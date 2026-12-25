"""Readers for SIGPROC .fil and Breakthrough Listen .h5 filterbank files."""
import copy
import mmap
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

_FIL_STR = {"source_name", "rawdatafile"}
_FIL_DBL = {"az_start", "za_start", "src_raj", "src_dej", "tstart", "tsamp", "fch1", "foff",
            "refdm", "period"}
_FIL_INT = {"telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric", "nbits",
            "nsamples", "nchans", "nifs", "nbeams", "ibeam"}
BITSHUFFLE = 32008


def _fil_header(buf):
    pos, out = 0, {}

    def string():
        nonlocal pos
        (n,) = struct.unpack_from("<i", buf, pos)
        if not 0 < n < 256:
            raise ValueError("not a SIGPROC filterbank header")
        s = buf[pos + 4:pos + 4 + n].decode("ascii", "replace")
        pos += 4 + n
        return s

    if string() != "HEADER_START":
        raise ValueError("not a SIGPROC filterbank file")
    while (key := string()) != "HEADER_END":
        if key in _FIL_STR:
            out[key] = string()
        elif key in _FIL_DBL:
            (out[key],) = struct.unpack_from("<d", buf, pos)
            pos += 8
        elif key in _FIL_INT:
            (out[key],) = struct.unpack_from("<i", buf, pos)
            pos += 4
        else:
            raise ValueError(f"unknown filterbank header field {key!r}")
    return out, pos


class Spectrogram:
    """Lazy view of a (time, channel) power spectrogram on disk.

    Attributes: rows, channels, fch1 [MHz], foff [MHz], tsamp [s], tstart [MJD], source, fine
    (fine channels per coarse channel, or `channels` if unknown).
    """

    def __init__(self, path, fine=None):
        self.path = Path(path)
        self._h5 = None
        with open(self.path, "rb") as f:
            magic = f.read(8)
            if magic == b"\x89HDF\r\n\x1a\n":
                self._open_h5()
            else:
                f.seek(0)
                self._open_fil(f.read(1 << 16))
        if self.header.get("nifs", 1) != 1:
            raise ValueError("only single-polarisation (total power) products are supported")
        h = self.header
        self.fch1, self.foff = float(h["fch1"]), float(h["foff"])
        self.tsamp, self.tstart = float(h["tsamp"]), float(h.get("tstart", 0.0))
        name = h.get("source_name", "")
        self.source = name.decode() if isinstance(name, bytes) else str(name)
        self.fine = int(fine) if fine else self._guess_fine()
        self.file_rows, self.bin = self.rows, 1

    def binned(self, k):
        """The same file with every `k` rows averaged (rows left over at the end are dropped)."""
        s = copy.copy(self)
        s.bin, s.rows, s.tsamp = self.bin * k, self.rows // k, self.tsamp * k
        return s

    def _open_fil(self, head):
        self.header, self._data_start = _fil_header(head)
        kind = {8: "u1", 16: "<u2", 32: "<f4"}.get(self.header["nbits"])
        if kind is None:
            raise ValueError(f"only 8, 16 and 32-bit data are supported, not {self.header['nbits']}-bit")
        self.channels = self.header["nchans"]
        size = os.path.getsize(self.path) - self._data_start
        self.rows = size // (np.dtype(kind).itemsize * self.channels * self.header.get("nifs", 1))
        self._raw = np.memmap(self.path, kind, "r", self._data_start, (self.rows, self.channels))

    def _open_h5(self):
        import h5py
        try:
            import hdf5plugin  # noqa: F401  (registers bitshuffle for the h5py path)
        except ImportError:
            pass
        self._h5 = h5py.File(self.path, "r")
        d = self._h5["data"]
        self.header = {k: v for k, v in d.attrs.items() if k != "DIMENSION_LABELS"}
        self.rows, self.channels = d.shape[0], d.shape[2]
        self.header["nifs"] = d.shape[1]
        self._data = d

    def _guess_fine(self):
        n = int(self.header.get("nfpc", 0) or 0)            # the file may say so itself
        if n > 1 and self.channels % n == 0:
            return n
        # Green Bank high-resolution products have 2^20 channels per coarse channel; older ones have
        # 1,033,216 or 999,424, which follows from the channel width (2.9297 MHz per coarse channel).
        width = 187.5e6 / 64 / abs(self.foff * 1e6) if self.foff else 0
        for n in (1 << 20, 1033216, 999424):
            if self.channels % n == 0 and abs(width / n - 1) < 1e-3:
                return n
        for n in (1 << 20, 1033216, 999424, 1 << 19, 1 << 18, 1 << 17):
            if self.channels % n == 0:
                return n
        return self.channels

    def frequency(self, channel):
        """Sky frequency in MHz of a (fractional) channel index."""
        return self.fch1 + self.foff * np.asarray(channel, float)

    def binned_source(self):
        s = copy.copy(self)
        s.rows, s.bin = self.file_rows, 1
        return s

    # -- host reads -----------------------------------------------------------------------------
    def read(self, c0, c1, out=None, pool=None):
        """Channels [c0, c1) of every row as float32."""
        if self.bin > 1:
            x = self.binned_source().read(c0, c1, pool=pool)[:self.rows * self.bin]
            x = x.reshape(self.rows, self.bin, -1).mean(1)
            if out is None:
                return x
            out[...] = x
            return out
        if out is None:
            out = np.empty((self.rows, c1 - c0), "f4")
        if self._h5 is not None:
            out[...] = self._data[:, 0, c0:c1]
        elif pool is None:
            out[...] = self._raw[:, c0:c1]
        else:
            list(pool.map(lambda t: np.copyto(out[t], self._raw[t, c0:c1]), range(self.rows)))
        return out

    # -- compressed chunk access for GPU decoding -------------------------------------------------
    @cached_property
    def packed(self):
        """Chunk table for direct GPU decoding, or None if the layout is not supported."""
        if self._h5 is None or self._data.chunks is None or self._data.dtype != np.dtype("<f4"):
            return None
        f = self._data._filters
        ct, _, cc = self._data.chunks
        if list(f) != [str(BITSHUFFLE)] or len(f[str(BITSHUFFLE)]) < 5 or f[str(BITSHUFFLE)][4] != 2:
            return None
        block = f[str(BITSHUFFLE)][3] or 2048
        if cc % block or block % 8 or self.channels % cc:
            return None
        rows = []
        self._data.id.chunk_iter(lambda c: rows.append((c.chunk_offset[0], c.chunk_offset[2],
                                                        c.byte_offset, c.size, c.filter_mask)))
        tab = np.array(rows, "i8")
        if len(tab) != -(-self.file_rows // ct) * (self.channels // cc) or tab[:, 4].any():
            return None
        tab = tab[np.lexsort((tab[:, 0], tab[:, 1]))]
        fh = open(self.path, "rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return dict(table=tab, ct=ct, cc=cc, block=block, walked={}, mm=mm, file=fh)

    def close(self):
        if self._h5 is not None:
            self._h5.close()


@lru_cache(maxsize=None)
def load_stream(slot, device=0):
    """GPU stream for read-ahead slot 0 or 1. CuPy keeps a separate memory pool per stream, so new
    streams for every file would leave the memory of the old ones allocated."""
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.cuda.Stream()


_SPARE = []         # pinned buffers of closed loaders; allocating one takes longer than filling it


class GpuLoader:
    """Moves channel ranges to the GPU through pinned memory, decoding bitshuffle there."""

    def __init__(self, spec, channels, threads=8):
        import cupy as cp
        self.cp, self.spec = cp, spec
        self.pool = ThreadPoolExecutor(threads)
        self.host = np.empty(0, "u1")               # pinned, grown on demand
        self.dev = cp.empty((spec.file_rows, channels), "f4")

    def close(self):
        self.pool.shutdown(wait=True)
        if self.host is not None and len(self.host) and len(_SPARE) < 2:
            _SPARE.append(self.host)
        self.host = self.dev = None

    def _reserve(self, size):
        if size > len(self.host):
            try:
                self.host = _SPARE.pop()            # several scans may be read at once
            except IndexError:
                pass
        if size > len(self.host):
            self.host = np.frombuffer(self.cp.cuda.alloc_pinned_memory(int(size * 1.05) + 64), "u1")

    def _read(self, off, size, at):
        """Positioned read into pinned memory (each worker opens its own handle)."""
        with open(self.spec.path, "rb", buffering=0) as f:
            f.seek(off)
            view = memoryview(self.host)[at:at + size]
            done = 0
            while done < size:
                k = f.readinto(view[done:])
                if not k:
                    raise EOFError(f"{self.spec.path}: file is truncated")
                done += k

    def load(self, c0, c1):
        """Channels [c0, c1) as a GPU array, valid until the next load."""
        return self.prepare(c0, c1)()

    def prepare(self, c0, c1):
        """Read [c0, c1) into host memory. The returned function moves it to the GPU and must run
        before the next call of `prepare`."""
        finish, k, rows = self._prepare(c0, c1), self.spec.bin, self.spec.rows
        return finish if k == 1 else lambda: finish()[:rows * k].reshape(rows, k, -1).mean(1)

    def _prepare(self, c0, c1):
        cp, sp, n = self.cp, self.spec, c1 - c0
        dev = self.dev if n == self.dev.shape[1] else cp.empty((sp.file_rows, n), "f4")
        pk = sp.packed
        unit = 0 if pk is None else pk["block"] if pk["ct"] == 1 else pk["cc"]
        if pk is None or c0 % unit or c1 % unit or sp.file_rows % pk["ct"]:
            rows, kind = sp.file_rows, np.dtype("f4") if sp._h5 is not None else sp._raw.dtype
            b = kind.itemsize
            self._reserve(rows * n * b)
            host = self.host[:rows * n * b].view(kind).reshape(rows, n)
            if sp._h5 is None:
                row = sp.channels * b
                list(self.pool.map(lambda t: self._read(sp._data_start + t * row + c0 * b, n * b,
                                                        t * n * b), range(rows)))
            else:
                sp.binned_source().read(c0, c1, host)

            def finish():
                if b == 4:
                    dev.set(host)
                else:
                    dev[...] = cp.asarray(host)
                return dev
            return finish
        return self._load_packed(pk, c0, c1, dev)

    def _load_packed(self, pk, c0, c1, dev):
        n = c1 - c0
        tab = pk["table"]
        ct, cc, block, walked = pk["ct"], pk["cc"], pk["block"], pk["walked"]
        per = ct * cc // block
        tab = tab[(tab[:, 1] + cc > c0) & (tab[:, 1] < c1)]
        tab = tab[np.argsort(tab[:, 2])]
        # Blocks b0..b1 of every chunk are needed. A chunk is a chain of length-prefixed blocks: read
        # it from the start unless an earlier window already recorded where its blocks lie.
        b0, b1 = (np.clip(c - tab[:, 1], 0, cc) // block if ct == 1 else np.full(len(tab), v)
                  for c, v in ((c0, 0), (c1, per)))
        known = [walked.get(int(o)) for o in tab[:, 2]]
        skip = np.array([0 if k is None or not i else k[i] for k, i in zip(known, b0)], "i8")
        longest = 4 + 4 * block + 4 * block // 255 + 16          # LZ4 bound for one block
        upto = [s if j == per else min(s, 12 + j * longest) if k is None else k[j]
                for k, j, s in zip(known, b1, tab[:, 3])]
        start, size = tab[:, 2] + skip, np.array(upto, "i8") - skip
        # Chunks of one row are normally neighbours on disk: read whole extents, not chunks.
        new = np.concatenate([[True], start[1:] - (start[:-1] + size[:-1]) > 1 << 16])
        first = np.flatnonzero(new)
        last = np.concatenate([first[1:], [len(tab)]]) - 1
        ext_lo, ext_hi = start[first], start[last] + size[last]
        ext_at = np.concatenate([[0], np.cumsum(ext_hi - ext_lo)])
        total = int(ext_at[-1])
        self._reserve(total)
        at = start - ext_lo[np.cumsum(new) - 1] + ext_at[np.cumsum(new) - 1]
        step = 1 << 22
        jobs = [(int(lo + o), int(min(step, hi - lo - o)), int(p + o))
                for lo, hi, p in zip(ext_lo, ext_hi, ext_at) for o in range(0, int(hi - lo), step)]
        list(self.pool.map(lambda j: self._read(*j), jobs))
        h = self.host
        off, csz, dest = [], [], []
        begin = np.where(skip > 0, b0, 0)
        for lo, want, hi in sorted(set(zip(begin.tolist(), b0.tolist(), b1.tolist()))):
            g = np.flatnonzero((begin == lo) & (b0 == want) & (b1 == hi))    # chunks that need the same blocks
            end = hi == per
            pos = at[g] + (12 if lo == 0 else 0)    # 8-byte size + 4-byte block size
            head = np.empty((len(g), hi - lo + 1), "i8")
            for b in range(hi - lo):                # block headers are big-endian lengths
                head[:, b] = pos
                pos = pos + 4 + (h[pos].astype("i8") << 24 | h[pos + 1].astype("i8") << 16
                                 | h[pos + 2].astype("i8") << 8 | h[pos + 3])
            head[:, -1] = pos
            if np.any(pos > at[g] + size[g]) or end and np.any(pos != at[g] + size[g]):
                raise ValueError(f"{self.spec.path}: unexpected bitshuffle chunk layout")
            if lo == 0 and end:
                for i, k in zip(g, head):
                    walked[int(tab[i, 2])] = k - at[i]
            use = want - lo
            inner = np.arange(lo + use, hi) * block              # element offset inside a chunk (row-major)
            off.append(head[:, use:-1] + 4)
            csz.append(np.diff(head[:, use:], axis=1) - 4)
            dest.append((tab[g, 0:1] + inner // cc) * n + (tab[g, 1:2] - c0) + inner % cc)
        off, csz, dest = (np.concatenate([v.ravel() for v in x]) for x in (off, csz, dest))
        csz = csz.astype("i4")
        return lambda: self._decode(h, total, off, csz, dest, block, dev)

    def _decode(self, h, total, off, csz, dest, block, dev):
        cp, m = self.cp, off.size
        packed = cp.empty(total + 8, "u1")
        packed[:total].set(h[:total])
        mod = _unpack_module()
        planes, bad = cp.empty(m * block * 4, "u1"), cp.zeros(1, "i4")
        mod.get_function("lz4_blocks")((-(-m // 64),), (64,), (
            packed, cp.asarray(off), cp.asarray(csz), np.int32(m),
            np.int32(block * 4), planes, bad))
        mod.get_function("unshuffle")((m,), (64,), (planes, np.int32(m), np.int32(block),
                                                    cp.asarray(dest), dev))
        if int(bad[0]):
            raise ValueError(f"{self.spec.path}: {int(bad[0])} corrupt compressed blocks")
        return dev


_MOD = None


def _unpack_module():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=(Path(__file__).parent / "unpack.cu").read_text())
    return _MOD
