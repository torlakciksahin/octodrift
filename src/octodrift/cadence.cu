// Joint search of all ON scans of a cadence, and forced photometry along candidate tracks.

struct Joint { int path; int combo; int pos; float score; };

// Largest value of each cell of a path-sum plane, and (last row of `out`) of all its paths together.
extern "C" __global__ void pool_plane(const unsigned short* __restrict__ plane, int npos, int npath, int ncell,
                                      const int* __restrict__ tiles, int tile, unsigned short* __restrict__ out) {
    const int c = (tiles ? tiles[blockIdx.x] : (int)blockIdx.x) * (tile / CELL) + threadIdx.x;  // tile / CELL threads
    if (c >= ncell) return;
    int all = 0;
    for (int p = 0; p < npath; ++p) {
        const unsigned short* v = plane + (size_t)p * npos + (size_t)c * CELL;
        int m = 0;
        for (int i = 0; i < CELL && c * CELL + i < npos; ++i) m = max(m, (int)v[i]);
        out[(size_t)p * ncell + c] = m;
        all = max(all, m);
    }
    out[(size_t)npath * ncell + c] = all;
}

// Path-sum planes of the ON scans (u16: (S/N + 4) * 2048), [path][position]. For each cell of the
// reference scan that is itself mildly positive, sum the other scans at the positions and drifts
// predicted by a small set of (drift refinement, acceleration) combinations.
extern "C" __global__ void joint_search(const unsigned short* __restrict__ ref,
                                        const unsigned short* const* __restrict__ other, int nother,
                                        int npos, int npath, int ncombo,
                                        const short* __restrict__ path_of,   // [path][combo][other]
                                        const int* __restrict__ shift,       // [path][combo][other]
                                        int smin, float threshold, float norm,
                                        const int* __restrict__ cells,       // cells to do, or null
                                        const unsigned short* __restrict__ top0,         // pooled planes
                                        const unsigned short* const* __restrict__ top, int ncell,
                                        const short* __restrict__ near_path, int nnear,  // [path][other][near]
                                        const int* __restrict__ near_shift,              // [path][other][lo, hi]; row npath: all paths
                                        Joint* __restrict__ out, unsigned int* __restrict__ count,
                                        unsigned int capacity) {
    __shared__ float bs[CELL];
    __shared__ int bp[CELL], bc[CELL];
    const int tid = threadIdx.x, pos = (cells ? cells[blockIdx.x] : (int)blockIdx.x) * CELL + tid;     // CELL threads
    __shared__ unsigned char go[256];
    const int cell = pos / CELL;
    // No track of this cell and path can beat the sum of the pooled maxima it could touch. Skipping
    // the ones that stay below threshold cannot change the result.
    const int need = (int)floorf((threshold / norm + 4.f * (nother + 1)) * 2048.f) - 2;
    // A cheaper and looser limit first: the best of any path in the cells any path could touch.
    __shared__ int part[CELL];
    int most = 0;
    for (int o = 0; o < nother; ++o) {
        const int* sh = near_shift + (npath * nother + o) * 2;
        const int a = max(0, cell * CELL + sh[0]) / CELL, b = min(npos - 1, cell * CELL + CELL - 1 + sh[1]);
        int m = 0;
        for (int x = a + tid; x * CELL <= b; x += CELL) m = max(m, (int)top[o][(size_t)npath * ncell + x]);
        part[tid] = m;
        __syncthreads();
        for (int i = 0; i < CELL; ++i) m = max(m, part[i]);
        most += m;
        __syncthreads();
    }
    for (int p = tid; p < npath; p += CELL) {
        int bound = top0[(size_t)p * ncell + cell];
        bool ok = bound >= smin && bound + most > need;
        for (int o = 0; ok && o < nother; ++o) {
            const int* sh = near_shift + (p * nother + o) * 2;
            const int a = max(0, cell * CELL + sh[0]) / CELL, b = min(npos - 1, cell * CELL + CELL - 1 + sh[1]);
            int m = 0;
            for (int j = 0; j < nnear; ++j) {
                const int q = near_path[(p * nother + o) * nnear + j];
                if (q < 0) break;
                for (int x = a; x * CELL <= b; ++x) m = max(m, (int)top[o][(size_t)q * ncell + x]);
            }
            ok = m >= smin;
            bound += m;
        }
        go[p] = ok && bound > need;
    }
    __syncthreads();
    int best = 0, bpath = 0, bcombo = 0;
    if (pos < npos)
        for (int p = 0; p < npath; ++p) {
            if (!go[p]) continue;
            const int s0 = ref[(size_t)p * npos + pos];
            if (s0 < smin) continue;
            for (int c = 0; c < ncombo; ++c) {
                int s = s0;
                const int row = (p * ncombo + c) * nother;
                for (int o = 0; o < nother; ++o) {
                    const int q = path_of[row + o], x = pos + shift[row + o];
                    const int v = (q >= 0 && x >= 0 && x < npos) ? other[o][(size_t)q * npos + x] : 0;
                    if (v < smin) { s = 0; break; }
                    s += v;
                }
                if (s > best) { best = s; bpath = p; bcombo = c; }
            }
        }
    bs[tid] = best ? (best / 2048.f - 4.f * (nother + 1)) * norm : -1e30f;
    bp[tid] = bpath; bc[tid] = bcombo;
    __syncthreads();
    if (tid == 0) {
        int m = 0;
        for (int i = 1; i < CELL; ++i) if (bs[i] > bs[m]) m = i;
        if (bs[m] > threshold) {
            const unsigned int slot = atomicAdd(count, 1u);
            if (slot < capacity) { Joint j = {bp[m], bc[m], pos + m, bs[m]}; out[slot] = j; }
        }
    }
}

struct Curve { float f, d, a, w; };     // channel at the pivot epoch, ch/row, ch/row^2, width

// S/N of a scan inside a box of width w that follows the curve. `cum` is the running sum of the
// normalised rows along frequency.
__device__ float box_snr(const float* __restrict__ cum, int n, int rows, float f, float d, float a,
                         float w, float t0) {
    float s = 0.f, v = 0.f;
    for (int t = 0; t < rows; ++t) {
        const float x = t0 + t, c = f + d * x + 0.5f * a * x * x;
        const float lo = c - 0.5f * w + 0.5f, hi = c + 0.5f * w + 0.5f;    // in cell edges
        if (lo < 1.f || hi > n - 1.f) continue;
        const int il = (int)ceilf(lo), ih = (int)floorf(hi);
        const float* r = cum + (size_t)t * n;                 // r[k] = sum of cells 0..k
        if (ih < il) { s += (hi - lo) * (r[ih] - r[ih - 1]); v += (hi - lo) * (hi - lo); continue; }
        const float a0 = il - lo, a1 = hi - ih;
        s += r[ih - 1] - r[il - 1] + a0 * (r[il - 1] - (il > 1 ? r[il - 2] : 0.f)) + a1 * (r[ih] - r[ih - 1]);
        v += (ih - il) + a0 * a0 + a1 * a1;
    }
    return v > 0.f ? s / sqrtf(v) : 0.f;
}

// The same with every row limited to `cap` S/N, so that a few bright rows of another signal that
// crosses the track do not count as a signal on it.
__device__ float box_snr_capped(const float* __restrict__ cum, int n, int rows, float f, float d, float a,
                                float w, float t0, float cap) {
    float s = 0.f;
    for (int t = 0; t < rows; ++t) s += fminf(box_snr(cum + (size_t)t * n, n, 1, f, d, a, w, t0 + t), cap);
    return s / sqrtf((float)rows);
}

// One block per candidate: maximise the joint ON S/N over a grid of small corrections, then report
// every scan along the best track. OFF scans take the best of +-2 half-width offsets.
extern "C" __global__ void follow_tracks(const float* const* __restrict__ cum, int nscan,
                                         const int* __restrict__ is_on, const float* __restrict__ epoch,
                                         const float* __restrict__ pivot,
                                         int n, int rows, const Curve* __restrict__ cand, int m,
                                         int nf, int nd, int na, float dstep, float amax,
                                         const int* __restrict__ real,      // rows that exist, per scan
                                         Curve* __restrict__ out, float* __restrict__ snr) {
    __shared__ float bs[256];
    __shared__ int bi[256];
    const int i = blockIdx.x, tid = threadIdx.x;               // 256 threads
    if (i >= m) return;
    const Curve c = cand[i];
    const float piv = pivot[i];             // the candidate is given at this epoch
    int non = 0;
    for (int s = 0; s < nscan; ++s) non += is_on[s];
    const float w = fmaxf(c.w, 1.f), ds = dstep * w;
    const float astep = na > 1 ? 2.f * amax / (na - 1) : 0.f;
    float best = -1e30f; int arg = 0;
    for (int q = tid; q < nf * nd * na; q += 256) {
        const int jf = q % nf, jd = (q / nf) % nd, ja = q / (nf * nd);
        const float f = c.f + (jf - (nf - 1) / 2) * 0.4f * w, d = c.d + (jd - (nd - 1) / 2) * ds,
                    a = c.a + (ja - (na - 1) / 2) * astep;
        float s = 0.f;
        for (int k = 0; k < nscan; ++k) if (is_on[k]) s += box_snr(cum[k], n, rows, f, d, a, w, epoch[k] - piv);
        if (s > best) { best = s; arg = q; }
    }
    bs[tid] = best; bi[tid] = arg;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (tid < h && bs[tid + h] > bs[tid]) { bs[tid] = bs[tid + h]; bi[tid] = bi[tid + h]; }
        __syncthreads();
    }
    const int q = bi[0];
    const float f = c.f + (q % nf - (nf - 1) / 2) * 0.4f * w, d = c.d + ((q / nf) % nd - (nd - 1) / 2) * ds,
                a = c.a + (q / (nf * nd) - (na - 1) / 2) * astep;
    if (tid < nscan) {
        float s = box_snr(cum[tid], n, rows, f, d, a, w, epoch[tid] - piv);
        if (!is_on[tid]) {
            // mean S/N of an ON row; the rows of a padded scan are scaled up to make up for the missing ones
            const float up = (float)rows / real[tid], cap = fmaxf(bs[0] / non / sqrtf((float)rows) * up, sqrtf(up));
            float z = -1e30f;
            for (int e = -2; e <= 2; ++e) {
                s = fmaxf(s, box_snr(cum[tid], n, rows, f + 0.5f * w * e, d, a, w, epoch[tid] - piv));
                z = fmaxf(z, box_snr_capped(cum[tid], n, rows, f + 0.5f * w * e, d, a, w, epoch[tid] - piv, cap));
            }
            s = fminf(s, z);
        }
        snr[i * nscan + tid] = s;
    }
    if (tid == 0) { Curve r = {f, d, a, c.w}; out[i] = r; }
}

// Joint ON S/N of `nshift` tracks parallel to each event, on both sides of it: a sample of what
// tracks of this very shape and width collect here without the signal. Rows are capped, so that a
// bright carrier which many of them cross for a row or two does not pass for scatter.
extern "C" __global__ void parallel_tracks(const float* const* __restrict__ cum, int nscan,
                                           const int* __restrict__ is_on, const float* __restrict__ epoch,
                                           int n, int rows, const Curve* __restrict__ cand, int m, int nshift,
                                           const float* __restrict__ cap,       // per event: largest S/N of a row
                                           float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * nshift) return;
    const Curve c = cand[i / nshift];
    const int j = i % nshift, side = j & 1 ? 1 : -1;
    const float w = fmaxf(c.w, 1.f), f = c.f + side * (j / 2 + 3) * (w + fabsf(c.d) * 0.5f);
    float s = 0.f; int non = 0;
    for (int k = 0; k < nscan; ++k)
        if (is_on[k]) { s += box_snr_capped(cum[k], n, rows, f, c.d, c.a, w, epoch[k], cap[i / nshift]); ++non; }
    out[i] = s / sqrtf((float)non);
}

// Flux and noise variance of every row of every scan inside a box that follows each curve.
extern "C" __global__ void track_rows(const float* const* __restrict__ cum, int nscan, int rows, int n,
                                      const float* __restrict__ epoch, const Curve* __restrict__ cand, int m,
                                      int tight,        // box of best S/N rather than one that holds all the flux
                                      float* __restrict__ flux, float* __restrict__ var) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;       // one thread per (event, scan, row)
    if (i >= m * nscan * rows) return;
    const int t = i % rows, k = i / rows % nscan;
    const Curve q = cand[i / rows / nscan];
    const float x = epoch[k] + t, v0 = fabsf(q.d + q.a * x),
                w = tight ? hypotf(fmaxf(q.w, 1.f), 0.8f * v0) : fmaxf(q.w, 1.f) + v0, c = q.f + q.d * x + 0.5f * q.a * x * x;
    const float lo = c - 0.5f * w + 0.5f, hi = c + 0.5f * w + 0.5f;
    flux[i] = 0.f; var[i] = 0.f;
    if (lo < 1.f || hi > n - 1.f) return;
    const float* r = cum[k] + (size_t)t * n;
    const int a = (int)floorf(lo), b = (int)floorf(hi);
    // A dropped row is normalised to zero, so its running sum is constant. It carries no evidence.
    if (r[min(n - 1, b + 8)] == r[max(0, a - 8)]) return;
    float s = 0.f, v = 0.f;
    for (int j = a; j <= b; ++j) {                              // cells touched, by overlap
        const float o = fminf(hi, j + 1.f) - fmaxf(lo, (float)j);
        if (o <= 0.f) continue;
        s += o * (r[j] - r[j - 1]); v += o * o;
    }
    flux[i] = s; var[i] = v;
}
