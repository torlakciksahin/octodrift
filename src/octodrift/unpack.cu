// GPU decoder for HDF5 bitshuffle+LZ4 chunks (the Breakthrough Listen archive format).
// Each compressed block (8 KiB of float32 by default) is decoded by one thread, then its bit
// planes are transposed back in place on the output.


extern "C" __global__ void lz4_blocks(const unsigned char* __restrict__ src,
                                      const long long* __restrict__ offset, const int* __restrict__ csize,
                                      int nblocks, int block_bytes, unsigned char* __restrict__ out,
                                      int* __restrict__ bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    const unsigned char* s = src + offset[i];
    const unsigned char* const end = s + csize[i];
    unsigned char* const base = out + (size_t)i * block_bytes;
    unsigned char* d = base;
    unsigned char* const dend = base + block_bytes;
    while (s < end) {
        const unsigned int token = *s++;
        unsigned int len = token >> 4, b;
        if (len == 15) do { b = s < end ? *s++ : 0; len += b; } while (b == 255);
        if (len > (size_t)(end - s) || len > (size_t)(dend - d)) { atomicAdd(bad, 1); return; }
        while (len && ((size_t)d & 3)) { *d++ = *s++; --len; }
        // funnel-shift word copies for the (long) literal runs of noise bits
        const unsigned int sh = 8 * ((size_t)s & 3);
        const unsigned int* sw = (const unsigned int*)((size_t)s & ~(size_t)3);
        unsigned int w0 = len >= 8 ? *sw : 0;
        while (len >= 8) {
            const unsigned int w1 = sw[1];
            *(unsigned int*)d = __funnelshift_r(w0, w1, sh);
            w0 = w1; ++sw; d += 4; s += 4; len -= 4;
        }
        while (len) { *d++ = *s++; --len; }
        if (s >= end) break;                                   // last sequence has no match
        const unsigned int dist = s[0] | (unsigned int)s[1] << 8;
        s += 2;
        unsigned int m = token & 15;
        if (m == 15) do { b = s < end ? *s++ : 0; m += b; } while (b == 255);
        m += 4;
        if (dist == 0 || dist > (size_t)(d - base) || m > (size_t)(dend - d)) { atomicAdd(bad, 1); return; }
        if (dist >= 4 || dist == 1) {
            while (m && ((size_t)d & 3)) { *d = *(d - dist); ++d; --m; }
            if (dist == 1) {
                const unsigned int v = 0x01010101u * *(d - 1);
                while (m >= 4) { *(unsigned int*)d = v; d += 4; m -= 4; }
            } else if ((dist & 3) == 0) {
                while (m >= 4) { *(unsigned int*)d = *(unsigned int*)(d - dist); d += 4; m -= 4; }
            }
        }
        while (m) { *d = *(d - dist); ++d; --m; }
    }
    if (d != dend) atomicAdd(bad, 1);
}

// Bit planes -> float32. Rows of the output are `n` channels wide; chunk c starts at dest[c].
extern "C" __global__ void unshuffle(const unsigned char* __restrict__ planes, int nblocks, int elems,
                                     const long long* __restrict__ dest, float* __restrict__ y) {
    const int i = blockIdx.x;
    const int stride = elems / 8;                              // bytes per bit plane
    const unsigned char* p = planes + (size_t)i * elems * 4;
    for (int byte = threadIdx.x; byte < stride; byte += blockDim.x) {
        unsigned int pl[32];
        #pragma unroll
        for (int b = 0; b < 32; ++b) pl[b] = p[b * stride + byte];
        for (int bit = 0; bit < 8; ++bit) {
            unsigned int v = 0;
            #pragma unroll
            for (int b = 0; b < 32; ++b) v |= ((pl[b] >> bit) & 1u) << b;
            y[dest[i] + byte * 8 + bit] = __uint_as_float(v);
        }
    }
}
