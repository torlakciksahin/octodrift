// Fused drift-search kernel for 16-row spectrograms (one compiled variant per grid level type).
//
// A tile of the spectrogram is read into on-chip shared memory once, and every drift trial for
// that tile is evaluated there. Tree codes that write each drift block back to device memory are
// limited by memory bandwidth; this kernel is limited by arithmetic.
//
// With PLANES=1 it writes every path sum instead of the best per cell (used by the cadence search).
//
// Compile-time constants: HALF (1: half-channel grid), TILE_W, MARGIN, NTRIAL, CELL,
// NTHREAD, PIECES and PATHS (unrolled path sums generated from bank.py),
// and the trial tables c_block, c_sign, c_kernel.
// PULSE (0: summed power, 1: burst statistic) with PULSE_CUT.

#define SEG 16
#define BUF_W (TILE_W + 16)
#if HALF
#define X_W ((TILE_W + 2 * MARGIN) / 2 + 4)
#else
#define X_W (TILE_W + 2 * MARGIN + 4)
#endif

struct Cand { int tag; int pos; float score; int pad; };   // tag = tag_base | trial << 8 | path


__device__ __forceinline__ float statistic(float z) {
#if PULSE
    return fmaxf(z - PULSE_CUT, 0.f);     // only rows that stand out on their own count
#else
    return z;
#endif
}

extern "C" __global__ void search_level(const float* __restrict__ y, int n,
                                        const int* __restrict__ tiles, int tag_base,
                                        float threshold, Cand* __restrict__ out,
                                        unsigned int* __restrict__ count, unsigned int capacity) {
    __shared__ float x[SEG][X_W];
    __shared__ float u[SEG][BUF_W];
    __shared__ float s1[SEG][BUF_W];
    const int tid = threadIdx.x;
    const int npos = HALF ? 2 * n : n;
    const int h0 = (tiles ? tiles[blockIdx.x] : (int)blockIdx.x) * TILE_W;
    const int c0 = (HALF ? (h0 - MARGIN) / 2 : h0 - MARGIN) - 1;     // column held in x[.][0]

    for (int j = tid; j < X_W; j += NTHREAD) {
        const int c = c0 + j;
        const bool in = c >= 0 && c < n;
        #pragma unroll
        for (int t = 0; t < SEG; ++t) x[t][j] = in ? y[(size_t)t * n + c] : 0.f;
    }
    __syncthreads();

    float best[2] = {-1e30f, -1e30f};    // per sign: threads run against frequency for sign -1
    int   arg[2]  = {0, 0};

    for (int tr = 0; tr < NTRIAL; ++tr) {
        const int b = c_block[tr], sg = c_sign[tr];
        const int p0 = (sg > 0 ? 0 : TILE_W - 1) + MARGIN + sg * tid, dp = sg * b;
#if HALF
        const float ka[8] = {c_kernel[tr][0], c_kernel[tr][1], c_kernel[tr][2], c_kernel[tr][3],
                             c_kernel[tr][4], c_kernel[tr][5], c_kernel[tr][6], c_kernel[tr][7]};
#else
        const float w0 = c_kernel[tr][0], w1 = c_kernel[tr][1],
                    w2 = c_kernel[tr][2], w3 = c_kernel[tr][3];
#endif
        if (tid < BUF_W) {
            #pragma unroll
            for (int t = 0; t < SEG; ++t) {
                const int p = p0 + dp * t;
#if HALF
                const float* v = &x[t][p >> 1];
                const bool h = p & 1;
                const float w0 = h ? ka[4] : ka[0], w1 = h ? ka[5] : ka[1],
                            w2 = h ? ka[6] : ka[2], w3 = h ? ka[7] : ka[3];
#else
                const float* v = &x[t][p];
#endif
                u[t][tid] = statistic(w0 * v[0] + w1 * v[1] + w2 * v[2] + w3 * v[3]);
            }
        }
        __syncthreads();

        // Four slopes for each 4-row piece.
        if (tid < BUF_W - 3) {
            PIECES
        }
        __syncthreads();

        // Sixteen full paths.
        if (tid < TILE_W) {
            const int d = sg > 0 ? 0 : 1;
            float s;
#if PLANES
            const int pos = h0 + (sg > 0 ? tid : TILE_W - 1 - tid);
#define KEEP(k) if (pos < npos) \
            ((unsigned short*)out)[(size_t)(tr * SEG + k) * npos + pos] = \
                (unsigned short)fminf(fmaxf((s * 0.25f + 4.f) * 2048.f, 0.f), 65535.f);
#else
#define KEEP(k) if (s > best[d]) { best[d] = s; arg[d] = tr << 8 | k; }
#endif
            PATHS
        }
        __syncthreads();
    }

#if !PLANES
    // Best trial per cell of CELL positions.
    int* iu = (int*)&u[0][0];
    if (tid < TILE_W) {
        s1[0][tid] = best[0];               iu[tid] = arg[0];
        s1[1][TILE_W - 1 - tid] = best[1];  iu[TILE_W + TILE_W - 1 - tid] = arg[1];
    }
    __syncthreads();
    if (tid < TILE_W / CELL) {
        float m = -1e30f; int a = 0, at = 0;
        for (int i = tid * CELL; i < (tid + 1) * CELL; ++i)
            for (int d = 0; d < 2; ++d)
                if (s1[d][i] > m) { m = s1[d][i]; a = iu[d * TILE_W + i]; at = i; }
        m *= 0.25f;                                                    // 1 / sqrt(16)
        if (m > threshold && h0 + at < npos) {
            unsigned int slot = atomicAdd(count, 1u);
            if (slot < capacity) {
                Cand c = {tag_base | a, h0 + at, m, 0};
                out[slot] = c;
            }
        }
    }
#endif
}
