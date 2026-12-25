// Normalisation, grid decimation, candidate selection, blanking and track profiles.

struct Cand { int tag; int pos; float score; int pad; };
struct Track { float f0; float slope; float half; float score; };   // channels, channels/step

// ---- Noise statistics -------------------------------------------------------------------------
// One GPU block per (row, frequency block). Start from the median and quartile of 256 samples,
// then refine with clipped moments over the whole block, so strong interference is ignored.
extern "C" __global__ void block_stats(const float* __restrict__ raw, int n, int width,
                                       float clip, float* __restrict__ mu, float* __restrict__ sd,
                                       const int* __restrict__ list) {      // list: blocks to do, or null
    __shared__ float s[256];
    __shared__ float acc[256][3];
    const int tid = threadIdx.x;                                // 256 threads
    const int t = blockIdx.y, b = blockIdx.x;
    const float* r = raw + (size_t)t * n + (size_t)(list ? list[b] : b) * width;
    s[tid] = r[(size_t)tid * width / 256];
    __syncthreads();
    for (int k = 2; k <= 256; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = tid ^ j;
            if (i > tid) {
                bool up = (tid & k) == 0;
                float a = s[tid], c = s[i];
                if ((a > c) == up) { s[tid] = c; s[i] = a; }
            }
            __syncthreads();
        }
    float m = 0.5f * (s[127] + s[128]);
    float sigma = 1.4826f * (m - s[64]);                        // lower side: free of RFI
    for (int pass = 0; pass < 3; ++pass) {
        float a = 0, a2 = 0, c = 0;
        const float lo = m - clip * sigma, hi = m + clip * sigma;
        for (int i = tid; i < width; i += 256) {
            float v = r[i];
            if (v >= lo && v <= hi) { v -= m; a += v; a2 += v * v; c += 1.f; }
        }
        acc[tid][0] = a; acc[tid][1] = a2; acc[tid][2] = c;
        __syncthreads();
        for (int h = 128; h > 0; h >>= 1) {
            if (tid < h) for (int q = 0; q < 3; ++q) acc[tid][q] += acc[tid + h][q];
            __syncthreads();
        }
        const float cnt = fmaxf(acc[0][2], 1.f), dm = acc[0][0] / cnt;
        sigma = sqrtf(fmaxf(acc[0][1] / cnt - dm * dm, 0.f));
        m += dm;
        __syncthreads();
    }
    if (tid == 0) { mu[(size_t)t * gridDim.x + b] = m; sd[(size_t)t * gridDim.x + b] = sigma; }
}

// Subtract the interpolated mean and divide by the interpolated sigma. The centre channel of
// every `fine` channels holds the digitiser's DC offset and is dropped (fine = 0: keep all).
extern "C" __global__ void normalise(const float* __restrict__ raw, int n, int rows, int width, int nb,
                                     int fine, int first,
                                     const float* __restrict__ mu, const float* __restrict__ sd,
                                     float* __restrict__ y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float g = (c + 0.5f) / width - 0.5f;
    int b = (int)floorf(g);
    float w = g - b;
    if (b < 0) { b = 0; w = 0; }
    if (b >= nb - 1) { b = nb - 1; w = 0; }
    const int b1 = b + 1 < nb ? b + 1 : b;
    const float share = w;
    const bool dc = fine > 1 && (c + first) % fine == fine / 2;
    for (int t = 0; t < rows; ++t) {
        // An empty block (padding, dead channels) says nothing about its neighbour.
        const bool e0 = !(sd[t * nb + b] > 0.f), e1 = !(sd[t * nb + b1] > 0.f);
        w = e0 ? 1.f : e1 ? 0.f : share;
        const float m = mu[t * nb + b] * (1 - w) + mu[t * nb + b1] * w;
        const float s = sd[t * nb + b] * (1 - w) + sd[t * nb + b1] * w;
        const float v = raw[(size_t)t * n + c];
        const bool empty = (share < 0.5f ? e0 : e1) && v == 0.f;
        y[(size_t)t * n + c] = (!dc && !empty && s > 0.f && isfinite(v)) ? (v - m) / s : 0.f;
    }
}

// ---- Local background -------------------------------------------------------------------------
// Some interference has smooth structure about 100 channels wide. A noise estimate over thousands of
// channels takes that for noise and hides narrow signals. In the blocks of `list` the background is
// the median of LW channels every LW/2, and the noise follows from the radiometer equation, raised
// where the pixels still scatter more than that (lower half of SW channels every SW/2). Only templates
// much narrower than LW may use the result: a signal that fills the window would be its own background.
// Zeros are missing data.
#define LW 32
#define SW 256
#define LFIRST 26                            // hops computed before the first channel of a block
#define SFIRST 1
template <int N> __device__ __forceinline__ void sort_shared(float* s, int tid) {
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = tid ^ j;
            if (i > tid) {
                const bool up = (tid & k) == 0;
                const float a = s[tid], c = s[i];
                if ((a > c) == up) { s[tid] = c; s[i] = a; }
            }
            __syncthreads();
        }
}

// level[(block * hops + hop), row]: one block of LW threads per value
extern "C" __global__ void local_level(const float* __restrict__ raw, int n, int width, int hops, int rows, float bias,
                                       const int* __restrict__ list, float* __restrict__ level) {
    __shared__ float s[LW];
    const int tid = threadIdx.x, q = blockIdx.x, t = blockIdx.y;
    int c = list[q / hops] * width + (q % hops - LFIRST) * (LW / 2);
    c = min(max(c, 0), n - LW);
    s[tid] = raw[(size_t)t * n + c + tid];
    __syncthreads();
    sort_shared<LW>(s, tid);
    if (tid == 0) {
        int z = 0;
        while (z < LW && !(s[z] > 0.f)) ++z;
        const int m = LW - z;
        level[(size_t)q * rows + t] = m ? 0.5f * (s[z + (m - 1) / 2] + s[z + m / 2]) * bias : 0.f;
    }
}

__device__ __forceinline__ float local_z(const float* __restrict__ raw, int n, const float* __restrict__ level,
                                         int block, int hops, int rows, int t, int c0, int j, float root) {
    const int c = c0 + j;
    if (c < 0 || c >= n) return 0.f;
    const float g = (j + 0.5f - LW / 2) / (LW / 2) + LFIRST;
    const int i = (int)g;
    const float u = g - i, b0 = level[((size_t)block * hops + i) * rows + t],
                b1 = level[((size_t)block * hops + i + 1) * rows + t];
    const float b = b0 > 0.f && b1 > 0.f ? b0 * (1 - u) + b1 * u : fmaxf(b0, b1);
    const float v = raw[(size_t)t * n + c];
    return b > 0.f && v > 0.f && isfinite(v) ? (v - b) / b * root : 0.f;
}

// spread[(block * steps + step), row]: median minus 16th percentile; one block of SW threads per value
extern "C" __global__ void local_spread(const float* __restrict__ raw, int n, int width, int hops, int steps, int rows,
                                        float root, const int* __restrict__ list, const float* __restrict__ level,
                                        float* __restrict__ spread) {
    __shared__ float s[SW];
    const int tid = threadIdx.x, q = blockIdx.x, t = blockIdx.y, c0 = list[q / steps] * width;
    int j = (q % steps - SFIRST) * (SW / 2);
    j = min(max(c0 + j, 0), n - SW) - c0;
    s[tid] = local_z(raw, n, level, q / steps, hops, rows, t, c0, j + tid, root);
    __syncthreads();
    sort_shared<SW>(s, tid);
    if (tid == 0) spread[(size_t)q * rows + t] = s[SW / 2] - s[41];
}

extern "C" __global__ void local_apply(const float* __restrict__ raw, int n, int width, int hops, int steps, int rows,
                                       float root, int fine, int first, const int* __restrict__ list,
                                       const float* __restrict__ level, const float* __restrict__ spread,
                                       float* __restrict__ y) {
    const int q = blockIdx.x / (width / 256), j = blockIdx.x % (width / 256) * 256 + threadIdx.x;   // 256 threads
    const int c0 = list[q] * width, c = c0 + j;
    if (c >= n) return;
    const bool dc = fine > 1 && (c + first) % fine == fine / 2;
    const float g = (j + 0.5f - SW / 2) / (SW / 2) + SFIRST;
    const int i = (int)g;
    const float u = g - i;
    for (int t = 0; t < rows; ++t) {
        const float sd = spread[((size_t)q * steps + i) * rows + t] * (1 - u) + spread[((size_t)q * steps + i + 1) * rows + t] * u;
        y[(size_t)t * n + c] = dc ? 0.f : local_z(raw, n, level, q, hops, rows, t, c0, j, root) / fmaxf(sd, 1.f);
    }
}

// Cheap test for blocks where some row has an unusual plain mean or spread (one flag per block).
extern "C" __global__ void burst_flags(const float* __restrict__ y, int n, int rows, int width,
                                       float max_mean, float max_sd, unsigned char* __restrict__ flag) {
    __shared__ float a[32], q[32];
    __shared__ int hit;
    const int tid = threadIdx.x, b = blockIdx.x;                // 32 threads
    if (tid == 0) hit = 0;
    for (int t = 0; t < rows; ++t) {
        const float* r = y + (size_t)t * n + (size_t)b * width;
        float s = 0.f, s2 = 0.f;
        for (int i = tid; i < width; i += 32) { s += r[i]; s2 += r[i] * r[i]; }
        a[tid] = s; q[tid] = s2;
        __syncthreads();
        for (int h = 16; h > 0; h >>= 1) {
            if (tid < h) { a[tid] += a[tid + h]; q[tid] += q[tid + h]; }
            __syncthreads();
        }
        if (tid == 0) {
            const float m = a[0] / width, v = q[0] / width - m * m;
            if (fabsf(m) > max_mean || v > max_sd * max_sd) hit = 1;
        }
        __syncthreads();
    }
    if (tid == 0) flag[b] = hit;
}

// Remove wideband bursts: where the clipped mean or spread of `width` normalised channels in one row
// is far from the typical row of the same channels (mu0, sd0), bring that row back to the typical
// level. Steady wide signals raise every row and are left alone, as are blocks that look like noise,
// so the estimate adds no error to clean data. Tones are narrower than a block and barely move it.
extern "C" __global__ void flatten(float* __restrict__ y, int n, int rows, int width,
                                   const int* __restrict__ list, int m0, float max_mean, float max_sd,
                                   const float* __restrict__ mu, const float* __restrict__ sd,
                                   const float* __restrict__ mu0, const float* __restrict__ sd0) {
    const int j = blockIdx.x;                                   // `width` threads per listed block
    if (threadIdx.x >= width || j >= m0) return;
    const size_t c = (size_t)list[j] * width + threadIdx.x;
    const float base = mu0[j], spread = fmaxf(sd0[j], 1.f);
    for (int t = 0; t < rows; ++t) {
        const float m = mu[(size_t)t * m0 + j], s = sd[(size_t)t * m0 + j];
        if (fabsf(m - base) <= max_mean * spread && s <= max_sd * spread) continue;
        float* v = y + (size_t)t * n + c;
        if (*v != 0.f) *v = (*v - m) * spread / fmaxf(s, spread) + base;
    }
}

// Next grid level: sum channel pairs, keep unit variance.
extern "C" __global__ void decimate(const float* __restrict__ y, int n, int rows, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, m = n / 2;
    if (c >= m) return;
    for (int t = 0; t < rows; ++t)
        out[(size_t)t * m + c] = (y[(size_t)t * n + 2 * c] + y[(size_t)t * n + 2 * c + 1]) * 0.70710678f;
}

// ---- Candidate selection ----------------------------------------------------------------------
// Tracks sorted by mid-scan frequency. A track is kept in this round unless a stronger one
// touches it in some row; the losers are not discarded, they are re-tested after the winner is
// blanked. `reach` bounds how far apart in mid-scan frequency two touching tracks can be.
extern "C" __global__ void select_tracks(const Track* __restrict__ tr, const float* __restrict__ mid,
                                         int m, int rows, float reach, float pad,
                                         unsigned char* __restrict__ keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const Track a = tr[i];
    const float last = rows - 1;
    unsigned char ok = 1;
    for (int dir = -1; dir <= 1 && ok; dir += 2)
        for (int j = i + dir; j >= 0 && j < m && fabsf(mid[j] - mid[i]) <= reach; j += dir) {
            const Track b = tr[j];
            if (b.score < a.score || (b.score == a.score && j > i)) continue;
            const float d0 = b.f0 - a.f0, d1 = d0 + (b.slope - a.slope) * last;
            const float gap = d0 * d1 <= 0.f ? 0.f : fminf(fabsf(d0), fabsf(d1));
            if (gap <= a.half + b.half + pad) { ok = 0; break; }
        }
    keep[i] = ok;
}

// The same for final tracks of a cadence, except that a stronger track only wins if it could supply
// the fraction `explain` of the weaker score. Interference that merely crosses or underlies a signal
// does not remove it. The supply is summed over the rows of all ON scans. In a row it is the S/N of
// the stronger track, reduced for the difference in width. Off the track
// itself it is that at the peaks of sinc^2 sidelobes, `skirt` times stronger than those of a pure tone.
// `snr`: [track][scan] in the ordinary copy of the data; `local`: the same in the local copy, where
// tracks with narrow[i] set were measured. Both are given for every track.
extern "C" __global__ void claim_tracks(const Track* __restrict__ tr, const float* __restrict__ mid,
                                        int m, int rows, float reach, float pad, float explain, float skirt,
                                        const float* __restrict__ accel, const float* __restrict__ width,
                                        const float* __restrict__ epoch, int scans,
                                        const float* __restrict__ snr, const float* __restrict__ local,
                                        const unsigned char* __restrict__ narrow, unsigned char* __restrict__ keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const Track a = tr[i];
    const float last = rows - 1, wa = fmaxf(width[i], 1.f);
    const float need = explain * a.score * sqrtf((float)scans);
    const float* z = narrow[i] ? local : snr;
    unsigned char ok = 1;
    for (int dir = -1; dir <= 1 && ok; dir += 2)
        for (int j = i + dir; j >= 0 && j < m && fabsf(mid[j] - mid[i]) <= reach; j += dir) {
            const Track b = tr[j];
            if (b.score < a.score || (b.score == a.score && j > i)) continue;
            const float d0 = b.f0 - a.f0, d1 = d0 + (b.slope - a.slope) * last;
            const float gap = d0 * d1 <= 0.f ? 0.f : fminf(fabsf(d0), fabsf(d1));
            if (gap > a.half + b.half + pad) continue;
            const float wb = fmaxf(width[j], 1.f), part = sqrtf(fminf(wa, wb) / fmaxf(wa, wb));
            const float edge = 0.5f * (wa + wb + fabsf(a.slope) + fabsf(b.slope)) + 1.f;
            float most = 0.f, sum = 0.f;
            for (int s = 0; s < scans; ++s) most += fmaxf(z[j * scans + s], 0.f);
            if (part * most < need) continue;
            for (int s = 0; s < scans; ++s) {
                float p = 0.f;
                for (int t = 0; t < rows; ++t) {
                    const float x = epoch[s] + t;
                    const float off = fabsf(d0 + (b.slope - a.slope) * x + 0.5f * (accel[j] - accel[i]) * x * x) - edge;
                    p += off > 0.f ? fminf(part, skirt * sqrtf(wa * wb) / (9.87f * off * off)) : part;
                }
                sum += p / rows * fmaxf(z[j * scans + s], 0.f);
            }
            if (sum >= need) { ok = 0; break; }
        }
    keep[i] = ok;
}

// Score candidates with the exact shape of a drifting tone. A tone that drifts by d channels per row
// spreads sinc^2 over d channels; `edge` tabulates the running integral of sinc^2 on [-8, 8].
// Track ends are varied independently: `half_steps` steps of `step[i]` channels either way.
// One block of (2 half_steps + 1)^2 threads per candidate. out: channel, drift, S/N.
#define EDGE_N 512
__device__ __forceinline__ float edge_at(const float* edge, float x) {
    const float u = fminf(fmaxf((x + 8.f) * (EDGE_N / 16.f), 0.f), EDGE_N - 1e-3f);
    const int i = (int)u;
    return edge[i] + (edge[i + 1] - edge[i]) * (u - i);
}

extern "C" __global__ void refine_tones(const float* __restrict__ y, int n, int rows,
                                        const int* __restrict__ base, const float* __restrict__ track,   // whole channel; [m][3]: rest, drift, step
                                        int m, int half_steps, const float* __restrict__ edge_table,
                                        float* __restrict__ out) {
    __shared__ float edge[EDGE_N + 1];
    __shared__ float best[1024];
    const int tid = threadIdx.x, k = 2 * half_steps + 1, c = blockIdx.x;
    if (c >= m) return;
    for (int i = tid; i <= EDGE_N; i += blockDim.x) edge[i] = edge_table[i];
    __syncthreads();
    const float g = track[3 * c + 2], last = rows - 1;
    const float a = track[3 * c] + (tid % k - half_steps) * g;
    const float e = track[3 * c] + track[3 * c + 1] * last + (tid / k - half_steps) * g;
    const float d = (e - a) / last, w = fmaxf(fabsf(d), 0.05f);
    float s = 0.f, q = 0.f;
    for (int t = 0; t < rows; ++t) {
        const float mid = a + d * t, lo = mid - 0.5f * w, hi = mid + 0.5f * w;
        const int c0 = (int)floorf(lo) - 1, c1 = (int)ceilf(hi) + 1;
        for (int j = c0; j <= c1; ++j) {
            const float v = (edge_at(edge, j - lo) - edge_at(edge, j - hi)) / w;
            q += v * v;
            const int i = base[c] + j;
            if (i >= 0 && i < n) s += v * y[(size_t)t * n + i];
        }
    }
    s /= sqrtf(q);
    best[tid] = s;
    __syncthreads();
    int at = 0;
    if (tid == 0) {
        for (int i = 1; i < k * k; ++i) if (best[i] > best[at]) at = i;
        const float a1 = track[3 * c] + (at % k - half_steps) * g;
        const float e1 = track[3 * c] + track[3 * c + 1] * last + (at / k - half_steps) * g;
        out[3 * c] = a1;                       // relative to base
        out[3 * c + 1] = (e1 - a1) / last; out[3 * c + 2] = best[at];
    }
}

// Replace the pixels of accepted tracks by the noise mean (zero).
extern "C" __global__ void blank_tracks(float* __restrict__ y, int n, int rows,
                                        const Track* __restrict__ tr, int m) {
    const int i = blockIdx.x;
    if (i >= m) return;
    const Track a = tr[i];
    for (int t = 0; t < rows; ++t) {
        const float c = a.f0 + a.slope * t;
        int lo = (int)ceilf(c - a.half), hi = (int)floorf(c + a.half);
        lo = lo < 0 ? 0 : lo; hi = hi >= n ? n - 1 : hi;
        for (int k = lo + threadIdx.x; k <= hi; k += blockDim.x) y[(size_t)t * n + k] = 0.f;
    }
}

// Power of a track in every row, in units of the row's noise (box of `width` channels).
extern "C" __global__ void track_profiles(const float* __restrict__ y, int n, int rows,
                                          const Track* __restrict__ tr, const float* __restrict__ width,
                                          int m, float* __restrict__ prof) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= m * rows) return;
    const int i = q / rows, t = q % rows;
    const float c = tr[i].f0 + tr[i].slope * t, w = fmaxf(width[i], 1.f);
    float s = 0.f, ww = 0.f;
    for (int k = (int)floorf(c - w / 2 - 0.5f); k <= (int)ceilf(c + w / 2 + 0.5f); ++k) {
        if (k < 0 || k >= n) continue;
        const float cover = fminf(fmaxf(w / 2 + 0.5f - fabsf(k - c), 0.f), 1.f);
        s += cover * y[(size_t)t * n + k]; ww += cover * cover;
    }
    prof[q] = ww > 0.f ? s / sqrtf(ww) : 0.f;
}
