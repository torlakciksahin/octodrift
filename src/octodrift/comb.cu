// Sum of an autocorrelation at the first `mult` multiples of every spacing lo + s / mult.
extern "C" __global__ void lag_sums(const float* __restrict__ r, int nb, int lo, int mult, int ns,
                                    float* __restrict__ out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ns) return;
    const float* a = r + (size_t)blockIdx.y * nb;
    float t = 0.f;
    for (int m = 1; m <= mult; ++m) {
        const long long k = (long long)s * m;                 // in units of 1 / mult, rounded to a bin
        t += a[lo * m + (int)((2 * k + mult) / (2 * mult))];
    }
    out[(size_t)blockIdx.y * ns + s] = t;
}

// Best run of teeth for every spacing: max over the first position ("phase") and over runs of blocks
// of teeth of sum(z) / sqrt(teeth). `at` holds the tooth offsets of each spacing, `best` the largest
// value (float bits, high word) with its phase (low word).
#define BLOCKS 48
extern "C" __global__ void stack_teeth(const unsigned short* __restrict__ row, int npos, const int* __restrict__ at,
                                       int teeth, int phases, int shortest, unsigned long long* __restrict__ best) {
    const int ph = blockIdx.x * blockDim.x + threadIdx.x;
    if (ph >= phases) return;
    const int* a = at + (size_t)blockIdx.y * teeth;
    const int nb = teeth < BLOCKS ? teeth : BLOCKS;
    float cs[BLOCKS + 1];
    int edge[BLOCKS + 1];
    float t = 0.f;
    cs[0] = 0.f;
    edge[0] = 0;
    for (int b = 0, i = 0; b < nb; ++b) {
        const int end = (int)((long long)(b + 1) * teeth / nb);
        for (; i < end; ++i) {
            const int p = a[i] + ph;
            if (p < npos) t += row[p] * (1.f / 2048.f) - 4.f;
        }
        cs[b + 1] = t;
        edge[b + 1] = end;
    }
    float top = 0.f;
    for (int run = nb; run >= 1; run = run > 12 ? run * 5 / 6 : run - 1)
        for (int s = 0; s + run <= nb; ++s) {
            const int n = edge[s + run] - edge[s];
            if (n < shortest) continue;
            const float v = (cs[s + run] - cs[s]) * rsqrtf((float)n);
            if (v > top) top = v;
        }
    unsigned long long* out = best + blockIdx.y;
    const unsigned long long mine = ((unsigned long long)__float_as_uint(top) << 32) | (unsigned)ph;
    if (mine > *out) atomicMax(out, mine);
}
