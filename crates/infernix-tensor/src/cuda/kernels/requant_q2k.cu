// Model-aware requantization, entirely in VRAM.
//
// This is the "less data = more decode" lever: a packed format cannot shrink
// bytes that are already at the entropy bound (measured: 1.000-1.008x on
// IQ-quantized experts with xz -9 and zstd -22 --long=27), so the only way to
// move fewer bytes per token is to lower the bit width. That is a lossy
// *conversion* (7z-MAQ paper section 7.1), not MAQ lossless compression (7.2),
// and it lives here rather than in the archive so the two can never be confused.
//
// dequant_iq4_nl_f32   : 18-byte IQ4_NL block  -> 32 f32   (exact inverse of
//                        ggml_quant::decode32's QFmt::IQ4_NL arm)
// quantize_q2_k_f32    : 256 f32               -> 84-byte Q2_K block
//                        (same algorithm and byte layout as
//                         ggml_quant::quantize_row_q2_k, which is validated
//                         against the ideal per-16 affine fit at 0.958x)
//
// The two are chained on the device so the requantizer never round-trips a
// model through the host: read bytes -> VRAM -> f32 -> Q2_K -> write.

// NVRTC here has no CUDA include path (the other kernels hit the same wall), so
// f16<->f32 is done by hand instead of via cuda_fp16.h.
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    unsigned int f32_bits;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32_bits = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __int_as_float(f32_bits);
}

// Round-to-nearest-even, matching Rust's `half::f16::from_f32`. The CPU encoder
// rounds the same way, and the two must agree byte for byte.
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    const unsigned int x = __float_as_uint(f);
    const unsigned int sign = (x >> 16) & 0x8000u;
    const unsigned int absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        return (unsigned short)(sign | 0x7C00u | ((absx & 0x007FFFFFu) ? 0x0200u : 0u));
    }
    int e = (int)((absx >> 23) & 0xFFu) - 127 + 15;
    unsigned int mant = absx & 0x007FFFFFu;
    if (e >= 31) return (unsigned short)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (unsigned short)sign;
        mant |= 0x00800000u;
        const int shift = 14 - e;
        unsigned int m = mant >> shift;
        const unsigned int rem = mant & ((1u << shift) - 1);
        const unsigned int halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (m & 1u))) m++;
        return (unsigned short)(sign | m);
    }
    unsigned int h = sign | ((unsigned int)e << 10) | (mant >> 13);
    const unsigned int rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (unsigned short)h;
}

__constant__ signed char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// One thread per 32-weight IQ4_NL block (18 bytes in, 128 bytes out).
extern "C" __global__ void dequant_iq4_nl_f32(
        const unsigned char* __restrict__ src,
        float* __restrict__ dst,
        int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    const unsigned char* b = src + (size_t)i * 18;
    unsigned short hd = (unsigned short)(b[0] | (b[1] << 8));
    const float d = f16_to_f32(hd);
    float* out = dst + (size_t)i * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        // Low nibble -> weights 0..15, high nibble -> 16..31. Not symmetric:
        // swapping these halves silently permutes every expert row.
        out[j]      = d * (float)KVALUES_IQ4NL[b[2 + j] & 0x0F];
        out[j + 16] = d * (float)KVALUES_IQ4NL[b[2 + j] >> 4];
    }
}

// One thread per 256-weight Q2_K superblock (1 KiB in, 84 bytes out).
// Each block is 16 groups of 16 weights, and each group gets its own 4-bit
// scale and 4-bit min multiplier; `d`/`dmin` are superblock-wide f16.
//
// Two passes over the groups instead of caching a[16]/m[16] in registers: the
// cached version needs >255 registers and the launch fails with
// CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES. The second pass re-reads the weights,
// which are already in L1.
extern "C" __global__ void __launch_bounds__(256) quantize_q2_k_f32(
        const float* __restrict__ src,
        unsigned char* __restrict__ dst,
        int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    const float* x = src + (size_t)i * 256;
    unsigned char* blk = dst + (size_t)i * 84;

    float max_a = 0.0f, max_m = 0.0f;
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        float vmin = 1e30f, vmax = -1e30f;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const float t = x[16 * g + l];
            vmin = fminf(vmin, t);
            vmax = fmaxf(vmax, t);
        }
        // The format's offset is -dmin*m with m >= 0, so only a negative
        // minimum can be represented.
        const float off = fminf(vmin, 0.0f);
        max_a = fmaxf(max_a, (vmax - off) / 3.0f);
        max_m = fmaxf(max_m, -off);
    }

    const unsigned short hd = f32_to_f16(max_a / 15.0f);
    const unsigned short hm = f32_to_f16(max_m / 15.0f);
    blk[80] = (unsigned char)(hd & 0xFF); blk[81] = (unsigned char)(hd >> 8);
    blk[82] = (unsigned char)(hm & 0xFF); blk[83] = (unsigned char)(hm >> 8);
    // Quantize against the f16-rounded values so decode reproduces the plan.
    const float dr = f16_to_f32(hd);
    const float dmr = f16_to_f32(hm);

    #pragma unroll
    for (int b = 0; b < 64; ++b) blk[16 + b] = 0;

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        float vmin = 1e30f, vmax = -1e30f;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const float t = x[16 * g + l];
            vmin = fminf(vmin, t);
            vmax = fmaxf(vmax, t);
        }
        const float off_g = fminf(vmin, 0.0f);
        const float a = (vmax - off_g) / 3.0f;
        const float m = -off_g;
        const int sc = dr > 0.0f ? __float2int_rn(fminf(fmaxf(a / dr, 0.0f), 15.0f)) : 0;
        const int mn = dmr > 0.0f ? __float2int_rn(fminf(fmaxf(m / dmr, 0.0f), 15.0f)) : 0;
        // Low nibble = scale, high nibble = min (decode32 reads it that way).
        blk[g] = (unsigned char)(sc | (mn << 4));
        const float step = dr * (float)sc;
        const float off = -(dmr * (float)mn);
        const int n = g / 8;
        const int half = g % 2;
        const int shift = 2 * ((g % 8) / 2);
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int q = step > 0.0f
                ? __float2int_rn(fminf(fmaxf((x[16 * g + l] - off) / step, 0.0f), 3.0f))
                : 0;
            blk[16 + 32 * n + 16 * half + l] |= (unsigned char)(q << shift);
        }
    }
}

// One thread per 64-weight Q2_0 block (18 bytes out). Levels are
// (q-1)*d, q in 0..=3, i.e. {-d, 0, d, 2d}; the asymmetry is why `d` is picked
// by a least-squares scan rather than from max/2. Mirrors
// ggml_quant::quantize_row_q2_0 byte for byte.
extern "C" __global__ void __launch_bounds__(256) quantize_q2_0_f32(
        const float* __restrict__ src,
        unsigned char* __restrict__ dst,
        int nb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    const float* v = src + (size_t)i * 64;
    unsigned char* blk = dst + (size_t)i * 18;

    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) amax = fmaxf(amax, fabsf(v[j]));
    if (amax == 0.0f) {
        for (int b = 0; b < 18; ++b) blk[b] = 0;
        return;
    }
    float best_d = amax * 0.5f, best_err = 1e38f;
    for (int step = 0; step <= 12; ++step) {
        const float d = amax * (0.40f + 0.05f * (float)step);
        float err = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float q = __float2int_rn(v[j] / d);
            q = fminf(fmaxf(q, -1.0f), 2.0f);
            const float e = q * d - v[j];
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_d = d; }
    }
    const unsigned short hd = f32_to_f16(best_d);
    blk[0] = (unsigned char)(hd & 0xFF);
    blk[1] = (unsigned char)(hd >> 8);
    const float stored = f16_to_f32(hd);
    for (int b = 2; b < 18; ++b) blk[b] = 0;
    for (int e = 0; e < 64; ++e) {
        float qf = __float2int_rn(v[e] / stored);
        qf = fminf(fmaxf(qf, -1.0f), 2.0f);
        const int q = (int)qf + 1;
        blk[2 + e / 4] |= (unsigned char)(q << (2 * (e % 4)));
    }
}
