// IQ2_XXS encoder, VRAM-side. Mirrors ggml_quant::quantize_row_iq2_xxs
// operation for operation (no FMA contraction, round-to-nearest-even) so the two
// produce byte-identical blocks — the test `iq2xxs_gpu` asserts that over a real
// requantized tensor.
//
// Why this kernel: the runtime's only fast 2-bit path is
// `iq2xxs_row_dot_avx512` (17 GB/s), so converting a 4.5-bpw tensor to
// IQ2_XXS keeps the fast kernel while cutting 54% of its bytes. Q2_0/Q2_K would
// be equally small but have no AVX-512 row kernel on x86 (measured: 27% slower).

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

// Coordinate `j` of grid word `i`, positive magnitudes (decoder: `g8`).
__device__ __constant__ unsigned char G8[256][8] = {
    {8,8,8,8,8,8,8,8},
    {43,8,8,8,8,8,8,8},
    {25,25,8,8,8,8,8,8},
    {8,43,8,8,8,8,8,8},
    {43,43,8,8,8,8,8,8},
    {25,8,25,8,8,8,8,8},
    {8,25,25,8,8,8,8,8},
    {8,8,43,8,8,8,8,8},
    {43,8,43,8,8,8,8,8},
    {8,43,43,8,8,8,8,8},
    {43,43,43,8,8,8,8,8},
    {25,8,8,25,8,8,8,8},
    {8,25,8,25,8,8,8,8},
    {8,8,25,25,8,8,8,8},
    {8,43,25,25,8,8,8,8},
    {25,8,43,25,8,8,8,8},
    {8,25,43,25,8,8,8,8},
    {8,8,8,43,8,8,8,8},
    {43,8,8,43,8,8,8,8},
    {43,43,8,43,8,8,8,8},
    {43,8,43,43,8,8,8,8},
    {25,8,8,8,25,8,8,8},
    {8,25,8,8,25,8,8,8},
    {8,8,25,8,25,8,8,8},
    {25,25,25,8,25,8,8,8},
    {8,8,8,25,25,8,8,8},
    {8,25,8,43,25,8,8,8},
    {8,43,25,43,25,8,8,8},
    {8,8,8,8,43,8,8,8},
    {43,8,8,8,43,8,8,8},
    {43,8,43,8,43,8,8,8},
    {43,8,8,43,43,8,8,8},
    {25,8,8,8,8,25,8,8},
    {8,25,8,8,8,25,8,8},
    {8,8,25,8,8,25,8,8},
    {25,8,43,8,8,25,8,8},
    {8,25,43,8,8,25,8,8},
    {8,8,8,25,8,25,8,8},
    {43,8,8,25,8,25,8,8},
    {8,43,8,25,8,25,8,8},
    {8,8,43,25,8,25,8,8},
    {25,8,8,43,8,25,8,8},
    {8,25,8,43,8,25,8,8},
    {8,8,25,43,8,25,8,8},
    {8,25,43,43,8,25,8,8},
    {8,8,8,8,25,25,8,8},
    {43,8,8,8,25,25,8,8},
    {8,43,8,8,25,25,8,8},
    {8,8,43,8,25,25,8,8},
    {43,25,8,25,25,25,8,8},
    {25,43,43,25,25,25,8,8},
    {8,8,8,43,25,25,8,8},
    {25,8,25,43,25,25,8,8},
    {25,43,8,8,43,25,8,8},
    {8,8,25,8,43,25,8,8},
    {8,8,8,25,43,25,8,8},
    {8,25,8,43,43,25,8,8},
    {8,25,43,43,43,25,8,8},
    {8,8,8,8,8,43,8,8},
    {25,25,8,8,8,43,8,8},
    {8,43,8,8,8,43,8,8},
    {8,25,25,8,8,43,8,8},
    {8,43,43,8,8,43,8,8},
    {25,8,8,25,8,43,8,8},
    {8,25,8,25,8,43,8,8},
    {8,8,25,25,8,43,8,8},
    {43,8,25,25,8,43,8,8},
    {8,43,8,43,8,43,8,8},
    {8,25,8,8,25,43,8,8},
    {8,8,8,25,25,43,8,8},
    {43,8,8,8,43,43,8,8},
    {8,25,25,8,43,43,8,8},
    {25,8,8,8,8,8,25,8},
    {8,25,8,8,8,8,25,8},
    {8,8,25,8,8,8,25,8},
    {25,8,43,8,8,8,25,8},
    {8,8,8,25,8,8,25,8},
    {8,8,43,25,8,8,25,8},
    {8,25,8,43,8,8,25,8},
    {8,8,25,43,8,8,25,8},
    {25,25,25,43,8,8,25,8},
    {8,8,8,8,25,8,25,8},
    {8,43,8,8,25,8,25,8},
    {8,8,43,8,25,8,25,8},
    {8,8,25,25,25,8,25,8},
    {43,43,25,25,25,8,25,8},
    {8,8,8,43,25,8,25,8},
    {8,25,43,8,43,8,25,8},
    {25,25,8,25,43,8,25,8},
    {8,8,8,8,8,25,25,8},
    {8,43,8,8,8,25,25,8},
    {8,8,43,8,8,25,25,8},
    {25,25,43,8,8,25,25,8},
    {25,43,8,25,8,25,25,8},
    {8,8,8,43,8,25,25,8},
    {8,43,25,8,25,25,25,8},
    {43,8,43,25,25,25,25,8},
    {8,8,8,8,43,25,25,8},
    {43,25,25,8,43,25,25,8},
    {25,8,8,8,8,43,25,8},
    {8,25,8,8,8,43,25,8},
    {8,8,25,8,8,43,25,8},
    {8,8,8,25,8,43,25,8},
    {25,8,8,43,8,43,25,8},
    {8,8,8,8,25,43,25,8},
    {25,25,8,8,25,43,25,8},
    {8,8,43,43,25,43,25,8},
    {25,8,25,25,43,43,25,8},
    {8,8,8,8,8,8,43,8},
    {43,8,8,8,8,8,43,8},
    {43,43,8,8,8,8,43,8},
    {8,25,8,25,8,8,43,8},
    {25,8,43,25,8,8,43,8},
    {8,8,8,43,8,8,43,8},
    {43,8,8,43,8,8,43,8},
    {25,43,43,8,25,8,43,8},
    {8,43,8,25,25,8,43,8},
    {8,8,8,8,43,8,43,8},
    {43,8,8,8,43,8,43,8},
    {25,8,8,8,8,25,43,8},
    {8,25,8,8,8,25,43,8},
    {8,8,25,8,8,25,43,8},
    {8,8,8,25,8,25,43,8},
    {43,25,25,25,8,25,43,8},
    {8,8,8,8,25,25,43,8},
    {25,8,8,25,25,25,43,8},
    {8,25,43,25,25,25,43,8},
    {8,8,25,43,43,25,43,8},
    {8,43,8,8,8,43,43,8},
    {8,8,43,8,8,43,43,8},
    {8,25,25,43,8,43,43,8},
    {8,25,8,25,43,43,43,8},
    {25,8,8,8,8,8,8,25},
    {8,25,8,8,8,8,8,25},
    {8,8,25,8,8,8,8,25},
    {8,43,25,8,8,8,8,25},
    {25,8,43,8,8,8,8,25},
    {8,25,43,8,8,8,8,25},
    {8,8,8,25,8,8,8,25},
    {8,43,8,25,8,8,8,25},
    {43,25,25,25,8,8,8,25},
    {8,8,43,25,8,8,8,25},
    {25,8,8,43,8,8,8,25},
    {8,25,8,43,8,8,8,25},
    {8,8,25,43,8,8,8,25},
    {8,8,8,8,25,8,8,25},
    {8,8,43,8,25,8,8,25},
    {25,8,43,25,25,8,8,25},
    {8,8,8,43,25,8,8,25},
    {25,25,8,43,25,8,8,25},
    {25,8,8,8,43,8,8,25},
    {8,8,25,8,43,8,8,25},
    {8,43,8,25,43,8,8,25},
    {43,25,25,25,43,8,8,25},
    {8,43,43,25,43,8,8,25},
    {8,8,8,8,8,25,8,25},
    {8,43,8,8,8,25,8,25},
    {8,8,43,8,8,25,8,25},
    {8,8,8,43,8,25,8,25},
    {25,43,25,43,8,25,8,25},
    {43,8,25,8,25,25,8,25},
    {8,25,43,8,25,25,8,25},
    {8,8,8,8,43,25,8,25},
    {25,8,8,8,8,43,8,25},
    {8,25,8,8,8,43,8,25},
    {8,8,25,8,8,43,8,25},
    {8,8,8,25,8,43,8,25},
    {25,25,8,25,8,43,8,25},
    {8,8,8,8,25,43,8,25},
    {8,43,25,25,25,43,8,25},
    {25,8,43,25,25,43,8,25},
    {43,8,8,43,25,43,8,25},
    {25,25,8,25,43,43,8,25},
    {8,8,25,43,43,43,8,25},
    {8,8,8,8,8,8,25,25},
    {8,43,8,8,8,8,25,25},
    {25,8,25,8,8,8,25,25},
    {25,43,25,8,8,8,25,25},
    {8,8,43,8,8,8,25,25},
    {8,8,8,43,8,8,25,25},
    {8,43,8,43,8,8,25,25},
    {8,25,8,8,25,8,25,25},
    {43,8,8,25,25,8,25,25},
    {8,25,43,43,25,8,25,25},
    {25,8,25,43,43,8,25,25},
    {8,8,25,43,8,25,25,25},
    {43,8,25,43,8,25,25,25},
    {43,43,8,8,25,25,25,25},
    {25,8,8,8,43,25,25,25},
    {8,25,25,25,43,25,25,25},
    {8,8,8,8,8,43,25,25},
    {25,8,25,8,8,43,25,25},
    {25,43,25,8,8,43,25,25},
    {8,25,43,25,8,43,25,25},
    {8,8,8,25,25,43,25,25},
    {8,43,8,8,43,43,25,25},
    {8,25,8,8,8,8,43,25},
    {8,8,25,8,8,8,43,25},
    {8,8,8,25,8,8,43,25},
    {8,43,43,25,8,8,43,25},
    {8,8,8,8,25,8,43,25},
    {25,25,25,25,25,8,43,25},
    {8,43,25,8,43,8,43,25},
    {8,8,43,25,43,8,43,25},
    {8,8,8,8,8,25,43,25},
    {25,25,8,8,8,25,43,25},
    {8,8,25,8,25,25,43,25},
    {43,8,25,8,25,25,43,25},
    {8,25,8,43,25,25,43,25},
    {43,8,8,25,8,43,43,25},
    {8,8,8,8,8,8,8,43},
    {43,8,8,8,8,8,8,43},
    {43,43,8,8,8,8,8,43},
    {25,8,8,25,8,8,8,43},
    {43,8,8,43,8,8,8,43},
    {8,25,8,8,25,8,8,43},
    {8,43,25,8,25,8,8,43},
    {8,8,8,25,25,8,8,43},
    {25,8,25,8,43,8,8,43},
    {25,8,8,8,8,25,8,43},
    {8,25,8,8,8,25,8,43},
    {8,8,25,8,8,25,8,43},
    {25,25,25,8,8,25,8,43},
    {8,8,8,25,8,25,8,43},
    {8,8,43,25,8,25,8,43},
    {8,8,8,8,25,25,8,43},
    {43,25,8,25,25,25,8,43},
    {8,25,25,43,25,25,8,43},
    {25,43,8,8,43,25,8,43},
    {8,8,8,25,43,25,8,43},
    {8,8,43,25,43,25,8,43},
    {43,8,8,8,8,43,8,43},
    {8,25,8,8,25,43,8,43},
    {25,8,25,8,43,43,8,43},
    {8,25,8,8,8,8,25,43},
    {8,8,25,8,8,8,25,43},
    {8,25,43,8,8,8,25,43},
    {8,8,8,25,8,8,25,43},
    {25,8,43,43,8,8,25,43},
    {43,25,25,8,25,8,25,43},
    {8,8,8,43,25,8,25,43},
    {25,25,8,25,43,8,25,43},
    {8,8,8,8,8,25,25,43},
    {43,8,43,8,8,25,25,43},
    {8,25,8,25,8,25,25,43},
    {25,8,25,25,25,25,25,43},
    {25,8,8,43,8,43,25,43},
    {8,8,43,8,25,43,25,43},
    {43,8,8,8,8,8,43,43},
    {8,8,25,25,8,8,43,43},
    {25,25,8,43,8,8,43,43},
    {25,43,8,8,25,8,43,43},
    {8,8,8,8,43,8,43,43},
    {8,43,25,8,8,25,43,43},
    {8,8,25,25,8,43,43,43},
    {8,25,8,8,25,43,43,43},
};

extern "C" __global__ void __launch_bounds__(256) quantize_iq2_xxs_f32(
    const float * __restrict__ x,
    unsigned char * __restrict__ out,
    int nb)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float * src = x + (size_t)b * 256;
    unsigned char * blk = out + (size_t)b * 66;

    unsigned char gi[8][4];
    unsigned char gmask[8][4];
    float db[8];
    unsigned int sc[8];

    // Pass 1: projection search, then a refinement against the resulting scale.
    // The CPU reference does exactly these two passes in this order, and the
    // loops must not be fused or reordered: `d` is a f16, so a one-ulp change in
    // `db` can round it to a different value and the archives would diverge.
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
    const float use_db_pass = pass ? 1.f : 0.f;
    for (int sub = 0; sub < 8; ++sub) {
        float num = 0.f, den = 0.f;
        for (int l = 0; l < 4; ++l) {
            float v[8];
            for (int j = 0; j < 8; ++j) v[j] = src[32*sub + 8*l + j];
            unsigned int m0 = 0u;
            for (int j = 0; j < 8; ++j) if (v[j] < 0.f) m0 |= 1u << j;
            unsigned int masks[8];
            int nmask;
            if ((__popc(m0) & 1) == 0) { masks[0] = m0; nmask = 1; }
            else { for (int k = 0; k < 8; ++k) masks[k] = m0 ^ (1u << k); nmask = 8; }
            float vv = 0.f;
            for (int j = 0; j < 8; ++j) vv = __fadd_rn(vv, __fmul_rn(v[j], v[j]));
            float best_err = 3.4e38f;
            unsigned char bg = 0, bm = 0;
            const float dbp = use_db_pass > 0.f ? db[sub] : 0.f;
            for (int mi = 0; mi < nmask; ++mi) {
                const unsigned int m = masks[mi];
                for (int i = 0; i < 256; ++i) {
                    float dot = 0.f, sq = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float s = ((m >> j) & 1u) ? -1.f : 1.f;
                        const float g = (float)G8[i][j];
                        dot = __fadd_rn(dot, __fmul_rn(__fmul_rn(v[j], s), g));
                        sq  = __fadd_rn(sq,  __fmul_rn(g, g));
                    }
                    if (dot <= 0.f) continue;
                    float err;
                    if (dbp > 0.f) {
                        err = __fsub_rn(vv, __fmul_rn(__fmul_rn(2.f, dbp), dot));
                        err = __fadd_rn(err, __fmul_rn(__fmul_rn(dbp, dbp), sq));
                    } else {
                        err = __fsub_rn(vv, __fdiv_rn(__fmul_rn(dot, dot), sq));
                    }
                    if (err < best_err) { best_err = err; bg = (unsigned char)i; bm = (unsigned char)m; }
                }
            }
            if (best_err == 3.4e38f) { bg = 0; bm = 0; }
            gi[sub][l] = bg; gmask[sub][l] = bm;
            for (int j = 0; j < 8; ++j) {
                const float s = ((bm >> j) & 1u) ? -1.f : 1.f;
                const float g = (float)G8[bg][j];
                num = __fadd_rn(num, __fmul_rn(__fmul_rn(v[j], s), g));
                den = __fadd_rn(den, __fmul_rn(g, g));
            }
        }
        db[sub] = den > 0.f ? __fdiv_rn(num, den) : 0.f;
    }
    }

    float dmax = 0.f;
    for (int sub = 0; sub < 8; ++sub) dmax = db[sub] > dmax ? db[sub] : dmax;
    const unsigned short d16 = f32_to_f16(__fdiv_rn(dmax, 3.875f));
    const float d = f16_to_f32(d16);
    blk[0] = (unsigned char)(d16 & 0xFF);
    blk[1] = (unsigned char)(d16 >> 8);
    // Pass 2: re-pick every grid against the scale the decoder will use.
    for (int sub = 0; sub < 8; ++sub) {
        const float w = d > 0.f ? __fdiv_rn(__fsub_rn(__fmul_rn(4.f, __fdiv_rn(db[sub], d)), 0.5f), 1.f) : 0.f;
        int si = __float2int_rn(d > 0.f ? w : 0.f);
        si = si < 0 ? 0 : (si > 15 ? 15 : si);
        sc[sub] = (unsigned int)si;
        const float dbr = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float)si)), 0.25f);
        for (int l = 0; l < 4; ++l) {
            float v[8];
            for (int j = 0; j < 8; ++j) v[j] = src[32*sub + 8*l + j];
            unsigned int m0 = 0u;
            for (int j = 0; j < 8; ++j) if (v[j] < 0.f) m0 |= 1u << j;
            unsigned int masks[8];
            int nmask;
            if ((__popc(m0) & 1) == 0) { masks[0] = m0; nmask = 1; }
            else { for (int k = 0; k < 8; ++k) masks[k] = m0 ^ (1u << k); nmask = 8; }
            float vv = 0.f;
            for (int j = 0; j < 8; ++j) vv = __fadd_rn(vv, __fmul_rn(v[j], v[j]));
            float best_err = 3.4e38f;
            unsigned char bg = 0, bm = 0;
            const float db2 = __fmul_rn(dbr, dbr);
            for (int mi = 0; mi < nmask; ++mi) {
                const unsigned int m = masks[mi];
                for (int i = 0; i < 256; ++i) {
                    float dot = 0.f, sq = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float s = ((m >> j) & 1u) ? -1.f : 1.f;
                        const float g = (float)G8[i][j];
                        dot = __fadd_rn(dot, __fmul_rn(__fmul_rn(v[j], s), g));
                        sq  = __fadd_rn(sq,  __fmul_rn(g, g));
                    }
                    if (dot <= 0.f) continue;
                    // vv - 2*db*dot + db^2*sq, same order as the CPU.
                    float err = __fsub_rn(vv, __fmul_rn(__fmul_rn(2.f, dbr), dot));
                    err = __fadd_rn(err, __fmul_rn(db2, sq));
                    if (err < best_err) { best_err = err; bg = (unsigned char)i; bm = (unsigned char)m; }
                }
            }
            if (best_err == 3.4e38f) { bg = 0; bm = 0; }
            gi[sub][l] = bg; gmask[sub][l] = bm;
        }
    }
    for (int sub = 0; sub < 8; ++sub) {
        const int o = 2 + 8*sub;
        unsigned int aux = sc[sub] << 28;
        for (int l = 0; l < 4; ++l) {
            blk[o + l] = gi[sub][l];
            aux |= ((unsigned int)(gmask[sub][l] & 0x7Fu)) << (7*l);
        }
        blk[o+0] = gi[sub][0]; blk[o+1] = gi[sub][1]; blk[o+2] = gi[sub][2]; blk[o+3] = gi[sub][3];
        blk[o+4] = (unsigned char)(aux & 0xFF);
        blk[o+5] = (unsigned char)((aux >> 8) & 0xFF);
        blk[o+6] = (unsigned char)((aux >> 16) & 0xFF);
        blk[o+7] = (unsigned char)((aux >> 24) & 0xFF);
    }
}
