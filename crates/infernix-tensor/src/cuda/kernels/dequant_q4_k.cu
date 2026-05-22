// Q4_K_M dequantization CUDA kernel.
// Block format: [d: f16, dmin: f16, scales: 12 bytes, qs: 128 bytes] = 144 bytes per 256 weights.
// Uses get_scale_min_k4 from llama.cpp for correct scale extraction.

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char& sc, unsigned char& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

extern "C" __global__ void dequant_q4_k_f32(
    const unsigned char* __restrict__ data,
    float* __restrict__ output,
    int num_blocks
) {
    int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_blocks) return;

    int off = block_id * 144;

    // Load d and dmin (f16 -> f32)
    unsigned short d_bits = *(const unsigned short*)(data + off);
    unsigned short dmin_bits = *(const unsigned short*)(data + off + 2);

    // Manual f16 to f32
    auto f16_to_f32 = [](unsigned short h) -> float {
        int sign = (h >> 15) & 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        float f;
        if (exp == 0) {
            f = (mant == 0) ? 0.0f : mant * (1.0f / 16384.0f);
        } else if (exp == 31) {
            f = (mant == 0) ? 1.0f / 0.0f : 0.0f / 0.0f; // inf or nan
        } else {
            f = (1.0f + mant / 1024.0f) * powf(2.0f, exp - 15);
        }
        return sign ? -f : f;
    };

    float d_val = f16_to_f32(d_bits);
    float dmin_val = f16_to_f32(dmin_bits);

    const unsigned char* scales = data + off + 4;
    const unsigned char* qs = data + off + 16;

    int out_base = block_id * 256;

    // 8 sub-groups of 32 weights each
    for (int is = 0; is < 8; is += 2) {
        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4(is, scales, sc0, m0);
        get_scale_min_k4(is + 1, scales, sc1, m1);

        float d1 = d_val * sc0;
        float m1v = dmin_val * m0;
        float d2 = d_val * sc1;
        float m2v = dmin_val * m1v;

        int q_off = (is / 2) * 32;
        int out0 = out_base + (is / 2) * 64;

        for (int l = 0; l < 32; l++) {
            unsigned char packed = qs[q_off + l];
            output[out0 + l] = d1 * (packed & 0x0F) - m1v;
            output[out0 + 32 + l] = d2 * (packed >> 4) - m2v;
        }
    }
}
