// KEPLER-ONLY mmvq GEMV kernels ("kepler_[kernel_name].cu" family).
//
// Loaded ONLY from the engine's pre-Pascal path (no __dp4a, cc < 6.1) in
// place of the standard `gemv_q4k_mmvq` module, so modern GPUs always run
// the untouched inline `GEMV_Q4K_MMVQ_KERNEL` source at full speed.
//
// Differences vs the inline source (all simulation, never behavior):
//   * `__dp4a(...)` -> `kepler_dp4a()`: below cc 6.1 it expands to the
//     EXACT same integer arithmetic dp4a performs (4 signed byte multiplies
//     + adds), so outputs are bit-identical - just more SASS instructions.
//   * `constexpr` -> `const`: NVRTC builds with C++03, the keyword is
//     rejected before optimization even starts.
//
// The module KEY ("kepler_gemv_q4k_mmvv") differs but every ENTRY POINT
// name is unchanged, so launch sites resolve `gemv_q4k_mmvq_*` functions
// identically no matter which module backs the name.
__device__ __forceinline__ int kepler_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char* a8 = (const signed char*)&a;
    const signed char* b8 = (const signed char*)&b;
    c += a8[0] * b8[0];
    c += a8[1] * b8[1];
    c += a8[2] * b8[2];
    c += a8[3] * b8[3];
    return c;
#endif
}
// f16 → f32 conversion (inline PTX, avoids cuda_fp16.h at NVRTC time).
__device__ __forceinline__ float f16_to_f32_mmvq(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

// 2-byte-aligned 32-bit load — port of `get_int_b2` (vecdotq.cuh:18-25).
// Q5_0/Q6_K block fields are NOT 4-byte aligned (qh at +2, qs at +6, etc.),
// so reading as `(const int*)ptr` triggers CUDA_ERROR_MISALIGNED_ADDRESS on
// sm_8x. Two u16 reads do the same load without alignment requirements.
__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const unsigned short* x16 = (const unsigned short*)x;
    return ((int)x16[2*i32 + 0]) | ((int)x16[2*i32 + 1] << 16);
}

// vec_dot_q4_K_q8_1_impl_vmmq — port of vecdotq.cuh:501-527
//   v[0..1]  = 8 bytes of Q4_K qs (16 nibbles → 32 weights via QR4_K=2 unroll)
//   u[0..3]  = 16 bytes of Q8_1 qs (32 q8 quants from 2 Q8_1 blocks)
//   sc[0..1] = 6-bit unsigned scales (one per QR4_K iter)
//   m[0..1]  = 6-bit unsigned mins
//   dm_x, dm_y = (d, dmin) from Q4_K block header
//   d8[0..1] = Q8_1 deltas (one per Q8_1 block touched)
__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int* v, const int* u,
    const unsigned char* sc, const unsigned char* m,
    float dm_x, float dm_y, const float* d8
) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {                          // QR4_K = 2
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;      // 4 q4 nibbles
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = kepler_dp4a(v1i, u[2*i+1], kepler_dp4a(v0i, u[2*i+0], 0));        // Σ q4·q8
        const int dot2 = kepler_dp4a(0x01010101, u[2*i+1], kepler_dp4a(0x01010101, u[2*i+0], 0));  // Σ q8

        sumf_d += d8[i] * (float)(dot1 * (int)sc[i]);
        sumf_m += d8[i] * (float)(dot2 * (int)m[i]);
    }
    return dm_x * sumf_d - dm_y * sumf_m;
}

// vec_dot_q4_K_q8_1 (vecdotq.cuh:864-907) — extracts v, u, sc, m, d8 from
// the byte-stream Q4_K block + the Q8_1 row, then calls the impl.
//   vbq    = pointer to the START of the Q4_K row (rows × num_blocks × 144 B).
//   kbx    = which Q4_K block within this row.
//   vbq8_1 = pointer to the START of the Q8_1 row (num_blocks × 8 Q8_1 × 36 B).
//            kby_off is added by the caller (= kbx * 8) so the lane just indexes
//            bq8_offset + i from here.
//   iqs    = vdr * (tid % 16) ∈ {0,2,…,30}
__device__ __forceinline__ float vec_dot_q4_K_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,           // already shifted by kby = kbx*8 by caller
    int iqs
) {
    const char* bq4_K = vbq + kbx * 144;

    int v[2];
    int u[4];                 // 2 × QR4_K = 4 ints from Q8_1
    float d8[2];

    // bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2)) = 2 * (iqs/8)   ∈ {0,2,4,6}
    const int bq8_offset = 2 * ((iqs/2) / 4);

    // q4 read: bq4_K->qs is at offset 16 (after d, dmin, scales[12]).
    // q4 = (const int*)(bq4_K->qs + 16*bq8_offset + 4*((iqs/2)%4))
    const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((iqs/2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    // Scales/mins (6-bit packed in 12-byte buffer at offset 4). Same shuffle
    // used by vec_dot_q4_K_q8_1 and our existing dot_q4k helper.
    const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
    unsigned short aux[2];
    const int j = bq8_offset / 2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
    }
    const unsigned char* sc = (const unsigned char*)aux;
    const unsigned char* m  = sc + 2;

    // d, dmin at offset 0..3 (two f16 halves of dm.x, dm.y).
    const unsigned short* dm = (const unsigned short*)bq4_K;
    const float dm_x = f16_to_f32_mmvq(dm[0]);
    const float dm_y = f16_to_f32_mmvq(dm[1]);

    // Two Q8_1 blocks at indices bq8_offset + 0..1.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const char* bq8i = vbq8_1 + (bq8_offset + i) * 36;
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);                    // d (low half of ds)

        const int* q8 = (const int*)bq8i + ((iqs/2) % 4);  // ints index, not bytes
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm_x, dm_y, d8);
}

// mul_mat_vec_q<Q4_K, ncols_dst=1, has_fusion=false, nwarps=4>
//   weights : [rows × num_blocks × 144]  Q4_K bytes
//   acts    : [num_blocks × 8 × 36]       Q8_1 bytes (pre-quantized by P1.1)
//   output  : [rows] f32
//
// num_blocks = cols / 256.   warp_size=32, nwarps=4 → 128 threads/block.
//
// Per llama.cpp's `calc_nwarps`, the non-Turing generic tuning for Q4_K is
// nwarps=4 (the Q4_K block has 256 weights → 8 q8_1 blocks → blocks_per_iter
// = vdr*nwarps*warp/qi = 2*4*32/32 = 8). 128 threads give the SM more warps
// to hide the dp4a latency vs the nwarps=2 path. Opt-in via
// `INFERNIX_MMVQ_NWARPS=4` so we can A/B against the nwarps=2 path before
// promoting it to default.
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32_nw4(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..127]
    const int blocks_per_iter = 8;                // vdr*nwarps*warp/qi
    // kbx_init still mod 16 — 16 threads per Q4_K block as before; the extra
    // warps simply move further down the kbx axis per iteration.
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }

    // 4-warp reduction: warps 1,2,3 stash their partials, warp 0 sums them
    // (3 entries) then reduces within the warp via shfl_down_sync.
    __shared__ float tmp_shared[3][32];      // nwarps-1 = 3
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    }
    if (threadIdx.x == 0) {
        dst[row0] = tmp;
    }
}

// mul_mat_vec_q<Q4_K, ncols_dst=1, has_fusion=false>
//   weights : [rows × num_blocks × 144]  Q4_K bytes
//   acts    : [num_blocks × 8 × 36]       Q8_1 bytes (pre-quantized by P1.1)
//   output  : [rows] f32
//
// num_blocks = cols / 256.   warp_size=32, nwarps=2 → 64 threads/block.
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32(
    const char*  __restrict__ vx,    // Q4_K weight rows (rows × num_blocks × 144)
    const char*  __restrict__ vy,    // Q8_1 pre-quantized activation row (num_blocks*8*36 B)
    float*       __restrict__ dst,   // [rows]
    int          rows,
    int          num_blocks          // = cols / 256
) {
    const int row0 = blockIdx.x;                 // rows_per_cuda_block = 1
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..63]
    // Initial kbx + stride from C++ mmvq.cu lines 572-583.
    const int blocks_per_iter = 4;           // vdr*nwarps*warp_size/qi
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);         // vdr=2

    // Per-row weight base.
    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;                 // q8_1 blocks per q4_K block = 8
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }

    // Warp-level partial sums → shared-mem buffer (one row per warp − 1) →
    // warp-0 final reduce → lane 0 writes the output row. Same layout as the
    // C++ mmvq template (mmvq.cu lines 594-642).
    __shared__ float tmp_shared[1][1][32];       // [nwarps-1][rows_per_cuda_block][warp_size]
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][0][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // Warp 0: combine all warp partials, then warp_reduce_sum.
    #pragma unroll
    for (int l = 0; l < 1; ++l) {                // nwarps - 1 = 1
        tmp += tmp_shared[l][0][threadIdx.x];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    }
    if (threadIdx.x == 0) {
        dst[row0] = tmp;
    }
}

// ─── P2.1 ──────────────────────────────────────────────────────────────────
// Q4_K mmvq with ncols_dst=2 — port of `mul_mat_vec_q<Q4_K, ncols_dst=2>`
// (mmvq.cu lines 565-590, the multi-col inner loop).
//
// Same vec_dot, same launch geometry as ncols_dst=1 (block_dim=(32,2,1) = 64
// threads, nwarps=2), but each thread accumulates TWO partial sums — one per
// activation column. The weight row read is SHARED across the 2 outputs,
// so the per-token weight DRAM read effectively halves for batched decode.
// This is the kernel-level unlock for speculative decoding (n-gram draft at
// N=2) and for the multi-token prefill path.
//
// vy layout: two consecutive Q8_1 activation rows packed in the same buffer.
//   col 0 starts at vy + 0
//   col 1 starts at vy + act_stride_bytes  (= num_blocks * 8 * 36)
// dst layout: dst[0..rows] = col 0 results, dst[rows..2*rows] = col 1.
extern "C" __global__ void gemv_q4k_mmvq_n2_q8_1_f32(
    const char*  __restrict__ vx,        // Q4_K weights
    const char*  __restrict__ vy,        // 2 packed Q8_1 activation rows
    unsigned long long act_stride_bytes, // bytes between the 2 activation rows
    float*       __restrict__ dst,       // [2 * rows] f32 output
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;
    const char* vy_col0 = vy;
    const char* vy_col1 = vy + act_stride_bytes;

    // Two partial sums — one per activation column.
    float tmp0 = 0.0f, tmp1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        // SAME weight row read, used twice (against col 0 + col 1 activations).
        // vec_dot_q4_K_q8_1_lane re-reads weight bytes per call but the L1 hit
        // on the second call makes the effective DRAM traffic ~1x weights.
        tmp0 += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                        vy_col0 + (long long)kby * 36, kqs);
        tmp1 += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                        vy_col1 + (long long)kby * 36, kqs);
    }

    // 2-warp reduce → warp 0 → lane 0 writes both outputs.
    __shared__ float sm0[32];
    __shared__ float sm1[32];
    if (threadIdx.y > 0) {
        sm0[threadIdx.x] = tmp0;
        sm1[threadIdx.x] = tmp1;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp0 += sm0[threadIdx.x];
    tmp1 += sm1[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp0 += __shfl_down_sync(0xffffffff, tmp0, o);
        tmp1 += __shfl_down_sync(0xffffffff, tmp1, o);
    }
    if (threadIdx.x == 0) {
        dst[row0]              = tmp0;     // col 0
        dst[(long long)rows + row0] = tmp1;     // col 1
    }
}

// ─── P1.3 ──────────────────────────────────────────────────────────────────
// Fused gate+up with shared Q8_1 input  (mmvq has_fusion=true SwiGLU path)
//
// Reference:  mmvq.cu lines 526-668 (has_fusion fork + GLU switch on line 652).
// Reads the SAME Q8_1 activation buffer twice — once against the gate row,
// once against the up row — then writes silu(gate_dot) * up_dot for the row.
// Saves a launch + a full read of the activation versus running two separate
// mmvq calls + a silu_mul fixup.
//
// Inputs:
//   gate_w / up_w : Q4_K weights, both [rows × num_blocks × 144 B].
//   q8_1_act      : Q8_1 pre-quantized activation row (cols/256 × 8 × 36 B).
//   dst           : [rows] f32, output of silu(gate·x)*(up·x) per row.
extern "C" __global__ void gemv_q4k_mmvq_gate_up_silu_mul_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row = gate_w + (long long)row0 * num_blocks * 144;
    const char* u_row = up_w   + (long long)row0 * num_blocks * 144;

    float tmp_g = 0.0f, tmp_u = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8 = q8_1_act + (long long)kby * 36;
        tmp_g += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8, kqs);
        tmp_u += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8, kqs);
    }

    // Cross-warp partial-sum reduce  (nwarps=2 ⇒ tmp_shared[1][32] per stream).
    __shared__ float sg[32];
    __shared__ float su[32];
    if (threadIdx.y == 1) {
        sg[threadIdx.x] = tmp_g;
        su[threadIdx.x] = tmp_u;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    tmp_g += sg[threadIdx.x];
    tmp_u += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp_g += __shfl_down_sync(0xffffffff, tmp_g, o);
        tmp_u += __shfl_down_sync(0xffffffff, tmp_u, o);
    }
    if (threadIdx.x == 0) {
        // SwiGLU = silu(gate_dot) * up_dot
        const float silu_g = tmp_g / (1.0f + __expf(-tmp_g));
        dst[row0] = silu_g * tmp_u;
    }
}

// ─── P2.2 ──────────────────────────────────────────────────────────────────
// Q4_K mmvq fused gate+up with ncols_dst=2 — the FFN-batched kernel that
// unlocks speculative decode at N=2.
//
// Reads ONE pair (gate_row, up_row) of weights, against TWO packed Q8_1
// activation rows. Per output row, computes:
//   gate_dot[c]  = gate_row · act[c]       (c = 0, 1)
//   up_dot[c]    = up_row   · act[c]
//   dst[c][row]  = silu(gate_dot[c]) * up_dot[c]
//
// Weight DRAM read PER OUTPUT TOKEN ≈ half what the ncols_dst=1 version
// does (one weight pair is consumed by 2 output tokens). FFN is ~half of
// per-layer time → expected effective per-token speedup ≈ 1.5× when paired
// with N=2 spec decode (gated on acceptance rate).
//
// Inputs:
//   gate_w / up_w : Q4_K weights, both [rows × num_blocks × 144 B].
//   q8_1_act      : 2 packed Q8_1 activation rows, offset by `act_stride_bytes`.
//   dst           : [2 * rows] f32 — col 0 fills dst[0..rows), col 1 fills [rows..2*rows).
extern "C" __global__ void gemv_q4k_mmvq_n2_gate_up_silu_mul_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;        // [0..63]
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row = gate_w + (long long)row0 * num_blocks * 144;
    const char* u_row = up_w   + (long long)row0 * num_blocks * 144;
    const char* act0  = q8_1_act;
    const char* act1  = q8_1_act + act_stride_bytes;

    // Four partial sums per thread: (gate|up) × (act0|act1).
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8_0 = act0 + (long long)kby * 36;
        const char* bq8_1 = act1 + (long long)kby * 36;
        // Weight row is read ONCE per kbx — the L1 hit on the 2nd/3rd/4th
        // call below covers the 2× activation reuse.
        g0 += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8_0, kqs);
        g1 += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8_1, kqs);
        u0 += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8_0, kqs);
        u1 += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8_1, kqs);
    }

    // Two-warp partial-sum reduction (nwarps=2).
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        const float silu_g1 = g1 / (1.0f + __expf(-g1));
        dst[row0]                  = silu_g0 * u0;            // col 0
        dst[(long long)rows + row0] = silu_g1 * u1;           // col 1
    }
}

// ─── T25 ───────────────────────────────────────────────────────────────────
// Q4_K mmvq fused gate+up + SwiGLU with **nrows_per_block=2**.
//
// Independent reimplementation of llama.cpp's mmvq.cu `rows_per_cuda_block=2`
// dispatch for Q4_K fused gate+up. See repo NOTICE — algorithm referenced,
// no source copied.
//
// Why this exists:
//   The 1-row-per-block fused kernel above launches one block per output
//   row. Every block re-reads the SAME activation row from L2 (or DRAM if
//   evicted). On Qwen 2.5 0.5B (intermediate=4864, hidden=896) that's
//   4864 redundant 1 KB activation reads = ~4.8 MB wasted DRAM per FFN.
//   At 24 layers × 297 tok/s baseline the savings show up as ~+10% tps
//   when each block instead handles 2 weight rows from the same activation.
//
// Per thread we now carry FOUR partial sums:
//   g0 = gate_row0 · act,    g1 = gate_row1 · act
//   u0 = up_row0   · act,    u1 = up_row1   · act
// The activation read inside `vec_dot_q4_K_q8_1_lane` is identical across
// the four calls — the L1 cache amortizes it (and on Ada the second/third/
// fourth `vec_dot` call hits in registers after the first iteration warmups).
//
// Grid: (ceil(rows/2), 1, 1)
// Block: (32, 2, 1) — same nwarps=2 layout as the 1-row kernel
//
// Inputs/outputs match `gemv_q4k_mmvq_gate_up_silu_mul_f32`; just `dst`
// gets two writes per block instead of one.
extern "C" __global__ void gemv_q4k_mmvq_gate_up_silu_mul_nrows2_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= rows) return;
    const bool have_row1 = (row0 + 1) < rows;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row0 = gate_w + (long long)(row0    ) * num_blocks * 144;
    const char* g_row1 = gate_w + (long long)(row0 + 1) * num_blocks * 144;
    const char* u_row0 = up_w   + (long long)(row0    ) * num_blocks * 144;
    const char* u_row1 = up_w   + (long long)(row0 + 1) * num_blocks * 144;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8 = q8_1_act + (long long)kby * 36;
        // Activation chunk `bq8` is reused FOUR times here — each
        // `vec_dot_q4_K_q8_1_lane` re-reads the same q8_1 bytes from
        // L1 after the first call warms it.
        g0 += vec_dot_q4_K_q8_1_lane(g_row0, kbx, bq8, kqs);
        u0 += vec_dot_q4_K_q8_1_lane(u_row0, kbx, bq8, kqs);
        if (have_row1) {
            g1 += vec_dot_q4_K_q8_1_lane(g_row1, kbx, bq8, kqs);
            u1 += vec_dot_q4_K_q8_1_lane(u_row1, kbx, bq8, kqs);
        }
    }

    // Cross-warp partial-sum reduction — same nwarps=2 layout as the
    // 1-row kernel; we just have four sums instead of two.
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        dst[row0] = silu_g0 * u0;
        if (have_row1) {
            const float silu_g1 = g1 / (1.0f + __expf(-g1));
            dst[row0 + 1] = silu_g1 * u1;
        }
    }
}

// ─── P1.4 Q5_0 mmvq ──────────────────────────────────────────────────────
//
// Reference:
//   vecdotq.cuh:172-198    (vec_dot_q5_0_q8_1_impl<vdr>)
//   vecdotq.cuh:757-775    (vec_dot_q5_0_q8_1)
//   mmvq.cu                (mul_mat_vec_q template, non-K-quant @ Turing)
//
// Constants (Q5_0): QK5_0=32, QR5_0=2, QI5_0=4, VDR_Q5_0_Q8_1_MMVQ=2.
// Turing @ ncols_dst=1, non-K-quant: nwarps=4, rows_per_cuda_block=1,
//   qi/vdr = 2 → blocks_per_iter = vdr * nwarps * warp_size / qi = 2*4*32/4 = 64.
// kbx_init = tid/2; kqs = vdr*(tid%2) ∈ {0,2}.
//
// Block layout (block_q5_0 in ggml-common.h:218-224):
//   d  : ggml_half  (2 B at offset 0)
//   qh : uint8[4]   (4 B at offset 2)
//   qs : uint8[16]  (16 B at offset 6)
//   total = 22 B / 32 weights.
//
// Per-call vec_dot covers vdr=2 q8_1-ints worth = 16 weights × 2 lanes/block
// → each q5_0 block fully covered.

// Q5_0 vec_dot — port of vecdotq.cuh:172-198 + 757-775.
__device__ __forceinline__ float vec_dot_q5_0_q8_1_lane(
    const char* vbq, int kbx,           // q5_0 row pointer + block index
    const char* vbq8_1,                  // q8_1 row pointer (caller offsets by kby = kbx)
    int iqs                              // 0 or 2 (vdr*(tid%2))
) {
    const char* bq5 = vbq + kbx * 22;

    // d (f16 at offset 0).
    const unsigned short* d_p = (const unsigned short*)bq5;
    const float d5 = f16_to_f32_mmvq(d_p[0]);

    // qh is 4 bytes at offset 2 (2-byte-aligned; needs get_int_b2).
    const int qh_int = get_int_b2(bq5 + 2, 0);

    // qs is 16 bytes at offset 6 (2-byte-aligned, NOT 4-byte) → 4 ints
    // accessed via get_int_b2 indexing.
    int vl[2], vh[2];
    int  u[4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {                 // VDR=2
        vl[i] = get_int_b2(bq5 + 6, iqs + i);
        vh[i] = qh_int >> (4 * (iqs + i));
    }

    // q8_1 qs is 32 bytes (8 ints) at offset 0; ds (half2) at offset 32.
    const int* q8_qs = (const int*)vbq8_1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[2*i+0] = q8_qs[iqs + i];
        u[2*i+1] = q8_qs[iqs + i + 4];            // +QI5_0=4
    }
    const unsigned short* ds = (const unsigned short*)(vbq8_1 + 32);
    const float d8 = f16_to_f32_mmvq(ds[0]);
    const float s8 = f16_to_f32_mmvq(ds[1]);

    // vec_dot_q5_0_q8_1_impl — exact port (vecdotq.cuh:172-198).
    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F;
        vi0    |= (vh[i] <<  4) & 0x00000010;
        vi0    |= (vh[i] << 11) & 0x00001000;
        vi0    |= (vh[i] << 18) & 0x00100000;
        vi0    |= (vh[i] << 25) & 0x10000000;
        sumi = kepler_dp4a(vi0, u[2*i+0], sumi);

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F;
        vi1    |= (vh[i] >> 12) & 0x00000010;
        vi1    |= (vh[i] >>  5) & 0x00001000;
        vi1    |= (vh[i] <<  2) & 0x00100000;
        vi1    |= (vh[i] <<  9) & 0x10000000;
        sumi = kepler_dp4a(vi1, u[2*i+1], sumi);
    }
    // Final form: d5 * (sumi * d8 - (16*vdr/QI5_0) * s8) = d5 * (sumi*d8 - 8*s8)
    return d5 * (sumi * d8 - 8.0f * s8);
}

// Q5_0 mmvq dense GEMV. 128 threads = 4 warps × 32.
// Pair of lanes (tid%2 == 0 / 1) cover one q5_0 block with kqs={0,2}.
extern "C" __global__ void gemv_q5_0_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 32
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..127]
    const int blocks_per_iter = 64;                 // vdr*nwarps*warp/qi
    const int kbx_init = tid / 2;
    const int kqs      = 2 * (tid % 2);                 // 0 or 2

    const char* vx_row = vx + (long long)row0 * num_blocks * 22;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;                            // qk/QK8_1 = 32/32 = 1
        tmp += vec_dot_q5_0_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    // 4-warp reduce → warp_0 → lane_0 writes.
    __shared__ float sm[3][32];                         // nwarps-1 = 3
    if (threadIdx.y > 0) {
        sm[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── Q5_0 mmvq fused gate+up (nrows_per_block=2) ─────────────────────────
//
// Same has_fusion=true SwiGLU fusion as the Q4_K kernels above (mmvq.cu
// 526-668), instantiated for Q5_0. Exists because unfusing Q5_0 gate/up
// (two dense mmvq launches + silu_mul) beat the legacy one-warp-per-row
// fused kernel by +46% — but paid for it by quantizing and streaming the
// SAME activation twice per FFN (quantize_q8_1 went to 132 launches/token,
// gemv_q5_0_mmvq to 96). This kernel keeps the mmvq dot path that made the
// unfused route fast while going back to ONE quantize + ONE activation
// stream + ONE launch, and drops the separate silu_mul launch too.
//
// Layout: nwarps=2 (64 threads), NOT the dense Q5_0 kernel's nwarps=4.
// blocks_per_iter = vdr*nwarps*warp/qi = 2*2*32/4 = 32. Gate/up cols on
// models that hit this path are small (Qwen2.5-0.5B: 896 → 28 q5_0
// blocks) — at nwarps=4 half of the 128 threads would never see a block;
// at nwarps=2, 56 of 64 lanes are live.
//
// nrows_per_block=2 (T25 pattern): one block emits rows (2b, 2b+1), so
// each activation chunk is reused FOUR times (gate/up × row0/row1) from
// L1 after the first vec_dot warms it.
extern "C" __global__ void gemv_q5_0_mmvq_gate_up_silu_mul_nrows2_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks       // = cols / 32
) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= rows) return;
    const bool have_row1 = (row0 + 1) < rows;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..63]
    const int blocks_per_iter = 32;               // vdr*nwarps*warp/qi
    const int kbx_init = tid / 2;
    const int kqs      = 2 * (tid % 2);               // 0 or 2

    const char* g_row0 = gate_w + (long long)(row0    ) * num_blocks * 22;
    const char* g_row1 = gate_w + (long long)(row0 + 1) * num_blocks * 22;
    const char* u_row0 = up_w   + (long long)(row0    ) * num_blocks * 22;
    const char* u_row1 = up_w   + (long long)(row0 + 1) * num_blocks * 22;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        // kby = kbx (qk/QK8_1 = 32/32 = 1), 36 B per q8_1 block.
        const char* bq8 = q8_1_act + (long long)kbx * 36;
        g0 += vec_dot_q5_0_q8_1_lane(g_row0, kbx, bq8, kqs);
        u0 += vec_dot_q5_0_q8_1_lane(u_row0, kbx, bq8, kqs);
        if (have_row1) {
            g1 += vec_dot_q5_0_q8_1_lane(g_row1, kbx, bq8, kqs);
            u1 += vec_dot_q5_0_q8_1_lane(u_row1, kbx, bq8, kqs);
        }
    }

    // Cross-warp partial-sum reduce — same nwarps=2 layout as the Q4_K
    // nrows2 kernel above.
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        dst[row0] = silu_g0 * u0;
        if (have_row1) {
            const float silu_g1 = g1 / (1.0f + __expf(-g1));
            dst[row0 + 1] = silu_g1 * u1;
        }
    }
}

// ─── P1.4 Q6_K mmvq ──────────────────────────────────────────────────────
//
// Reference:
//   vecdotq.cuh:624-644    (vec_dot_q6_K_q8_1_impl_mmvq)
//   vecdotq.cuh:956-980    (vec_dot_q6_K_q8_1)
//
// Constants (Q6_K): QK_K=256, QR6_K=2, QI6_K=32, VDR_Q6_K_Q8_1_MMVQ=1.
// Turing K-quant @ ncols_dst=1: nwarps=2, rows_per_cuda_block=1,
//   qi/vdr = 32 → blocks_per_iter = 1*2*32/32 = 2.
// kbx_init = tid/32 (warp_id); kqs = vdr*(tid%32) = tid%32 ∈ [0,31].
//
// Block layout (block_q6_K in ggml-common.h:352-360):
//   ql      : uint8[128]  (lower 4 bits, offset 0)
//   qh      : uint8[64]   (upper 2 bits, offset 128)
//   scales  : int8[16]    (signed scales, offset 192)
//   d       : ggml_half   (offset 208)
//   total = 210 B / 256 weights.
__device__ __forceinline__ float vec_dot_q6_K_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,                  // base Q8_1 ptr (caller offsets by kby = kbx*8)
    int iqs                              // tid % 32 ∈ [0..31]
) {
    const char* bq6 = vbq + kbx * 210;        // 210 % 4 != 0 — bq6 is only 2-byte aligned.

    const int bq8_offset   = 2 * 2 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift     = 2 * ((iqs % 16) / 8);

    // All int reads via get_int_b2 to tolerate the 2-byte block stride.
    const int vl = get_int_b2(bq6, iqs);
    const int vh = get_int_b2(bq6 + 128, 8 * (iqs / 16) + (iqs % 16) % 8) >> vh_shift;

    // scales (16 int8 at offset 192) — byte access, alignment-agnostic.
    const signed char* scales = (const signed char*)(bq6 + 192) + scale_offset;

    // d at offset 208 (f16) — 2-byte access, alignment-agnostic.
    const unsigned short* d_p = (const unsigned short*)(bq6 + 208);
    const float d = f16_to_f32_mmvq(d_p[0]);

    int   u[2];
    float d8[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {            // QR6_K = 2
        // Each Q8_1 block is 36 B (4-byte aligned), so bq8i is 4-byte aligned
        // and `(int*)bq8i` is safe. Kept as get_int_b2 for symmetry / future
        // tolerance if the buffer is ever re-laid-out.
        const char* bq8i = vbq8_1 + (bq8_offset + 2*i) * 36;
        u[i] = get_int_b2(bq8i, iqs % 8);    // iqs % QI8_1
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);
    }

    // vec_dot_q6_K_q8_1_impl_mmvq — exact port (vecdotq.cuh:624-644).
    float sumf = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = (int)scales[4*i];
        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
        const int vi  = __vsubss4((vil | vih), 0x20202020);     // - 32 element-wise
        sumf += d8[i] * (float)(kepler_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

// ─── Q8_0 mmvq ──────────────────────────────────────────────────────────
//
// Reference:  vecdotq.cuh:243-255 (vec_dot_q8_0_q8_1_impl), 797-811 (wrapper).
//
// Constants: QK8_0=32, QR8_0=1, QI8_0=8, VDR_Q8_0_Q8_1_MMVQ=2.
// nwarps=4 @ Turing/Ada non-K-quant, ncols_dst=1, rows_per_cuda_block=1.
//   qi/vdr = 4 → blocks_per_iter = vdr*nwarps*warp_size/qi = 2*4*32/8 = 32.
//   kbx_init = tid / 4; kqs = vdr * (tid % 4) ∈ {0,2,4,6}.
//
// Block layout (block_q8_0 in ggml-common.h:241-246):
//   d  : ggml_half  (2 B at offset 0)
//   qs : int8[32]   (32 B at offset 2)
//   total = 34 B / 32 weights. 2-byte aligned only — reads via get_int_b2.
__device__ __forceinline__ float vec_dot_q8_0_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,                  // q8_1 block ptr (caller offsets by kby = kbx)
    int iqs                              // 0, 2, 4, or 6 = vdr*(tid%4)
) {
    const char* bq8 = vbq + kbx * 34;

    // d at offset 0 (2-byte aligned read).
    const unsigned short* d_p = (const unsigned short*)bq8;
    const float dw = f16_to_f32_mmvq(d_p[0]);

    // qs at offset 2 — read 2 ints (vdr=2) starting at iqs.
    int v[2];
    int u[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        v[i] = get_int_b2(bq8 + 2, iqs + i);
    }

    // Q8_1 qs is 32 bytes (8 ints) at offset 0; ds at offset 32.
    const int* q8_1_qs = (const int*)vbq8_1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = q8_1_qs[iqs + i];
    }
    const unsigned short* ds = (const unsigned short*)(vbq8_1 + 32);
    const float da = f16_to_f32_mmvq(ds[0]);

    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        sumi = kepler_dp4a(v[i], u[i], sumi);
    }
    return dw * da * (float)sumi;
}

extern "C" __global__ void gemv_q8_0_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 32
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..127]
    const int blocks_per_iter = 32;
    const int kbx_init = tid / 4;
    const int kqs      = 2 * (tid % 4);

    const char* vx_row = vx + (long long)row0 * num_blocks * 34;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;                            // qk/QK8_1 = 32/32 = 1
        tmp += vec_dot_q8_0_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float sm[3][32];
    if (threadIdx.y > 0) sm[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── P1.5 Q4_K MoE mmvq (mul_mat_id variant) ────────────────────────────
//
// Reference:  mmvq.cu lines 510-512  (channel_x = ids[channel_dst] for
//             ncols_dst==1 && ids != nullptr — the expert-indirect path).
//
// Same Q4_K dot product as gemv_q4k_mmvq_q8_1_f32 but the weight pointer is
// offset by `ids[k_idx] * expert_stride` first. Lets the MoE forward loop
// run one mmvq launch per (k, projection) instead of routing through the
// slower gemv_bigrows_256_id_f32 path.
extern "C" __global__ void gemv_q4k_mmvq_id_q8_1_f32(
    const char*  __restrict__ vx,                  // expert slab base
    const char*  __restrict__ vy,                  // Q8_1 activation
    const int*   __restrict__ ids,                 // selected expert ids
    int                       k_idx,
    unsigned long long        expert_stride,       // bytes per expert
    float*       __restrict__ dst,
    int                       rows,
    int                       num_blocks
) {
    // Pick the right expert's weight slab.
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;

    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx_expert + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float tmp_shared[1][32];
    if (threadIdx.y > 0) tmp_shared[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += tmp_shared[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}


// ─── MoE batched weighted accumulate (member list) ───────────────────────
//
//   acc      [n_tok * n]                  per-token accumulator
//   inp      [ncols * n]                  expert outputs, column c = one member
//   w        [n_tok * n_used]             router weights, (token, slot)
//   members  [n_members]                  packed t*n_used + kx per member
//
// Accumulates column `col` ONLY into the tokens that actually selected this
// expert — the member list, not every token in the batch. (Looping over all
// n_tok would cross-contaminate: token t would pick up experts it never routed
// to, and the error grows with the token's index.)
extern "C" __global__ void moe_scale_accum_batch_f32(
    float*       __restrict__ acc,
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const int*   __restrict__ members,
    int                      member_off,
    int                      col,
    int                      n_members,
    int                      n_used,
    int                      n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_members * n;
    if (idx >= total) return;
    const int c = idx / n;
    const int r = idx - c * n;
    const int m = members[member_off + c];
    const int t = m / n_used;
    const int kx = m - t * n_used;
    acc[(long long)t * n + r] += w[(long long)t * n_used + kx] * inp[(long long)col * n + r];
}



// Q6_K mmvq dense GEMV. 64 threads = 2 warps × 32. blocks_per_iter = 2.
extern "C" __global__ void gemv_q6k_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 256
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..63]
    const int blocks_per_iter = 2;
    const int kbx_init = tid / 32;
    const int kqs      = tid % 32;                      // vdr=1

    const char* vx_row = vx + (long long)row0 * num_blocks * 210;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;                        // qk/QK8_1 = 256/32 = 8
        tmp += vec_dot_q6_K_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float sm[1][32];
    if (threadIdx.y > 0) sm[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += sm[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── P5 Persistent FFN — down_proj + residual fused into one launch ──────────
//
// Identical dot-product math to the dense gemv_*_mmvq_q8_1_f32 kernels above,
// but the final write is `dst[row] += tmp` instead of `dst[row] = tmp`. This
// lets the dense-FFN down projection write straight into the residual buffer
// (`hidden`), eliminating the separate add_f32 launch + its full hidden-dim
// read+write of VRAM. Each CUDA block owns one output row (grid = rows), so the
// `+=` has a single writer per element — no atomics, no race. Used only when
// the layer has no post-FFN norm (Gemma2/3 sandwich norm keeps the split path).
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);
    const char* vx_row = vx + (long long)row0 * num_blocks * 144;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float tmp_shared[1][1][32];
    if (threadIdx.y > 0) tmp_shared[threadIdx.y - 1][0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 1; ++l) tmp += tmp_shared[l][0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

extern "C" __global__ void gemv_q6k_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 2;
    const int kbx_init = tid / 32;
    const int kqs      = tid % 32;
    const char* vx_row = vx + (long long)row0 * num_blocks * 210;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float sm[1][32];
    if (threadIdx.y > 0) sm[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += sm[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

extern "C" __global__ void gemv_q8_0_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 32;
    const int kbx_init = tid / 4;
    const int kqs      = 2 * (tid % 4);
    const char* vx_row = vx + (long long)row0 * num_blocks * 34;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;
        tmp += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float sm[3][32];
    if (threadIdx.y > 0) sm[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

// ─── MMQ-style batched prefill primitive ─────────────────────────────────────
// gemv_q4k_mmvq_ncols_f32 — N-token batched Q4_K GEMM.
//
// Generalizes the n2 kernel to an arbitrary column count (1..MMVQ_MAX_NCOLS).
// The decisive change vs. calling the GEMV N times: each Q4_K weight block's
// decoded components (v[2], 6-bit scales sc[2]/mins m[2], dm.x/dm.y) are
// extracted ONCE per kbx iteration and then reused across every activation
// column. So an N-token prompt reads each weight byte from DRAM ~1x instead of
// ~Nx — this is the prefill win (weights read once, not once per token).
//
//   vx                : Q4_K weights  [rows × num_blocks × 144]
//   vy                : N packed Q8_1 columns, base of column 0
//   act_stride_bytes  : byte stride between consecutive activation columns
//   dst               : [ncols × rows] f32, column-major over rows
//                       (dst[c*rows + row] = weight_row · activation_col_c)
//   rows, num_blocks  : geometry; num_blocks = cols/256
//   ncols             : live column count, 1..MMVQ_MAX_NCOLS
//
// Launch: grid = (rows,1,1)  block = (32, 2, 1)   (nwarps=2, blocks_per_iter=4)
// Per-thread register array width (float tmp[MMVQ_MAX_NCOLS]) and the shared
// reduction staging width. Must be >= PREFILL_MAX_N on the Rust side; the
// batched prefill's eligibility screen assumes they match.
//
// Cost of raising it: MMVQ_MAX_NCOLS registers per thread, plus the cross-warp
// reduction below iterates the FULL width rather than the live `ncols`, so a
// short tail chunk pays for the unused lanes. The main accumulate loop does
// honor `ncols`, which is where the time actually goes.
#ifndef MMVQ_MAX_NCOLS
#define MMVQ_MAX_NCOLS 8
#endif

// Activation-only half of the Q4_K·Q8_1 dot: weight-derived v/sc/m/dm are
// passed in (extracted once by the caller); this only touches the Q8_1 column.
//   vbq8_1 : already shifted to (column base + kby*36) by the caller.
__device__ __forceinline__ float vec_dot_q4_K_q8_1_act(
    const int* v, const unsigned char* sc, const unsigned char* m,
    float dm_x, float dm_y, int bq8_offset,
    const char* vbq8_1, int iqs
) {
    int u[4];
    float d8[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const char* bq8i = vbq8_1 + (bq8_offset + i) * 36;
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);
        const int* q8 = (const int*)bq8i + ((iqs/2) % 4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm_x, dm_y, d8);
}

template <int NC>
__device__ __forceinline__ void gemv_q4k_mmvq_ncols_f32_body(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp[NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c) tmp[c] = 0.0f;

    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;

        // ---- weight decode: ONCE per block, reused across all columns ----
        const char* bq4_K = vx_row + kbx * 144;
        const int bq8_offset = 2 * ((kqs/2) / 4);
        const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((kqs/2) % 4));
        int v[2]; v[0] = q4[0]; v[1] = q4[4];
        const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
        unsigned short aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j+0] & 0x3f3f;
            aux[1] = scales[j+2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
        }
        const unsigned char* sc = (const unsigned char*)aux;
        const unsigned char* m  = sc + 2;
        const unsigned short* dm = (const unsigned short*)bq4_K;
        const float dm_x = f16_to_f32_mmvq(dm[0]);
        const float dm_y = f16_to_f32_mmvq(dm[1]);

        // ---- accumulate against each activation column ----
        for (int c = 0; c < NC; ++c) {
            const char* vy_col = vy + (long long)c * act_stride_bytes
                                    + (long long)kby * 36;
            tmp[c] += vec_dot_q4_K_q8_1_act(v, sc, m, dm_x, dm_y,
                                            bq8_offset, vy_col, kqs);
        }
    }

    // 2-warp reduce → warp 0 → lane 0 writes all columns for this row.
    __shared__ float sm[NC][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) sm[c][threadIdx.x] = tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c = 0; c < NC; ++c) tmp[c] += sm[c][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int c = 0; c < NC; ++c)
            tmp[c] += __shfl_down_sync(0xffffffff, tmp[c], o);
    }
    if (threadIdx.x == 0) {
        for (int c = 0; c < NC; ++c)
            dst[(long long)c * rows + row0] = tmp[c];
    }
}

// Column count as a template constant: a runtime `ncols` loop indexing
// tmp[] forced the accumulators into local memory (measured: 2 columns
// cost 1.8x one column instead of ~1.1x).
extern "C" __global__ void gemv_q4k_mmvq_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks,
    int ncols
) {
    if ((int)blockIdx.x >= rows) return;
    switch (ncols) {
    case 1: gemv_q4k_mmvq_ncols_f32_body<1>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 2: gemv_q4k_mmvq_ncols_f32_body<2>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 3: gemv_q4k_mmvq_ncols_f32_body<3>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 4: gemv_q4k_mmvq_ncols_f32_body<4>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 5: gemv_q4k_mmvq_ncols_f32_body<5>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 6: gemv_q4k_mmvq_ncols_f32_body<6>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 7: gemv_q4k_mmvq_ncols_f32_body<7>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 8: gemv_q4k_mmvq_ncols_f32_body<8>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    default: break;
    }
}

// Q6_K sibling of gemv_q4k_mmvq_id_ncols_f32. Ornith-style models ship
// gate/up = Q4_K but down = Q6_K, so the batched MoE needs BOTH — the Q4_K-only
// version silently bails on every real qwen35moe checkpoint.
// Q6_K re-derives its ql/qh per block inside vec_dot_q6_K_q8_1_lane, so there is
// nothing to hoist out of the column loop here (unlike Q4_K); the win still
// comes from reading the slab once per group instead of once per token.
extern "C" __global__ void gemv_q6k_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 2;
    const int kbx_init = tid/32;
    const int kqs = tid%32;
    const char* vx_row = vx_expert + (long long)row0*num_blocks*210;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx*8;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[1][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[0][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[0][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff, tmp[c], o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}


// Slot-indirect + N-column sibling of `gemv_q5_0_mmvq_ncols_f32`, generated from it so the two
// stay in lockstep. Lets one cached expert serve several batched tokens
// with a single weight pass.
extern "C" __global__ void gemv_q5_0_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 64;
    const int kbx_init = tid/2;
    const int kqs = 2*(tid%2);
    const char* vx_row = vx_expert + (long long)row0*num_blocks*22;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q5_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

// Slot-indirect + N-column sibling of `gemv_q8_0_mmvq_ncols_f32`, generated from it so the two
// stay in lockstep. Lets one cached expert serve several batched tokens
// with a single weight pass.
extern "C" __global__ void gemv_q8_0_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 32;
    const int kbx_init = tid/4;
    const int kqs = 2*(tid%4);
    const char* vx_row = vx_expert + (long long)row0*num_blocks*34;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}
// ─── MoE batched: slot-indirect AND N-token (the continuous-batching kernel) ──
//
// Merges the two mechanisms the MoE forward needs but which previously existed
// only separately:
//   * `gemv_q4k_mmvq_id_q8_1_f32`      — weight slab chosen from ids[k_idx]
//   * `gemv_q4k_mmvq_ncols_f32`        — N activation columns, weights read ~1x
//
// Continuous batching needs both at once: several sequences (one token each) can
// select the SAME expert, and that expert's slab must be read from DRAM once and
// reused across every column that wants it. The weight decode (v/sc/m/dm) is
// hoisted out of the column loop exactly as in the ncols kernel, so an expert
// serving c tokens costs ~1 weight pass instead of c.
//
//   vx                : expert pool base (slot s slab at vx + s*expert_stride)
//   vy                : Q8_1 activation columns, base of column 0
//   ids, k_idx        : slot table + index selecting this expert's slab
//   expert_stride     : bytes per slot
//   act_stride_bytes  : byte stride between activation columns
//   dst               : [ncols × rows] f32, column-major (dst[c*rows + row])
//   ncols             : live column count, 1..MMVQ_MAX_NCOLS
//
// Launch: grid = (rows,1,1)  block = (32, 2, 1)
extern "C" __global__ void gemv_q4k_mmvq_id_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    const int*   __restrict__ ids,
    int                       k_idx,
    unsigned long long        expert_stride,
    unsigned long long        act_stride_bytes,
    float*       __restrict__ dst,
    int                       rows,
    int                       num_blocks,
    int                       ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;

    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx_expert + (long long)row0 * num_blocks * 144;

    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) tmp[c] = 0.0f;

    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;

        // ---- weight decode: ONCE per block, reused across all columns ----
        const char* bq4_K = vx_row + kbx * 144;
        const int bq8_offset = 2 * ((kqs/2) / 4);
        const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((kqs/2) % 4));
        int v[2]; v[0] = q4[0]; v[1] = q4[4];
        const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
        unsigned short aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j+0] & 0x3f3f;
            aux[1] = scales[j+2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
        }
        const unsigned char* sc = (const unsigned char*)aux;
        const unsigned char* m  = sc + 2;
        const unsigned short* dm = (const unsigned short*)bq4_K;
        const float dm_x = f16_to_f32_mmvq(dm[0]);
        const float dm_y = f16_to_f32_mmvq(dm[1]);

        for (int c = 0; c < ncols; ++c) {
            const char* vy_col = vy + (long long)c * act_stride_bytes
                                    + (long long)kby * 36;
            tmp[c] += vec_dot_q4_K_q8_1_act(v, sc, m, dm_x, dm_y,
                                            bq8_offset, vy_col, kqs);
        }
    }

    __shared__ float sm[MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) sm[c][threadIdx.x] = tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) tmp[c] += sm[c][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int c = 0; c < MMVQ_MAX_NCOLS; ++c)
            tmp[c] += __shfl_down_sync(0xffffffff, tmp[c], o);
    }
    if (threadIdx.x == 0) {
        for (int c = 0; c < ncols; ++c)
            dst[(long long)c * rows + row0] = tmp[c];
    }
}

// ─── N-token batched GEMM for the remaining stable formats ───────────────────
// Same weights-read-~1x-via-L1 strategy as the n2 kernel, generalized to
// MMVQ_MAX_NCOLS columns. Each reuses the exact, already-validated single-column
// vec_dot_*_lane helper, looped over the activation columns. Output is
// column-major: dst[c*rows + row]. Reduction width matches each format's
// single-column kernel (Q5_0/Q8_0 nwarps=4, Q6_K nwarps=2).

extern "C" __global__ void gemv_q5_0_mmvq_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 64;
    const int kbx_init = tid/2;
    const int kqs = 2*(tid%2);
    const char* vx_row = vx + (long long)row0*num_blocks*22;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q5_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

extern "C" __global__ void gemv_q8_0_mmvq_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 32;
    const int kbx_init = tid/4;
    const int kqs = 2*(tid%4);
    const char* vx_row = vx + (long long)row0*num_blocks*34;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

template <int NC>
__device__ __forceinline__ void gemv_q6k_mmvq_ncols_f32_body(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int blocks_per_iter = 2;
    const int kbx_init = tid/32;
    const int kqs = tid%32;
    const char* vx_row = vx + (long long)row0*num_blocks*210;
    float tmp[NC];
    #pragma unroll
    for (int c=0;c<NC;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx*8;
        for (int c=0;c<NC;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[1][NC][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<NC;++c) sm[0][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c=0;c<NC;++c) tmp[c]+=sm[0][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<NC;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<NC;++c) dst[(long long)c*rows+row0]=tmp[c];
}

// Column count as a template constant: a runtime `ncols` loop indexing
// tmp[] forced the accumulators into local memory (measured: 2 columns
// cost 1.8x one column instead of ~1.1x).
extern "C" __global__ void gemv_q6k_mmvq_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks,
    int ncols
) {
    if ((int)blockIdx.x >= rows) return;
    switch (ncols) {
    case 1: gemv_q6k_mmvq_ncols_f32_body<1>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 2: gemv_q6k_mmvq_ncols_f32_body<2>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 3: gemv_q6k_mmvq_ncols_f32_body<3>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 4: gemv_q6k_mmvq_ncols_f32_body<4>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 5: gemv_q6k_mmvq_ncols_f32_body<5>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 6: gemv_q6k_mmvq_ncols_f32_body<6>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 7: gemv_q6k_mmvq_ncols_f32_body<7>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 8: gemv_q6k_mmvq_ncols_f32_body<8>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    default: break;
    }
}

// ─── Decode MoE: all routed experts of a layer per launch ───────────────
// grid.y = expert slot index kx (0..n_used); slots[kx] < 0 = not on GPU
// (host-deferred) and is skipped. Same per-row dot products as
// gemv_q4k_mmvq_id_q8_1_f32 / gemv_q6k_mmvq_q8_1_f32; one launch replaces
// n_used of them, so a 512-row expert GEMV no longer leaves most SMs idle.

// inter[kx*rows + r] = silu(gate_r . x) * (up_r . x) for every selected expert.
extern "C" __global__ void moe_gate_up_silu_q4k_ids(
    const char* __restrict__ gate_pool, const char* __restrict__ up_pool,
    const char* __restrict__ vy, const int* __restrict__ slots,
    unsigned long long g_stride, unsigned long long u_stride,
    float* __restrict__ inter, int rows, int num_blocks
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = gate_pool + (unsigned long long)slot * g_stride + (long long)row0 * num_blocks * 144;
    const char* ur = up_pool   + (unsigned long long)slot * u_stride + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

// out[kx*rows + r] = down_r . inter_kx  (Q4_K experts; vy row kx at kx*vy_stride bytes).
extern "C" __global__ void moe_down_q4k_ids(
    const char* __restrict__ pool, const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long stride, float* __restrict__ out, int rows, int num_blocks, int vy_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* vr = pool + (unsigned long long)slot * stride + (long long)row0 * num_blocks * 144;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4)
        t += vec_dot_q4_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// Same for Q6_K experts (210-byte superblocks, vdr=1 lane split).
extern "C" __global__ void moe_down_q6k_ids(
    const char* __restrict__ pool, const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long stride, float* __restrict__ out, int rows, int num_blocks, int vy_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 32, kqs = tid % 32;
    const char* vr = pool + (unsigned long long)slot * stride + (long long)row0 * num_blocks * 210;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 2)
        t += vec_dot_q6_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// Verify-window form: grid.y = m * n_per_col (column, slot) pairs; pair kx
// reads column kx / n_per_col of the Q8_1 activations at vy_col_stride bytes.
// Each pair's dot products are moe_gate_up_silu_q4k_ids's, so every column is
// bit-identical to the single-token decode step.
extern "C" __global__ void moe_gate_up_silu_q4k_ids_cols(
    const char* __restrict__ gate_pool, const char* __restrict__ up_pool,
    const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long g_stride, unsigned long long u_stride,
    float* __restrict__ inter, int rows, int num_blocks, int n_per_col, long long vy_col_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const char* vy = vy_all + (long long)(kx / n_per_col) * vy_col_stride;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = gate_pool + (unsigned long long)slot * g_stride + (long long)row0 * num_blocks * 144;
    const char* ur = up_pool   + (unsigned long long)slot * u_stride + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

// Verify-window weighted sum: blockIdx.y = column c, its pairs are
// [c*n_used, (c+1)*n_used). Same rule as moe_weighted_sum_add_f32.
extern "C" __global__ void moe_weighted_sum_add_cols_f32(
    float* __restrict__ hidden, const float* __restrict__ eout, const float* __restrict__ w,
    const int* __restrict__ slots, int n_used, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = 0; k < n_used; k++) {
        const int kx = c * n_used + k;
        if (slots[kx] < 0) continue;
        const float a = w[kx] * eout[(long long)kx * n + i];
        s += isfinite(a) ? a : 0.0f;
    }
    hidden[(long long)c * n + i] += s;
}

// ─── Verify-window doorbell (Strata core/verify.cpp) ─────────────────────
// Inside ONE captured graph, each MoE layer publishes its routing to mapped
// host memory and rings a sequence word; a host thread computes the misses
// and raises a flag the GPU spins on. No stream sync, no relaunch per layer.

// slots[i] = VRAM slot of expert ids[i] in this layer, or -1 (a miss).
extern "C" __global__ void vg_resolve_slots(const int* __restrict__ ids, const int* __restrict__ table,
                                            int table_off, int n_expert, int* __restrict__ slots, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    slots[i] = (e >= 0 && e < n_expert) ? table[table_off + e] : -1;
}

// Copy n_x floats of x and n_p (ids, w, slots) to the mapped region, then
// make them visible to the host before the ring kernel that follows.
extern "C" __global__ void vg_publish(const float* __restrict__ x, int n_x,
                                      const int* __restrict__ ids, const float* __restrict__ w,
                                      const int* __restrict__ slots, int n_p,
                                      float* hx, int* hids, float* hw, int* hslots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_x) hx[i] = x[i];
    if (i < n_p) { hids[i] = ids[i]; hw[i] = w[i]; hslots[i] = slots[i]; }
    __threadfence_system();
}

extern "C" __global__ void vg_ring(volatile unsigned int* seq, unsigned int v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { __threadfence_system(); *seq = v; __threadfence_system(); }
}

// Spin until the host raised `flag` to at least v.
extern "C" __global__ void vg_wait(const volatile unsigned int* flag, unsigned int v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*flag < v) { __nanosleep(2000); }
    }
    __threadfence_system();
}

// hidden[i] += acc[i], acc in mapped host memory (the host's expert sum).
extern "C" __global__ void vg_add_mapped(float* __restrict__ hidden, const volatile float* acc, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] += acc[i];
}

// hidden[i] += sum_kx w[kx] * eout[kx*n + i] over GPU-resident experts, with
// moe_scale_accum_f32's rule: a non-finite contribution is dropped.
extern "C" __global__ void moe_weighted_sum_add_f32(
    float* __restrict__ hidden, const float* __restrict__ eout, const float* __restrict__ w,
    const int* __restrict__ slots, int n_used, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int kx = 0; kx < n_used; kx++) {
        if (slots[kx] < 0) continue;
        const float a = w[kx] * eout[(long long)kx * n + i];
        s += isfinite(a) ? a : 0.0f;
    }
    hidden[i] += s;
}

// ─── Zero-copy decode MoE ───────────────────────────────────────────────
// Each selected expert's weights are read through a pointer: its VRAM pool
// slot when resident, else its slab in page-locked host RAM (mapped into the
// device address space), read over PCIe by the same kernels. No host sync is
// needed to route a token, so the whole decode step can run as one graph.
// ptrs = [gate x n_used | up x n_used | down x n_used]; miss[miss_off + k] =
// expert id e on a miss (the host promotes between tokens), -(e + 2) on a hit
// (the host refreshes its LRU/LFU bookkeeping);
// slots_out[k] = 0 so moe_weighted_sum_add_f32 counts every expert.
extern "C" __global__ void moe_resolve_ptrs(
    const int* __restrict__ ids, const int* __restrict__ table, int table_off, int n_used, int n_expert, int n_slots,
    unsigned long long gpool, unsigned long long upool, unsigned long long dpool,
    unsigned long long gps, unsigned long long ups, unsigned long long dps,
    unsigned long long ghost, unsigned long long uhost, unsigned long long dhost,
    unsigned long long ghs, unsigned long long uhs, unsigned long long dhs,
    unsigned long long* __restrict__ ptrs, int* __restrict__ slots_out,
    int* __restrict__ miss, int miss_off
) {
    const int k = threadIdx.x;
    if (k >= n_used) return;
    int e = ids[k];
    if (e < 0 || e >= n_expert) e = 0;
    const int s = table[table_off + e];
    const bool hit = s > 0 && s < n_slots;
    ptrs[k]              = hit ? gpool + (unsigned long long)s * gps : ghost + (unsigned long long)e * ghs;
    ptrs[n_used + k]     = hit ? upool + (unsigned long long)s * ups : uhost + (unsigned long long)e * uhs;
    ptrs[2 * n_used + k] = hit ? dpool + (unsigned long long)s * dps : dhost + (unsigned long long)e * dhs;
    miss[miss_off + k] = hit ? -(e + 2) : e;
    slots_out[k] = 0;
}

extern "C" __global__ void moe_gate_up_silu_q4k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy,
    float* __restrict__ inter, int rows, int num_blocks, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = (const char*)ptrs[kx] + (long long)row0 * num_blocks * 144;
    const char* ur = (const char*)ptrs[n_used + kx] + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

extern "C" __global__ void moe_down_q4k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy_all,
    float* __restrict__ out, int rows, int num_blocks, int vy_stride, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* vr = (const char*)ptrs[2 * n_used + kx] + (long long)row0 * num_blocks * 144;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4)
        t += vec_dot_q4_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

extern "C" __global__ void moe_down_q6k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy_all,
    float* __restrict__ out, int rows, int num_blocks, int vy_stride, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 32, kqs = tid % 32;
    const char* vr = (const char*)ptrs[2 * n_used + kx] + (long long)row0 * num_blocks * 210;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 2)
        t += vec_dot_q6_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// ─── Mapped doorbell (Basalt's non-sync, non-D2H handshake) ─────────────
//
// The host expert pool needs three things from the device: the post-attention
// activation, the router's top-k ids, and the routing weights. Today that is
// `cuStreamSynchronize` + three `cuMemcpyDtoHAsync` calls per routed layer -
// 48 drains and ~144 D2H copies per token on qwen4exp, which nsys bills at 33%
// of the wall clock.
//
// Basalt (`native_moe.cu:dm_mix_publish_kernel`) instead copies them into
// PAGE-LOCKED HOST MEMORY that the device address space already contains, and
// then rings one u32 word. The host spins on that word with a plain load - no
// driver call, no queue drain, no copy API - and the same protocol runs the
// other way (`dm_combine4_kernel` spins on `cpu_done`, reads the pool's rows
// in place).
//
// `base` is the device address of one page-locked host buffer; every region is
// an offset into it. One block publishes, then thread 0 fences to system scope
// and stores the ring, which is what makes the word the release that orders the
// copies before it.
extern "C" __global__ void moe_doorbell_publish(
    const float* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ w,
    const int* __restrict__ pred, unsigned long long base,
    int off_x, int off_ids, int off_w, int off_pred, int off_seq,
    int n_embd, int n_used, int n_pred, unsigned int ring
) {
    float*       hx   = (float*)       (base + (unsigned)off_x);
    int*         hids = (int*)         (base + (unsigned)off_ids);
    float*       hw   = (float*)       (base + (unsigned)off_w);
    int*         hpre = (int*)         (base + (unsigned)off_pred);
    volatile unsigned* hseq = (volatile unsigned*)(base + (unsigned)off_seq);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) hx[i] = x[i];
    for (int i = threadIdx.x; i < n_used; i += blockDim.x) { hids[i] = ids[i]; hw[i] = w[i]; }
    if (pred != nullptr)
        for (int i = threadIdx.x; i < n_pred; i += blockDim.x) hpre[i] = pred[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *hseq = ring;
    }
}

// The other direction: `hidden[i] += acc_m[i]` where `acc_m` is the weighted
// sum the host pool wrote IN PLACE into the same page-locked buffer, after
// spinning on the host's `done` word. One thread of the launch waits and the
// rest of the block reads once it has, so the wait costs one word per grid and
// not one per thread (Basalt's `dm_combine4_kernel` shape).
extern "C" __global__ void moe_add_mapped_spin(
    float* __restrict__ hidden, unsigned long long base, int off_acc, int off_done,
    unsigned int ring, int n
) {
    const float* acc_m = (const float*)(base + (unsigned)off_acc);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        volatile unsigned* hdone = (volatile unsigned*)(base + (unsigned)off_done);
        while (*hdone < ring) __nanosleep(64);
    }
    __syncthreads();
    __threadfence_system();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] += acc_m[i];
}
