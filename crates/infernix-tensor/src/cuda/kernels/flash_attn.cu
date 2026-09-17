// flash_attn.cu — Simplified FlashAttention-style tiled online-softmax attention (f32).
//
// Core algorithm (FlashAttention-1, Dao et al. 2022):
//   For each tile of Q rows (Br rows):
//     Initialize O = 0, running max m = -inf, running sum l = 0
//     For each tile of KV rows (Bc rows):
//       S = Q_tile @ K_tile^T * scale            [tiled, in shared memory]
//       m_new = max(m, rowmax(S))                 [online softmax]
//       P = exp(S - m_new)                        [attention weights]
//       l = exp(m - m_new) * l + rowsum(P)        [rescaled running sum]
//       O = exp(m - m_new) * O + P @ V_tile       [rescaled accumulator]
//       m = m_new
//     Output = O / l                              [final normalization]
//
// This avoids materializing the full seq_len x seq_len attention matrix.
// Only O(seq_len * tile_size) intermediate data in SRAM.
//
// GQA support: Q heads mapped to KV heads via kv_head = q_head / (H / Hkv).
//
// Grid:  (ceil(seq_len / BR), batch * num_heads)
// Block: (256,)
// Shared memory: dynamically allocated — see smem_bytes formula below.
//
// smem_bytes = ((2*BR + BC) * head_dim + BR*BC + 2*BR) * sizeof(float)
// For BR=BC=32, head_dim=64:  ~28 KB (fits default 48 KB)
// For BR=BC=32, head_dim=128: ~52 KB (needs cudaFuncSetAttribute for >48 KB)
//
// Tensor layout: [batch, seq_len, num_heads, head_dim] contiguous.

#define WARP_SIZE 32
#define NUM_THREADS 256

extern "C" __global__ void
flash_attn_f32(
    float* __restrict__ out,          // [B, S, H, D]
    const float* __restrict__ q,      // [B, S, H, D]
    const float* __restrict__ k,      // [B, S, Hkv, D]
    const float* __restrict__ v,      // [B, S, Hkv, D]
    const int seq_len,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,                // 1.0f / sqrtf(head_dim)
    const int BR_,                    // tile size (32 for head_dim<=64, 16 for head_dim>64)
    const int BC_
) {
    const int BR = BR_;
    const int BC = BC_;
    if (BR <= 0 || BC <= 0) return;
    // ===== Block-level indices =====
    const int tile_idx  = blockIdx.x;                    // which Q tile
    const int bh        = blockIdx.y;                    // batch * num_heads + head
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;

    // GQA: map Q head to its corresponding KV head
    // e.g. num_heads=32, num_kv_heads=8 => group_size=4, kv_head = q_head / 4
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    // Q rows this block handles
    const int q_start    = tile_idx * BR;
    const int q_end      = min(q_start + BR, seq_len);
    const int num_q_rows = q_end - q_start;
    if (num_q_rows <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;  // 8

    // ===== Shared memory layout =====
    // K and V share the same buffer (loaded sequentially, never needed simultaneously).
    extern __shared__ float smem[];
    float* Q_smem = smem;                                          // [BR, D]
    float* KV_smem = Q_smem + (size_t)BR * head_dim;               // [BC, D] reused for K then V
    float* P_smem  = KV_smem + (size_t)BC * head_dim;              // [BR, BC]
    float* m_smem  = P_smem + (size_t)BR * BC;                     // [BR] running row max
    float* l_smem  = m_smem + BR;                                   // [BR] running row sum
    float* O_smem  = l_smem + BR;                                   // [BR, D] output accumulator

    // ===== Strides for global memory =====
    // Layout: [B, S, H, D] => stride between consecutive seq positions = H * D
    const int q_seq_stride  = num_heads * head_dim;
    const int kv_seq_stride = num_kv_heads * head_dim;
    const int q_base  = (size_t)batch_idx * seq_len * q_seq_stride
                      + (size_t)q_start * q_seq_stride
                      + (size_t)head_idx * head_dim;
    const int kv_base = (size_t)batch_idx * seq_len * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    // ===== Step 1: Load Q tile into shared memory, initialize O/m/l =====
    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS) {
        int r = i / head_dim;
        int d = i % head_dim;
        Q_smem[r * head_dim + d] = q[q_base + (size_t)r * q_seq_stride + d];
    }

    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS)
        O_smem[i] = 0.0f;

    for (int i = tid; i < BR; i += NUM_THREADS) {
        m_smem[i] = -1e30f;
        l_smem[i] = 0.0f;
    }
    __syncthreads();

    // ===== Step 2: Loop over KV tiles =====
    const int num_kv_tiles = (seq_len + BC - 1) / BC;

    for (int jt = 0; jt < num_kv_tiles; jt++) {
        const int kv_start    = jt * BC;
        const int kv_end      = min(kv_start + BC, seq_len);
        const int num_kv_rows = kv_end - kv_start;

        // ---- 2a: Load K tile into KV_smem ----
        for (int i = tid; i < num_kv_rows * head_dim; i += NUM_THREADS) {
            int r = i / head_dim;
            int d = i % head_dim;
            KV_smem[r * head_dim + d] = k[kv_base + (size_t)(kv_start + r) * kv_seq_stride + d];
        }
        __syncthreads();

        // ---- 2b: Compute S = Q @ K^T * scale, online softmax, store P, rescale O ----
        // Thread organization: each warp handles one Q row.
        // BC=32 matches warp size, so lane_id = KV column index.
        // With 8 warps and BR=32: 4 passes (rows 0-7, 8-15, 16-23, 24-31).
        for (int qr_offset = 0; qr_offset < num_q_rows; qr_offset += num_warps) {
            int row = qr_offset + warp_id;  // local row index within Q tile
            if (row >= num_q_rows) break;

            // Each thread (lane) computes: S[row, lane] = dot(Q[row], K[lane]) * scale
            float s_val = 0.0f;
            if (lane_id < num_kv_rows) {
                const float* q_row_ptr = Q_smem  + (size_t)row * head_dim;
                const float* k_row_ptr = KV_smem + (size_t)lane_id * head_dim;
                #pragma unroll 8
                for (int d = 0; d < head_dim; d++)
                    s_val += q_row_ptr[d] * k_row_ptr[d];
                s_val *= scale;
            } else {
                s_val = -1e30f;  // masked: beyond actual KV length
            }

            // --- Online softmax update for this row ---
            float m_old = m_smem[row];

            // Row max of S via warp shuffle reduction
            float s_max = s_val;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                s_max = fmaxf(s_max, __shfl_down_sync(0xffffffff, s_max, off));
            s_max = __shfl_sync(0xffffffff, s_max, 0);  // broadcast max to all lanes

            // New running max
            float m_new = fmaxf(m_old, s_max);

            // P = exp(S - m_new)  [numerically stable]
            float p_val = (lane_id < num_kv_rows) ? expf(s_val - m_new) : 0.0f;

            // Row sum of P via warp shuffle reduction
            float p_sum = p_val;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                p_sum += __shfl_down_sync(0xffffffff, p_sum, off);
            p_sum = __shfl_sync(0xffffffff, p_sum, 0);  // broadcast sum to all lanes

            // Rescale factor for previously accumulated O
            float alpha = expf(m_old - m_new);

            // Update running sum: l_new = alpha * l_old + rowsum(P)
            l_smem[row] = alpha * l_smem[row] + p_sum;
            m_smem[row] = m_new;

            // Store P into P_smem for use in P @ V
            if (lane_id < num_kv_rows)
                P_smem[(size_t)row * BC + lane_id] = p_val;

            // Rescale O accumulator for this row: O *= alpha
            for (int d = lane_id; d < head_dim; d += WARP_SIZE)
                O_smem[(size_t)row * head_dim + d] *= alpha;
        }
        __syncthreads();

        // ---- 2c: Load V tile into KV_smem (overwrites K — that's OK) ----
        for (int i = tid; i < num_kv_rows * head_dim; i += NUM_THREADS) {
            int r = i / head_dim;
            int d = i % head_dim;
            KV_smem[r * head_dim + d] = v[kv_base + (size_t)(kv_start + r) * kv_seq_stride + d];
        }
        __syncthreads();

        // ---- 2d: O += P @ V ----
        // Each warp handles one Q row; threads iterate over head_dim elements.
        // For head_dim=128 and 32 threads: 4 iterations per row.
        for (int row = warp_id; row < num_q_rows; row += num_warps) {
            for (int d_base = 0; d_base < head_dim; d_base += WARP_SIZE) {
                int d = d_base + lane_id;
                if (d >= head_dim) continue;

                float acc = 0.0f;
                #pragma unroll 8
                for (int c = 0; c < num_kv_rows; c++) {
                    acc += P_smem[(size_t)row * BC + c] * KV_smem[(size_t)c * head_dim + d];
                }
                O_smem[(size_t)row * head_dim + d] += acc;
            }
        }
        __syncthreads();
    }

    // ===== Step 3: Final normalization O /= l, write to global memory =====
    const int out_base = (size_t)batch_idx * seq_len * q_seq_stride
                       + (size_t)q_start * q_seq_stride
                       + (size_t)head_idx * head_dim;

    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS) {
        int r = i / head_dim;
        int d = i % head_dim;
        float inv_l = 1.0f / l_smem[r];
        out[out_base + (size_t)r * q_seq_stride + d] = O_smem[(size_t)r * head_dim + d] * inv_l;
    }
}


// ===== Decode-optimized attention kernel =====
// For Q_len=1 (autoregressive token generation).
// Much simpler: one block per (batch, head), iterate over all KV positions.
// No tiling needed — just online softmax over the full KV sequence.
//
// Grid:  (batch * num_heads,)
// Block: (256,)
// Shared memory: head_dim * sizeof(float) + 32 * sizeof(float) = ~560 bytes

extern "C" __global__ void
flash_attn_decode_f32(
    float* __restrict__ out,          // [B, 1, H, D]  (single query token)
    const float* __restrict__ q,      // [B, 1, H, D]
    const float* __restrict__ k,      // [B, S, Hkv, D]
    const float* __restrict__ v,      // [B, S, Hkv, D]
    const int kv_len,                  // number of KV rows to attend
    const int kv_stride,               // rows actually allocated in the K/V slab
                                       // (== kv_len for full-cache attention;
                                       //  > kv_len when attending a sliding
                                       //  window in the tail of a larger cache)
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale
) {
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    // Load Q vector into shared memory
    extern __shared__ float smem[];
    float* Q_smem = smem;  // [D]

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;

    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    // Online softmax state
    float m_running = -1e30f;  // running max
    float l_running = 0.0f;    // running sum of exp(s - m)

    // Output accumulator (each warp handles a subset of head_dim)
    // With 8 warps and D=128: each warp handles 16 dims
    // With 8 warps and D=64:  each warp handles 8 dims
    int dims_per_warp = (head_dim + num_warps - 1) / num_warps;
    int d_start = warp_id * dims_per_warp;
    int d_end   = min(d_start + dims_per_warp, head_dim);

    // Initialize O accumulator in registers
    // Max dims per warp: ceil(128/8) = 16
    float O_reg[16];
    for (int i = 0; i < 16; i++) O_reg[i] = 0.0f;

    const int kv_seq_stride = num_kv_heads * head_dim;
    const int kv_base = (size_t)batch_idx * kv_stride * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    // Reduction workspace in shared memory for cross-warp communication
    float* warp_reduce_smem = Q_smem + head_dim;  // [num_warps] floats

    // ---- Process each KV position ----
    for (int j = 0; j < kv_len; j++) {
        const float* k_j = k + kv_base + (size_t)j * kv_seq_stride;

        // Compute S_j = dot(Q, K_j) * scale — all threads cooperate
        float partial = 0.0f;
        for (int d = tid; d < head_dim; d += NUM_THREADS)
            partial += Q_smem[d] * k_j[d];

        // Warp-level reduction
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);

        // Cross-warp reduction via shared memory
        if (lane_id == 0) warp_reduce_smem[warp_id] = partial;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? warp_reduce_smem[lane_id] : 0.0f;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                val += __shfl_down_sync(0xffffffff, val, off);
            if (lane_id == 0) warp_reduce_smem[0] = val;
        }
        __syncthreads();

        float s_j = warp_reduce_smem[0] * scale;

        // Online softmax update
        float m_new = fmaxf(m_running, s_j);
        float alpha = expf(m_running - m_new);
        float p_j   = expf(s_j - m_new);

        // Rescale running sum and output accumulator
        l_running = alpha * l_running + p_j;
        for (int idx = 0; idx < (d_end - d_start); idx++)
            O_reg[idx] *= alpha;
        m_running = m_new;

        // O += p_j * V_j  (each warp handles its dim range)
        const float* v_j = v + kv_base + (size_t)j * kv_seq_stride;
        for (int idx = 0; idx < (d_end - d_start); idx++)
            O_reg[idx] += p_j * v_j[d_start + idx];
    }

    // ---- Write normalized output ----
    // Need to reduce O across warps... actually no.
    // Each warp accumulated its own O_reg for its dims independently.
    // The m_running and l_running are the same across all warps (computed via shared reduction).
    // So we just normalize and write.
    float inv_l = 1.0f / l_running;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;

    for (int idx = 0; idx < (d_end - d_start); idx++)
        out[out_base + d_start + idx] = O_reg[idx] * inv_l;
}
