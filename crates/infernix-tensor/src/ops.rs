//! Tensor operations — matmul, softmax, RMSNorm, RoPE, SiLU, etc.
//! Uses cache-blocked matmul with SIMD-friendly inner loops + rayon parallelism.

use crate::cpu::CpuStorage;
use rayon::prelude::*;

/// Cache-blocked dot product — processes 8 elements at a time for SIMD auto-vectorization.
#[inline(always)]
fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut sum4 = 0.0f32;
    let mut sum5 = 0.0f32;
    let mut sum6 = 0.0f32;
    let mut sum7 = 0.0f32;

    let unroll = k / 8 * 8;
    for i in (0..unroll).step_by(8) {
        sum0 += a[i] * b[i];
        sum1 += a[i+1] * b[i+1];
        sum2 += a[i+2] * b[i+2];
        sum3 += a[i+3] * b[i+3];
        sum4 += a[i+4] * b[i+4];
        sum5 += a[i+5] * b[i+5];
        sum6 += a[i+6] * b[i+6];
        sum7 += a[i+7] * b[i+7];
    }
    let mut sum = sum0 + sum1 + sum2 + sum3 + sum4 + sum5 + sum6 + sum7;
    for i in unroll..k {
        sum += a[i] * b[i];
    }
    sum
}

/// Matrix multiply with B transposed: C = A @ B^T
/// A: (m, k), B: (n, k) stored row-major, C: (m, n)
/// Blocked for L2 cache + 8-wide SIMD unroll + rayon parallel rows.
pub fn matmul_transb(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> CpuStorage {
    assert_eq!(a.len(), m * k, "A shape mismatch");
    assert_eq!(b.len(), n * k, "B shape mismatch (expected [n, k])");

    let out_size = m.checked_mul(n).expect("matmul_transb output size overflow");
    let mut out = CpuStorage::zeros(out_size);
    let c = out.as_mut_slice();

    // Process in row blocks for cache locality on A rows
    const ROW_BLOCK: usize = 32;

    c.par_chunks_mut(ROW_BLOCK * n)
        .enumerate()
        .for_each(|(block_idx, c_block)| {
            let row_start = block_idx * ROW_BLOCK;
            let block_rows = ROW_BLOCK.min(m - row_start);

            for i in 0..block_rows {
                let row = row_start + i;
                let a_row = &a[row * k..(row + 1) * k];

                for j in 0..n {
                    let b_row = &b[j * k..(j + 1) * k];
                    let idx = i * n + j;
                    if idx < c_block.len() {
                        c_block[idx] = dot_blocked(a_row, b_row);
                    }
                }
            }
        });

    out
}

/// Matrix multiply: C = A @ B
/// A: (m, k), B: (k, n) row-major, C: (m, n)
/// C[i][j] = sum_l A[i][l] * B[l][j]
/// Blocked for L2 cache + rayon parallel rows.
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> CpuStorage {
    assert_eq!(a.len(), m * k, "A shape mismatch");
    assert_eq!(b.len(), k * n, "B shape mismatch");

    let out_size = m.checked_mul(n).expect("matmul output size overflow");
    let mut out = CpuStorage::zeros(out_size);
    let c = out.as_mut_slice();

    const ROW_BLOCK: usize = 32;

    c.par_chunks_mut(ROW_BLOCK * n)
        .enumerate()
        .for_each(|(block_idx, c_block)| {
            let row_start = block_idx * ROW_BLOCK;
            let block_rows = ROW_BLOCK.min(m - row_start);

            for i in 0..block_rows {
                let row = row_start + i;
                let a_row = &a[row * k..(row + 1) * k];

                // C[row][j] = sum_l A[row][l] * B[l][j]
                // B is (k, n) row-major: B[l][j] = b[l * n + j]
                for j in 0..n {
                    let mut val = 0.0f32;
                    for l in 0..k {
                        val += a_row[l] * b[l * n + j];
                    }
                    let idx = i * n + j;
                    if idx < c_block.len() {
                        c_block[idx] = val;
                    }
                }
            }
        });

    out
}

/// Batched matrix multiply: for each batch, C[b] = A[b] @ B[b]
/// A: (batch, m, k), B: (batch, k, n), C: (batch, m, n)
pub fn bmm(a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> CpuStorage {
    assert_eq!(a.len(), batch * m * k);
    assert_eq!(b.len(), batch * k * n);

    let mut out = CpuStorage::zeros(batch * m * n);
    for bi in 0..batch {
        let a_off = bi * m * k;
        let b_off = bi * k * n;
        let c_off = bi * m * n;
        let result = matmul(&a[a_off..a_off + m * k], &b[b_off..b_off + k * n], m, k, n);
        out.as_mut_slice()[c_off..c_off + m * n].copy_from_slice(result.as_slice());
    }
    out
}

/// Transpose matrix: A (m, n) -> A^T (n, m)
pub fn transpose(a: &[f32], m: usize, n: usize) -> CpuStorage {
    let mut out = CpuStorage::zeros(m * n);
    let c = out.as_mut_slice();
    for i in 0..m {
        for j in 0..n {
            c[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Softmax along the last dimension.
/// Input: (..., n), Output: (..., n)
pub fn softmax(input: &[f32], n: usize) -> CpuStorage {
    let total = input.len();
    assert!(total % n == 0);
    let mut out = CpuStorage::zeros(total);
    let c = out.as_mut_slice();

    for chunk in 0..(total / n) {
        let off = chunk * n;
        // Find max for numerical stability
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..n {
            max_val = max_val.max(input[off + i]);
        }
        // Exp and sum
        let mut sum = 0.0f32;
        for i in 0..n {
            let val = (input[off + i] - max_val).exp();
            c[off + i] = val;
            sum += val;
        }
        // Normalize
        for i in 0..n {
            c[off + i] /= sum;
        }
    }
    out
}

/// RMSNorm: output = input * gamma / sqrt(mean(input^2) + eps)
/// Input: (..., dim), gamma: (dim,)
pub fn rms_norm(input: &[f32], gamma: &[f32], eps: f32) -> CpuStorage {
    let total = input.len();
    let dim = gamma.len();
    assert!(total % dim == 0);

    let mut out = CpuStorage::zeros(total);
    let c = out.as_mut_slice();

    for chunk in 0..(total / dim) {
        let off = chunk * dim;
        // Compute RMS
        let mut sum_sq = 0.0f32;
        for i in 0..dim {
            sum_sq += input[off + i] * input[off + i];
        }
        let rms = (sum_sq / dim as f32 + eps).sqrt();
        let inv_rms = 1.0 / rms;

        // Normalize and scale
        for i in 0..dim {
            c[off + i] = input[off + i] * inv_rms * gamma[i];
        }
    }
    out
}

/// SiLU activation: output = input * sigmoid(input)
pub fn silu(input: &[f32]) -> CpuStorage {
    let mut out = CpuStorage::zeros(input.len());
    let c = out.as_mut_slice();
    for (i, &x) in input.iter().enumerate() {
        let sig = 1.0 / (1.0 + (-x).exp());
        c[i] = x * sig;
    }
    out
}

/// Element-wise multiply: output = a * b
pub fn mul(a: &[f32], b: &[f32]) -> CpuStorage {
    assert_eq!(a.len(), b.len());
    let mut out = CpuStorage::zeros(a.len());
    let c = out.as_mut_slice();
    for i in 0..a.len() {
        c[i] = a[i] * b[i];
    }
    out
}

/// Element-wise add: output = a + b
pub fn add(a: &[f32], b: &[f32]) -> CpuStorage {
    assert_eq!(a.len(), b.len());
    let mut out = CpuStorage::zeros(a.len());
    let c = out.as_mut_slice();
    for i in 0..a.len() {
        c[i] = a[i] + b[i];
    }
    out
}

/// Rotary Position Embedding (RoPE).
/// Applies rotation to pairs of elements in q and k tensors.
/// input: (..., dim), where dim must be even.
/// pos: position index, theta: base frequency.
pub fn rope_inplace(input: &mut [f32], dim: usize, pos: usize, theta: f32) {
    assert!(dim % 2 == 0, "RoPE dimension must be even");
    let half_dim = dim / 2;
    let interleaved = infernix_core::env_on("INFERNIX_ROPE_INTERLEAVED");
    let total_pairs = input.len() / dim;

    for i in 0..half_dim {
        let freq = 1.0 / theta.powf(2.0 * i as f32 / dim as f32);
        let angle = pos as f32 * freq;
        let cos = angle.cos();
        let sin = angle.sin();

        for p in 0..total_pairs {
            let base = p * dim;
            if interleaved {
                // GPT-J / NORM convention: rotate adjacent pairs (2i, 2i+1).
                let a = base + 2 * i;
                let b = base + 2 * i + 1;
                let x = input[a];
                let y = input[b];
                input[a] = x * cos - y * sin;
                input[b] = x * sin + y * cos;
            } else {
                // NEOX convention: rotate split-half pairs (i, i + dim/2).
                let x = input[base + i];
                let y = input[base + i + half_dim];
                input[base + i] = x * cos - y * sin;
                input[base + i + half_dim] = x * sin + y * cos;
            }
        }
    }
}

/// Scaled dot-product attention.
/// q: (batch, num_heads, seq_q, head_dim)
/// k: (batch, num_kv_heads, seq_k, head_dim)
/// v: (batch, num_kv_heads, seq_k, head_dim)
/// Returns: (batch, num_heads, seq_q, head_dim)
pub fn scaled_dot_product_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
) -> CpuStorage {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let head_ratio = num_heads / num_kv_heads; // for GQA

    let mut out = CpuStorage::zeros(batch * num_heads * seq_q * head_dim);
    let out_slice = out.as_mut_slice();

    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / head_ratio; // GQA: map to KV head

            for qi in 0..seq_q {
                // Causal mask: query position qi may only attend to keys
                // ki <= qi + (seq_k - seq_q). For full-sequence self-attention
                // (seq_q == seq_k) this is ki <= qi. Essential for decoders.
                let causal_limit = qi + (seq_k - seq_q);

                // NOTE: Q/K/V are laid out [batch][seq][head][dim] (as produced by
                // matmul_transb and consumed by o_proj), NOT [batch][head][seq][dim].
                let q_seq_stride = num_heads * head_dim;
                let kv_seq_stride = num_kv_heads * head_dim;

                // Compute attention scores
                let mut scores = vec![f32::NEG_INFINITY; seq_k];
                for ki in 0..=causal_limit.min(seq_k - 1) {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let q_idx = b * seq_q * q_seq_stride + qi * q_seq_stride + h * head_dim + d;
                        let k_idx = b * seq_k * kv_seq_stride + ki * kv_seq_stride + kv_h * head_dim + d;
                        dot += q[q_idx] * k[k_idx];
                    }
                    scores[ki] = dot * scale;
                }

                // Softmax
                let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = scores.iter().map(|&s| (s - max_score).exp()).sum();
                for s in scores.iter_mut() {
                    *s = (*s - max_score).exp() / sum_exp;
                }

                // Weighted sum of values
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for ki in 0..=causal_limit.min(seq_k - 1) {
                        let v_idx = b * seq_k * kv_seq_stride + ki * kv_seq_stride + kv_h * head_dim + d;
                        val += scores[ki] * v[v_idx];
                    }
                    let out_idx = b * seq_q * q_seq_stride + qi * q_seq_stride + h * head_dim + d;
                    out_slice[out_idx] = val;
                }
            }
        }
    }
    out
}

/// Greedy sampling: return the index of the maximum value.
pub fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Temperature sampling with top-p (nucleus) filtering.
pub fn sample_token(logits: &[f32], temperature: f32, top_p: f32, top_k: i32) -> usize {
    if temperature <= 0.0 || top_p <= 0.0 {
        return argmax(logits);
    }

    let n = logits.len();

    // Apply temperature
    let mut scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();

    // Softmax
    let max_val = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = scaled.iter().map(|&s| (s - max_val).exp()).sum();
    for s in scaled.iter_mut() {
        *s = (*s - max_val).exp() / sum_exp;
    }

    // Build (index, probability) pairs and sort descending
    let mut pairs: Vec<(usize, f32)> = scaled.into_iter().enumerate().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Top-k filtering
    let k = if top_k > 0 { (top_k as usize).min(n) } else { n };
    let pairs = &pairs[..k];

    // Top-p (nucleus) filtering
    let mut cumsum = 0.0f32;
    let mut cutoff = pairs.len();
    for (i, &(_, prob)) in pairs.iter().enumerate() {
        cumsum += prob;
        if cumsum >= top_p {
            cutoff = i + 1;
            break;
        }
    }
    let pairs = &pairs[..cutoff];

    // Renormalize
    let sum: f32 = pairs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 {
        return pairs.first().map(|&(i, _)| i).unwrap_or(0);
    }

    // Sample
    let r: f32 = rand::random::<f32>() * sum;
    let mut cumsum = 0.0f32;
    for &(idx, prob) in pairs {
        cumsum += prob;
        if cumsum >= r {
            return idx;
        }
    }
    pairs.last().map(|&(i, _)| i).unwrap_or(0)
}
