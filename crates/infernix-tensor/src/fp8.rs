// ══════════════════════════════════════════════════════════════════════════════
// FP8 QUANTIZATION — FP8 E4M3 and E5M2 support
// ══════════════════════════════════════════════════════════════════════════════
//
// Pure Rust FP8 quantization — no cuBLAS, no PyTorch.
// Ported from vLLM/SGLang's FP8 support.
//
// FP8 E4M3: 1 sign + 4 exponent + 3 mantissa bits
//   Range: ±448, Resolution: ~0.002
//   Best for: weights and activations
//
// FP8 E5M2: 1 sign + 5 exponent + 2 mantissa bits
//   Range: ±57344, Resolution: ~0.0625
//   Best for: gradients (wider range)

/// FP8 E4M3 format constants
pub const FP8_E4M3_MAX: f32 = 448.0;
pub const FP8_E4M3_MIN_EXP: i32 = -6;

/// FP8 E5M2 format constants
pub const FP8_E5M2_MAX: f32 = 57344.0;
pub const FP8_E5M2_MIN_EXP: i32 = -14;

/// Convert f32 to FP8 E4M3 (1 byte).
///
/// # Arguments
/// * `value` - The f32 value to convert
///
/// # Returns
/// FP8 E4M3 byte
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    let sign = if value < 0.0 { 1u8 } else { 0u8 };
    let abs_val = value.abs();

    if abs_val == 0.0 {
        return sign << 7;
    }

    if abs_val > FP8_E4M3_MAX {
        // Overflow — clamp to max
        return (sign << 7) | 0x7F;
    }

    // Find exponent (floor of log2)
    let exp = abs_val.log2().floor() as i32;
    let mantissa = abs_val / (2.0f32).powi(exp);

    // Bias exponent (bias = 7 for E4M3)
    let biased_exp = (exp + 7).max(0) as u8;

    // Quantize mantissa to 3 bits (8 levels)
    let mantissa_bits = ((mantissa - 1.0) * 8.0).round() as u8;

    // Pack: sign(1) + exp(4) + mantissa(3)
    (sign << 7) | (biased_exp << 3) | mantissa_bits
}

/// Convert FP8 E4M3 byte to f32.
///
/// # Arguments
/// * `bits` - FP8 E4M3 byte
///
/// # Returns
/// f32 value
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mantissa_bits = bits & 0x07;

    // Special cases: NaN (exp=1111, mantissa!=0), Inf (exp=1111, mantissa=0)
    if exp == 0x0F {
        return if mantissa_bits == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }

    if exp == 0 {
        // Denormal: implicit leading bit is 0, not 1
        let mantissa = (mantissa_bits as f32) / 8.0;
        sign * mantissa * (2.0f32).powi(-6)
    } else {
        // Normal: implicit leading 1
        let mantissa = 1.0 + (mantissa_bits as f32) / 8.0;
        sign * mantissa * (2.0f32).powi(exp - 7)
    }
}

/// Convert f32 to FP8 E5M2 (1 byte).
pub fn f32_to_fp8_e5m2(value: f32) -> u8 {
    let sign = if value < 0.0 { 1u8 } else { 0u8 };
    let abs_val = value.abs();

    if abs_val == 0.0 {
        return sign << 7;
    }

    if abs_val > FP8_E5M2_MAX {
        return (sign << 7) | 0x7F;
    }

    let exp = abs_val.log2().floor() as i32;
    let mantissa = abs_val / (2.0f32).powi(exp);

    // Bias = 15 for E5M2
    let biased_exp = (exp + 15).max(0) as u8;

    // 2 bits mantissa (4 levels)
    let mantissa_bits = ((mantissa - 1.0) * 4.0).round() as u8;

    (sign << 7) | (biased_exp << 2) | mantissa_bits
}

/// Convert FP8 E5M2 byte to f32.
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 2) & 0x1F) as i32 - 15;
    let mantissa = 1.0 + ((bits & 0x03) as f32) / 4.0;

    sign * mantissa * (2.0f32).powi(exp)
}

/// Quantize a slice of f32 values to FP8 E4M3 with per-tensor scaling.
///
/// # Arguments
/// * `input` - f32 values to quantize
///
/// # Returns
/// (quantized_bytes, scale) — the scale can be used to dequantize
pub fn quantize_fp8_e4m3_per_tensor(input: &[f32]) -> (Vec<u8>, f32) {
    if input.is_empty() {
        return (Vec::new(), 1.0);
    }

    // Find per-tensor scale (max absolute value)
    let max_abs = input.iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);

    if max_abs == 0.0 {
        return (vec![0u8; input.len()], 1.0);
    }

    let scale = max_abs / FP8_E4M3_MAX;

    let quantized: Vec<u8> = input.iter()
        .map(|&x| f32_to_fp8_e4m3(x / scale))
        .collect();

    (quantized, scale)
}

/// Quantize a slice of f32 values to FP8 E4M3 with per-block scaling.
///
/// # Arguments
/// * `input` - f32 values to quantize
/// * `block_size` - Number of elements per block (typically 128)
///
/// # Returns
/// (quantized_bytes, scales) — one scale per block
pub fn quantize_fp8_e4m3_per_block(input: &[f32], block_size: usize) -> (Vec<u8>, Vec<f32>) {
    if input.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let num_blocks = (input.len() + block_size - 1) / block_size;
    let mut quantized = Vec::with_capacity(input.len());
    let mut scales = Vec::with_capacity(num_blocks);

    for block_idx in 0..num_blocks {
        let start = block_idx * block_size;
        let end = (start + block_size).min(input.len());
        let block = &input[start..end];

        // Find block scale
        let max_abs = block.iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);

        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / FP8_E4M3_MAX };
        scales.push(scale);

        // Quantize block
        for &x in block {
            quantized.push(f32_to_fp8_e4m3(x / scale));
        }
    }

    (quantized, scales)
}

/// Dequantize FP8 E4M3 bytes to f32 with scale.
pub fn dequantize_fp8_e4m3(input: &[u8], scale: f32) -> Vec<f32> {
    input.iter()
        .map(|&bits| fp8_e4m3_to_f32(bits) * scale)
        .collect()
}

/// Dequantize FP8 E4M3 with per-block scales.
pub fn dequantize_fp8_e4m3_per_block(input: &[u8], scales: &[f32], block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(input.len());

    for (block_idx, &scale) in scales.iter().enumerate() {
        let start = block_idx * block_size;
        let end = (start + block_size).min(input.len());
        let block = &input[start..end];

        for &bits in block {
            output.push(fp8_e4m3_to_f32(bits) * scale);
        }
    }

    output
}

/// Compute quantization error (MSE) between original and quantized.
pub fn fp8_error_mse(original: &[f32], quantized: &[f32]) -> f32 {
    if original.len() != quantized.len() || original.is_empty() {
        return 0.0;
    }

    let sum_sq_error: f32 = original.iter().zip(quantized.iter())
        .map(|(o, q)| (o - q).powi(2))
        .sum();

    sum_sq_error / original.len() as f32
}

/// Compute signal-to-noise ratio (SNR) in dB.
pub fn fp8_snr_db(original: &[f32], quantized: &[f32]) -> f32 {
    if original.len() != quantized.len() || original.is_empty() {
        return 0.0;
    }

    let signal_power: f32 = original.iter().map(|x| x.powi(2)).sum();
    let noise_power: f32 = original.iter().zip(quantized.iter())
        .map(|(o, q)| (o - q).powi(2))
        .sum();

    if noise_power == 0.0 {
        return f32::INFINITY;
    }

    10.0 * (signal_power / noise_power).log10()
}

// ══════════════════════════════════════════════════════════════════════════════
// TESTS
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3_roundtrip() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 448.0, -448.0, 0.001];
        for &v in &values {
            let bits = f32_to_fp8_e4m3(v);
            let recovered = fp8_e4m3_to_f32(bits);
            // FP8 has limited precision, so check relative error
            if v.abs() > 0.01 {
                assert!((v - recovered).abs() / v.abs() < 0.2,
                    "FP8 roundtrip failed for {}: got {}", v, recovered);
            }
        }
    }

    #[test]
    fn test_fp8_e5m2_roundtrip() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0];
        for &v in &values {
            let bits = f32_to_fp8_e5m2(v);
            let recovered = fp8_e5m2_to_f32(bits);
            if v.abs() > 0.01 {
                assert!((v - recovered).abs() / v.abs() < 0.3,
                    "FP8 E5M2 roundtrip failed for {}: got {}", v, recovered);
            }
        }
    }

    #[test]
    fn test_quantize_per_tensor() {
        let input: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
        let (quantized, scale) = quantize_fp8_e4m3_per_tensor(&input);

        assert_eq!(quantized.len(), input.len());
        assert!(scale > 0.0);

        // Dequantize and check error
        let dequantized = dequantize_fp8_e4m3(&quantized, scale);
        let mse = fp8_error_mse(&input, &dequantized);
        assert!(mse < 0.001, "MSE too high: {}", mse);
    }

    #[test]
    fn test_quantize_per_block() {
        let input: Vec<f32> = (0..256).map(|i| (i as f32) / 256.0).collect();
        let (quantized, scales) = quantize_fp8_e4m3_per_block(&input, 128);

        assert_eq!(quantized.len(), input.len());
        assert_eq!(scales.len(), 2);  // 256 / 128 = 2 blocks

        // Dequantize and check error
        let dequantized = dequantize_fp8_e4m3_per_block(&quantized, &scales, 128);
        let mse = fp8_error_mse(&input, &dequantized);
        assert!(mse < 0.001, "Per-block MSE too high: {}", mse);
    }

    #[test]
    fn test_snr() {
        let original = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let quantized = vec![1.01, 1.99, 3.02, 3.98, 5.01];
        let snr = fp8_snr_db(&original, &quantized);
        assert!(snr > 40.0, "SNR should be high for small errors: {}", snr);
    }

    #[test]
    fn test_empty_input() {
        let (q, s) = quantize_fp8_e4m3_per_tensor(&[]);
        assert!(q.is_empty());
        assert_eq!(s, 1.0);
    }
}
