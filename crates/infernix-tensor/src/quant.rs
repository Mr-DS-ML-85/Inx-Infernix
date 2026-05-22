//! Comprehensive quantization format support for all model types.
//!
//! Covers every practical format: GGUF K-quants, GPTQ, AWQ, EXL2/3, NF4, FP8/6/4,
//! INT1-8, AQLM, QuIP, SpQR, HIGGS, SVDQuant, KV cache quantization, and more.

// ═══════════════════════════════════════════════════════════════════════════════
// FORMAT ENUM — every supported quantization format
// ═══════════════════════════════════════════════════════════════════════════════

/// Every supported quantization format.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    // ── No quantization ──
    None,

    // ── Floating-point formats ──
    FP32,
    FP16,
    BF16,
    FP8E4M3,
    FP8E5M2,
    MXFP8,
    FP6E3M2,
    FP6E2M3,
    NVFP4,
    MXFP4,
    NF4,
    FP4,

    // ── Integer formats ──
    INT8,
    INT8WeightOnly,
    W8A8,
    INT4,
    W4A16,
    W4A8,
    INT3,
    INT2,
    INT1,

    // ── GPTQ variants ──
    GPTQ4Bit,
    GPTQ3Bit,
    GPTQ2Bit,
    GPTQ8Bit,
    GPTQGroupwise128,
    GPTQGroupwise64,

    // ── AWQ variants ──
    AWQ4Bit,
    AWQGroupwise,

    // ── EXL2/EXL3 ──
    EXL2_2Bit,
    EXL2_3Bit,
    EXL2_4Bit,
    EXL2_5Bit,
    EXL2_6Bit,
    EXL2Mixed,
    EXL3,

    // ── GGUF K-quants ──
    Q8_0,
    Q8_1,
    Q6_K,
    Q5_0,
    Q5_1,
    Q4_0,
    Q4_1,
    Q4_K,
    Q4_K_M,
    Q4_K_S,
    Q3_K,
    Q3_K_M,
    Q3_K_S,
    Q2_K,
    IQ4_XS,
    IQ3_XS,
    IQ2_XS,
    IQ1_S,
    IQ1_M,

    // ── Research / advanced ──
    AQLM,
    SpQR,
    SqueezeLLM,
    QuIP,
    QuIPSharp,
    HIGGS,
    SVDQuant,
    AutoRound,
    SmoothQuant,
    QuaRot,
    BlockDialect,
    MicroMix,

    // ── Ternary / binary ──
    BitNet158,
    BitNet1Bit,

    // ── KV cache quantization ──
    TurboQuant3Bit,
    TurboQuant4Bit,
    KIVI2Bit,
    KVCacheFP16,
    KVCacheINT8,
    KVCacheFP8,
    KVCacheINT4,
}

impl QuantFormat {
    /// Bits per weight (approximate, for mixed formats returns average).
    pub fn bits_per_weight(&self) -> f32 {
        match self {
            Self::None | Self::FP32 => 32.0,
            Self::FP16 | Self::BF16 => 16.0,
            Self::FP8E4M3 | Self::FP8E5M2 | Self::MXFP8 => 8.0,
            Self::FP6E3M2 | Self::FP6E2M3 => 6.0,
            Self::NVFP4 | Self::MXFP4 | Self::NF4 | Self::FP4 => 4.0,
            Self::INT8 | Self::INT8WeightOnly | Self::W8A8 | Self::GPTQ8Bit | Self::Q8_0 | Self::Q8_1 => 8.0,
            Self::Q6_K => 6.5,
            Self::INT4 | Self::W4A16 | Self::W4A8 | Self::GPTQ4Bit | Self::AWQ4Bit => 4.0,
            Self::Q5_0 | Self::Q5_1 => 5.0,
            Self::Q4_0 | Self::Q4_1 | Self::Q4_K | Self::Q4_K_M | Self::Q4_K_S => 4.5,
            Self::Q3_K | Self::Q3_K_M | Self::Q3_K_S | Self::INT3 | Self::GPTQ3Bit => 3.0,
            Self::Q2_K | Self::INT2 | Self::GPTQ2Bit | Self::KIVI2Bit => 2.5,
            Self::IQ4_XS => 4.25,
            Self::IQ3_XS => 3.25,
            Self::IQ2_XS => 2.25,
            Self::IQ1_S | Self::IQ1_M => 1.5,
            Self::INT1 | Self::BitNet1Bit => 1.0,
            Self::BitNet158 => 1.58,
            Self::EXL2_2Bit => 2.0,
            Self::EXL2_3Bit => 3.0,
            Self::EXL2_4Bit => 4.0,
            Self::EXL2_5Bit => 5.0,
            Self::EXL2_6Bit => 6.0,
            Self::EXL2Mixed | Self::EXL3 => 4.0, // average
            Self::AQLM | Self::QuIP | Self::QuIPSharp => 2.0,
            Self::SpQR | Self::SqueezeLLM => 3.5,
            Self::HIGGS => 3.5,
            Self::SVDQuant => 4.5, // 4-bit + low-rank
            Self::TurboQuant3Bit => 3.5,
            Self::TurboQuant4Bit => 4.5,
            Self::KVCacheFP16 => 16.0,
            Self::KVCacheINT8 | Self::KVCacheFP8 => 8.0,
            Self::KVCacheINT4 => 4.0,
            _ => 4.0,
        }
    }

    /// Compression ratio vs FP32.
    pub fn compression_ratio(&self) -> f32 {
        32.0 / self.bits_per_weight()
    }

    /// Is this format lossless?
    pub fn is_lossless(&self) -> bool {
        matches!(self, Self::FP32)
    }

    /// Is this a KV cache format?
    pub fn is_kv_cache(&self) -> bool {
        matches!(self,
            Self::TurboQuant3Bit | Self::TurboQuant4Bit | Self::KIVI2Bit |
            Self::KVCacheFP16 | Self::KVCacheINT8 | Self::KVCacheFP8 | Self::KVCacheINT4
        )
    }

    /// Is this a weight quantization format?
    pub fn is_weight_quant(&self) -> bool {
        !matches!(self, Self::None | Self::FP32 | Self::FP16 | Self::BF16) && !self.is_kv_cache()
    }

    /// Recommended group size for this format (0 = no grouping).
    pub fn recommended_group_size(&self) -> usize {
        match self {
            Self::GPTQ4Bit | Self::AWQ4Bit | Self::W4A16 => 128,
            Self::GPTQGroupwise128 => 128,
            Self::GPTQGroupwise64 => 64,
            Self::INT8 | Self::W8A8 => 0,
            _ => 0,
        }
    }

    /// Is this format compatible with Ada Lovelace (RTX 4060/4070/4090)?
    pub fn is_ada_compatible(&self) -> bool {
        matches!(self,
            Self::None | Self::FP32 | Self::FP16 | Self::BF16 |
            Self::FP8E4M3 | Self::FP8E5M2 |
            Self::INT8 | Self::INT8WeightOnly | Self::W8A8 |
            Self::INT4 | Self::W4A16 | Self::W4A8 | Self::INT3 | Self::INT2 | Self::INT1 |
            Self::GPTQ4Bit | Self::GPTQ3Bit | Self::GPTQ2Bit | Self::GPTQ8Bit |
            Self::GPTQGroupwise128 | Self::GPTQGroupwise64 |
            Self::AWQ4Bit | Self::AWQGroupwise |
            Self::EXL2_2Bit | Self::EXL2_3Bit | Self::EXL2_4Bit | Self::EXL2_5Bit | Self::EXL2_6Bit | Self::EXL2Mixed | Self::EXL3 |
            Self::Q8_0 | Self::Q8_1 | Self::Q6_K | Self::Q5_0 | Self::Q5_1 |
            Self::Q4_0 | Self::Q4_1 | Self::Q4_K | Self::Q4_K_M | Self::Q4_K_S |
            Self::Q3_K | Self::Q3_K_M | Self::Q3_K_S | Self::Q2_K |
            Self::IQ4_XS | Self::IQ3_XS | Self::IQ2_XS | Self::IQ1_S | Self::IQ1_M |
            Self::NF4 | Self::FP4 |
            Self::AQLM | Self::SpQR | Self::SqueezeLLM | Self::QuIP | Self::QuIPSharp |
            Self::HIGGS | Self::SVDQuant | Self::AutoRound | Self::SmoothQuant |
            Self::BitNet158 | Self::BitNet1Bit |
            Self::TurboQuant3Bit | Self::TurboQuant4Bit | Self::KIVI2Bit |
            Self::KVCacheFP16 | Self::KVCacheINT8 | Self::KVCacheFP8 | Self::KVCacheINT4
        )
    }

    /// Is this format compatible with Blackwell (RTX 5090, B100, B200)?
    pub fn is_blackwell_compatible(&self) -> bool {
        self.is_ada_compatible() || matches!(self,
            Self::MXFP8 | Self::FP6E3M2 | Self::FP6E2M3 | Self::NVFP4 | Self::MXFP4
        )
    }

    /// Does this format support MoE Stackable + TurboQuant stacking?
    /// Both are orthogonal: MoE Stackable reduces expert KV, TurboQuant compresses remaining KV.
    pub fn supports_moe_stackable(&self) -> bool {
        // MoE Stackable works with any weight quant format
        self.is_weight_quant() || matches!(self, Self::FP16 | Self::BF16 | Self::FP32)
    }

    /// Does this format support DFlash speculative decoding?
    /// DFlash only works with autoregressive decoder models.
    pub fn supports_dflash(&self) -> bool {
        // DFlash works with any format on decoder models
        true
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// NF4 — NormalFloat4 (QLoRA)
// ═══════════════════════════════════════════════════════════════════════════════

/// The 16 NF4 levels — information-theoretically optimal for normal distributions.
pub const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// FP4 E2M1 levels (NVIDIA NVFP4 / MXFP4).
pub const FP4_E2M1_LEVELS: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

// ═══════════════════════════════════════════════════════════════════════════════
// GGUF K-QUANT DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// GGUF Q4_0 block: 32 weights, 4-bit quantized, 1 scale per block.
/// Block size: 2 bytes scale + 16 bytes data = 18 bytes for 32 weights.
pub fn dequant_q4_0(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_blocks * 32);
    for b in 0..num_blocks {
        let offset = b * 18;
        if offset + 18 > data.len() { break; }
        let scale = f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        for i in 0..16 {
            let byte = data[offset + 2 + i];
            let lo = (byte & 0x0F) as i8 - 8;
            let hi = ((byte >> 4) & 0x0F) as i8 - 8;
            output.push(lo as f32 * scale);
            output.push(hi as f32 * scale);
        }
    }
    output
}

/// GGUF Q8_0 block: 32 weights, 8-bit quantized, 1 scale per block.
pub fn dequant_q8_0(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_blocks * 32);
    for b in 0..num_blocks {
        let offset = b * 34;
        if offset + 34 > data.len() { break; }
        let scale = f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        for i in 0..32 {
            let val = data[offset + 2 + i] as i8;
            output.push(val as f32 * scale);
        }
    }
    output
}

/// GGUF Q4_K block: 256 weights, mixed 4-bit with super-block scales.
pub fn dequant_q4_k(data: &[u8], num_blocks: usize) -> Vec<f32> {
    // Q4_K_M uses 144 bytes per 256-weight block
    let block_size = 144;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let offset = b * block_size;
        if offset + block_size > data.len() { break; }
        // Read super-block scales
        let d = f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([data[offset + 2], data[offset + 3]]));
        // 8 sub-block scales
        let scales: Vec<f32> = (0..8).map(|i| {
            data[offset + 4 + i] as f32 * d / 255.0
        }).collect();
        let mins: Vec<f32> = (0..8).map(|i| {
            data[offset + 12 + i] as f32 * dmin / 255.0
        }).collect();
        // 256 4-bit weights
        for i in 0..128 {
            let byte = data[offset + 20 + i];
            let sub = i / 16;
            let lo = (byte & 0x0F) as f32;
            let hi = ((byte >> 4) & 0x0F) as f32;
            output.push(lo * scales[sub] - mins[sub]);
            output.push(hi * scales[sub] - mins[sub]);
        }
    }
    output
}

/// GGUF Q6_K block: [ql: 128 bytes, qh: 64 bytes, scales: 16 xi8, d: f16]
pub fn dequant_q6_k(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 210;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let off = b * block_size;
        if off + block_size > data.len() { break; }
        let ql = &data[off..off+128];
        let qh = &data[off+128..off+192];
        let scales_raw = &data[off+192..off+208];
        let d = f16_to_f32(u16::from_le_bytes([data[off+208], data[off+209]]));
        for i in 0..256 {
            let sub = i / 16;
            let sc = scales_raw[sub] as i8 as f32;
            let lo = (ql[i/2] >> ((i%2)*4)) & 0x0F;
            let hi = (qh[i/4] >> ((i%4)*2)) & 0x03;
            let q = lo | (hi << 4);
            output.push(d * sc * (q as i8 - 32) as f32);
        }
    }
    output
}

/// GGUF Q2_K block: [scales: 16 bytes (4-bit), qs: 64 bytes (2-bit), d: f16, dmin: f16]
pub fn dequant_q2_k(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 84;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let off = b * block_size;
        if off + block_size > data.len() { break; }
        let scales = &data[off..off+16];
        let qs = &data[off+16..off+80];
        let d = f16_to_f32(u16::from_le_bytes([data[off+80], data[off+81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([data[off+82], data[off+83]]));
        for i in 0..256 {
            let sub = i / 16;
            let sc = scales[sub] as f32;
            let q = (qs[i/4] >> ((i%4)*2)) & 0x03;
            output.push(d * sc * q as f32 - dmin * sc);
        }
    }
    output
}

/// GGUF Q5_0 block: 32 weights, 5-bit quantized.
pub fn dequant_q5_0(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 22;
    let mut output = Vec::with_capacity(num_blocks * 32);
    for b in 0..num_blocks {
        let offset = b * block_size;
        if offset + block_size > data.len() { break; }
        let scale = f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        // 5-bit packed weights
        let qh = u32::from_le_bytes([data[offset+2], data[offset+3], data[offset+4], data[offset+5]]);
        for i in 0..32 {
            let byte_idx = offset + 6 + i / 2;
            let val = if i % 2 == 0 {
                (data[byte_idx] & 0x0F) as i8
            } else {
                ((data[byte_idx] >> 4) & 0x0F) as i8
            };
            let hi = ((qh >> i) & 1) as i8;
            let full = val | (hi << 4);
            output.push((full - 16) as f32 * scale);
        }
    }
    output
}

/// GGUF Q3_K block: [hmask: 32 bytes, qs: 64 bytes, scales: 12 bytes (6-bit packed), d: f16]
pub fn dequant_q3_k(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 110;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let off = b * block_size;
        if off + block_size > data.len() { break; }
        let hmask = &data[off..off+32];
        let qs = &data[off+32..off+96];
        let scales_raw = &data[off+96..off+108];
        let d = f16_to_f32(u16::from_le_bytes([data[off+108], data[off+109]]));
        for i in 0..256 {
            let sub = i / 16;
            // 6-bit scales packed into 12 bytes
            let sc_byte = scales_raw[sub/2];
            let sc = if sub % 2 == 0 {
                (sc_byte & 0x3F) as f32 - 32.0
            } else {
                ((sc_byte >> 2) & 0x3F) as f32 - 32.0
            };
            let lo = (qs[i/4] >> ((i%4)*2)) & 0x03;
            let hi = ((hmask[i/8] >> (i%8)) & 1) as u8;
            let q = lo | (hi << 2);
            output.push(d * sc * (q as i8 - 4) as f32);
        }
    }
    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// GGUF IMPRECISE QUANTS (IQ family)
// ═══════════════════════════════════════════════════════════════════════════════

/// IQ4_XS: 4-bit imprecise quantization, extra-small.
pub fn dequant_iq4_xs(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 68;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let offset = b * block_size;
        if offset + block_size > data.len() { break; }
        let d = f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
        // Grid-based 4-bit
        for i in 0..128 {
            let byte = data[offset + 2 + i];
            let lo = (byte & 0x0F) as f32;
            let hi = ((byte >> 4) & 0x0F) as f32;
            output.push((lo - 8.0) * d);
            output.push((hi - 8.0) * d);
        }
    }
    output
}

/// IQ2_XS: 2-bit imprecise quantization. 64 bytes per 256-weight block.
pub fn dequant_iq2_xs(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 64;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let off = b * block_size;
        if off + block_size > data.len() { break; }
        let d = f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
        for i in 0..256 {
            let byte_idx = off + 2 + i/4;
            let bit_offset = (i%4)*2;
            if byte_idx >= data.len() { output.push(0.0); continue; }
            let q = (data[byte_idx] >> bit_offset) & 0x03;
            output.push(d * (q as f32 - 1.5));
        }
    }
    output
}

/// IQ1_S: 1-bit imprecise quantization. 56 bytes per 256-weight block.
pub fn dequant_iq1_s(data: &[u8], num_blocks: usize) -> Vec<f32> {
    let block_size = 56;
    let mut output = Vec::with_capacity(num_blocks * 256);
    for b in 0..num_blocks {
        let off = b * block_size;
        if off + block_size > data.len() { break; }
        let d = f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
        for i in 0..256 {
            let byte_idx = off + 2 + i/8;
            let bit = (data[byte_idx] >> (i%8)) & 1;
            output.push(if bit == 1 { d } else { -d });
        }
    }
    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// GPTQ DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// GPTQ 4-bit dequantization with per-group scales.
pub fn dequant_gptq_4bit(
    qweight: &[i32],    // packed int32 (8 x 4-bit per i32)
    qzeros: &[i32],     // packed zero points
    scales: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    let num_groups = if group_size > 0 { rows / group_size } else { 1 };
    let mut output = vec![0.0f32; rows * cols];

    for col in 0..cols {
        for group in 0..num_groups {
            let scale = scales.get(group * cols + col).copied().unwrap_or(1.0);
            let zero = qzeros.get(group * cols + col).map(|&z| z as f32).unwrap_or(8.0);

            for i in 0..group_size {
                let row = group * group_size + i;
                if row >= rows { break; }
                let packed_idx = col * (rows / 8) + row / 8;
                let bit_offset = (row % 8) * 4;

                let val = if packed_idx < qweight.len() {
                    ((qweight[packed_idx] >> bit_offset) & 0x0F) as f32
                } else {
                    0.0
                };

                output[row * cols + col] = (val - zero) * scale;
            }
        }
    }

    output
}

/// GPTQ 3-bit dequantization.
pub fn dequant_gptq_3bit(
    qweight: &[i32],
    qzeros: &[i32],
    scales: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    let num_groups = if group_size > 0 { rows / group_size } else { 1 };
    let mut output = vec![0.0f32; rows * cols];

    for col in 0..cols {
        for group in 0..num_groups {
            let scale = scales.get(group * cols + col).copied().unwrap_or(1.0);
            let zero = qzeros.get(group * cols + col).map(|&z| z as f32).unwrap_or(4.0);

            for i in 0..group_size {
                let row = group * group_size + i;
                if row >= rows { break; }
                let packed_idx = col * (rows / 10) + row / 10;
                let bit_offset = (row % 10) * 3;

                let val = if packed_idx < qweight.len() {
                    ((qweight[packed_idx] >> bit_offset) & 0x07) as f32
                } else {
                    0.0
                };

                output[row * cols + col] = (val - zero) * scale;
            }
        }
    }

    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// AWQ DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// AWQ 4-bit dequantization.
pub fn dequant_awq_4bit(
    qweight: &[u8],
    scales: &[f32],
    zeros: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Vec<f32> {
    let num_groups = if group_size > 0 { rows / group_size } else { 1 };
    let mut output = vec![0.0f32; rows * cols];

    for col in 0..cols {
        for group in 0..num_groups {
            let scale = scales.get(group * cols + col).copied().unwrap_or(1.0);
            let zero = zeros.get(group * cols + col).copied().unwrap_or(0.0);

            for i in 0..group_size {
                let row = group * group_size + i;
                if row >= rows { break; }
                let byte_idx = (col * rows + row) / 2;
                let nibble = if row % 2 == 0 {
                    qweight.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0)
                } else {
                    qweight.get(byte_idx).map(|&b| (b >> 4) & 0x0F).unwrap_or(0)
                };
                output[row * cols + col] = (nibble as f32 - zero) * scale;
            }
        }
    }

    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// FP8 / FP6 / FP4 DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// FP8 E4M3 dequantization.
pub fn dequant_fp8_e4m3(data: &[u8], num_elements: usize) -> Vec<f32> {
    data[..num_elements.min(data.len())].iter().map(|&byte| {
        let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let exponent = ((byte >> 3) & 0x0F) as i32;
        let mantissa = (byte & 0x07) as f32;

        if exponent == 0 {
            // Subnormal: sign * 2^(1-bias) * (mantissa / 2^num_mantissa_bits)
            // = sign * 2^(-6) * mantissa * 2^(-3) = sign * mantissa * 2^(-9)
            sign * mantissa * 2.0_f32.powi(-9)
        } else if exponent == 15 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 15 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 7) * (1.0 + mantissa / 8.0)
        }
    }).collect()
}

/// FP8 E5M2 dequantization.
pub fn dequant_fp8_e5m2(data: &[u8], num_elements: usize) -> Vec<f32> {
    data[..num_elements.min(data.len())].iter().map(|&byte| {
        let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let exponent = ((byte >> 2) & 0x1F) as i32;
        let mantissa = (byte & 0x03) as f32;

        if exponent == 0 {
            // Subnormal: sign * 2^(1-bias) * (mantissa / 2^num_mantissa_bits)
            // = sign * 2^(-14) * mantissa * 2^(-2) = sign * mantissa * 2^(-16)
            sign * mantissa * 2.0_f32.powi(-16)
        } else if exponent == 31 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 31 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 15) * (1.0 + mantissa / 4.0)
        }
    }).collect()
}

/// NVFP4 E2M1 dequantization (NVIDIA Blackwell).
pub fn dequant_nvfp4(data: &[u8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 2;
        let nibble = if i % 2 == 0 {
            data.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0) as usize
        } else {
            data.get(byte_idx).map(|&b| ((b >> 4) & 0x0F) as usize).unwrap_or(0)
        };
        let base = FP4_E2M1_LEVELS.get(nibble).copied().unwrap_or(0.0);
        let scale_idx = i / block_size;
        let scale = scales.get(scale_idx).copied().unwrap_or(1.0);
        output.push(base * scale);
    }
    output
}

/// NF4 dequantization (QLoRA).
pub fn dequant_nf4(data: &[u8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 2;
        let nibble = if i % 2 == 0 {
            data.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0) as usize
        } else {
            data.get(byte_idx).map(|&b| ((b >> 4) & 0x0F) as usize).unwrap_or(0)
        };
        let nf4_val = NF4_LEVELS.get(nibble).copied().unwrap_or(0.0);
        let scale_idx = i / block_size;
        let scale = scales.get(scale_idx).copied().unwrap_or(1.0);
        output.push(nf4_val * scale);
    }
    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// BLACKWELL FORMAT DEQUANTIZATION (NVFP4, MXFP4, MXFP8, FP6)
// ═══════════════════════════════════════════════════════════════════════════════

/// MXFP8 E4M3 dequantization (Blackwell, block size 32).
pub fn dequant_mxfp8_e4m3(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte = data.get(i).copied().unwrap_or(0);
        let scale_idx = i / block_size;
        let scale_exp = scales.get(scale_idx).copied().unwrap_or(127); // E8M0 scale
        let scale = 2.0_f32.powi(scale_exp as i32 - 127);

        let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let exponent = ((byte >> 3) & 0x0F) as i32;
        let mantissa = (byte & 0x07) as f32;

        let val = if exponent == 0 {
            sign * mantissa * 2.0_f32.powi(-9)
        } else if exponent == 15 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 15 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 7) * (1.0 + mantissa / 8.0)
        };

        output.push(val * scale);
    }
    output
}

/// MXFP8 E5M2 dequantization (Blackwell, block size 32).
pub fn dequant_mxfp8_e5m2(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte = data.get(i).copied().unwrap_or(0);
        let scale_idx = i / block_size;
        let scale_exp = scales.get(scale_idx).copied().unwrap_or(127);
        let scale = 2.0_f32.powi(scale_exp as i32 - 127);

        let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let exponent = ((byte >> 2) & 0x1F) as i32;
        let mantissa = (byte & 0x03) as f32;

        let val = if exponent == 0 {
            sign * mantissa * 2.0_f32.powi(-16)
        } else if exponent == 31 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 31 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 15) * (1.0 + mantissa / 4.0)
        };

        output.push(val * scale);
    }
    output
}

/// FP6 E3M2 dequantization (Blackwell, MX block format).
pub fn dequant_fp6_e3m2(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i * 6 / 8;
        let bit_offset = (i * 6) % 8;
        if byte_idx >= data.len() { output.push(0.0); continue; }

        let mut val = (data[byte_idx] >> bit_offset) as u32 & 0x3F;
        if bit_offset > 2 && byte_idx + 1 < data.len() {
            val |= (data[byte_idx + 1] as u32) << (8 - bit_offset);
            val &= 0x3F;
        }

        let scale_idx = i / block_size;
        let scale_exp = scales.get(scale_idx).copied().unwrap_or(127);
        let scale = 2.0_f32.powi(scale_exp as i32 - 127);

        let sign = if val & 0x20 != 0 { -1.0 } else { 1.0 };
        let exponent = ((val >> 2) & 0x07) as i32;
        let mantissa = (val & 0x03) as f32;

        let fp_val = if exponent == 0 {
            sign * mantissa * 2.0_f32.powi(-2) * 2.0_f32.powi(-3)
        } else if exponent == 7 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 7 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 3) * (1.0 + mantissa / 4.0)
        };

        output.push(fp_val * scale);
    }
    output
}

/// FP6 E2M3 dequantization (Blackwell, MX block format).
pub fn dequant_fp6_e2m3(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i * 6 / 8;
        let bit_offset = (i * 6) % 8;
        if byte_idx >= data.len() { output.push(0.0); continue; }

        let mut val = (data[byte_idx] >> bit_offset) as u32 & 0x3F;
        if bit_offset > 2 && byte_idx + 1 < data.len() {
            val |= (data[byte_idx + 1] as u32) << (8 - bit_offset);
            val &= 0x3F;
        }

        let scale_idx = i / block_size;
        let scale_exp = scales.get(scale_idx).copied().unwrap_or(127);
        let scale = 2.0_f32.powi(scale_exp as i32 - 127);

        let sign = if val & 0x20 != 0 { -1.0 } else { 1.0 };
        let exponent = ((val >> 3) & 0x03) as i32;
        let mantissa = (val & 0x07) as f32;

        let fp_val = if exponent == 0 {
            sign * mantissa * 2.0_f32.powi(-1) * 2.0_f32.powi(-2)
        } else if exponent == 3 && mantissa > 0.0 {
            f32::NAN
        } else if exponent == 3 {
            sign * f32::INFINITY
        } else {
            sign * 2.0_f32.powi(exponent - 1) * (1.0 + mantissa / 8.0)
        };

        output.push(fp_val * scale);
    }
    output
}

/// NVFP4 E2M1 dequantization (Blackwell RTX 50xx, block size 16, FP8 E4M3 scale).
pub fn dequant_nvfp4_e2m1(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 2;
        let nibble = if i % 2 == 0 {
            data.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0)
        } else {
            data.get(byte_idx).map(|&b| (b >> 4) & 0x0F).unwrap_or(0)
        };

        // FP8 E4M3 scale
        let scale_idx = i / block_size;
        let scale_byte = scales.get(scale_idx).copied().unwrap_or(0x3C); // 1.0 in FP8 E4M3
        let scale_sign = if scale_byte & 0x80 != 0 { -1.0 } else { 1.0 };
        let scale_exp = ((scale_byte >> 3) & 0x0F) as i32;
        let scale_mantissa = (scale_byte & 0x07) as f32;
        let scale = scale_sign * 2.0_f32.powi(scale_exp - 7) * (1.0 + scale_mantissa / 8.0);

        // E2M1 value
        let sign = if nibble & 0x8 != 0 { -1.0 } else { 1.0 };
        let exponent = ((nibble >> 1) & 0x03) as i32;
        let mantissa = (nibble & 0x01) as f32;

        let val = if exponent == 0 {
            sign * mantissa * 0.5
        } else {
            sign * 2.0_f32.powi(exponent - 1) * (1.0 + mantissa / 2.0)
        };

        output.push(val * scale);
    }
    output
}

/// MXFP4 dequantization (Blackwell, OCP standard, block size 32, E8M0 scale).
pub fn dequant_mxfp4(data: &[u8], scales: &[u8], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 2;
        let nibble = if i % 2 == 0 {
            data.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0)
        } else {
            data.get(byte_idx).map(|&b| (b >> 4) & 0x0F).unwrap_or(0)
        };

        // E8M0 scale
        let scale_idx = i / block_size;
        let scale_exp = scales.get(scale_idx).copied().unwrap_or(127);
        let scale = 2.0_f32.powi(scale_exp as i32 - 127);

        // E2M1 value
        let sign = if nibble & 0x8 != 0 { -1.0 } else { 1.0 };
        let exponent = ((nibble >> 1) & 0x03) as i32;
        let mantissa = (nibble & 0x01) as f32;

        let val = if exponent == 0 {
            sign * mantissa * 0.5
        } else {
            sign * 2.0_f32.powi(exponent - 1) * (1.0 + mantissa / 2.0)
        };

        output.push(val * scale);
    }
    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// INT DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// INT8 symmetric dequantization.
pub fn dequant_int8(data: &[i8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    data[..num_elements.min(data.len())].iter().enumerate().map(|(i, &val)| {
        let scale_idx = i / block_size;
        val as f32 * scales.get(scale_idx).copied().unwrap_or(1.0)
    }).collect()
}

/// INT4 symmetric dequantization (packed, 2 per byte).
pub fn dequant_int4(data: &[u8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 2;
        let nibble = if i % 2 == 0 {
            data.get(byte_idx).map(|&b| b & 0x0F).unwrap_or(0)
        } else {
            data.get(byte_idx).map(|&b| (b >> 4) & 0x0F).unwrap_or(0)
        };
        let val = if nibble >= 8 { nibble as i8 - 16 } else { nibble as i8 };
        let scale_idx = i / block_size;
        output.push(val as f32 * scales.get(scale_idx).copied().unwrap_or(1.0));
    }
    output
}

/// INT2 dequantization (4 values per byte).
pub fn dequant_int2(data: &[u8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 4;
        let bit_offset = (i % 4) * 2;
        let val = data.get(byte_idx).map(|&b| ((b >> bit_offset) & 0x03) as i8 - 2).unwrap_or(0);
        let scale_idx = i / block_size;
        output.push(val as f32 * scales.get(scale_idx).copied().unwrap_or(1.0));
    }
    output
}

/// INT1 / binary dequantization (8 values per byte).
pub fn dequant_int1(data: &[u8], scales: &[f32], num_elements: usize, block_size: usize) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let byte_idx = i / 8;
        let bit = data.get(byte_idx).map(|&b| (b >> (i % 8)) & 1).unwrap_or(0);
        let val = if bit == 1 { 1.0 } else { -1.0 };
        let scale_idx = i / block_size;
        output.push(val * scales.get(scale_idx).copied().unwrap_or(1.0));
    }
    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// EXL2 / EXL3 DEQUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// EXL2 mixed-precision dequantization.
pub fn dequant_exl2(
    data: &[u8],
    scales: &[f32],
    bits_per_weight: &[u8],
    num_elements: usize,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(num_elements);
    let mut bit_offset = 0usize;

    for i in 0..num_elements {
        let bits = bits_per_weight.get(i % bits_per_weight.len()).copied().unwrap_or(4) as usize;
        let mask = (1u32 << bits) - 1;

        let byte_idx = bit_offset / 8;
        let bit_idx = bit_offset % 8;

        let val = if byte_idx < data.len() {
            let mut raw = (data[byte_idx] >> bit_idx) as u32;
            if bit_idx + bits > 8 && byte_idx + 1 < data.len() {
                raw |= (data[byte_idx + 1] as u32) << (8 - bit_idx);
            }
            (raw & mask) as f32
        } else {
            0.0
        };

        bit_offset += bits;

        let scale_idx = i / 128;
        let scale = scales.get(scale_idx).copied().unwrap_or(1.0);
        let centered = val - (mask as f32) / 2.0;
        output.push(centered * scale / ((mask as f32) / 2.0));
    }

    output
}

// ═══════════════════════════════════════════════════════════════════════════════
// KV CACHE QUANTIZATION
// ═══════════════════════════════════════════════════════════════════════════════

/// KIVI 2-bit KV cache dequantization.
/// Per-channel key quantization, per-token value quantization.
pub fn dequant_kivi_2bit(
    kdata: &[u8],
    vdata: &[u8],
    k_scales: &[f32],
    v_scales: &[f32],
    num_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let k = dequant_int2(kdata, k_scales, num_tokens * num_kv_heads * head_dim, head_dim);
    let v = dequant_int2(vdata, v_scales, num_tokens * num_kv_heads * head_dim, num_tokens);
    (k, v)
}

// ═══════════════════════════════════════════════════════════════════════════════
// FORMAT DETECTION
// ═══════════════════════════════════════════════════════════════════════════════

/// Detect quantization format from tensor names and config.
pub fn detect_quant_format(tensor_names: &[&str], config_quant: Option<&str>) -> QuantFormat {
    if let Some(q) = config_quant {
        return match q.to_lowercase().as_str() {
            "awq" | "awq-4bit" => QuantFormat::AWQ4Bit,
            "gptq" | "gptq-4bit" => QuantFormat::GPTQ4Bit,
            "gptq-3bit" => QuantFormat::GPTQ3Bit,
            "gptq-2bit" => QuantFormat::GPTQ2Bit,
            "gptq-8bit" => QuantFormat::GPTQ8Bit,
            "exl2" | "exl2-4bit" => QuantFormat::EXL2_4Bit,
            "exl2-mixed" => QuantFormat::EXL2Mixed,
            "exl3" => QuantFormat::EXL3,
            "nf4" | "qlora" => QuantFormat::NF4,
            "fp8" | "fp8-e4m3" => QuantFormat::FP8E4M3,
            "fp8-e5m2" => QuantFormat::FP8E5M2,
            "nvfp4" | "fp4" => QuantFormat::NVFP4,
            "mxfp4" => QuantFormat::MXFP4,
            "int4" | "w4a16" => QuantFormat::INT4,
            "int8" | "w8a8" => QuantFormat::INT8,
            "aqlm" => QuantFormat::AQLM,
            "quip" => QuantFormat::QuIP,
            "higgs" => QuantFormat::HIGGS,
            "smoothquant" => QuantFormat::SmoothQuant,
            "autoround" => QuantFormat::AutoRound,
            "bitnet-1.58" => QuantFormat::BitNet158,
            _ => QuantFormat::None,
        };
    }

    // Detect from tensor names
    let has_qweight = tensor_names.iter().any(|n| n.contains("qweight"));
    let has_qzeros = tensor_names.iter().any(|n| n.contains("qzeros"));
    let has_scales = tensor_names.iter().any(|n| n.contains("scales"));
    let has_exl2 = tensor_names.iter().any(|n| n.contains("exl2") || n.contains("q_groups"));
    let has_exl3 = tensor_names.iter().any(|n| n.contains("exl3") || n.contains("trellis"));
    let has_nf4 = tensor_names.iter().any(|n| n.contains("nf4") || n.contains("quant_state"));
    let has_aqlm = tensor_names.iter().any(|n| n.contains("aqlm") || n.contains("codebook"));
    let has_quip = tensor_names.iter().any(|n| n.contains("quip"));

    if has_exl3 { QuantFormat::EXL3 }
    else if has_exl2 { QuantFormat::EXL2Mixed }
    else if has_aqlm { QuantFormat::AQLM }
    else if has_quip { QuantFormat::QuIP }
    else if has_qweight && has_qzeros { QuantFormat::GPTQ4Bit }
    else if has_qweight && has_scales { QuantFormat::AWQ4Bit }
    else if has_nf4 { QuantFormat::NF4 }
    else { QuantFormat::None }
}

/// Map GGUF type name to QuantFormat.
pub fn gguf_type_to_format(type_name: &str) -> QuantFormat {
    match type_name {
        "Q8_0" => QuantFormat::Q8_0,
        "Q8_1" => QuantFormat::Q8_1,
        "Q6_K" => QuantFormat::Q6_K,
        "Q5_0" => QuantFormat::Q5_0,
        "Q5_1" => QuantFormat::Q5_1,
        "Q4_0" => QuantFormat::Q4_0,
        "Q4_1" => QuantFormat::Q4_1,
        "Q4_K" => QuantFormat::Q4_K,
        "Q4_K_M" => QuantFormat::Q4_K_M,
        "Q4_K_S" => QuantFormat::Q4_K_S,
        "Q3_K" => QuantFormat::Q3_K,
        "Q3_K_M" => QuantFormat::Q3_K_M,
        "Q3_K_S" => QuantFormat::Q3_K_S,
        "Q2_K" => QuantFormat::Q2_K,
        "IQ4_XS" => QuantFormat::IQ4_XS,
        "IQ3_XS" => QuantFormat::IQ3_XS,
        "IQ2_XS" => QuantFormat::IQ2_XS,
        "IQ1_S" => QuantFormat::IQ1_S,
        "IQ1_M" => QuantFormat::IQ1_M,
        "F32" => QuantFormat::FP32,
        "F16" => QuantFormat::FP16,
        "BF16" => QuantFormat::BF16,
        _ => QuantFormat::None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// UTILITY
// ═══════════════════════════════════════════════════════════════════════════════

/// Convert f16 (as u16 bits) to f32.
fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exponent = (h >> 10) & 0x1F;
    let mantissa = h & 0x03FF;

    let f = if exponent == 0 {
        if mantissa == 0 {
            0.0
        } else {
            let m = mantissa as f32 / 1024.0;
            m * 2.0_f32.powi(-14)
        }
    } else if exponent == 31 {
        if mantissa == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        let m = 1.0 + mantissa as f32 / 1024.0;
        m * 2.0_f32.powi(exponent as i32 - 15)
    };

    if sign == 1 { -f } else { f }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nf4_levels() {
        assert_eq!(NF4_LEVELS[0], -1.0);
        assert_eq!(NF4_LEVELS[15], 1.0);
        assert!(NF4_LEVELS[7].abs() < 1e-6); // zero
    }

    #[test]
    fn test_fp4_levels() {
        assert_eq!(FP4_E2M1_LEVELS[0], 0.0);
        assert!(FP4_E2M1_LEVELS[7] > 0.0); // positive max
        assert!(FP4_E2M1_LEVELS[8] == 0.0 || FP4_E2M1_LEVELS[8] == -0.0); // negative zero
    }

    #[test]
    fn test_dequant_q8_0() {
        // Create a minimal Q8_0 block: 2 bytes scale (f16) + 32 bytes data
        let scale_f16 = 0x3C00u16; // 1.0 in f16
        let mut block = scale_f16.to_le_bytes().to_vec();
        block.extend_from_slice(&[64i8 as u8; 32]); // all values = 64
        let out = dequant_q8_0(&block, 1);
        assert_eq!(out.len(), 32);
        assert!((out[0] - 64.0).abs() < 0.1);
    }

    #[test]
    fn test_dequant_int8() {
        let data = vec![0i8, 64, -64, 127];
        let scales = vec![0.01];
        let out = dequant_int8(&data, &scales, 4, 4);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.64).abs() < 1e-6);
        assert!((out[2] + 0.64).abs() < 1e-6);
    }

    #[test]
    fn test_dequant_int4() {
        // Pack: low nibble = 5, high nibble = 10
        let data = vec![0xA5u8]; // low=5, high=10
        let scales = vec![1.0];
        let out = dequant_int4(&data, &scales, 2, 2);
        assert_eq!(out[0], 5.0);
        assert_eq!(out[1], 10.0 - 16.0); // sign extended
    }

    #[test]
    fn test_dequant_int2() {
        let data = vec![0b11_10_01_00u8]; // values 0,1,2,3
        let scales = vec![1.0];
        let out = dequant_int2(&data, &scales, 4, 4);
        assert_eq!(out[0], -2.0); // 0 - 2
        assert_eq!(out[1], -1.0); // 1 - 2
        assert_eq!(out[2], 0.0);  // 2 - 2
        assert_eq!(out[3], 1.0);  // 3 - 2
    }

    #[test]
    fn test_dequant_int1() {
        let data = vec![0b10101010u8]; // alternating bits
        let scales = vec![1.0];
        let out = dequant_int1(&data, &scales, 8, 8);
        assert_eq!(out[0], -1.0); // bit 0 = 0
        assert_eq!(out[1], 1.0);  // bit 1 = 1
    }

    #[test]
    fn test_f16_to_f32() {
        // 1.0 in f16 = 0x3C00
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        // 0.5 in f16 = 0x3800
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        // 0.0 in f16 = 0x0000
        assert!((f16_to_f32(0x0000) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_format_properties() {
        assert!((QuantFormat::Q4_K_M.bits_per_weight() - 4.5).abs() < 0.1);
        assert!((QuantFormat::FP16.compression_ratio() - 2.0).abs() < 0.1);
        assert!(QuantFormat::TurboQuant4Bit.is_kv_cache());
        assert!(QuantFormat::GPTQ4Bit.is_weight_quant());
        assert!(!QuantFormat::FP32.is_weight_quant());
    }

    #[test]
    fn test_hardware_compatibility() {
        // Ada Lovelace (RTX 4060/4070/4090)
        assert!(QuantFormat::FP16.is_ada_compatible());
        assert!(QuantFormat::FP8E4M3.is_ada_compatible());
        assert!(QuantFormat::AWQ4Bit.is_ada_compatible());
        assert!(QuantFormat::GPTQ4Bit.is_ada_compatible());
        assert!(QuantFormat::Q4_K_M.is_ada_compatible());
        assert!(QuantFormat::EXL2_4Bit.is_ada_compatible());
        assert!(QuantFormat::NF4.is_ada_compatible());
        assert!(!QuantFormat::NVFP4.is_ada_compatible());
        assert!(!QuantFormat::MXFP4.is_ada_compatible());
        assert!(!QuantFormat::MXFP8.is_ada_compatible());
        assert!(!QuantFormat::FP6E3M2.is_ada_compatible());

        // Blackwell (RTX 5090, B100, B200)
        assert!(QuantFormat::FP16.is_blackwell_compatible());
        assert!(QuantFormat::NVFP4.is_blackwell_compatible());
        assert!(QuantFormat::MXFP4.is_blackwell_compatible());
        assert!(QuantFormat::MXFP8.is_blackwell_compatible());
        assert!(QuantFormat::FP6E3M2.is_blackwell_compatible());
        assert!(QuantFormat::FP6E2M3.is_blackwell_compatible());
        assert!(QuantFormat::AWQ4Bit.is_blackwell_compatible());
    }

    #[test]
    fn test_moe_dflash_stackability() {
        // MoE Stackable works with any weight quant
        assert!(QuantFormat::AWQ4Bit.supports_moe_stackable());
        assert!(QuantFormat::GPTQ4Bit.supports_moe_stackable());
        assert!(QuantFormat::Q4_K_M.supports_moe_stackable());
        assert!(QuantFormat::FP16.supports_moe_stackable());

        // DFlash works with any format (on decoder models)
        assert!(QuantFormat::AWQ4Bit.supports_dflash());
        assert!(QuantFormat::FP16.supports_dflash());
    }

    #[test]
    fn test_detect_quant_format() {
        let names = vec!["model.layers.0.qweight", "model.layers.0.qzeros", "model.layers.0.scales"];
        assert_eq!(detect_quant_format(&names, None), QuantFormat::GPTQ4Bit);

        assert_eq!(detect_quant_format(&[], Some("awq")), QuantFormat::AWQ4Bit);
        assert_eq!(detect_quant_format(&[], Some("exl2")), QuantFormat::EXL2_4Bit);
        assert_eq!(detect_quant_format(&[], Some("bitnet-1.58")), QuantFormat::BitNet158);
    }

    #[test]
    fn test_gguf_type_to_format() {
        assert_eq!(gguf_type_to_format("Q4_K_M"), QuantFormat::Q4_K_M);
        assert_eq!(gguf_type_to_format("Q8_0"), QuantFormat::Q8_0);
        assert_eq!(gguf_type_to_format("F16"), QuantFormat::FP16);
    }
}
