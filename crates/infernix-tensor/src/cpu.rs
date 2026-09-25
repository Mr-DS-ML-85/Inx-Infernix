//! CPU tensor storage — f32-based with dequantization support.

use std::alloc::{Layout, alloc, dealloc};

/// CPU tensor storage backed by a heap-allocated f32 buffer.
#[derive(Debug)]
pub struct CpuStorage {
    ptr: *mut f32,
    len: usize,
    capacity: usize,
}

unsafe impl Send for CpuStorage {}
unsafe impl Sync for CpuStorage {}

impl CpuStorage {
    /// Allocate a zeroed f32 buffer of `len` elements.
    pub fn zeros(len: usize) -> Self {
        let layout = Layout::array::<f32>(len).expect("invalid layout");
        let ptr = unsafe { alloc(layout) as *mut f32 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe { std::ptr::write_bytes(ptr, 0, len) };
        Self { ptr, len, capacity: len }
    }

    /// Allocate uninitialized f32 buffer.
    pub fn uninit(len: usize) -> Self {
        let layout = Layout::array::<f32>(len).expect("invalid layout");
        let ptr = unsafe { alloc(layout) as *mut f32 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, len, capacity: len }
    }

    /// Create from a Vec<f32>.
    pub fn from_vec(mut v: Vec<f32>) -> Self {
        let ptr = v.as_mut_ptr();
        let len = v.len();
        let capacity = v.capacity();
        std::mem::forget(v);
        Self { ptr, len, capacity }
    }

    /// Create from a slice.
    pub fn from_slice(data: &[f32]) -> Self {
        let s = Self::zeros(data.len());
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), s.ptr, data.len());
        }
        s
    }

    /// View as a slice.
    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// View as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Convert to Vec<f32>.
    pub fn to_vec(&self) -> Vec<f32> {
        self.as_slice().to_vec()
    }

    /// Get element at index.
    pub fn get(&self, idx: usize) -> f32 {
        assert!(idx < self.len, "index {idx} out of bounds (len={})", self.len);
        unsafe { *self.ptr.add(idx) }
    }

    /// Set element at index.
    pub fn set(&mut self, idx: usize, val: f32) {
        assert!(idx < self.len, "index {idx} out of bounds (len={})", self.len);
        unsafe { *self.ptr.add(idx) = val; }
    }

    /// Convert f16 bytes to f32 storage.
    pub fn from_f16_bytes(data: &[u8]) -> Self {
        assert!(data.len() % 2 == 0, "f16 data must be even length");
        let n = data.len() / 2;
        let mut out = Self::zeros(n);
        for i in 0..n {
            let bits = u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
            let val = half::f16::from_bits(bits);
            out.set(i, val.to_f32());
        }
        out
    }

    /// Convert bf16 bytes to f32 storage.
    pub fn from_bf16_bytes(data: &[u8]) -> Self {
        assert!(data.len() % 2 == 0, "bf16 data must be even length");
        let n = data.len() / 2;
        let mut out = Self::zeros(n);
        for i in 0..n {
            let bits = u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
            // bf16: shift left 16 bits to get f32
            let f32_bits = (bits as u32) << 16;
            let val = f32::from_bits(f32_bits);
            out.set(i, val);
        }
        out
    }

    /// Dequantize Q4_0 block to f32.
    /// Block format: [scale: f16 (2 bytes), weights: 16 nibbles (8 bytes)] = 10 bytes per block
    pub fn from_q4_0(data: &[u8], num_elements: usize) -> Self {
        let block_size = 32;
        let block_bytes = 18; // 2 (scale) + 16 (packed 4-bit)
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let offset = b * block_bytes;
            if offset + block_bytes > data.len() { break; }

            let scale = half::f16::from_bits(u16::from_le_bytes([data[offset], data[offset + 1]])).to_f32();

            for i in 0..16 {
                let byte_idx = offset + 2 + i;
                if byte_idx >= data.len() { break; }
                let packed = data[byte_idx];
                let lo = (packed & 0x0F) as i8 - 8;
                let hi = ((packed >> 4) & 0x0F) as i8 - 8;

                let idx_lo = b * block_size + i * 2;
                let idx_hi = b * block_size + i * 2 + 1;

                if idx_lo < num_elements {
                    out.set(idx_lo, scale * lo as f32);
                }
                if idx_hi < num_elements {
                    out.set(idx_hi, scale * hi as f32);
                }
            }
        }
        out
    }

    /// Dequantize Q4_1 block to f32.
    /// Block format: [scale: f16, offset: f16, weights: 16 nibbles] = 20 bytes per block
    pub fn from_q4_1(data: &[u8], num_elements: usize) -> Self {
        let block_size = 32;
        let block_bytes = 20;
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            let m = half::f16::from_bits(u16::from_le_bytes([data[off+2], data[off+3]])).to_f32();
            for i in 0..16 {
                let packed = data[off + 4 + i];
                let lo = (packed & 0x0F) as f32;
                let hi = ((packed >> 4) & 0x0F) as f32;
                let idx_lo = b * block_size + i * 2;
                let idx_hi = b * block_size + i * 2 + 1;
                if idx_lo < num_elements { out.set(idx_lo, d * lo + m); }
                if idx_hi < num_elements { out.set(idx_hi, d * hi + m); }
            }
        }
        out
    }

    /// Dequantize Q5_1 block to f32.
    /// Block format: [scale: f16, offset: f16, qh: 4 bytes, qs: 16 bytes] = 24 bytes per block
    pub fn from_q5_1(data: &[u8], num_elements: usize) -> Self {
        let block_size = 32;
        let block_bytes = 24;
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            let m = half::f16::from_bits(u16::from_le_bytes([data[off+2], data[off+3]])).to_f32();
            let qh = u32::from_le_bytes([data[off+4], data[off+5], data[off+6], data[off+7]]);
            let qs = &data[off+8..off+24];
            for i in 0..32 {
                let lo = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                let hi = ((qh >> i) & 1) as u8;
                let q = lo | (hi << 4);
                let base = b * block_size + i;
                if base < num_elements { out.set(base, d * q as f32 + m); }
            }
        }
        out
    }

    /// Dequantize Q8_0 block to f32.
    /// Block format: [scale: f16 (2 bytes), weights: 32 x i8 (32 bytes)] = 34 bytes per block
    pub fn from_q8_0(data: &[u8], num_elements: usize) -> Self {
        let block_size = 32;
        let block_bytes = 34;
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let offset = b * block_bytes;
            if offset + block_bytes > data.len() { break; }

            let scale = half::f16::from_bits(u16::from_le_bytes([data[offset], data[offset + 1]])).to_f32();

            for i in 0..block_size {
                let byte_idx = offset + 2 + i;
                let elem_idx = b * block_size + i;
                if byte_idx >= data.len() || elem_idx >= num_elements { break; }
                let q = data[byte_idx] as i8;
                out.set(elem_idx, scale * q as f32);
            }
        }
        out
    }

    /// Dequantize Q8_1 block to f32.
    /// Block format: [d: f16, s: f16, qs: 32 xi8] = 36 bytes per block
    /// Formula: d * q + s  (s = d * sum(qs[i]) per llama.cpp)
    pub fn from_q8_1(data: &[u8], num_elements: usize) -> Self {
        let block_size = 32;
        let block_bytes = 36;
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }

            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            let m = half::f16::from_bits(u16::from_le_bytes([data[off+2], data[off+3]])).to_f32();

            for i in 0..block_size {
                let elem_idx = b * block_size + i;
                if elem_idx >= num_elements { break; }
                let q = data[off + 4 + i] as i8;
                out.set(elem_idx, d * q as f32 + m);
            }
        }
        out
    }

    /// Dequantize Q4_K_M block to f32.
    /// Super-block: 256 weights, with 2x6-bit scales + 2x6-bit mins per 16-weight sub-block
    pub fn from_q4_km(data: &[u8], num_elements: usize) -> Self {
        let block_size = 256;
        let block_bytes = 144;
        let num_blocks = (num_elements + block_size - 1) / block_size;
        let mut out = Self::zeros(num_elements);

        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }

            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]])).to_f32();
            let dmin = half::f16::from_bits(u16::from_le_bytes([data[off + 2], data[off + 3]])).to_f32();
            let scales = &data[off + 4..off + 16];
            let qs = &data[off + 16..off + 144];

            // 8 sub-groups of 32 weights, using get_scale_min_k4
            for is in (0..8).step_by(2) {
                let (sc0, m0) = get_scale_min_k4(is, scales);
                let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                let d1 = d * sc0 as f32;
                let m1v = dmin * m0 as f32;
                let d2 = d * sc1 as f32;
                let m2v = dmin * m1 as f32;

                let base = b * block_size + (is / 2) * 64;
                let q_off = (is / 2) * 32;

                for l in 0..32 {
                    let idx0 = base + l;
                    let idx1 = base + 32 + l;
                    if idx0 < num_elements {
                        out.set(idx0, d1 * (qs[q_off + l] & 0x0F) as f32 - m1v);
                    }
                    if idx1 < num_elements {
                        out.set(idx1, d2 * (qs[q_off + l] >> 4) as f32 - m2v);
                    }
                }
            }
        }
        out
    }

    /// Dequantize Q5_0: block = [d: f16, qh: 4 bytes (high bits), qs: 16 bytes (low 4 bits)]
    pub fn from_q5_0(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 22; // 2 + 4 + 16
        let num_blocks = (num_elements + 31) / 32;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            let qh = u32::from_le_bytes([data[off+2], data[off+3], data[off+4], data[off+5]]);
            let qs = &data[off+6..off+22];
            // Canonical GGUF Q5_0 layout (llama.cpp dequantize_q5_0):
            //   value[j]    = ((qs[j] & 0x0F) | (bit j    of qh)<<4) - 16
            //   value[j+16] = ((qs[j] >>   4) | (bit j+16 of qh)<<4) - 16
            for j in 0..16 {
                let xh0 = ((qh >> j) & 1) as u8;
                let xh1 = ((qh >> (j + 16)) & 1) as u8;
                let x0 = ((qs[j] & 0x0F) | (xh0 << 4)) as i32 - 16;
                let x1 = ((qs[j] >> 4) | (xh1 << 4)) as i32 - 16;
                let b0 = b * 32 + j;
                let b1 = b * 32 + j + 16;
                if b0 < num_elements { out.set(b0, d * x0 as f32); }
                if b1 < num_elements { out.set(b1, d * x1 as f32); }
            }
        }
        out
    }

    /// Dequantize Q2_K: block = [scales: 16 bytes (4-bit), qs: 64 bytes (2-bit), d: f16, dmin: f16]
    pub fn from_q2_k(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 84;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let scales = &data[off..off+16];
            let qs = &data[off+16..off+80];
            let d = half::f16::from_bits(u16::from_le_bytes([data[off+80], data[off+81]])).to_f32();
            let dmin = half::f16::from_bits(u16::from_le_bytes([data[off+82], data[off+83]])).to_f32();
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let sub = i / 16;
                let sc = scales[sub] as f32;
                let q = (qs[i/4] >> ((i%4)*2)) & 0x03;
                out.set(base, d * sc * q as f32 - dmin * sc);
            }
        }
        out
    }

    /// Dequantize Q3_K: block = [hmask: 32 bytes, qs: 64 bytes, scales: 12 bytes, d: f16]
    pub fn from_q3_k(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 110;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let hmask = &data[off..off+32];
            let qs = &data[off+32..off+96];
            let scales_raw = &data[off+96..off+108];
            let d = half::f16::from_bits(u16::from_le_bytes([data[off+108], data[off+109]])).to_f32();
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let sub = i / 16;
                // 6-bit scales packed into 12 bytes
                let sc_byte = scales_raw[sub/2];
                let sc = if sub % 2 == 0 { (sc_byte & 0x3F) as f32 - 32.0 } else { ((sc_byte >> 2) & 0x3F) as f32 - 32.0 };
                let lo = (qs[i/4] >> ((i%4)*2)) & 0x03;
                let hi = ((hmask[i/8] >> (i%8)) & 1) as u8;
                let q = lo | (hi << 2);
                out.set(base, d * sc * (q as i8 - 4) as f32);
            }
        }
        out
    }

    /// Dequantize Q5_K: block = [d: f16, dmin: f16, scales: 12 bytes, qh: 32 bytes, qs: 128 bytes]
    pub fn from_q5_k(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 176;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            let dmin = half::f16::from_bits(u16::from_le_bytes([data[off+2], data[off+3]])).to_f32();
            let scales = &data[off+4..off+16];
            let qh = &data[off+16..off+48];
            let qs = &data[off+48..off+176];
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let sub = i / 16;
                let sc = scales[sub] as f32;
                let lo = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                let hi = ((qh[i/8] >> (i%8)) & 1) as u8;
                let q = lo | (hi << 4);
                out.set(base, d * sc * q as f32 - dmin * sc);
            }
        }
        out
    }

    /// Dequantize Q6_K: block = [ql: 128 bytes, qh: 64 bytes, scales: 16 bytes, d: f16]
    pub fn from_q6_k(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 210;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let ql = &data[off..off+128];
            let qh = &data[off+128..off+192];
            let scales_raw = &data[off+192..off+208];
            let d = half::f16::from_bits(u16::from_le_bytes([data[off+208], data[off+209]])).to_f32();
            // Canonical GGUF Q6_K layout (llama.cpp dequantize_block_q6_K):
            // two 128-element halves; each half has 4 groups (l, l+32, l+64, l+96).
            let blk = b * 256;
            for half in 0..2 {
                let qlb = half * 64;
                let qhb = half * 32;
                let scb = half * 8;
                let yb = half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[qlb + l]      & 0x0F) | (((qh[qhb + l] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[qlb + l + 32] & 0x0F) | (((qh[qhb + l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[qlb + l]      >> 4)   | (((qh[qhb + l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[qlb + l + 32] >> 4)   | (((qh[qhb + l] >> 6) & 3) << 4)) as i32 - 32;
                    let s1 = scales_raw[scb + is]     as i8 as f32;
                    let s2 = scales_raw[scb + is + 2] as i8 as f32;
                    let s3 = scales_raw[scb + is + 4] as i8 as f32;
                    let s4 = scales_raw[scb + is + 6] as i8 as f32;
                    let p = blk + yb + l;
                    if p +  0 < num_elements { out.set(p +  0, d * s1 * q1 as f32); }
                    if p + 32 < num_elements { out.set(p + 32, d * s2 * q2 as f32); }
                    if p + 64 < num_elements { out.set(p + 64, d * s3 * q3 as f32); }
                    if p + 96 < num_elements { out.set(p + 96, d * s4 * q4 as f32); }
                }
            }
        }
        out
    }

    /// Dequantize Q8_K: block = [d: f32, qs: 256 bytes, bsums: 32 bytes]
    pub fn from_q8_k(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 352;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = f32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]);
            let qs = &data[off+4..off+260];
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                out.set(base, d * qs[i] as i8 as f32);
            }
        }
        out
    }

    /// Dequantize IQ2 (2-bit importance quantization).
    pub fn from_iq2(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 64;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let byte_idx = off + 2 + i/4;
                let bit_offset = (i%4)*2;
                let q = (data[byte_idx] >> bit_offset) & 0x03;
                out.set(base, d * (q as f32 - 1.5));
            }
        }
        out
    }

    /// Dequantize IQ3 (3-bit importance quantization).
    pub fn from_iq3(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 72;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let byte_idx = off + 2 + i*3/8;
                let bit_offset = (i%8)*3;
                if byte_idx + 1 >= data.len() { continue; }
                let mut q = ((data[byte_idx] >> (bit_offset % 8)) & 0x07) as u16;
                if bit_offset + 3 > 8 && byte_idx + 1 < data.len() {
                    q |= ((data[byte_idx+1] << (8 - bit_offset%8)) as u16) & 0x07;
                }
                out.set(base, d * (q as f32 - 3.5));
            }
        }
        out
    }

    /// Dequantize IQ1 (1-bit importance quantization).
    pub fn from_iq1(data: &[u8], num_elements: usize) -> Self {
        let block_bytes = 56;
        let num_blocks = (num_elements + 255) / 256;
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off+1]])).to_f32();
            for i in 0..256 {
                let base = b * 256 + i;
                if base >= num_elements { break; }
                let bit = (data[off + 2 + i/8] >> (i%8)) & 1;
                out.set(base, d * if bit == 1 { 1.0 } else { -1.0 });
            }
        }
        out
    }

    /// Dequantize IQ4_NL: `block_iq4_nl { f16 d; u8 qs[16] }` = 18 bytes / 32
    /// weights. Port of llama.cpp `dequantize_row_iq4_nl` (ggml-quants.c:2725).
    ///
    /// Two earlier mistakes here silently produced NaN garbage for GPT-2:
    ///   * block stride was 32 bytes, not 18 — the reader ran off the end of
    ///     the file half-way through and left every remaining element at 0
    ///     (V = 0, K half-zero, tail of the embedding table zeroed).
    ///   * weights used `q - 8` (the Q4_NL grid) with interleaved nibbles.
    ///     IQ4_NL packs TWO weights per byte — low nibble -> y[0..16], high
    ///     nibble -> y[16..32] — and indexes the non-uniform KVALUES_IQ4NL.
    pub fn from_iq4_nl(data: &[u8], num_elements: usize) -> Self {
        const QK4_NL: usize = 32;
        let block_bytes = 18;
        let num_blocks = num_elements.div_ceil(QK4_NL);
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * block_bytes;
            if off + block_bytes > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]])).to_f32();
            for j in 0..QK4_NL / 2 {
                let qs = data[off + 2 + j];
                let lo = (qs & 0x0F) as usize;
                let hi = (qs >> 4) as usize;
                let i0 = b * QK4_NL + j;
                let i1 = i0 + QK4_NL / 2;
                if i0 < num_elements { out.set(i0, d * KVALUES_IQ4NL[lo] as f32); }
                if i1 < num_elements { out.set(i1, d * KVALUES_IQ4NL[hi] as f32); }
            }
        }
        out
    }

    /// Dequantize IQ4_XS: `block_iq4_xs { f16 d; u16 scales_h; u8 scales_l[4];
    /// u8 qs[128] }` = 136 bytes / 256 weights. Port of llama.cpp
    /// `dequantize_row_iq4_xs` (ggml-quants.c:2744). Shares the KVALUES_IQ4NL
    /// grid with IQ4_NL but adds a 6-bit per-32 scale (32 + `ls`).
    pub fn from_iq4_xs(data: &[u8], num_elements: usize) -> Self {
        const QK_K: usize = 256;
        const BLOCK_BYTES: usize = 136;
        let num_blocks = num_elements.div_ceil(QK_K);
        let mut out = Self::zeros(num_elements);
        for b in 0..num_blocks {
            let off = b * BLOCK_BYTES;
            if off + BLOCK_BYTES > data.len() { break; }
            let d = half::f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]])).to_f32();
            let scales_h = u16::from_le_bytes([data[off + 2], data[off + 3]]);
            let scales_l = &data[off + 4..off + 8];
            let qs = &data[off + 8..off + BLOCK_BYTES];
            for ib in 0..QK_K / 32 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16)
                    | ((((scales_h >> (2 * ib)) & 0x3) as u16) << 4);
                let dl = d * (ls as f32 - 32.0);
                for j in 0..16 {
                    let q = qs[ib * 16 + j];
                    let i0 = b * QK_K + ib * 32 + j;
                    let i1 = i0 + 16;
                    if i0 < num_elements { out.set(i0, dl * KVALUES_IQ4NL[(q & 0x0F) as usize] as f32); }
                    if i1 < num_elements { out.set(i1, dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32); }
                }
            }
        }
        out
    }
}

/// `kvalues_iq4nl` — llama.cpp ggml-common.h:1120 (TODO comment there says the
/// name should be `kvalues_iq4_nl`). The IQ4 grid is deliberately NON-uniform,
/// so `q as f32 - 8.0` is not an acceptable substitute.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// get_scale_min_k4 from llama.cpp — extracts 6-bit scale and min from packed scales.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
         (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

impl Drop for CpuStorage {
    fn drop(&mut self) {
        if self.capacity > 0 && !self.ptr.is_null() {
            let layout = Layout::array::<f32>(self.capacity).expect("invalid layout");
            unsafe { dealloc(self.ptr as *mut u8, layout) };
        }
    }
}

#[cfg(test)]
mod dequant_tests {
    use super::CpuStorage;

    fn f16_le(x: f32) -> [u8; 2] { half::f16::from_f32(x).to_bits().to_le_bytes() }

    #[test]
    fn q8_0_basic() {
        // block = [d:f16][32 x i8]; d=2.0, qs[i]=i-16 -> out[i]=2*(i-16)
        let mut b = Vec::new();
        b.extend_from_slice(&f16_le(2.0));
        for i in 0..32i32 { b.push(((i - 16) as i8) as u8); }
        let out = CpuStorage::from_q8_0(&b, 32);
        for i in 0..32i32 {
            assert!((out.as_slice()[i as usize] - 2.0 * (i - 16) as f32).abs() < 1e-3, "q8_0 idx {i}");
        }
    }

    #[test]
    fn q5_0_layout() {
        // d=1.0, qh=0, qs[j]=0x10 (lo nibble 0, hi nibble 1) for j=0..15
        // canonical: out[j]=(0|0)-16=-16 ; out[j+16]=(1|0)-16=-15
        let mut b = Vec::new();
        b.extend_from_slice(&f16_le(1.0));
        b.extend_from_slice(&0u32.to_le_bytes()); // qh
        for _ in 0..16 { b.push(0x10); }          // qs
        let out = CpuStorage::from_q5_0(&b, 32);
        for j in 0..16 { assert_eq!(out.as_slice()[j] as i32, -16, "q5_0 lo idx {j}"); }
        for j in 16..32 { assert_eq!(out.as_slice()[j] as i32, -15, "q5_0 hi idx {j}"); }
    }

    #[test]
    fn q5_0_5th_bit() {
        // qh sets bit 0 (-> out[0] high bit) and bit 16 (-> out[16] high bit)
        // qs[0]=0x00 -> out[0]=(0|0x10)-16=0 ; out[16]=(0|0x10)-16=0
        let mut b = Vec::new();
        b.extend_from_slice(&f16_le(1.0));
        let qh: u32 = (1 << 0) | (1 << 16);
        b.extend_from_slice(&qh.to_le_bytes());
        for _ in 0..16 { b.push(0x00); }
        let out = CpuStorage::from_q5_0(&b, 32);
        assert_eq!(out.as_slice()[0] as i32, 0, "q5_0 5th-bit out[0]");
        assert_eq!(out.as_slice()[16] as i32, 0, "q5_0 5th-bit out[16]");
        // a position WITHOUT the 5th bit set stays -16
        assert_eq!(out.as_slice()[1] as i32, -16, "q5_0 out[1]");
    }

    /// IQ4_NL: one 18-byte block. The two nibbles of a qs byte land in
    /// DIFFERENT halves of the output, not at adjacent indices.
    #[test]
    fn iq4_nl_block_layout() {
        let mut b = Vec::new();
        b.extend_from_slice(&f16_le(2.0));
        b.push(0x10); // lo=0 -> -127, hi=1 -> -104
        for _ in 1..16 { b.push(0x88); } // lo=hi=8 -> 1
        let out = CpuStorage::from_iq4_nl(&b, 32);
        let s = out.as_slice();
        assert_eq!(s[0], -254.0, "y[0] = d * kvalues[0]");
        assert_eq!(s[16], -208.0, "y[16] = d * kvalues[1]");
        assert_eq!(s[1], 2.0, "y[1] = d * kvalues[8]");
        assert_eq!(s[17], 2.0, "y[17] = d * kvalues[8]");
        assert_eq!(s[31], 2.0, "last element");
    }

    /// Two blocks = 36 bytes for 64 weights. Every element must be produced;
    /// the old stride-32 reader consumed 64 bytes here and stopped early.
    #[test]
    fn iq4_nl_multiblock_no_tail_zero() {
        let mut b = Vec::new();
        for _ in 0..2 {
            b.extend_from_slice(&f16_le(1.0));
            for _ in 0..16 { b.push(0xFF); } // lo=hi=15 -> 113
        }
        let out = CpuStorage::from_iq4_nl(&b, 64);
        assert!(out.as_slice().iter().all(|&v| v == 113.0), "64 weights, 36 bytes");
    }

    /// Regression for GPT-2 garbage output: 12288 weights are 6912 bytes of
    /// IQ4_NL. The stride-32 bug bailed at element 6912, zeroing the V slice
    /// (elems 8192..12287) and the tail of the token embedding table.
    #[test]
    fn iq4_nl_gpt2_sized_tensor_fully_filled() {
        let n = 12288usize;
        let blocks = n / 32;
        let mut b = Vec::with_capacity(blocks * 18);
        for _ in 0..blocks {
            b.extend_from_slice(&f16_le(1.0));
            for _ in 0..16 { b.push(0xFF); }
        }
        let out = CpuStorage::from_iq4_nl(&b, n);
        let s = out.as_slice();
        for idx in [0, 4095, 4096, 6911, 6912, 8191, 8192, 12287] {
            assert_eq!(s[idx], 113.0, "elem {idx} must be filled (was 0 before)");
        }
    }

    /// IQ4_XS: 136-byte block / 256 weights, 6-bit per-group scale.
    /// scales_l=scales_h=0 -> ls=0 -> dl = d * (0 - 32).
    #[test]
    fn iq4_xs_group_scale() {
        let mut b = Vec::new();
        b.extend_from_slice(&f16_le(1.0)); // d
        b.extend_from_slice(&0u16.to_le_bytes()); // scales_h
        for _ in 0..4 { b.push(0x00); } // scales_l
        for _ in 0..128 { b.push(0x00); } // qs -> lo=hi=0 -> -127
        let out = CpuStorage::from_iq4_xs(&b, 256);
        let s = out.as_slice();
        assert_eq!(s[0], -32.0 * -127.0, "group0 lo");
        assert_eq!(s[16], -32.0 * -127.0, "group0 hi");
        assert_eq!(s[255], -32.0 * -127.0, "last weight");
    }
}
