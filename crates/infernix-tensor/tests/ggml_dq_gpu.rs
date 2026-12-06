//! GPU decode of every GGML weight type, checked against the CPU decoder
//! (`ggml_quant::decode`, itself pinned to gguf-py by its unit test).
//!
//! Covers both consumers of `gq_deq32`: the decode-in-kernel GEMV
//! (`gemv_dq_f32`, f32 math, tight tolerance) and the tensor-core prefill GEMM
//! (`prefill_gemm_f16mma`, f16 operands, loose tolerance).

#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{gemv_dq_kernel_name, gemv_dq_smem_bytes, gemv_dq_source, is_cuda_available, prefill_kernel_source, CudaContextWrapper};
use infernix_tensor::ggml_quant::{decode, QFmt};

struct Rec { fmt: QFmt, n: usize, data: Vec<u8> }

fn records() -> Vec<Rec> {
    let buf = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ggml_decode_ref.bin"))
        .expect("fixture (scripts/ggml_decode_ref.py)");
    let mut o = 0;
    let mut out = Vec::new();
    let rd = |o: &mut usize| { let v = u32::from_le_bytes(buf[*o..*o + 4].try_into().unwrap()); *o += 4; v as usize };
    while o < buf.len() {
        let t = rd(&mut o) as u32; let n = rd(&mut o); let nb = rd(&mut o);
        out.push(Rec { fmt: QFmt::from_ggml_type(t).unwrap(), n, data: buf[o..o + nb].to_vec() });
        o += nb + 4 * n;
    }
    out
}

/// Host Q8_1 encoding matching `quantize_q8_1_f32_blocks` (36 B per 32 values).
fn q8_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for b in x.chunks(32) {
        let am = b.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = am / 127.0;
        let id = if am == 0.0 { 0.0 } else { 1.0 / d };
        let q: Vec<i8> = b.iter().map(|v| (v * id).round().clamp(-127.0, 127.0) as i8).collect();
        out.extend(q.iter().map(|&v| v as u8));
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(b.iter().sum::<f32>()).to_bits().to_le_bytes());
    }
    out
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn gemv_dq_and_prefill_match_cpu_decoder() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("gemv_dq_test", &gemv_dq_source()).expect("compile gemv_dq");
    ctx.load_ptx("prefill_test", &prefill_kernel_source()).expect("compile prefill");
    let m_dq = ctx.get_module("gemv_dq_test").unwrap();
    let pre = ctx.get_module("prefill_test").unwrap().load_function("prefill_gemm_f16mma").unwrap();
    let ncols = 3usize;
    let mut seed = 7u64;
    let recs = records();
    assert_eq!(recs.len(), 25);
    for r in recs {
        let cols = if r.n % 256 == 0 && 256 % r.fmt.block_weights() == 0 { 256 } else { r.fmt.block_weights() };
        let rows = r.n / cols;
        let row_bytes = r.fmt.row_bytes(cols);
        assert_eq!(row_bytes * rows, r.data.len(), "{:?}", r.fmt);
        let w = decode(r.fmt, &r.data, r.n);
        let x: Vec<f32> = (0..ncols * cols).map(|_| lcg(&mut seed)).collect();
        let mut want = vec![0f64; ncols * rows];
        let mut scale = vec![0f64; ncols * rows];
        for c in 0..ncols { for i in 0..rows { for k in 0..cols {
            let p = w[i * cols + k] as f64 * x[c * cols + k] as f64;
            want[c * rows + i] += p; scale[c * rows + i] += p.abs();
        } } }

        let dw = ctx.host_to_device_u8(&r.data).unwrap();
        let dx = ctx.host_to_device(&x).unwrap();
        let mut dy = ctx.alloc_f32(ncols * rows).unwrap();
        let code = r.fmt.code();
        // Both x paths: staged in shared memory, and read from global.
        for smem in [gemv_dq_smem_bytes(ncols, cols), 0] {
            let cfg = LaunchConfig { grid_dim: (((rows + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
            unsafe {
                ctx.stream.launch_builder(&m_dq.load_function(&gemv_dq_kernel_name(r.fmt)).unwrap()).arg(&mut dy).arg(&dx).arg(&dw)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(row_bytes as i32))
                    .arg(&(ncols as i32)).arg(&(cols as i32)).arg(&(rows as i32)).arg(&0i32)
                    .launch(cfg).unwrap();
            }
            let got = ctx.device_to_host(&dy).unwrap();
            for i in 0..ncols * rows {
                let err = (got[i] as f64 - want[i]).abs();
                assert!(err <= 2e-3 * scale[i] + 1e-6, "gemv_dq {:?} smem={smem} out {i}: got {} want {}", r.fmt, got[i], want[i]);
            }
        }

        let mut dy2 = ctx.alloc_f32(ncols * rows).unwrap();
        let cfg2 = LaunchConfig { grid_dim: (((rows + 63) / 64) as u32, ((ncols + 63) / 64) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            ctx.stream.launch_builder(&pre).arg(&mut dy2).arg(&dx).arg(&dw)
                .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(ncols as i32))
                .arg(&(row_bytes as i32)).arg(&code).arg(&(rows as i32)).arg(&0i32)
                .launch(cfg2).unwrap();
        }
        let got2 = ctx.device_to_host(&dy2).unwrap();
        for i in 0..ncols * rows {
            let err = (got2[i] as f64 - want[i]).abs();
            assert!(err <= 2e-3 * scale[i] + 1e-4, "prefill {:?} out {i}: got {} want {}", r.fmt, got2[i], want[i]);
        }
        eprintln!("{:?}: rows={rows} cols={cols} ok", r.fmt);
    }
}

/// Production-sized rows (many 32-groups per lane) for the 32-weight formats.
#[test]
fn gemv_dq_wide_rows() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("gemv_dq_wide", &gemv_dq_source()).expect("compile gemv_dq");
    let m_dq = ctx.get_module("gemv_dq_wide").unwrap();
    let mut seed = 99u64;
    for fmt in [QFmt::Q4_0, QFmt::IQ4_NL, QFmt::MXFP4, QFmt::IQ4_XS] {
        let (rows, cols) = (64usize, 4864usize);
        let rb = fmt.row_bytes(cols);
        let mut data: Vec<u8> = (0..rows * rb).map(|_| ((lcg(&mut seed) + 1.0) * 127.9) as u8).collect();
        let bb = fmt.block_bytes();
        for blk in data.chunks_exact_mut(bb) {
            match fmt {
                QFmt::MXFP4 => blk[0] = 120 + (blk[0] % 16),
                _ => blk[..2].copy_from_slice(&half::f16::from_f32(lcg(&mut seed) * 0.05).to_bits().to_le_bytes()),
            }
        }
        let w = decode(fmt, &data, rows * cols);
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let dw = ctx.host_to_device_u8(&data).unwrap();
        let dx = ctx.host_to_device(&x).unwrap();
        for smem in [gemv_dq_smem_bytes(1, cols), 0] {
            let mut dy = ctx.alloc_f32(rows).unwrap();
            let cfg = LaunchConfig { grid_dim: (((rows + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
            unsafe {
                ctx.stream.launch_builder(&m_dq.load_function(&gemv_dq_kernel_name(fmt)).unwrap()).arg(&mut dy).arg(&dx).arg(&dw)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(rb as i32))
                    .arg(&1i32).arg(&(cols as i32)).arg(&(rows as i32)).arg(&0i32)
                    .launch(cfg).unwrap();
            }
            let got = ctx.device_to_host(&dy).unwrap();
            for i in 0..rows {
                let (mut want, mut sc) = (0f64, 0f64);
                for k in 0..cols { let p = w[i * cols + k] as f64 * x[k] as f64; want += p; sc += p.abs(); }
                assert!((got[i] as f64 - want).abs() <= 2e-3 * sc + 1e-6,
                        "{fmt:?} smem={smem} row {i}: got {} want {want}", got[i]);
            }
        }
        eprintln!("{fmt:?} wide ok");
    }
}

/// Effective weight bandwidth of `gemv_dq_f32` per format on an FFN-sized
/// matrix. Informational: `cargo test ... gemv_dq_bandwidth -- --ignored --nocapture`.
#[test]
#[ignore]
fn gemv_dq_bandwidth() {
    if !is_cuda_available() { return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("gemv_dq_bw", &gemv_dq_source()).unwrap();
    let m_dq = ctx.get_module("gemv_dq_bw").unwrap();
    let (rows, cols) = (10752usize, 3072usize);
    let x = ctx.host_to_device(&vec![0.5f32; cols]).unwrap();
    for fmt in [QFmt::Q8_0, QFmt::Q4_K, QFmt::Q6_K, QFmt::Q4_0, QFmt::IQ4_XS, QFmt::IQ4_NL, QFmt::IQ3_S, QFmt::IQ2_XS, QFmt::Q2_K, QFmt::MXFP4] {
        let rb = fmt.row_bytes(cols);
        let w = ctx.host_to_device_u8(&vec![0x11u8; rows * rb]).unwrap();
        let mut y = ctx.alloc_f32(rows).unwrap();
        let cfg = LaunchConfig { grid_dim: (((rows + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: gemv_dq_smem_bytes(1, cols) };
        let gemv = m_dq.load_function(&gemv_dq_kernel_name(fmt)).unwrap();
        let run = |y: &mut cudarc::driver::CudaSlice<f32>| unsafe {
            ctx.stream.launch_builder(&gemv).arg(y).arg(&x).arg(&w)
                .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(rb as i32))
                .arg(&1i32).arg(&(cols as i32)).arg(&(rows as i32)).arg(&0i32).launch(cfg).unwrap();
        };
        for _ in 0..5 { run(&mut y); }
        ctx.sync().unwrap();
        let t = std::time::Instant::now();
        let iters = 50;
        for _ in 0..iters { run(&mut y); }
        ctx.sync().unwrap();
        let s = t.elapsed().as_secs_f64() / iters as f64;
        let mut line = format!("{fmt:?}: f32 {:.1} us, {:.0} GB/s", s * 1e6, (rows * rb) as f64 / s / 1e9);
        if let Some((name, smem)) = infernix_tensor::cuda::gemv_dq8_launch(fmt, cols) {
            let f8 = m_dq.load_function(&name).unwrap();
            let cfg8 = LaunchConfig { grid_dim: (((rows + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
            let xq = ctx.host_to_device_u8(&q8_1(&vec![0.5f32; cols])).unwrap();
            let run8 = |y: &mut cudarc::driver::CudaSlice<f32>| unsafe {
                ctx.stream.launch_builder(&f8).arg(y).arg(&xq).arg(&w)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(rb as i32)).arg(&0i32).launch(cfg8).unwrap();
            };
            for _ in 0..5 { run8(&mut y); }
            ctx.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters { run8(&mut y); }
            ctx.sync().unwrap();
            let s8 = t.elapsed().as_secs_f64() / iters as f64;
            line += &format!(" | dp4a {:.1} us, {:.0} GB/s", s8 * 1e6, (rows * rb) as f64 / s8 / 1e9);
        }
        eprintln!("{line}");
    }
}

/// dp4a path: int8 activations bound the error (~1% of Σ|w·x|), same as mmvq.
#[test]
fn gemv_dq8_matches_cpu_decoder() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("gemv_dq8_test", &gemv_dq_source()).expect("compile");
    let m = ctx.get_module("gemv_dq8_test").unwrap();
    let mut seed = 11u64;
    for r in records() {
        let Some((name, smem)) = infernix_tensor::cuda::gemv_dq8_launch(r.fmt, 256) else { continue };
        let cols = if r.n % 256 == 0 && 256 % r.fmt.block_weights() == 0 { 256 } else { r.fmt.block_weights() };
        let rows = r.n / cols;
        let w = decode(r.fmt, &r.data, r.n);
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let dw = ctx.host_to_device_u8(&r.data).unwrap();
        let dx = ctx.host_to_device_u8(&q8_1(&x)).unwrap();
        let mut dy = ctx.alloc_f32(rows).unwrap();
        let f = m.load_function(&name).unwrap();
        let cfg = LaunchConfig { grid_dim: (((rows + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            ctx.stream.launch_builder(&f).arg(&mut dy).arg(&dx).arg(&dw)
                .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(r.fmt.row_bytes(cols) as i32)).arg(&0i32)
                .launch(cfg).unwrap();
        }
        let got = ctx.device_to_host(&dy).unwrap();
        for i in 0..rows {
            let (mut want, mut sc) = (0f64, 0f64);
            for k in 0..cols { let p = w[i * cols + k] as f64 * x[k] as f64; want += p; sc += p.abs(); }
            assert!((got[i] as f64 - want).abs() <= 2e-2 * sc + 1e-5, "{:?} row {i}: got {} want {want}", r.fmt, got[i]);
        }
        eprintln!("{:?}: dp4a ok", r.fmt);
    }
}

#[test]
fn prefill_grouped_iqmma_matches_cpu_decoder() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("prefill_grouped_iq", &prefill_kernel_source()).expect("compile prefill");
    let f = ctx.get_module("prefill_grouped_iq").unwrap()
        .load_function("prefill_gemm_q8mma_grouped").unwrap();
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    const N_INPUTS: usize = 4;
    const N_PAIRS: usize = 4;
    const ROWS: usize = 64;
    let x_index = [2i32, 0, 3, 1];
    let tile_slot = [0i32];
    let tile_p0 = [0i32];
    let tile_np = [N_PAIRS as i32];
    let x_index_d = ctx.host_to_device_i32(&x_index).unwrap();
    let tile_slot_d = ctx.host_to_device_i32(&tile_slot).unwrap();
    let tile_p0_d = ctx.host_to_device_i32(&tile_p0).unwrap();
    let tile_np_d = ctx.host_to_device_i32(&tile_np).unwrap();
    let null_range = 0u64;

    for rec in records().into_iter().filter(|r| infernix_tensor::ggml_quant::has_i8_codes(r.fmt)) {
        let cols = rec.fmt.block_weights().max(128);
        assert_eq!(cols % 128, 0, "{:?} columns {cols}", rec.fmt);
        let row_bytes = rec.fmt.row_bytes(cols);
        let block_bytes = rec.fmt.block_bytes();
        let block = &rec.data[..block_bytes];
        let mut row = Vec::with_capacity(row_bytes);
        for _ in 0..cols / rec.fmt.block_weights() { row.extend_from_slice(block); }
        let mut weights_bytes = Vec::with_capacity(ROWS * row_bytes);
        for _ in 0..ROWS { weights_bytes.extend_from_slice(&row); }
        let weights = decode(rec.fmt, &weights_bytes, ROWS * cols);

        let x: Vec<f32> = (0..N_INPUTS * cols).map(|_| lcg(&mut seed)).collect();
        let xq = q8_1(&x);
        let xq_stride = cols / 32 * 36;
        let x_dequant: Vec<f32> = (0..N_INPUTS * cols).map(|i| {
            let token = i / cols;
            let k = i % cols;
            let base = token * xq_stride + (k / 32) * 36;
            let q = xq[base + k % 32] as i8 as f32;
            let bits = u16::from_le_bytes(xq[base + 32..base + 34].try_into().unwrap());
            q * half::f16::from_bits(bits).to_f32()
        }).collect();

        let mut want = vec![0f64; N_PAIRS * ROWS];
        let mut magnitude = vec![0f64; N_PAIRS * ROWS];
        for pair in 0..N_PAIRS {
            let xrow = x_index[pair] as usize;
            for r in 0..ROWS {
                for k in 0..cols {
                    let p = weights[r * cols + k] as f64 * x_dequant[xrow * cols + k] as f64;
                    want[pair * ROWS + r] += p;
                    magnitude[pair * ROWS + r] += p.abs();
                }
            }
        }

        let pool = ctx.host_to_device_u8(&weights_bytes).unwrap();
        let xq_d = ctx.host_to_device_u8(&xq).unwrap();
        let mut y = ctx.alloc_f32(N_PAIRS * ROWS).unwrap();
        ctx.memcpy_htod_f32(&vec![0.0; N_PAIRS * ROWS], &mut y).unwrap();
        let expert_stride = weights_bytes.len() as u64;
        let (rows_i, cols_i, row_bytes_i, fmt_i, stride_i, accumulate) =
            (ROWS as i32, cols as i32, row_bytes as i32, rec.fmt.code(), ROWS as i32, 0i32);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            ctx.stream.launch_builder(&f)
                .arg(&mut y).arg(&xq_d).arg(&pool).arg(&x_index_d)
                .arg(&tile_slot_d).arg(&tile_p0_d).arg(&tile_np_d).arg(&expert_stride)
                .arg(&rows_i).arg(&cols_i).arg(&row_bytes_i).arg(&fmt_i)
                .arg(&stride_i).arg(&accumulate).arg(&null_range)
                .launch(cfg).unwrap();
        }
        let got = ctx.device_to_host(&y).unwrap();
        for i in 0..N_PAIRS * ROWS {
            let err = (got[i] as f64 - want[i]).abs();
            assert!(err <= 2e-3 * magnitude[i] + 1e-4,
                    "grouped prefill {:?} output {i}: got {}, want {}", rec.fmt, got[i], want[i]);
        }
        eprintln!("{:?}: grouped prefill ok", rec.fmt);
    }
}
