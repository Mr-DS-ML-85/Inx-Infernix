//! Host→device bandwidth, measured, because MAQ's "decompress into VRAM" idea
//! only pays if the GPU decoder outruns the copy it replaces.
#![cfg(feature = "cuda")]

use infernix_tensor::cuda::CudaContextWrapper;
use std::time::Instant;

#[test]
#[ignore = "needs a CUDA device; run with --ignored --nocapture"]
fn h2d_bandwidth() {
    let ctx = CudaContextWrapper::new(0).expect("cuda");
    let n = 512usize << 20;
    let host = vec![0x5au8; n];
    let mut dev = ctx.alloc_u8(n).expect("alloc");
    for rep in 0..3 {
        let t = Instant::now();
        ctx.memcpy_htod_u8(&host, &mut dev).expect("h2d");
        let s = t.elapsed().as_secs_f64();
        println!("H2D 512 MB: {s:.3} s = {:.2} GB/s (rep {rep})", n as f64 / s / 1e9);
    }
}
