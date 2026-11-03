//! Batched-decode parity: one decode step for the same sequence through the
//! single-sequence path and through `forward_decode_batch` at several batch
//! widths (N-column GEMV path up to `PREFILL_MAX_N`, tensor-core GEMM past
//! it), comparing every batch row's logits with the single-path logits.
//!
//! cargo run --release -p infernix-engine --features cuda --example batch_parity -- MODEL.gguf

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use infernix_engine::llama_cuda::LlamaGpuModel;
    use infernix_model::{GgufReader, TokenizerWrapper};

    let path = std::env::args().nth(1).ok_or("usage: batch_parity MODEL.gguf")?;
    std::env::set_var("INFERNIX_PAGED_KV", "1");
    std::env::set_var("INFERNIX_KV_F16", "1");
    if std::env::var("INFERNIX_CTX_SIZE").is_err() { std::env::set_var("INFERNIX_CTX_SIZE", "32768"); }
    let gguf = GgufReader::open(&path)?;
    let tok = TokenizerWrapper::load_auto(&gguf, None)?;
    let mut m = LlamaGpuModel::from_gguf(&gguf, 0)?;
    let widths: Vec<usize> = [2usize, 8, 9, 16, 32].into_iter().filter(|&w| w <= m.max_batch_slots()).collect();
    let slots = widths.iter().copied().max().unwrap_or(1) + 1;
    m.paged_reserve_slots(slots)?;
    let prompt = tok.encode("The quick brown fox jumps over the lazy dog. In a short paragraph, explain \
                             why the sky looks blue during the day and red at sunset.", true)?;
    let p = prompt.len();
    let t = *prompt.last().unwrap();
    let fill = |m: &mut LlamaGpuModel, s: usize| -> Result<(), Box<dyn std::error::Error>> {
        m.set_active_slot(Some(s));
        m.prefill_prompt(&prompt[..p - 1], 0)?;
        m.set_active_slot(None);
        Ok(())
    };

    // Reference: the single-sequence decode in the last slot.
    let last = slots - 1;
    fill(&mut m, last)?;
    m.set_active_slot(Some(last));
    m.embed_and_forward(t, p - 1)?;
    let single = m.last_logits()?;
    m.set_active_slot(None);
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;

    for &w in &widths {
        for s in 0..w { fill(&mut m, s)?; }
        m.forward_decode_batch(&vec![t; w], &vec![p - 1; w])?;
        let rows = m.batch_logits_rows(&(0..w).collect::<Vec<_>>())?;
        let mut worst = 0f32;
        let mut agree = 0;
        for r in &rows {
            let d = r.iter().zip(&single).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            worst = worst.max(d);
            if argmax(r) == argmax(&single) { agree += 1; }
        }
        let spread = rows.iter().map(|r| r.iter().zip(&rows[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max))
            .fold(0f32, f32::max);
        println!("width {w:>2}: max|batch - single| = {worst:.4}, rows agreeing on top-1 {agree}/{w}, \
                  max spread across rows {spread:.4}");
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() { eprintln!("batch_parity needs --features cuda"); }
