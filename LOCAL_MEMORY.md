# infernix-rs Local Memory — SAVE POINT 2026-05-21

## Performance: 119.5 tok/s (target 600+)
- Qwen2.5-0.5B, seq-len 64, RTX 4060
- CUDA graphs WORKING (captured at pos=2)

## cudarc Patches Applied (MUST REAPPLY AFTER cargo update)
1. `~/.cargo/registry/src/index.crates.io-*/cudarc-0.19.7/src/driver/safe/core.rs` line 1180: `device_ptr_unchecked()` method on CudaSlice
2. `~/.cargo/registry/src/index.crates.io-*/cudarc-0.19.7/src/driver/safe/launch.rs` line 1: `GRAPH_CAPTURE_MODE` thread-local + `set_graph_capture_mode()` / `is_graph_capture_mode()`
3. Same file line 208: `launch()` checks thread-local flag — if true, skips `bind_to_thread()` and event sync
4. `mod.rs`: Re-exports `set_graph_capture_mode`, `is_graph_capture_mode`

## IN PROGRESS — Quantized FFN Weights
- Weight loading changed to load quantized format (Q5_0, Q6_K, etc.)
- Code in `llama_cuda.rs` line ~392: loads raw bytes, stores as CudaSlice<u8>
- Forward pass already has quantized GEMV dispatch (checks `layer.gate_proj_q`)
- NEEDS: rebuild + test — may need to fix `load_weight_raw` or `detect_ffn_format`
- Expected: 225MB weights / 272 GB/s = 0.83ms + graph = ~600 tok/s

## Bugs Fixed (all working)
1. FFN buffer overread — quantized GEMV dispatch
2. CUDA stream destructor — removed unused streams + Drop sync
3. Q4_K dequant — correct get_scale_min_k4 layout
4. Generate function — embeds current token each iteration
5. CudaGraphHandle cfg gate
6. cudarc bind_to_thread — thread-local capture mode

## Key Files
- `crates/infernix-engine/src/llama_cuda.rs` — forward pass, weight loading
- `crates/infernix-tensor/src/cuda.rs` — CUDA context, graph helpers
- `crates/infernix-api/src/main.rs` — CLI bench
- `crates/infernix-tensor/src/cuda/kernels/gemv_quant.cu` — added `gemv_q4k_f32_reg` kernel (untested)

## Build
```bash
cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 64
```

## Force cudarc recompile after patching
```bash
rm -rf target/release/.fingerprint/cudarc-*
```

## Next Steps (priority order)
1. Test quantized FFN weights with CUDA graphs
2. If slower: try register-only Q4_K kernel (gemv_q4k_f32_reg in gemv_quant.cu)
3. Wire fused_qkv kernel (concatenate Q/K/V weights at load time)
4. Wire fused_gate_up kernel
5. Quantize attention projections too
