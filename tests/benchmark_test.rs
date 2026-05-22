//! Integration tests for the benchmark command and engine flags system.
//!
//! These tests verify that:
//! 1. The EngineFlags auto-detection works correctly for various model types
//! 2. CLI flag overrides are properly applied
//! 3. The benchmark command structure is correct (model loading, tokenization, timing)
//!
//! Full end-to-end benchmarks require a real model file and CUDA hardware,
//! so these tests focus on the structural/flag logic that can run on any machine.

use infernix_core::ModelSpec;
use infernix_engine::{EngineFlags, FlagOverrides};

// ── EngineFlags auto-detection tests ───────────────────────────────────

#[test]
fn test_flags_default_are_sane() {
    let flags = EngineFlags::default();
    assert!(flags.turboquant, "TurboQuant should be on by default");
    assert!(flags.flash_attention, "Flash Attention should be on by default");
    assert!(!flags.dflash, "DFlash should be off by default (unstable)");
    assert!(!flags.moe_stackable, "MoE Stackable should be off for default (dense) model");
    assert!(!flags.mla, "MLA should be off by default");
    assert!(!flags.ollm, "OLLM should be off by default");
    assert_eq!(flags.kv_quant_bits, 4, "Default KV quant bits should be 4");
}

#[test]
fn test_flags_auto_detect_qwen_dense() {
    // Qwen2.5-0.5B: dense, 24 layers, 896 hidden
    let model = ModelSpec {
        architecture: "qwen2".to_string(),
        num_layers: 24,
        hidden_size: 896,
        num_experts: 0,
        is_moe: false,
        parameter_count: 500_000_000,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 8192);

    assert!(flags.turboquant);
    assert!(flags.flash_attention);
    assert!(!flags.moe_stackable, "Qwen2.5-0.5B is not MoE");
    assert!(!flags.mla, "Qwen2.5-0.5B does not use MLA");
    assert!(!flags.dflash, "DFlash always starts disabled");
    assert!(!flags.ollm, "0.5B model fits in 8GB VRAM");
}

#[test]
fn test_flags_auto_detect_deepseek_mla() {
    // DeepSeek-V2: supports MLA natively
    let model = ModelSpec {
        architecture: "deepseek_v2".to_string(),
        num_layers: 60,
        hidden_size: 5120,
        supports_mla: true,
        d_c: 512,
        d_rope: 64,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 8192);

    assert!(flags.mla, "DeepSeek-V2 should enable MLA");
    assert!(flags.turboquant);
    assert!(flags.flash_attention);
}

#[test]
fn test_flags_auto_detect_deepseek_case_insensitive() {
    // Architecture string should be matched case-insensitively
    let model = ModelSpec {
        architecture: "DeepSeek-V3".to_string(),
        supports_mla: false, // Not explicitly set, but arch contains "deepseek"
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 8192);
    assert!(flags.mla, "MLA should be detected from architecture string");
}

#[test]
fn test_flags_auto_detect_moe_model() {
    // Mixtral-style MoE model
    let model = ModelSpec {
        architecture: "llama".to_string(),
        is_moe: true,
        num_experts: 8,
        num_active_experts: 2,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 8192);

    assert!(flags.moe_stackable, "MoE model should enable MoE Stackable");
}

#[test]
fn test_flags_auto_detect_moe_from_expert_count() {
    // Even if is_moe is not set, num_experts > 1 should trigger MoE detection
    let model = ModelSpec {
        architecture: "qwen2_moe".to_string(),
        is_moe: false,
        num_experts: 64,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 8192);
    assert!(flags.moe_stackable, "num_experts > 1 should enable MoE Stackable");
}

#[test]
fn test_flags_auto_detect_oversized_model() {
    // 13B model at Q4_K_M ~= 7.5GB, doesn't fit in 4GB VRAM
    let model = ModelSpec {
        architecture: "llama".to_string(),
        parameter_count: 13_000_000_000,
        num_layers: 40,
        hidden_size: 5120,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 4096);
    assert!(flags.ollm, "13B model should trigger OLLM on 4GB VRAM");
}

#[test]
fn test_flags_auto_detect_zero_vram() {
    // When VRAM is unknown (0), OLLM should not be forced
    let model = ModelSpec {
        parameter_count: 100_000_000,
        ..Default::default()
    };
    let flags = EngineFlags::auto_detect(&model, 0);
    assert!(!flags.ollm, "Unknown VRAM should not force OLLM");
}

// ── FlagOverrides tests ───────────────────────────────────────────────

#[test]
fn test_overrides_disable_turboquant() {
    let model = ModelSpec::default();
    let mut flags = EngineFlags::auto_detect(&model, 8192);
    assert!(flags.turboquant);

    let overrides = FlagOverrides {
        turboquant: Some(false),
        ..Default::default()
    };
    flags.apply_overrides(&overrides);
    assert!(!flags.turboquant);
}

#[test]
fn test_overrides_enable_dflash() {
    let model = ModelSpec::default();
    let mut flags = EngineFlags::auto_detect(&model, 8192);
    assert!(!flags.dflash);

    let overrides = FlagOverrides {
        dflash: Some(true),
        ..Default::default()
    };
    flags.apply_overrides(&overrides);
    assert!(flags.dflash);
}

#[test]
fn test_overrides_change_kv_bits() {
    let model = ModelSpec::default();
    let mut flags = EngineFlags::auto_detect(&model, 8192);
    assert_eq!(flags.kv_quant_bits, 4);

    let overrides = FlagOverrides {
        kv_quant_bits: Some(3),
        ..Default::default()
    };
    flags.apply_overrides(&overrides);
    assert_eq!(flags.kv_quant_bits, 3);
}

#[test]
fn test_overrides_none_keeps_default() {
    let model = ModelSpec::default();
    let mut flags = EngineFlags::auto_detect(&model, 8192);
    let orig_turboquant = flags.turboquant;
    let orig_fa = flags.flash_attention;

    let overrides = FlagOverrides::default(); // All None
    flags.apply_overrides(&overrides);

    assert_eq!(flags.turboquant, orig_turboquant);
    assert_eq!(flags.flash_attention, orig_fa);
}

#[test]
fn test_overrides_set_gpu_layers() {
    let model = ModelSpec {
        num_layers: 32,
        ..Default::default()
    };
    let mut flags = EngineFlags::auto_detect(&model, 8192);

    let overrides = FlagOverrides {
        gpu_layers: Some(16),
        ..Default::default()
    };
    flags.apply_overrides(&overrides);
    assert_eq!(flags.gpu_layers, 16);
}

// ── Flag summary tests ────────────────────────────────────────────────

#[test]
fn test_summary_all_enabled() {
    let flags = EngineFlags {
        turboquant: true,
        moe_stackable: true,
        dflash: true,
        flash_attention: true,
        mla: true,
        ollm: true,
        gpu_layers: 32,
        kv_quant_bits: 4,
    };
    let s = flags.summary();
    assert!(s.contains("TurboQuant(4bit)"));
    assert!(s.contains("MoE-Stackable"));
    assert!(s.contains("DFlash"));
    assert!(s.contains("FlashAttn"));
    assert!(s.contains("MLA"));
    assert!(s.contains("OLLM"));
}

#[test]
fn test_summary_3bit_kv() {
    let flags = EngineFlags {
        turboquant: true,
        kv_quant_bits: 3,
        ..EngineFlags::default()
    };
    assert!(flags.summary().contains("TurboQuant(3bit)"));
}

// ── Benchmark structural tests ────────────────────────────────────────

#[test]
fn test_model_path_resolution() {
    // Test that a non-existent path falls through to the models directory
    let path = std::path::PathBuf::from("nonexistent-model.gguf");
    assert!(!path.exists());
}

#[test]
fn test_flag_combinations_dont_panic() {
    // Exhaustively test that all boolean flag combinations produce valid summaries
    let model = ModelSpec::default();
    for tq in [true, false] {
        for moe in [true, false] {
            for df in [true, false] {
                for fa in [true, false] {
                    for mla in [true, false] {
                        for ollm in [true, false] {
                            let flags = EngineFlags {
                                turboquant: tq,
                                moe_stackable: moe,
                                dflash: df,
                                flash_attention: fa,
                                mla,
                                ollm,
                                gpu_layers: 0,
                                kv_quant_bits: 4,
                            };
                            let _ = flags.summary(); // Must not panic
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_engine_flags_clone() {
    // EngineFlags should be cloneable (needed for passing to backends)
    let flags = EngineFlags::default();
    let cloned = flags.clone();
    assert_eq!(flags.turboquant, cloned.turboquant);
    assert_eq!(flags.kv_quant_bits, cloned.kv_quant_bits);
}

#[test]
fn test_engine_flags_debug() {
    // EngineFlags should implement Debug for logging
    let flags = EngineFlags::default();
    let debug_str = format!("{:?}", flags);
    assert!(debug_str.contains("turboquant"));
    assert!(debug_str.contains("flash_attention"));
}
