//! RoPE pairing per GGUF architecture, shared by the CUDA loader (which
//! de-interleaves NORM-paired Q/K rows at load) and the CPU forward (which
//! rotates the stored layout directly).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    /// No rotary embedding (absolute positions, ALiBi, or no attention).
    None,
    /// Adjacent-pair rotation — needs the load-time Q/K row remap.
    Norm,
    /// Split-half rotation — what the kernels compute natively.
    Neox,
    /// Multi-section (mRoPE / IM-RoPE) — owned by the qwen35/VL paths.
    Multi,
}

impl RopeType {
    /// Pairing the GGUF weights of `arch` expect. Membership mirrors the
    /// reference engine's per-arch rope-type table (metadata, not code).
    /// Unknown arches return `None` so callers can refuse rather than guess.
    pub fn for_arch(arch: &str) -> Option<Self> {
        // --rope-interleaved: adjacent-pair rotation whatever the table says,
        // for GGUFs converted with the other layout.
        let t = Self::table(arch)?;
        let forced = infernix_core::env_on("INFERNIX_ROPE_INTERLEAVED");
        Some(if forced && t == RopeType::Neox { RopeType::Norm } else { t })
    }

    fn table(arch: &str) -> Option<Self> {
        // Strings are the GGUF `general.architecture` values exactly as the
        // reference converter writes them (e.g. `seed_oss`, `granitemoe`,
        // `ernie4_5`) — a near-miss spelling silently never matches.
        Some(match arch {
            "gpt2" | "gptj" | "mpt" | "refact" | "bloom" | "mamba" | "mamba2"
            | "jamba" | "jina-bert-v2" | "t5" | "t5encoder" | "jais" | "rwkv6"
            | "rwkv6qwen2" | "rwkv7" | "arwkv7" | "nemotron_h" | "nemotron_h_moe"
            | "kimi-linear" | "kimi-k3" => RopeType::None,
            "llama" | "llada" | "llama4" | "deci" | "baichuan" | "starcoder"
            | "internlm2" | "minicpm" | "xverse" | "command-r" | "cohere2"
            | "cohere2moe" | "olmo" | "arctic" | "deepseek" | "deepseek2"
            | "deepseek2-ocr" | "deepseek32" | "deepseek4" | "plm" | "chatglm"
            | "granite" | "granitemoe" | "granitehybrid" | "graniteswitch" | "granite_swa"
            | "chameleon" | "bailingmoe" | "bailingmoe3" | "neo-bert" | "smollm3"
            | "arcee" | "ernie4_5" | "ernie4_5-moe" | "mistral3" | "mistral4" | "eagle3"
            | "llama-embed" | "maincoder" | "glm-dsa" | "dots3note" | "nanbeige"
            | "hy_v4" | "glm4" => RopeType::Norm,
            "falcon" | "falcon-h1" | "grok" | "dbrx" | "bert" | "jina-bert-v3"
            | "modern-bert" | "nomic-bert" | "nomic-bert-moe" | "eurobert"
            | "stablelm" | "bitnet" | "qwen" | "qwen2" | "dream" | "qwen2moe"
            | "qwen3" | "qwen3moe" | "llada-moe" | "rnd1" | "olmo2" | "olmoe"
            | "phi2" | "phi3" | "phimoe" | "plamo" | "plamo2" | "plamo3" | "gemma"
            | "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "gemma4-assistant"
            | "gemma-embedding" | "starcoder2" | "openelm" | "gptneox"
            | "codeshell" | "orion" | "nemotron" | "exaone" | "exaone4"
            | "exaone-moe" | "minicpm3" | "bailingmoe2" | "dots1" | "hunyuan-moe"
            | "jais2" | "gpt-oss" | "hunyuan-dense" | "hy_v3" | "lfm2" | "lfm2moe"
            | "smallthinker" | "seed_oss" | "grovemoe" | "apertus" | "minimax-01"
            | "minimax-m2" | "minimax-m3" | "cogvlm" | "pangu-embedded" | "afmoe"
            | "laguna" | "qwen3next" | "mimo2" | "step35" | "spark2_5" | "talkie"
            | "mellum" | "maple" | "glm4moe" => RopeType::Neox,
            "qwen2vl" | "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe"
            | "qwen4exp" | "paddleocr" => RopeType::Multi,
            _ => return None,
        })
    }
}
