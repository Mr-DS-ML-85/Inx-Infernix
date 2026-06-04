//! Simple chat template rendering for Llama-style models.

use infernix_core::ChatMessage;

/// Render messages into a Llama 3.x style prompt string.
pub fn render_llama3(messages: &[ChatMessage], bos: &str, eos: &str) -> String {
    let mut out = String::new();
    out.push_str(bos);
    for msg in messages {
        out.push_str(&format!("<|start_of_text|><|{}|>\n{}{}\n", msg.role, msg.content, eos));
    }
    out.push_str("<|start_of_text|><|assistant|>\n");
    out
}

/// Generic fallback: just concatenate role: content lines.
pub fn render_generic(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!("{}: {}\n", msg.role, msg.content));
    }
    out.push_str("assistant: ");
    out
}

/// ChatML template (Qwen2/Qwen3, Yi, many modern instruct models, and the safe
/// universal default). Uses the `<|im_start|>` / `<|im_end|>` special tokens.
pub fn render_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", msg.role, msg.content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Llama 3.x instruct template.
pub fn render_llama3_instruct(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        out.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.role, msg.content
        ));
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

/// Gemma 2/3 template (no system role; merged into first user turn upstream).
pub fn render_gemma(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<bos>");
    for msg in messages {
        let role = if msg.role == "assistant" { "model" } else { "user" };
        out.push_str(&format!("<start_of_turn>{}\n{}<end_of_turn>\n", role, msg.content));
    }
    out.push_str("<start_of_turn>model\n");
    out
}

/// Mistral / Mixtral instruct template ([INST] ... [/INST]).
pub fn render_mistral(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<s>");
    let mut sys = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => sys = msg.content.clone(),
            "user" => {
                let body = if sys.is_empty() { msg.content.clone() } else { format!("{}\n\n{}", sys, msg.content) };
                sys.clear();
                out.push_str(&format!("[INST] {} [/INST]", body));
            }
            _ => out.push_str(&format!(" {}</s>", msg.content)),
        }
    }
    out
}

/// Select a built-in template by GGUF architecture string and render.
/// Falls back to ChatML, the safest modern default.
pub fn render_for_arch(arch: &str, messages: &[ChatMessage]) -> String {
    match arch {
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "yi" => render_chatml(messages),
        "llama" | "llama3" => render_llama3_instruct(messages),
        "gemma" | "gemma2" | "gemma3" => render_gemma(messages),
        "mistral" | "mixtral" => render_mistral(messages),
        "phi3" | "phi2" => render_chatml(messages),
        _ => render_chatml(messages),
    }
}
