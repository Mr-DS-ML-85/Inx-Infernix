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
