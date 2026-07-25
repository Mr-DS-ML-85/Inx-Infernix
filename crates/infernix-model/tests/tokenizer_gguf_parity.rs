//! Token-id parity: tokenizer built from GGUF metadata vs the reference sidecar
//! `tokenizer.json`. Skips unless both paths are provided via env vars:
//!
//!   INFERNIX_TEST_GGUF=/path/model.gguf \
//!   INFERNIX_TEST_TOKJSON=/path/tokenizer.json \
//!   cargo test -p infernix-model --test tokenizer_gguf_parity -- --nocapture

use infernix_model::gguf::GgufReader;
use infernix_model::tokenizer::TokenizerWrapper;

const CASES: &[&str] = &[
    "Hello, world!",
    "The capital of France is",
    "  leading spaces and   multiple   gaps",
    "Numbers: 0 1 42 1234 999999 3.14159",
    "snake_case CamelCase kebab-case SCREAMING_CASE",
    "Contractions: I'm you're it's we've they'll don't can't I'd",
    "Tabs\tand\nnewlines\r\nand mixed\t\twhitespace",
    "Punctuation!!! ??? ... ,,, ;;; ::: ()[]{}<>",
    "Unicode: café résumé naïve Zürich — déjà vu",
    "Accents NFC/NFD: e\u{0301} vs \u{00e9}",
    "Emoji: 🚀🔥✨ and CJK: 你好世界 こんにちは 안녕하세요",
    "Code: fn main() { let x: u32 = 0xFF; println!(\"{x}\"); }",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
     <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "Tool tokens: <tool_call>{}</tool_call> <|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>",
    "Mix <|endoftext|> and text and <|object_ref_start|>ref<|object_ref_end|>",
    "a", "ab", "abc", " ", "  ", "\n", "the", " the", "the ",
    "antidisestablishmentarianism supercalifragilisticexpialidocious",
];

#[test]
fn gguf_tokenizer_matches_sidecar() {
    let (Ok(gguf_path), Ok(tok_path)) = (
        std::env::var("INFERNIX_TEST_GGUF"),
        std::env::var("INFERNIX_TEST_TOKJSON"),
    ) else {
        eprintln!("SKIP: set INFERNIX_TEST_GGUF and INFERNIX_TEST_TOKJSON to run parity test");
        return;
    };

    let gguf = GgufReader::open(&gguf_path).expect("open gguf");
    let from_gguf = TokenizerWrapper::from_gguf(&gguf).expect("build tokenizer from gguf");
    let oracle = TokenizerWrapper::from_file(&tok_path).expect("load sidecar tokenizer");

    eprintln!(
        "vocab: gguf={} oracle={}",
        from_gguf.vocab_size(),
        oracle.vocab_size()
    );

    let mut failures = 0usize;
    for (add_special, label) in [(false, "no-special"), (true, "with-special")] {
        for &case in CASES {
            let a = from_gguf.encode(case, add_special).expect("encode gguf");
            let b = oracle.encode(case, add_special).expect("encode oracle");
            if a != b {
                failures += 1;
                eprintln!("MISMATCH [{label}] {case:?}\n   gguf  = {a:?}\n   oracle= {b:?}");
            }
        }
    }

    assert_eq!(failures, 0, "{failures} encode mismatches vs sidecar oracle");
    eprintln!(
        "PARITY OK: {} cases x2 modes all match",
        CASES.len()
    );
}
