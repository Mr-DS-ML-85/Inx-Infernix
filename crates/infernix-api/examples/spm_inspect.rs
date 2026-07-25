use infernix_model::{GgufReader, TokenizerWrapper};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(||
        "/home/irfan/.infernix/models/TheBloke__TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q2_K.gguf".into());
    let gguf = GgufReader::open(&path)?;
    let tk = TokenizerWrapper::from_gguf(&gguf)?;
    println!("vocab_size={}, bos={:?}, eos={:?}",
        tk.vocab_size(), tk.bos_token_id(), tk.eos_token_id());
    for s in ["Hello", "The capital of France is", " Paris", "Once upon"] {
        let ids = tk.encode(s, false)?;
        let dec = tk.decode(&ids)?;
        println!("encode({:?}) -> {:?}", s, ids);
        println!("  decode -> {:?}", dec);
    }
    Ok(())
}
