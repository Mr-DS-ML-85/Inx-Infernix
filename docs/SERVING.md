[← README](../README.md)

# Serving for agents (OpenAI-compatible)

## 🤖 Serving for agents (OpenAI-compatible)

`inx serve` is meant to sit behind coding agents (opencode, Cline, Claude-Code-style
harnesses) as well as chat clients:

- **Chat templates** are the model's own Jinja, rendered in Rust. `tojson` matches HF /
  Python byte for byte (insertion-ordered keys, `", "` / `": "`), so tool schemas reach
  the model in the layout it was trained on.
- **Tokenizers** use llama.cpp's full `tokenizer.ggml.pre` → split-regex table; an unknown
  name is a loud warning, never a silent GPT-2 fallback. (Qwen3.5 / Ornith declare
  `qwen35`; the fallback once split `list_dir` into `list`,`_`,`dir`, and the model wrote
  tool names like `list_Dir`.)
- **Tool calls**: Hermes `<tool_call>{json}` and Qwen3-Coder XML (`<function=..>
  <parameter=..>`), streamed as OpenAI `tool_calls`, parallel calls included;
  `reasoning_content` is split from `content`.
- **Prefix cache**: each turn reuses the previous turn's KV and recurrent state (message
  checkpoints for hybrid models). `usage.prompt_tokens_details.cached_tokens` reports the
  reuse; `stream_options.include_usage` adds a usage chunk to streams.
- **Concurrent requests** (`--parallel N --paged-kv`, llama-server `-np`): each request
  gets its own paged KV slot, requests join and leave between steps (continuous
  batching), and every decoding one advances in one batched pass over the weights. A new
  prompt is prefilled in chunks (`--parallel-prefill-chunk`, default 256 tokens)
  interleaved with the decode steps, so running streams keep flowing. Measured on an
  RTX 4060 with Qwen2.5-0.5B, a stream decoding while a 1,200-token prompt arrived stalled
  for at most 33 ms (172 ms unchunked); the new request's first token came at 0.20 s
  (0.17 s unchunked). Outputs are identical either way. Needs the generic layer stack
  (not yet the hybrid Qwen3.5 forward).
- **Images**: start with `--mmproj <projector.gguf>` and send OpenAI content parts
  `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` (several per
  message, earlier turns' images included). Only base64 data URIs: the server does not fetch
  URLs. Qwen3.5 / 3.6 / 3.8-family projectors (`qwen3vl_merger`); Ornith-35B answers the
  llama.cpp test newspaper correctly on GPU and CPU.
- **API key**: `--api-key KEY` requires `Authorization: Bearer KEY` (or `x-api-key`) on every
  route but `/health`.
- `max_completion_tokens` and `max_tokens` are both accepted; `chat_template_kwargs`
  (e.g. `{"enable_thinking": false}`) and `reasoning_effort` reach the template.
- **Speculation** (`--spec-type draft-mtp,ngram-simple`) works for sampling requests and
  pays most where agents spend their output: reproducing code they were shown.
- `INFERNIX_DEBUG_PROMPT=<file>` appends every rendered prompt to a file.

Measured with an opencode-shaped harness (8K tokens of tool definitions, real file tools):
8 steps with 0 malformed calls and 90–98% of each turn's prompt from the cache (first token
in 0.5–3.5 s instead of ~38 s); a fact from the system prompt recalled at 35K and 70K
tokens.
