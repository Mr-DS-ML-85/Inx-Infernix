#!/usr/bin/env python3
"""Concurrent greedy completions against an OpenAI-compatible server (inx
serve --parallel N or llama-server -np N). Sends CONCURRENCY requests at once
(distinct prompts), prints each completion's text, and the aggregate
generation throughput (total completion tokens / wall time).
Usage: parallel_load.py PORT CONCURRENCY MAX_TOKENS [--seq] [--ignore-eos]
  --seq: send the same requests one after another (the reference outputs).
  --ignore-eos: every request generates exactly MAX_TOKENS (equal work)."""
import hashlib, json, sys, time, threading, urllib.request

port, conc, maxt = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
seq = "--seq" in sys.argv[4:]
ignore_eos = "--ignore-eos" in sys.argv[4:]
topics = ["the water cycle", "how a bicycle gear works", "why the sky is blue",
          "the rules of chess", "how vaccines train the immune system",
          "the history of the printing press", "how compilers optimize loops",
          "what causes ocean tides"]
prompts = [f"Explain {topics[i % len(topics)]} in a short paragraph." for i in range(conc)]


def one(i, out):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": prompts[i]}],
                       "max_tokens": maxt, "temperature": 0, "top_k": 1,
                       "ignore_eos": ignore_eos}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    msg = r["choices"][0]["message"]
    out[i] = ((msg.get("reasoning_content") or "") + (msg.get("content") or ""),
              r.get("usage", {}).get("completion_tokens", 0))


out = [None] * conc
t = time.time()
if seq:
    for i in range(conc):
        one(i, out)
else:
    th = [threading.Thread(target=one, args=(i, out)) for i in range(conc)]
    for x in th: x.start()
    for x in th: x.join()
wall = time.time() - t
toks = sum(o[1] for o in out)
for i, o in enumerate(out):
    print(f"[{i}] {o[1]} tok md5 {hashlib.md5(o[0].encode()).hexdigest()[:10]}: {o[0][:100]!r}")
print(f"TOTAL {toks} completion tokens in {wall:.2f}s = {toks / wall:.1f} tok/s aggregate "
      f"({'sequential' if seq else f'{conc} concurrent'})")
