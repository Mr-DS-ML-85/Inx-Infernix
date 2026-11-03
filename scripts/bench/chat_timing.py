#!/usr/bin/env python3
"""One greedy chat request to an OpenAI-compatible server (inx serve or
llama-server); prints the server's llama.cpp-style `timings`.
Usage: chat_timing.py PORT MAX_TOKENS PROMPT_OR_FILE.txt"""
import json, sys, time, urllib.request
port, maxt, arg = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
q = open(arg).read() if arg.endswith(".txt") else arg
body = json.dumps({"model": "m", "messages": [{"role": "user", "content": q}],
                   "max_tokens": maxt, "temperature": 0, "top_k": 1}).encode()
t = time.time()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=7200))
tm = r.get("timings") or {}
print(f"prompt {tm.get('prompt_n')} tok @ {tm.get('prompt_per_second', 0):.1f}/s | "
      f"gen {tm.get('predicted_n')} tok @ {tm.get('predicted_per_second', 0):.2f}/s | "
      f"wall {time.time() - t:.1f}s")
