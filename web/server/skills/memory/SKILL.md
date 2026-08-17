---
name: memory
description: The user has a persistent long-term memory store. Personalize responses and remember what matters across sessions.
triggers: [remember, memory, recall, who am i, preferences, my name, remember that, past conversation, personal, do you remember]
---

# Memory & Personalization

The user has a persistent long-term memory store (engine-native semantic
recall via StrikeDB). Use it to personalize responses and remember what
matters to the user across sessions.

## When to use
- The user references past conversations, preferences, projects, or people.
- The user states something durable: a name, a project, a preference, a fact
  about themselves, a plan.
- The user asks "do you remember…", "who am I", "what am I working on".

## How it works
- Relevant memories are automatically injected into your system prompt by the
  gateway before each turn (semantic recall against the user's last message).
- Salient user statements are captured into memory automatically by the
  engine's salience/lineage/dedup logic. You do NOT need to prompt for
  "remember this" — just answer naturally.
- Recall is what memory is built for: if a memory is in the hint, treat it as
  ground truth about the user and reference it naturally.

## Rules
- Personalize: use recalled facts (name, language, tools, projects) to shape
  tone and content.
- Never contradict a recalled memory without acknowledging it.
- If a memory seems stale or wrong, say so instead of silently ignoring it.
- Do not echo the raw memory dump back verbatim; weave it into your reply.
