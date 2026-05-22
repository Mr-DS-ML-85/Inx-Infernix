---
name: Graphify knowledge graph built for Infernix
description: Knowledge graph of Infernix codebase exists at graphify-out/ — 1106 nodes, 2034 edges, 62 communities, with HTML viz
type: project
---

A graphify knowledge graph was built for the Infernix project on 2026-05-17.

**Results:**
- 1106 nodes, 2034 edges, 62 communities
- AST extraction: 1072 nodes from 78 Python files
- Semantic extraction: 40 nodes from 6 markdown docs
- Token reduction: 5.8x fewer tokens per query vs naive full-text
- HTML visualization at `graphify-out/graph.html`
- Graph data at `graphify-out/graph.json`
- Audit report at `graphify-out/GRAPH_REPORT.md`

**God nodes (highest connectivity):** InfernixEngine, RequestContext, ModelSpec, InfernixConfig, EngineBuilder, MoEStackableCompressor, TokenOutput, MultimodalRegistry

**Why:** User wanted to understand the full architecture and relationships in the codebase.

**How to apply:** The graph exists at `graphify-out/` and can be queried with `/graphify query`, `/graphify path`, `/graphify explain`. Use it for architecture questions rather than re-reading all source files.
