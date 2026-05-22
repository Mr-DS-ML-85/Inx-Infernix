---
name: No GUI - CLI only
description: User removed PySide6 GUI, wants everything CLI-based
type: feedback
---

Remove the GUI (PySide6 desktop app) entirely. Everything must be CLI-based.

**Why:** User explicitly said to remove GUI. The `infernix/gui/` directory was deleted, PySide6 dependency removed from pyproject.toml, `infernix-gui` entry point removed.

**How to apply:**
- Do NOT add GUI code or PySide6 dependencies
- All user interaction via CLI commands (`infernix serve`, `infernix run`, etc.)
- API server is the programmatic interface, CLI is the human interface
