---
name: Never delete content when rewriting files
description: Preserve all existing sections when rewriting files - user caught deleted README sections TWICE
type: feedback
---

When rewriting a file (especially README.md), NEVER delete existing sections. Always preserve the full original content and only add new sections.

**Why:** The user caught me deleting important sections from README.md TWICE:
1. First time: deleted Serve Options, Configuration sections, VRAM savings table, OLLM auto-detect, TurboQuant+Stackable combined section
2. Second time: same sections deleted again when I rewrote the README to add new features

These are critical documentation sections the user cares deeply about. The user reads documentation very carefully and will catch any missing content.

**How to apply:**
- Before rewriting any file, read it fully and ensure every section is preserved
- Use Edit (not Write) when modifying existing files to avoid accidental deletions
- If using Write for a full rewrite, the new content MUST include everything from the original
- After rewriting, do a side-by-side comparison to verify nothing was lost
- The user will audit the result — assume they will check every section
