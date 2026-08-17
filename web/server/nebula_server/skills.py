"""Agent skills registry.

Implements the SKILL.md pattern with progressive disclosure:
  - The skills index is a one-line description per skill (cheap — always
    included in the model context).
  - A skill's full SKILL.md body is injected ONLY when the user's message
    matches its trigger keywords, so context stays lean and skills stay
    readable.

Skills live in `web/server/skills/<name>/SKILL.md`. The frontmatter is a
simplified `---` block:

    ---
    name: sandbox
    description: run commands and manage files in the sandbox container
    triggers: [terminal, file, command, run, script, write file, check]
    ---
    # body...

The body is the full SKILL.md content (progressive disclosure payload).
"""

from __future__ import annotations

from pathlib import Path

from . import config

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"
_MAX_INDEX_DESC = 200


def _parse_skill(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    meta: dict = {"name": path.parent.name, "triggers": []}
    body = text
    if text.lstrip().startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm = parts[1]
            body = parts[2].lstrip("\n")
            for line in fm.splitlines():
                if ":" not in line:
                    continue
                key, _, value = line.partition(":")
                key = key.strip().lower()
                value = value.strip()
                if key == "name":
                    meta["name"] = value
                elif key == "description":
                    meta["description"] = value
                elif key == "triggers":
                    raw = value.strip().strip("[]").strip()
                    if raw.startswith("["):
                        raw = raw[1:]
                    if raw.endswith("]"):
                        raw = raw[:-1]
                    meta["triggers"] = [t.strip().strip("'\"") for t in raw.split(",") if t.strip()]
    desc = str(meta.get("description") or "")
    if not desc:
        # Fall back to the first non-heading line.
        first = next((l for l in body.splitlines() if l.strip() and not l.startswith("#")), "")
        desc = first
    meta["description"] = desc[:_MAX_INDEX_DESC]
    return {"name": meta["name"], "description": desc, "triggers": meta["triggers"], "body": body}


def list_skills() -> list[dict]:
    out = []
    if not SKILLS_DIR.is_dir():
        return out
    for skill_dir in sorted(SKILLS_DIR.iterdir()):
        md = skill_dir / "SKILL.md"
        if md.is_file():
            parsed = _parse_skill(md)
            if parsed:
                out.append(parsed)
    return out


def _matched_skills(message: str, skills: list[dict]) -> list[dict]:
    if not message:
        return []
    low = message.lower()
    hits = []
    for s in skills:
        for t in s.get("triggers") or []:
            if t.lower() in low:
                hits.append(s)
                break
    return hits


def build_skill_hint(message: str) -> str:
    """Return a system-prompt fragment: skill index + bodies of matches.

    Index is always present (cheap); matched skill bodies are injected only
    when triggered (progressive disclosure).
    """
    skills = list_skills()
    if not skills:
        return ""
    lines = ["You have the following skills available:"]
    for s in skills:
        lines.append(f"- {s['name']}: {s['description']}")
    matches = _matched_skills(message or "", skills)
    for m in matches:
        lines.append("")
        lines.append(f"=== SKILL: {m['name']} ===")
        lines.append(m["body"])
    return "\n".join(lines)
