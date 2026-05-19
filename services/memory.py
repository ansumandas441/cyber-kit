"""Persistent memory system for the voice agent.

Stores durable facts, user preferences, and references as markdown files
with YAML frontmatter. Memories survive across sessions and are loaded
into the LLM context at startup.

Layout:
  memory/
    MEMORY.md          -- index (one-line pointers, loaded at startup)
    user-role.md       -- individual memory files
    project-xyz.md
    ...
"""

import os
import re
import time
from pathlib import Path

from loguru import logger

MEMORY_DIR = Path(__file__).parent.parent / "memory"
INDEX_FILE = MEMORY_DIR / "MEMORY.md"
MAX_INDEX_LINES = 100


def _ensure_dir():
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_]+", "-", slug).strip("-")
    return slug[:60]


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Parse YAML-like frontmatter from a memory file."""
    if not content.startswith("---"):
        return {}, content

    end = content.find("---", 3)
    if end == -1:
        return {}, content

    fm_text = content[3:end].strip()
    body = content[end + 3:].strip()

    meta = {}
    for line in fm_text.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            meta[key.strip()] = val.strip()

    return meta, body


def list_memories() -> list[dict]:
    """List all memory files with their metadata."""
    _ensure_dir()
    memories = []

    for f in sorted(MEMORY_DIR.glob("*.md")):
        if f.name == "MEMORY.md":
            continue
        try:
            content = f.read_text()
            meta, body = _parse_frontmatter(content)
            memories.append({
                "name": meta.get("name", f.stem),
                "type": meta.get("type", "unknown"),
                "description": meta.get("description", ""),
                "file": f.name,
                "preview": body[:200] if body else "",
            })
        except Exception as e:
            logger.warning(f"Failed to read memory {f}: {e}")

    return memories


def search_memories(query: str) -> list[dict]:
    """Search memories by keyword matching against name, description, and body."""
    query_lower = query.lower()
    results = []

    for mem in list_memories():
        score = 0
        if query_lower in mem["name"].lower():
            score += 3
        if query_lower in mem["description"].lower():
            score += 2
        if query_lower in mem["preview"].lower():
            score += 1

        if score > 0:
            results.append({**mem, "relevance": score})

    results.sort(key=lambda x: x["relevance"], reverse=True)
    return results[:10]


def read_memory(name: str) -> dict:
    """Read a specific memory file by name slug."""
    _ensure_dir()
    slug = _slugify(name)

    for f in MEMORY_DIR.glob("*.md"):
        if f.name == "MEMORY.md":
            continue
        content = f.read_text()
        meta, body = _parse_frontmatter(content)
        if meta.get("name") == slug or f.stem == slug:
            return {
                "name": meta.get("name", f.stem),
                "type": meta.get("type", "unknown"),
                "description": meta.get("description", ""),
                "content": body,
            }

    return {"error": f"Memory '{name}' not found"}


def save_memory(name: str, memory_type: str, description: str, content: str) -> dict:
    """Save or update a memory file and update the index."""
    _ensure_dir()
    slug = _slugify(name)
    filepath = MEMORY_DIR / f"{slug}.md"

    file_content = f"""---
name: {slug}
description: {description}
type: {memory_type}
updated: {time.strftime('%Y-%m-%d')}
---

{content}
"""

    filepath.write_text(file_content)
    _update_index()

    logger.info(f"Memory saved: {slug} ({memory_type})")
    return {"status": "saved", "name": slug, "file": filepath.name}


def delete_memory(name: str) -> dict:
    """Delete a memory file and update the index."""
    _ensure_dir()
    slug = _slugify(name)

    for f in MEMORY_DIR.glob("*.md"):
        if f.name == "MEMORY.md":
            continue
        content = f.read_text()
        meta, _ = _parse_frontmatter(content)
        if meta.get("name") == slug or f.stem == slug:
            f.unlink()
            _update_index()
            logger.info(f"Memory deleted: {slug}")
            return {"status": "deleted", "name": slug}

    return {"error": f"Memory '{name}' not found"}


def _update_index():
    """Rebuild the MEMORY.md index from all memory files."""
    _ensure_dir()
    memories = list_memories()

    lines = ["# Memory Index", ""]
    for mem in memories[:MAX_INDEX_LINES]:
        lines.append(f"- [{mem['name']}]({mem['file']}) ({mem['type']}) — {mem['description']}")

    INDEX_FILE.write_text("\n".join(lines) + "\n")


def load_memory_context() -> str:
    """Load all memories into a string for the system prompt.

    Returns a concise summary of all stored memories that gets prepended
    to the LLM context so the agent is aware of past sessions.
    """
    memories = list_memories()
    if not memories:
        return ""

    sections = []
    sections.append("You have the following memories from previous sessions:")

    by_type: dict[str, list[dict]] = {}
    for mem in memories:
        by_type.setdefault(mem["type"], []).append(mem)

    for mtype, mems in by_type.items():
        sections.append(f"\n[{mtype.upper()}]")
        for mem in mems:
            preview = mem["preview"].replace("\n", " ").strip()
            if preview:
                sections.append(f"- {mem['name']}: {preview}")
            else:
                sections.append(f"- {mem['name']}: {mem['description']}")

    sections.append(
        "\nUse save_memory to store new facts, preferences, or references. "
        "Use recall_memories to search for specific information."
    )

    return "\n".join(sections)
