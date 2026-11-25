from collections import Counter

def render_tree(tree: dict[str, int], depth: int = 2) -> str:
    """Collapse deep folders into 'src/app/ (40 files)'."""
    counts = Counter()
    for p in tree:
        parts = p.split("/")
        counts["/".join(parts[:depth]) + ("/" if len(parts) > depth else "")] += 1
    return "\n".join(f"{k} ({n} files)" if k.endswith("/") else k for k, n in sorted(counts.items()))

def render_context(r, max_chars: int = 8000) -> tuple[str, dict[str, str]]:
    candidates = [                                   # priority order: what's cut last is least valuable
        ("README", (r.readme or "(none)")[:4000]),
        ("DEPENDENCIES", ", ".join(sorted(r.dependencies))[:1500] or "(none found)"),
        ("FILE TREE", render_tree(r.tree)),
        *[(f"MANIFEST {p}", t[:1500]) for p, t in r.manifests.items()],
        *[(f"OUTLINE {p}", t[:600]) for p, t in r.outlines.items()],
        ("RECENT COMMITS", "\n".join(c["message"] for c in r.recent_commits[:10])),
    ]
    sections, used = {}, 0
    for label, body in candidates:
        room = max_chars - used - len(label) - 10    # 10 = the "=== ... ===" wrapper characters
        if room <= 0:
            break
        sections[label] = body[:room]
        used += len(label) + len(sections[label]) + 10
    text = "".join(f"=== {k} ===\n{v}\n" for k, v in sections.items())
    return text, sections