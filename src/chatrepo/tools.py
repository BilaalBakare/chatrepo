"""Read-only tools that let a model explore one repository snapshot.

make_tools(report, root) returns six tools. Design rules:
  * a path is served only if it is an exact key in report.tree (the allowlist);
  * every result is capped, and tells the model what to call next;
  * tools never raise: problems come back as strings that start with "Error:";
  * every successful result starts with a [label] line, for the evidence ledger.
"""
import difflib
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

from langchain.tools import tool

from chatrepo.inspector import build_outline
from chatrepo.models import RepoReport

# ---- limits (tune these from your LangSmith traces) --------------------------
LIST_LIMIT = 60            # files listed before switching to a folder summary
IMPORT_LIMIT = 30          # entries per import list
DEPENDENCY_LIMIT = 60
OUTLINE_CHARS = 3_000
READ_MAX_LINES = 80
READ_MAX_CHARS = 3_000
LINE_CHARS = 300           # minified files have enormous lines
GREP_MAX_HITS = 20
GREP_PER_FILE = 3
GREP_LINE_CHARS = 160

# ---- helpers (module level, so they can be tested alone) ---------------------
def clean_path(raw: str) -> str:
    """Undo common model sloppiness: whitespace, quotes or backticks, a leading './' or '/'.

    Nothing else is normalised. The result is only ever used as a key into the tree.
    """
    p = raw.strip().strip("`'\"")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def suggest(path: str, paths) -> str:
    """Hint for the model after a bad path: same file name elsewhere, or the closest real paths."""
    name = PurePosixPath(path).name
    same_name = [p for p in paths if PurePosixPath(p).name == name] if name else []
    close = difflib.get_close_matches(path, list(paths), n=3, cutoff=0.5)
    options = list(dict.fromkeys(same_name[:3] + close))[:3]
    if options:
        return f" Did you mean: {', '.join(options)}?"
    return " Use list_files or grep to find valid paths."


def cap_lines(lines: list[str], max_chars: int) -> tuple[list[str], int]:
    """Keep whole lines until the character budget runs out. Returns (kept, number omitted)."""
    kept, used = [], 0
    for line in lines:
        if kept and used + len(line) + 1 > max_chars:
            break
        kept.append(line)
        used += len(line) + 1
    return kept, len(lines) - len(kept)

# ---- the factory ---------------------------------------------------------------
def make_tools(report: RepoReport, root: Path) -> list:
    """Build the tools for one repository. `root` is the folder holding its files."""
    root = Path(root).resolve()
    tree = report.tree

    @lru_cache(maxsize=256)
    def lines_of(path: str) -> tuple[str, ...] | None:
        """Lines of an allowed file, or None if it is binary or unreadable. Call only after the tree check."""
        full = (root / path).resolve()
        if not full.is_relative_to(root) or not full.is_file():     # defence in depth
            return None
        data = full.read_bytes()
        if b"\0" in data[:4096]:
            return None
        return tuple(data.decode("utf-8", errors="replace").splitlines())

    def bad_path(path: str) -> str:
        return f"Error: '{path}' is not a file in this repository.{suggest(path, tree)}"

    @tool
    def list_files(prefix: str = "", suffix: str = "") -> str:
        """List files in the repository, optionally only those whose path starts with `prefix`
        (e.g. 'src/api/') and ends with `suffix` (e.g. '.py').
        Use this to learn what exists and where. If there are many matches you get a summary of
        sub-folders with file counts instead; call again with a longer prefix to drill down."""
        prefix = clean_path(prefix)
        matches = sorted(p for p in tree if p.startswith(prefix) and p.endswith(suffix))
        label = f"[files:{prefix or '/'}]"
        if not matches:
            return f"{label}\nNo files match. Try a shorter prefix, or call list_files with no arguments."
        total = len(matches)
        if total <= LIST_LIMIT:
            body = "\n".join(f"{p} ({tree[p]} bytes)" for p in matches)
            return f"{label}\n{total} files\n{body}"
        groups = Counter()
        for p in matches:
            head = p[len(prefix):].lstrip("/").split("/", 1)
            groups[head[0] + "/" if len(head) > 1 else head[0]] += 1
        shown = sorted(groups.items())[:LIST_LIMIT]
        body = "\n".join(f"{name} ({n} files)" if name.endswith("/") else name for name, n in shown)
        return (f"{label}\n{total} files match, so this is a summary of what is directly under the prefix. "
                f"Call again with a longer prefix to see inside a folder.\n{body}")

    @tool
    def get_imports(path: str) -> str:
        """Show which repository files a Python file imports, and which files import it.
        Use this to understand how parts connect or what would be affected by a change.
        Covers Python files only, and only imports that resolve to files inside this repository."""
        path = clean_path(path)
        if path not in tree:
            return bad_path(path)
        if not path.endswith(".py"):
            return (f"[imports:{path}]\nThe import graph only covers Python files, so nothing is known "
                    f"about this file's imports. Use read_file or grep instead.")
        imports = sorted({b for a, b in report.edges if a == path})
        importers = sorted({a for a, b in report.edges if b == path})

        def fmt(items: list[str]) -> str:
            if not items:
                return "(none found)"
            extra = f"\n  (+{len(items) - IMPORT_LIMIT} more)" if len(items) > IMPORT_LIMIT else ""
            return "\n  ".join(items[:IMPORT_LIMIT]) + extra

        return (f"[imports:{path}]\nimports ({len(imports)}):\n  {fmt(imports)}\n"
                f"imported by ({len(importers)}):\n  {fmt(importers)}\n"
                f"(Dynamic imports and imports of external packages are not listed.)")

    @tool
    def get_outline(path: str) -> str:
        """List the classes and functions defined in a Python file, with line numbers and the first
        line of each docstring. Cheaper than read_file: use it first to see what a file contains,
        then read_file for the lines that matter. Python files only."""
        path = clean_path(path)
        if path not in tree:
            return bad_path(path)
        outline = report.outlines.get(path)
        if outline is None and path.endswith(".py"):
            lines = lines_of(path)
            if lines is None:
                return f"Error: '{path}' is binary or unreadable."
            outline = build_outline("\n".join(lines))
        if not outline:
            return (f"[outline:{path}]\nNo outline available (outlines exist only for Python files with "
                    f"classes or functions). Use read_file.")
        kept, omitted = cap_lines(outline.splitlines(), OUTLINE_CHARS)
        more = f"\n(+{omitted} more definitions not shown; use read_file or grep)" if omitted else ""
        return f"[outline:{path}]\n" + "\n".join(kept) + more

    @tool
    def get_dependencies(contains: str = "") -> str:
        """List the libraries the project depends on, with version requirements, as parsed from
        requirements.txt, pyproject.toml and package.json. Pass `contains` to filter by name
        (e.g. 'sql'). It does not say which manifest a dependency came from; use read_file on the
        manifest if that matters."""
        deps = report.dependencies
        if not deps:
            return ("[dependencies]\nNo dependencies were parsed (supported manifests: requirements.txt, "
                    "pyproject.toml, package.json). Try read_file on a manifest.")
        needle = contains.strip().lower()
        items = sorted((n, v) for n, v in deps.items() if needle in n.lower())
        if not items:
            return f"[dependencies]\nNo dependency name contains '{contains}'. {len(deps)} dependencies exist in total."
        lines = [f"{n} {v or ''}".strip() for n, v in items[:DEPENDENCY_LIMIT]]
        more = f"\n(+{len(items) - DEPENDENCY_LIMIT} more; filter with `contains`)" if len(items) > DEPENDENCY_LIMIT else ""
        return f"[dependencies]\n{len(items)} found\n" + "\n".join(lines) + more

    @tool
    def grep(text: str, path_prefix: str = "") -> str:
        """Case-insensitive search for a literal string (not a regex) across repository files.
        Returns 'path:line: content'. Start here when you do not know where something lives
        (a function name, an error message, a setting). Restrict with `path_prefix` (e.g. 'src/').
        Then use read_file on the interesting lines."""
        needle = text.strip().lower()
        if not needle:
            return "Error: give a non-empty search string."
        prefix = clean_path(path_prefix)
        shown, total_hits, files_hit = [], 0, 0
        for path in sorted(tree):
            if not path.startswith(prefix):
                continue
            lines = lines_of(path)
            if lines is None:
                continue
            hits = [(n, ln) for n, ln in enumerate(lines, 1) if needle in ln.lower()]
            if not hits:
                continue
            files_hit += 1
            total_hits += len(hits)
            for n, ln in hits[:GREP_PER_FILE]:
                if len(shown) < GREP_MAX_HITS:
                    shown.append(f"{path}:{n}: {ln.strip()[:GREP_LINE_CHARS]}")
        if not shown:
            return f"[grep:{text.strip()}]\nNo matches. Try a shorter or different term."
        omitted = total_hits - len(shown)
        more = (f"\n(+{omitted} more matches across {files_hit} files not shown; "
                f"use a more specific term or path_prefix)") if omitted else ""
        return f"[grep:{text.strip()}]\n" + "\n".join(shown) + more

    @tool
    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Read lines start..end (1-based, inclusive) of one repository file and return them with
        line numbers. Use it after grep or get_outline has told you which file and lines matter.
        At most about 80 lines are returned per call; the result says how to continue."""
        path = clean_path(path)
        if path not in tree:
            return bad_path(path)
        lines = lines_of(path)
        if lines is None:
            return f"Error: '{path}' is binary or unreadable."
        total = len(lines)
        if total == 0:
            return f"[file:{path}]\nThe file is empty."
        if start < 1 or start > total:
            return f"Error: start must be between 1 and {total} for this file."
        if end is not None and end < start:
            return "Error: end must not be smaller than start."
        stop = min(end if end is not None else total, total, start + READ_MAX_LINES - 1)
        window = [f"{i}: {lines[i - 1][:LINE_CHARS]}" for i in range(start, stop + 1)]
        kept, _ = cap_lines(window, READ_MAX_CHARS)
        last = start + len(kept) - 1
        tail = (f"\n(file has {total} lines; call again with start={last + 1} to continue)"
                if last < total else f"\n(end of file; {total} lines)")
        return f"[file:{path}:{start}-{last}]\n" + "\n".join(kept) + tail

    return [list_files, get_imports, get_outline, get_dependencies, grep, read_file]
    