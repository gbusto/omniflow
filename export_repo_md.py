"""Export selected repository files into a single Markdown document.

Produces sections like:

# File: path/to/file.py

```py
<code>
```

Skips heavy/unnecessary paths by default (e.g., tests, caches, REPOS models).

Usage:
  python -m omniflow.export_repo_md --root .. --out repo_bundle.md \
      --include README.md omniflow/*.py scripts/*.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import fnmatch
from typing import Iterable

DEFAULT_SKIP = {
    ".git",
    ".gitignore",
    ".pytest_cache",
    "__pycache__",
    ".venv",
    "REPOS",
    "MODELS",
    "MODELS_OUT",
    "OUT",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.glb",
    "*.bin",
    "*.pt",
    "*.onnx",
    "*.npz",
    "*.npy",
    "*.zip",
    "*.tar",
    "*.gz",
}


def load_gitignore_patterns(root: Path) -> set[str]:
    patterns: set[str] = set()
    for rel in [".gitignore"]:
        fp = (root / rel)
        if not fp.exists():
            continue
        try:
            for line in fp.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Normalize: add recursive variants so Path.match can catch them
                p = line
                if p.endswith("/"):
                    p = p[:-1]
                patterns.add(p)
                patterns.add(f"**/{p}")
                patterns.add(f"**/{p}/**")
        except Exception:
            continue
    return patterns


def should_skip(path: Path, skip_globs: set[str]) -> bool:
    parts = set(path.parts)
    # Fast directory-name checks
    if parts & {".git", "__pycache__", "node_modules", ".venv", ".pytest_cache"}:
        return True
    for pattern in skip_globs:
        # Try pathlib-style match first
        if path.match(pattern):
            return True
        # Fallback to fnmatch on POSIX-like string
        if fnmatch.fnmatch(str(path), pattern):
            return True
    # If pattern is a bare name, check membership in path parts
    if "/" not in pattern and "*" not in pattern and pattern in parts:
        return True
    # skip tests by default
    if any(p in {"tests", "test"} for p in parts):
        return True
    return False


def _normalize_patterns(patterns: set[str]) -> set[str]:
    expanded: set[str] = set()
    for p in patterns:
        q = p[:-1] if p.endswith("/") else p
        expanded.add(q)
        # Recursive variants to match at any depth
        expanded.add(f"**/{q}")
        expanded.add(f"**/{q}/**")
    return expanded


def iter_paths(root: Path, includes: list[str] | None, skip_globs: set[str]) -> Iterable[Path]:
    skip_globs = _normalize_patterns(skip_globs)
    if includes:
        for inc in includes:
            for p in root.glob(inc):
                if p.is_file() and not should_skip(p, skip_globs):
                    yield p
    else:
        for p in root.rglob("*"):
            if p.is_file() and not should_skip(p, skip_globs):
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(Path(__file__).resolve().parents[1]), help="Repository root")
    ap.add_argument("--out", type=str, required=True, help="Output markdown path")
    ap.add_argument("--include", nargs="*", default=None, help="Glob patterns relative to root to include (default: scan all)")
    ap.add_argument("--skip", nargs="*", default=[], help="Additional glob patterns to skip")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_path = Path(args.out).resolve()
    skip_globs = set(DEFAULT_SKIP) | set(args.skip) | load_gitignore_patterns(root)

    files = list(iter_paths(root, args.include, skip_globs))
    files.sort()

    blocks: list[str] = []
    for fp in files:
        rel = fp.relative_to(root)
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # pick code fence language based on suffix
        ext = fp.suffix.lower()
        lang = ""
        if ext in {".py"}:
            lang = "py"
        elif ext in {".md"}:
            lang = "md"
        elif ext in {".sh"}:
            lang = "bash"
        else:
            lang = ""
        blocks.append(f"# File: {rel}\n\n```{lang}\n{text}\n```\n\n---\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks), encoding="utf-8")
    print(f"Wrote {len(files)} files to {out_path}")


if __name__ == "__main__":
    main()


