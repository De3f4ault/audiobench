#!/usr/bin/env python3
"""Trace all emojis across the entire codebase using the `emoji` library.

Usage:
    ./venv/bin/python scripts/trace_emojis.py [--summary] [--category src|tests|scripts|docs]
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import subprocess
import sys

try:
    import emoji
except ImportError:
    print("Error: The 'emoji' package is not installed. Install it via: pip install emoji", file=sys.stderr)
    sys.exit(1)

EXCLUDED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".wav", ".mp3", ".flac", ".ogg", ".m4a",
    ".db", ".sqlite", ".sqlite3", ".lance", ".bin",
    ".tar", ".gz", ".zip", ".7z",
    ".ckpt", ".pt", ".pth", ".onnx", ".npy", ".npz",
    ".parquet", ".pyc", ".so", ".dylib",
}

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache",
    ".idea", ".vscode", "node_modules", "dist", "build",
}


def get_target_files(repo_root: Path) -> list[Path]:
    """Retrieve all candidate text files tracked or untracked in git."""
    try:
        cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
        out = subprocess.check_output(cmd, cwd=repo_root, text=True)
        files = [repo_root / p for p in out.splitlines()]
    except Exception:
        # Fallback to filesystem walk
        files = []
        for root, dirs, filenames in os.walk(repo_root):
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS and not d.endswith(".egg-info")]
            for f in filenames:
                files.append(Path(root) / f)

    valid_files = []
    for p in files:
        if p.is_file() and p.suffix.lower() not in EXCLUDED_EXTENSIONS:
            # Check path components
            if not any(part in EXCLUDED_DIRS for part in p.parts):
                valid_files.append(p)
    return valid_files


def trace_emojis(files: list[Path], repo_root: Path):
    """Scan files using the emoji library and return categorized findings."""
    findings = defaultdict(list)
    emoji_counts = Counter()

    for path in files:
        rel_path = path.relative_to(repo_root).as_posix()
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line_idx, line in enumerate(f, 1):
                    # emoji.emoji_list returns list of dicts: [{'match_start': x, 'match_end': y, 'emoji': '...'}]
                    em_matches = emoji.emoji_list(line)
                    if em_matches:
                        line_emojis = []
                        for m in em_matches:
                            char = m["emoji"]
                            shortcode = emoji.demojize(char)
                            codepoints = "+".join(f"U+{ord(c):04X}" for c in char)
                            line_emojis.append({
                                "char": char,
                                "shortcode": shortcode,
                                "codepoints": codepoints,
                                "start": m["match_start"],
                                "end": m["match_end"],
                            })
                            emoji_counts[char] += 1
                        findings[rel_path].append({
                            "line_num": line_idx,
                            "emojis": line_emojis,
                            "line": line.strip(),
                        })
        except Exception as e:
            continue

    return findings, emoji_counts


def categorize_path(path: str) -> str:
    if path.startswith("src/"):
        return "Source Code (src/)"
    elif path.startswith("tests/"):
        return "Tests (tests/)"
    elif path.startswith(("scripts/", "scratch/")):
        return "Scripts & Scratch"
    elif path.startswith("docs/") or path in ("README.md", "ROADMAP.md", "CHANGELOG.md"):
        return "Documentation & Root Markdown"
    return "Other"


def main():
    parser = argparse.ArgumentParser(description="Trace emojis in codebase using `emoji` library")
    parser.add_argument("--summary", action="store_true", help="Print summary counts only")
    parser.add_argument("--category", choices=["src", "tests", "scripts", "docs", "all"], default="all")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    files = get_target_files(repo_root)
    findings, emoji_counts = trace_emojis(files, repo_root)

    total_occurrences = sum(emoji_counts.values())
    print("=" * 80)
    print(f" EMOJI CODEBASE TRACE (Powered by `emoji` v{emoji.__version__})")
    print(f" Scanned: {len(files)} files | Found: {total_occurrences} emoji instances across {len(findings)} files")
    print("=" * 80)

    # Top emojis
    print("\n[TOP EMOJIS FOUND]")
    for em, count in emoji_counts.most_common(20):
        name = emoji.demojize(em)
        codepoints = "+".join(f"U+{ord(c):04X}" for c in em)
        print(f"  {em}  {name:<30} ({codepoints:<16}): {count:>4} occurrences")

    if args.summary:
        return

    # Group by category
    categorized = defaultdict(dict)
    for path, matches in findings.items():
        cat = categorize_path(path)
        categorized[cat][path] = matches

    cat_order = [
        "Source Code (src/)",
        "Tests (tests/)",
        "Scripts & Scratch",
        "Documentation & Root Markdown",
        "Other",
    ]

    for cat in cat_order:
        cat_matches = categorized.get(cat, {})
        if not cat_matches:
            continue

        if args.category == "src" and not cat.startswith("Source"):
            continue
        if args.category == "tests" and not cat.startswith("Tests"):
            continue
        if args.category == "scripts" and not cat.startswith("Scripts"):
            continue
        if args.category == "docs" and not cat.startswith("Documentation"):
            continue

        cat_instances = sum(len(m) for file_matches in cat_matches.values() for m in file_matches)
        print("\n" + "#" * 80)
        print(f" {cat.upper()} — {len(cat_matches)} files, {cat_instances} lines with emojis")
        print("#" * 80)

        for path in sorted(cat_matches.keys()):
            file_entries = cat_matches[path]
            print(f"\n--- {path} ({len(file_entries)} line{'s' if len(file_entries) > 1 else ''}) ---")
            for entry in file_entries:
                lno = entry["line_num"]
                em_labels = " ".join(f"{item['char']} ({item['shortcode']})" for item in entry["emojis"])
                content = entry["line"]
                if len(content) > 100:
                    content = content[:97] + "..."
                print(f"  Line {lno:>4} | {em_labels}")
                print(f"             {content}")


if __name__ == "__main__":
    main()
