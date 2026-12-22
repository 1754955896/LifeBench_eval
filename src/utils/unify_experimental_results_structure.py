#!/usr/bin/env python3
"""Normalize the directory layout of `experimental_results/`.

Rules
-----
1. Every experiment is a flat directory under `experimental_results/<name>/`.
   If an experiment directory contains exactly one nested directory that holds
   the result files (e.g. the locomo-cutoff runs), the files are moved up.
2. The experiment root only keeps the canonical result files:
       eval_results.json, answer_results.json, search_results.json,
       add_latency.json, search_latency.json
   Everything else (checkpoint, report, sqlite history, logs, tracker, backups,
   token stats) is moved into `<experiment>/auxiliary/` preserved as-is.

The script is non-destructive (moves only) and idempotent.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

CANONICAL_FILES = {
    "eval_results.json",
    "answer_results.json",
    "search_results.json",
    "add_latency.json",
    "search_latency.json",
}
AUX_DIRNAME = "auxiliary"


def is_result_dir(path: Path) -> bool:
    return path.is_dir() and (path / "eval_results.json").exists()


def flatten_nested(exp_dir: Path, dry_run: bool) -> list[str]:
    """Move files out of a single nested run directory into exp_dir."""
    actions: list[str] = []
    subdirs = [p for p in exp_dir.iterdir() if p.is_dir() and p.name != AUX_DIRNAME]
    if len(subdirs) != 1:
        return actions
    inner = subdirs[0]
    if not is_result_dir(inner):
        return actions
    # Only flatten when the outer dir has no result files of its own.
    if is_result_dir(exp_dir) and any((exp_dir / f).exists() for f in CANONICAL_FILES):
        return actions
    for item in sorted(inner.iterdir()):
        dest = exp_dir / item.name
        if dest.exists():
            print(f"  ! skip (exists): {dest}", file=sys.stderr)
            continue
        actions.append(f"flatten {inner.name}/{item.name} -> {item.name}")
        if not dry_run:
            shutil.move(str(item), str(dest))
    if not dry_run:
        try:
            inner.rmdir()
        except OSError:
            pass
    return actions


def move_extras(exp_dir: Path, dry_run: bool) -> list[str]:
    """Move non-canonical files/dirs into exp_dir/auxiliary/."""
    actions: list[str] = []
    for item in sorted(exp_dir.iterdir()):
        if item.name == AUX_DIRNAME:
            continue
        if item.is_file() and item.name in CANONICAL_FILES:
            continue
        dest = exp_dir / AUX_DIRNAME / item.name
        if dest.exists():
            print(f"  ! skip (exists): {dest}", file=sys.stderr)
            continue
        actions.append(f"move {item.name} -> {AUX_DIRNAME}/{item.name}")
        if not dry_run:
            aux = exp_dir / AUX_DIRNAME
            aux.mkdir(exist_ok=True)
            shutil.move(str(item), str(dest))
    return actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "experimental_results",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root: Path = args.root
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    total = 0
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        actions = flatten_nested(exp_dir, args.dry_run)
        if is_result_dir(exp_dir):
            actions += move_extras(exp_dir, args.dry_run)
        if actions:
            print(f"[{exp_dir.name}]")
            for a in actions:
                print(f"  {a}")
            total += len(actions)
    print(f"\n{'Would apply' if args.dry_run else 'Applied'} {total} changes.")


if __name__ == "__main__":
    main()
