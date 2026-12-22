#!/usr/bin/env python3
"""Normalize every `eval_results.json` to the legacy (old-experiment) schema.

Legacy schema (field order preserved):
  top-level: total_questions, correct, accuracy, weighted_score,
             detailed_results, question_type_stats
  detailed : question_id, question, golden_answer, generated_answer,
             question_types, is_correct, weighted_score, point_hits
  qtype    : name, count, correct, accuracy, weighted_score

Changes:
  - drop `metadata` (top-level), `reasoning` and `judge_votes` (per-question)
  - backfill missing top-level `weighted_score` from detailed_results
  - backfill missing `question_type_stats` (and per-type `weighted_score`)

Original files that are modified are backed up to
`<experiment>/auxiliary/eval_results.original.json`.
No judgement values / answers / point_hits are altered.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experimental_results"
AUX = "auxiliary"

DETAIL_KEYS = [
    "question_id",
    "question",
    "golden_answer",
    "generated_answer",
    "question_types",
    "is_correct",
    "weighted_score",
    "point_hits",
]


def build_detailed(det: List[dict]) -> List[dict]:
    return [
        {k: r.get(k) for k in DETAIL_KEYS}
        for r in det
    ]


def compute_weighted_mean(det: List[dict]) -> float | None:
    vals = [r["weighted_score"] for r in det if r.get("weighted_score") is not None]
    return sum(vals) / len(vals) if vals else None


def build_qtype_stats(det: List[dict]) -> Dict[str, dict]:
    stats: Dict[str, dict] = OrderedDict()
    for r in det:
        for t in r.get("question_types") or []:
            st = stats.setdefault(t, {"name": t, "count": 0, "correct": 0,
                                      "_score_sum": 0.0, "_score_n": 0})
            st["count"] += 1
            st["correct"] += int(bool(r.get("is_correct")))
            ws = r.get("weighted_score")
            if ws is not None:
                st["_score_sum"] += float(ws)
                st["_score_n"] += 1
    out: Dict[str, dict] = OrderedDict()
    for t, st in stats.items():
        out[t] = {
            "name": st["name"],
            "count": st["count"],
            "correct": st["correct"],
            "accuracy": st["correct"] / st["count"] if st["count"] else 0.0,
            "weighted_score": (
                st["_score_sum"] / st["_score_n"] if st["_score_n"] else None
            ),
        }
    return out


def normalize_qtype_stats(existing: Dict[str, dict] | None, det: List[dict]) -> Dict[str, dict]:
    computed = build_qtype_stats(det)
    if existing is None:
        return computed
    out: Dict[str, dict] = OrderedDict()
    for t, st in existing.items():
        ws = st.get("weighted_score")
        if ws is None:
            ws = computed.get(t, {}).get("weighted_score")
        out[t] = {
            "name": st.get("name", t),
            "count": st["count"],
            "correct": st["correct"],
            "accuracy": st["accuracy"],
            "weighted_score": ws,
        }
    return out


def normalize(e: dict) -> tuple[dict, List[str], dict]:
    notes: List[str] = []
    removed_top = sorted(set(e.keys()) - {
        "total_questions", "correct", "accuracy", "weighted_score",
        "detailed_results", "question_type_stats",
    })
    if removed_top:
        notes.append(f"removed top-level fields: {removed_top}")
    det_raw = e["detailed_results"]
    extra_det = sorted({
        k for r in det_raw for k in r.keys()
    } - set(DETAIL_KEYS))
    if extra_det:
        notes.append(f"removed detailed fields: {extra_det}")
    det = build_detailed(det_raw)

    weighted = e.get("weighted_score")
    if weighted is None:
        weighted = compute_weighted_mean(det)
        if weighted is not None:
            notes.append(f"backfilled top-level weighted_score={weighted:.6f}")

    if "question_type_stats" not in e or e.get("question_type_stats") is None:
        qts = normalize_qtype_stats(None, det)
        notes.append("rebuilt question_type_stats")
    else:
        qts = normalize_qtype_stats(e["question_type_stats"], det)
        if any(
            (st.get("weighted_score") is None and qts.get(t, {}).get("weighted_score") is not None)
            for t, st in e["question_type_stats"].items()
        ) or any("weighted_score" not in st for st in e["question_type_stats"].values()):
            notes.append("backfilled per-type weighted_score in question_type_stats")

    normalized = OrderedDict([
        ("total_questions", e["total_questions"]),
        ("correct", e["correct"]),
        ("accuracy", e["accuracy"]),
        ("weighted_score", weighted),
        ("detailed_results", det),
        ("question_type_stats", qts),
    ])
    changed = (
        list(e.keys()) != list(normalized.keys())
        or list(e.keys()) != [k for k in normalized.keys()]
        or det_raw != det
        or e.get("weighted_score") != weighted
        or e.get("question_type_stats") != qts
        or isinstance(e.get("question_type_stats"), dict)
        and list(e["question_type_stats"].keys()) != list(qts.keys())
    )
    return normalized, notes, {"changed": changed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    changed_exps = 0
    for path in sorted(args.root.rglob("eval_results.json")):
        if "auxiliary" in path.parts:
            continue
        with open(path, encoding="utf-8") as f:
            e = json.load(f)
        normalized, notes, meta = normalize(e)
        if not meta["changed"] and not notes:
            continue
        changed_exps += 1
        exp_dir = path.parent
        print(f"[{exp_dir.relative_to(args.root)}]")
        for n in notes:
            print(f"  - {n}")
        if args.dry_run:
            continue
        aux = exp_dir / AUX
        backup = aux / "eval_results.original.json"
        if not backup.exists():
            aux.mkdir(exist_ok=True)
            shutil.copy2(path, backup)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(f"\n{'Would normalize' if args.dry_run else 'Normalized'} {changed_exps} eval_results.json files.")


if __name__ == "__main__":
    main()
