"""Compute character-level F1 scores for experimental answer results.

For every experiment folder under `experimental_results/` that contains an
`answer_results.json`, compute a SQuAD-style token/character F1 between each
generated answer and its golden answer, and write per-sample + summary results
to `output/f1_scores/` (never to `experimental_results/` or `results/`).

Normalization: Unicode NFKC, lowercase, keep only letters/numbers (drops
punctuation, whitespace and symbols).

Unanswerable questions (category contains 4, golden answer "无法回答"):
raw character F1 against "无法回答" is misleading, so the primary `f1` is
abstention-aware (1.0 if the model abstains, else 0.0). The raw character F1
is kept as `char_f1_raw` for reference.

Usage (from LifeBench_eval/):
    python -m src.utils.compute_answer_f1
    python -m src.utils.compute_answer_f1 --experiments lifebench-bm25 lifebench-dense
"""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


ABSTAIN_PATTERNS = (
    "无法回答", "无法确定", "无法判断", "无法得知", "无法确认", "无法提供",
    "不知道", "不确定", "未提及", "没有提及", "没有提到", "未提到",
    "未找到", "没有找到", "无从", "没有相关", "没有足够", "没有记录",
    "未记录", "查无", "无法从", "没有信息", "没有这方面的", "无法得知",
)
_ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS))


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] in ("L", "N")
    )


def char_f1(golden: str, generated: str) -> Dict[str, float]:
    """SQuAD-style F1 over character multiset after normalization."""
    gold_chars = normalize_text(golden)
    gen_chars = normalize_text(generated)
    if not gold_chars or not gen_chars:
        f1 = 1.0 if gold_chars == gen_chars else 0.0
        return {"precision": f1, "recall": f1, "f1": f1}

    gold_counter = Counter(gold_chars)
    gen_counter = Counter(gen_chars)
    overlap = sum((gold_counter & gen_counter).values())
    precision = overlap / len(gen_chars)
    recall = overlap / len(gold_chars)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def is_abstention(text: Optional[str]) -> bool:
    norm = normalize_text(text)
    return bool(norm) and bool(_ABSTAIN_RE.search(norm))


def is_unanswerable(item: dict) -> bool:
    category = str(item.get("category", ""))
    nums = re.findall(r"\d+", category)
    golden = normalize_text(item.get("golden_answer"))
    return "4" in nums or golden in ("无法回答", "无法确定", "无法判断")


def compute_experiment(answer_path: Path, eval_path: Optional[Path] = None) -> dict:
    items = json.loads(answer_path.read_text(encoding="utf-8"))
    eval_correct = {}
    if eval_path and eval_path.exists():
        try:
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            for r in eval_data.get("detailed_results", []) or []:
                if "question_id" in r:
                    eval_correct[r["question_id"]] = r.get("is_correct")
        except Exception:
            pass

    detailed = []
    precisions, recalls, f1s, raw_f1s = [], [], [], []
    unans_f1s, answerable_f1s = [], []

    for it in items:
        golden = it.get("golden_answer", "")
        generated = it.get("answer", "")
        unans = is_unanswerable(it)

        raw = char_f1(golden, generated)
        if unans:
            abstain = is_abstention(generated)
            eff_f1 = 1.0 if abstain else 0.0
            eff_p = eff_r = eff_f1
        else:
            eff_p, eff_r, eff_f1 = raw["precision"], raw["recall"], raw["f1"]

        exact = normalize_text(golden) == normalize_text(generated)
        row = {
            "question_id": it.get("question_id"),
            "question": it.get("question"),
            "golden_answer": golden,
            "generated_answer": generated,
            "category": it.get("category"),
            "conversation_id": it.get("conversation_id"),
            "is_unanswerable": unans,
            "predicted_abstention": is_abstention(generated),
            "f1": eff_f1,
            "precision": eff_p,
            "recall": eff_r,
            "char_f1_raw": raw["f1"],
            "char_precision_raw": raw["precision"],
            "char_recall_raw": raw["recall"],
            "exact_match_normalized": exact,
            "is_correct_llm_judge": eval_correct.get(it.get("question_id")),
        }
        detailed.append(row)
        precisions.append(eff_p)
        recalls.append(eff_r)
        f1s.append(eff_f1)
        raw_f1s.append(raw["f1"])
        (unans_f1s if unans else answerable_f1s).append(eff_f1)

    n = len(detailed)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0

    by_conversation = {}
    for row in detailed:
        key = row["conversation_id"] or "unknown"
        by_conversation.setdefault(key, []).append(row["f1"])
    by_category = {}
    for row in detailed:
        key = str(row["category"])
        by_category.setdefault(key, []).append(row["f1"])

    return {
        "experiment": answer_path.parent.name,
        "answer_results_path": str(answer_path),
        "total_questions": n,
        "mean_f1": mean(f1s),
        "mean_precision": mean(precisions),
        "mean_recall": mean(recalls),
        "mean_char_f1_raw": mean(raw_f1s),
        "exact_match_normalized_rate": mean([1.0 if r["exact_match_normalized"] else 0.0 for r in detailed]),
        "unanswerable_count": len(unans_f1s),
        "unanswerable_mean_f1": mean(unans_f1s),
        "answerable_count": len(answerable_f1s),
        "answerable_mean_f1": mean(answerable_f1s),
        "by_conversation": {
            k: {"count": len(v), "mean_f1": mean(v)} for k, v in by_conversation.items()
        },
        "by_category": {
            k: {"count": len(v), "mean_f1": mean(v)}
            for k, v in sorted(by_category.items(), key=lambda kv: -len(kv[1]))
        },
        "detailed_results": detailed,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute per-answer F1 scores for experimental_results")
    parser.add_argument("--results-dir", default="experimental_results")
    parser.add_argument("--output-dir", default="output/f1_scores")
    parser.add_argument("--experiments", nargs="*", default=None,
                        help="Experiment folder names to process (default: all)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The paper archive groups the original runs by experiment. Supplemental
    # LoCoMo and density files use different cohorts and repeated folder names.
    index = results_dir / "existing.csv"
    if index.is_file():
        with index.open(encoding="utf-8-sig", newline="") as stream:
            exp_dirs = sorted(results_dir / row["directory"] for row in csv.DictReader(stream))
    else:
        exp_dirs = sorted(p for p in results_dir.iterdir() if p.is_dir())
    if args.experiments:
        wanted = set(args.experiments)
        exp_dirs = [p for p in exp_dirs if p.name in wanted]

    summaries = []
    for exp_dir in exp_dirs:
        answer_path = exp_dir / "answer_results.json"
        if not answer_path.exists():
            print(f"[skip] {exp_dir.name}: no answer_results.json")
            continue
        eval_path = exp_dir / "eval_results.json"
        result = compute_experiment(answer_path, eval_path)
        out_path = output_dir / f"{exp_dir.name}_f1.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append({k: v for k, v in result.items() if k not in ("detailed_results", "by_category", "by_conversation")})
        print(f"[done] {exp_dir.name}: n={result['total_questions']} "
              f"mean_f1={result['mean_f1']:.4f} (raw={result['mean_char_f1_raw']:.4f}) "
              f"P={result['mean_precision']:.4f} R={result['mean_recall']:.4f}")

    summaries.sort(key=lambda r: -r["mean_f1"])
    (output_dir / "summary.json").write_text(
        json.dumps({"experiments": summaries}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if summaries:
        fields = ["experiment", "total_questions", "mean_f1", "mean_precision", "mean_recall",
                  "mean_char_f1_raw", "exact_match_normalized_rate",
                  "unanswerable_count", "unanswerable_mean_f1",
                  "answerable_count", "answerable_mean_f1"]
        with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
    print(f"\nSaved per-experiment results and summary to {output_dir}")


if __name__ == "__main__":
    main()
