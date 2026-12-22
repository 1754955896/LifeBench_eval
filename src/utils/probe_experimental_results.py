#!/usr/bin/env python3
"""Audit `experimental_results/` for structural and data-consistency issues.

Outputs:
  - experimental_results/audit_report.json  (machine-readable)
  - experimental_results/AUDIT_REPORT.md    (human-readable)

Checks:
  1. Structure: nested dirs, missing/extra files, missing top-level metrics.
  2. Coverage: question-id sets vs datasets, answer/search alignment.
  3. Evaluation arithmetic: total/correct/accuracy/weighted/qtype stats.
  4. Judge consistency: judge model/runs metadata, weighted_score vs rubric,
     point_hits length, legacy scoring, manual-fix leftovers.
  5. Data gaps: empty answers, empty context, empty search results.
  6. Latency / report anomalies: failed adds, duplicate sessions,
     report.txt vs eval_results.json mismatch, negative timings.
"""

from __future__ import annotations

import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experimental_results"
CANONICAL_FILES = [
    "eval_results.json",
    "answer_results.json",
    "search_results.json",
    "add_latency.json",
    "search_latency.json",
]

DATASET_FILES = {
    "full": "datasets/lifebench_locomo_format/lifebench_locomo_conversation_format_v2.0_3380QA.json",
    "dense": "datasets/lifebench_dense/lifebench_dense.json",
    "sparse": "datasets/lifebench_dense/lifebench_sparse.json",
    "cutoff_2025-06-15": "datasets/lifebench_locomo_cutoff/lifebench_locomo_cutoff_2025-06-15.json",
    "cutoff_2025-08-15": "datasets/lifebench_locomo_cutoff/lifebench_locomo_cutoff_2025-08-15.json",
}


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_dataset_qas() -> Dict[str, Dict[str, dict]]:
    out: Dict[str, Dict[str, dict]] = {}
    for name, rel in DATASET_FILES.items():
        path = REPO / rel
        if not path.exists():
            continue
        mapping: Dict[str, dict] = {}
        for sample in load_json(path):
            for qa in sample.get("qa", []):
                mapping[qa["question_id"]] = qa
        out[name] = mapping
    return out


def match_dataset(qids: set, datasets: Dict[str, Dict[str, dict]]) -> Optional[str]:
    for name in ("cutoff_2025-06-15", "cutoff_2025-08-15", "dense", "sparse"):
        if name in datasets and qids == set(datasets[name]):
            return name
    if "full" in datasets and qids <= set(datasets["full"]):
        return "full"
    return None


def parse_report(path: Path) -> Optional[dict]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"Total Questions:\s*(\d+)\s+Correct:\s*(\d+)\s+Accuracy:\s*([\d.]+)%"
        r"\s+Weighted Score:\s*([\d.]+)%",
        txt,
    )
    if not m:
        return None
    timings = {
        "add_search": None,
        "answer": None,
        "evaluate": None,
    }
    for label, key in (("Add Search", "add_search"), ("Answer", "answer"), ("Evaluate", "evaluate")):
        tm = re.search(rf"{label}:\s*(-?[\d.]+)s", txt)
        if tm:
            timings[key] = float(tm.group(1))
    return {
        "total": int(m.group(1)),
        "correct": int(m.group(2)),
        "accuracy_pct": float(m.group(3)),
        "weighted_pct": float(m.group(4)),
        "timings": timings,
    }


def discover_result_dirs() -> List[Path]:
    dirs = []
    for dp, _dn, fn in os.walk(ROOT):
        if "eval_results.json" in fn:
            dirs.append(Path(dp))
    return sorted(dirs)


def audit_experiment(exp_dir: Path, datasets: Dict[str, Dict[str, dict]]) -> dict:
    rel = str(exp_dir.relative_to(ROOT))
    issues: List[dict] = []

    def add(sev: str, code: str, msg: str, **extra):
        issues.append({"severity": sev, "code": code, "message": msg, **extra})

    files_here = sorted(p.name for p in exp_dir.iterdir())
    aux = exp_dir / "auxiliary"
    aux_files = sorted(p.name for p in aux.iterdir()) if aux.is_dir() else []
    canonical_present = [f for f in CANONICAL_FILES if (exp_dir / f).exists()]
    missing_core = [f for f in ("eval_results.json", "answer_results.json", "search_results.json")
                    if not (exp_dir / f).exists()]
    if missing_core:
        add("info", "missing_optional_file",
            f"未包含标准结果文件: {', '.join(missing_core)}（可能为评估方式决定，如 offline/direct_evidence）")
    missing_latency = [f for f in ("add_latency.json", "search_latency.json")
                       if not (exp_dir / f).exists()]
    if missing_latency:
        add("info", "missing_latency_file",
            f"未包含时延统计文件: {', '.join(missing_latency)}")
    # nested dirs other than auxiliary
    nested = [d for d in files_here if (exp_dir / d).is_dir() and d != "auxiliary"]
    if nested:
        add("high", "nested_directory", f"存在未拍平的嵌套实验目录: {nested}")

    ev = load_json(exp_dir / "eval_results.json")
    ans = load_json(exp_dir / "answer_results.json") if (exp_dir / "answer_results.json").exists() else None
    sr = load_json(exp_dir / "search_results.json") if (exp_dir / "search_results.json").exists() else None
    al = load_json(exp_dir / "add_latency.json") if (exp_dir / "add_latency.json").exists() else None
    sl = load_json(exp_dir / "search_latency.json") if (exp_dir / "search_latency.json").exists() else None

    det = ev.get("detailed_results", [])
    qids_ev = [r.get("question_id") for r in det]
    qset = set(qids_ev)
    n = len(det)

    # --- arithmetic / internal consistency ---
    if n != ev.get("total_questions"):
        add("high", "total_mismatch", f"total_questions={ev.get('total_questions')} 但 detailed_results={n}")
    if len(qset) != n:
        add("high", "duplicate_ids", f"eval detailed_results 存在 {n - len(qset)} 个重复 question_id")
    correct = sum(1 for r in det if r.get("is_correct"))
    if correct != ev.get("correct"):
        add("high", "correct_mismatch", f"correct={ev.get('correct')} 但逐题统计={correct}")
    if n and abs(correct / n - float(ev.get("accuracy", 0))) > 1e-9:
        add("high", "accuracy_mismatch", "accuracy 与逐题统计不一致")
    ws_vals = [r.get("weighted_score") for r in det if r.get("weighted_score") is not None]
    ws_mean = sum(ws_vals) / len(ws_vals) if ws_vals else None
    if ev.get("weighted_score") is None and ws_mean is not None:
        add("medium", "missing_weighted_score",
            f"eval_results 顶层缺少 weighted_score（可由 detailed_results 重算: {ws_mean:.4f}）")
    elif ev.get("weighted_score") is not None and ws_mean is not None:
        if abs(ws_mean - float(ev["weighted_score"])) > 1e-6:
            add("high", "weighted_mismatch",
                f"顶层 weighted_score={ev['weighted_score']:.6f} 与逐题均值={ws_mean:.6f} 不一致")
    if "question_type_stats" not in ev:
        add("medium", "missing_qtype_stats", "eval_results 缺少 question_type_stats")
    else:
        qts = ev["question_type_stats"]
        tc = Counter(t for r in det for t in (r.get("question_types") or []))
        for t, st in qts.items():
            if st.get("count") != tc.get(t):
                add("high", "qtype_count_mismatch", f"{t}: stats count={st.get('count')} 实际={tc.get(t)}")
            cc = sum(1 for r in det if t in (r.get("question_types") or []) and r.get("is_correct"))
            if st.get("correct") != cc:
                add("high", "qtype_correct_mismatch", f"{t}: stats correct={st.get('correct')} 实际={cc}")

    # --- answer / search alignment ---
    if ans is not None:
        qids_ans = [r.get("question_id") for r in ans]
        if len(set(qids_ans)) != len(qids_ans):
            add("high", "duplicate_answer_ids", f"answer_results 重复 id: {len(qids_ans)-len(set(qids_ans))}")
        if set(qids_ans) != qset:
            add("high", "answer_id_diff",
                f"answer_results 与 eval 的 question_id 差集: {len(set(qids_ans) ^ qset)}")
        amap = {r["question_id"]: r for r in ans}
        ans_text_diff = sum(
            1 for r in det
            if r["question_id"] in amap and amap[r["question_id"]].get("answer") != r.get("generated_answer")
        )
        if ans_text_diff:
            add("high", "answer_text_diff", f"answer_results.answer 与 eval.generated_answer 不一致: {ans_text_diff}")
    if sr is not None:
        qids_sr = [r.get("question_id") for r in sr]
        if len(set(qids_sr)) != len(qids_sr):
            add("high", "duplicate_search_ids", f"search_results 重复 id: {len(qids_sr)-len(set(qids_sr))}")
        if set(qids_sr) != qset:
            add("high", "search_id_diff", f"search_results 与 eval 的 question_id 差集: {len(set(qids_sr) ^ qset)}")

    # --- dataset alignment ---
    ds_name = match_dataset(qset, datasets)
    if ds_name is None:
        add("high", "dataset_unknown", "question_id 集合无法匹配任何现有数据集")
    else:
        ds = datasets[ds_name]
        text_diff = sum(
            1 for r in det
            if r["question_id"] in ds
            and (r.get("question") != ds[r["question_id"]]["question"]
                 or r.get("golden_answer") != ds[r["question_id"]]["answer"])
        )
        if text_diff:
            add("high", "dataset_text_diff", f"{text_diff} 题 question/golden_answer 与数据集({ds_name})不一致")
        type_diff = sum(
            1 for r in det
            if r["question_id"] in ds
            and sorted(r.get("question_types") or []) != sorted(ds[r["question_id"]].get("question_type") or [])
        )
        if type_diff:
            add("high", "dataset_type_diff", f"{type_diff} 题 question_types 与数据集({ds_name})不一致")
        if ans is not None:
            qdiff = sum(1 for r in ans if r["question_id"] in ds and r.get("question") != ds[r["question_id"]]["question"])
            if qdiff:
                add("high", "answer_question_diff", f"{qdiff} 题 answer_results.question 与数据集不一致")
        # rubric consistency
        ws_rubric_diff = 0
        ws_rubric_examples: List[str] = []
        ph_len_diff = 0
        ws_none = 0
        legacy_07 = 0
        rubric_vals: List[float] = []
        for r in det:
            q = ds.get(r["question_id"])
            if not q:
                continue
            sp = q.get("score_points") or []
            ph = r.get("point_hits") or []
            if len(ph) != len(sp):
                ph_len_diff += 1
            if r.get("weighted_score") is None:
                ws_none += 1
                continue
            if (r.get("weighted_score") == 0.7 and r.get("is_correct")
                    and (r.get("judge_votes") or {}).get("correct") is None):
                legacy_07 += 1
            if not sp or len(ph) != len(sp):
                continue
            tot = sum(float((x or {}).get("score", 0) or 0) for x in sp)
            if tot <= 0:
                continue
            got = sum(
                float((x or {}).get("score", 0) or 0)
                for x, h in zip(sp, ph)
                if (h.get("hit") if isinstance(h, dict) else bool(h))
            )
            rubric_val = got / tot
            rubric_vals.append(rubric_val)
            if abs(rubric_val - float(r["weighted_score"])) > 1e-6:
                ws_rubric_diff += 1
                if len(ws_rubric_examples) < 3:
                    ws_rubric_examples.append(r["question_id"])
        if ph_len_diff:
            add("medium", "point_hits_len_mismatch",
                f"point_hits 数量与 score_points 不一致: {ph_len_diff} 题（weighted_score=None: {ws_none}）")
        if ws_rubric_diff:
            rubric_mean = sum(rubric_vals) / len(rubric_vals) if rubric_vals else None
            msg = f"weighted_score 与数据集 score_points×point_hits 重算不一致: {ws_rubric_diff} 题"
            if legacy_07:
                msg += (f"（该实验共 {legacy_07} 题为 weighted_score=0.7、无 judge_votes 的旧版计分记录；"
                        f"按 rubric 重算的 weighted 均值≈{rubric_mean:.4f}）")
            add("high", "weighted_rubric_mismatch", msg,
                examples=ws_rubric_examples,
                rubric_recomputed_weighted=rubric_mean)

    # --- canonical legacy schema check ---
    meta = ev.get("metadata")
    canonical_top = [
        "total_questions", "correct", "accuracy", "weighted_score",
        "detailed_results", "question_type_stats",
    ]
    if list(ev.keys()) != canonical_top:
        add("high", "eval_schema_mismatch",
            f"eval_results 顶层字段与旧实验格式不一致: {list(ev.keys())}")
    canonical_det = [
        "question_id", "question", "golden_answer", "generated_answer",
        "question_types", "is_correct", "weighted_score", "point_hits",
    ]
    bad_det = Counter(
        tuple(r.keys()) for r in det if list(r.keys()) != canonical_det
    )
    if bad_det:
        add("high", "eval_detail_schema_mismatch",
            f"detailed_results 记录字段与旧实验格式不一致: {dict(bad_det)}")
    qts_raw = ev.get("question_type_stats") or {}
    canonical_qts = ["name", "count", "correct", "accuracy", "weighted_score"]
    bad_qts = [t for t, st in qts_raw.items() if list(st.keys()) != canonical_qts]
    if bad_qts:
        add("high", "eval_qtype_schema_mismatch",
            f"question_type_stats 字段与旧实验格式不一致: {bad_qts[:5]}")

    # --- data gaps ---
    if ans is not None:
        empty_ans = [r["question_id"] for r in ans if not str(r.get("answer") or "").strip()]
        if empty_ans:
            judged_correct = [r["question_id"] for r in det
                              if r["question_id"] in set(empty_ans) and r.get("is_correct")]
            add("high", "empty_answer",
                f"answer 为空: {len(empty_ans)} 题（其中被判对 {len(judged_correct)} 题）",
                examples=empty_ans[:5])
        empty_ctx = [r["question_id"] for r in ans if not str(r.get("formatted_context") or "").strip()]
        if empty_ctx:
            scope = "全部题目" if len(empty_ctx) == len(ans) else f"{len(empty_ctx)}/{len(ans)} 题"
            add("medium", "empty_context", f"formatted_context 为空: {scope}", examples=empty_ctx[:3])
    if sr is not None:
        empty_sr = [r["question_id"] for r in sr if not (r.get("results") or [])]
        if empty_sr:
            add("medium", "empty_search", f"search_results.results 为空: {len(empty_sr)} 题", examples=empty_sr[:5])

    # --- latency anomalies ---
    if al is not None:
        if al and not isinstance(al[0], dict):
            pass
        else:
            keys = [(x.get("date"), x.get("session_id")) for x in al]
            dups = len(keys) - len(set(keys))
            failed = sum(int(x.get("failed", 0) or 0) for x in al)
            timed = sum(1 for x in al if x.get("timed_out"))
            if dups:
                add("medium", "add_latency_duplicates",
                    f"add_latency 有 {len(al)} 条记录、{dups} 条重复 (date, session_id) 键")
            if failed:
                add("medium", "add_failed",
                    f"add_latency 记录失败条目 {failed} 个"
                    + (f"（timed_out={timed}）" if timed else ""))
    if sl is not None and isinstance(sl, list) and sl and isinstance(sl[0], dict):
        ids = [x.get("question_id") for x in sl]
        dups = len(ids) - len(set(ids))
        if dups:
            add("medium", "search_latency_duplicates",
                f"search_latency 有 {len(sl)} 条记录、{dups} 条重复 question_id")
        if ans is not None and len(sl) != len(ans):
            add("low", "search_latency_len", f"search_latency 条数 {len(sl)} != answer_results {len(ans)}")

    # --- report.txt vs eval_results ---
    report_path = exp_dir / "report.txt"
    if not report_path.exists() and (exp_dir / "auxiliary" / "report.txt").exists():
        report_path = exp_dir / "auxiliary" / "report.txt"
    report_info = None
    if report_path.exists():
        rep = parse_report(report_path)
        if rep is None:
            add("medium", "report_unparsable", "report.txt 无法解析")
        else:
            report_info = rep
            mism = []
            if rep["total"] != ev.get("total_questions"):
                mism.append(f"total {rep['total']}≠{ev.get('total_questions')}")
            if rep["correct"] != ev.get("correct"):
                mism.append(f"correct {rep['correct']}≠{ev.get('correct')}")
            if abs(rep["accuracy_pct"] - float(ev.get("accuracy", 0)) * 100) > 0.015:
                mism.append(f"accuracy {rep['accuracy_pct']}%≠{float(ev.get('accuracy', 0))*100:.2f}%")
            if ev.get("weighted_score") is not None and abs(rep["weighted_pct"] - float(ev["weighted_score"]) * 100) > 0.015:
                mism.append(f"weighted {rep['weighted_pct']}%≠{float(ev['weighted_score'])*100:.2f}%")
            if mism:
                add("medium", "report_stale", "report.txt 与 eval_results.json 不一致: " + "; ".join(mism))
            bad_t = {k: v for k, v in rep["timings"].items() if v is not None and v < 0}
            if bad_t:
                add("low", "report_negative_timing", f"report.txt 阶段耗时为负: {bad_t}")

    return {
        "name": rel,
        "n_questions": n,
        "correct": correct,
        "accuracy": ev.get("accuracy"),
        "weighted_score": ev.get("weighted_score"),
        "weighted_score_recomputed": ws_mean,
        "dataset_matched": ds_name,
        "files": files_here,
        "auxiliary_files": aux_files,
        "canonical_present": canonical_present,
        "judge_metadata": meta,
        "report": report_info,
        "issues": issues,
    }


def severity_rank(sev: str) -> int:
    return {"high": 0, "medium": 1, "low": 2, "info": 3}.get(sev, 9)


def write_markdown(report: dict, path: Path) -> None:
    exps = report["experiments"]
    lines: List[str] = []
    lines.append("# experimental_results 审计报告")
    lines.append("")
    lines.append(f"- 实验数: {len(exps)}")
    counts = Counter(i["severity"] for e in exps for i in e["issues"])
    lines.append(f"- 问题数: high={counts.get('high',0)}, medium={counts.get('medium',0)}, "
                 f"low={counts.get('low',0)}, info={counts.get('info',0)}")
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| 实验 | QA数 | 正确 | 准确率 | weighted(顶层/重算) | judge元数据 | 问题数(h/m/l) |")
    lines.append("|---|---:|---:|---:|---|---|---|")
    for e in exps:
        h = sum(1 for i in e["issues"] if i["severity"] == "high")
        m = sum(1 for i in e["issues"] if i["severity"] == "medium")
        l = sum(1 for i in e["issues"] if i["severity"] == "low")
        meta = e["judge_metadata"]
        meta_s = "—" if not meta else f"{meta.get('model')} / runs={meta.get('num_runs')}"
        ws_top = "—" if e["weighted_score"] is None else f"{e['weighted_score']:.4f}"
        ws_rec = "—" if e["weighted_score_recomputed"] is None else f"{e['weighted_score_recomputed']:.4f}"
        acc = "—" if e["accuracy"] is None else f"{e['accuracy']*100:.2f}%"
        lines.append(f"| {e['name']} | {e['n_questions']} | {e['correct']} | {acc} | "
                     f"{ws_top}/{ws_rec} | {meta_s} | {h}/{m}/{l} |")
    lines.append("")
    lines.append("## 按问题类别汇总")
    lines.append("")
    by_code: Dict[str, List[dict]] = {}
    for e in exps:
        for i in e["issues"]:
            by_code.setdefault(i["code"], []).append({"name": e["name"], **i})
    for code in sorted(by_code, key=lambda c: (-len(by_code[c]), c)):
        entries = by_code[code]
        sev = min((x["severity"] for x in entries), key=severity_rank)
        lines.append(f"### [{sev}] `{code}` — {len(entries)} 个实验")
        lines.append("")
        for x in entries[:40]:
            lines.append(f"- **{x['name']}**: {x['message']}")
        if len(entries) > 40:
            lines.append(f"- ... 其余 {len(entries)-40} 个实验略（见 audit_report.json）")
        lines.append("")
    lines.append("## 逐实验问题明细")
    lines.append("")
    for e in exps:
        if not e["issues"]:
            continue
        lines.append(f"### {e['name']}")
        lines.append("")
        for i in sorted(e["issues"], key=lambda x: severity_rank(x["severity"])):
            lines.append(f"- [{i['severity']}] `{i['code']}`: {i['message']}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    datasets = load_dataset_qas()
    exps = [audit_experiment(d, datasets) for d in discover_result_dirs()]
    report = {
        "summary": {
            "experiments": len(exps),
            "severity_counts": dict(Counter(i["severity"] for e in exps for i in e["issues"])),
        },
        "experiments": exps,
    }
    json_path = ROOT / "audit_report.json"
    md_path = ROOT / "AUDIT_REPORT.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for e in exps:
        codes = Counter(i["severity"] for i in e["issues"])
        if e["issues"]:
            print(f"  {e['name']}: h={codes.get('high',0)} m={codes.get('medium',0)} l={codes.get('low',0)}")
        else:
            print(f"  {e['name']}: OK")


if __name__ == "__main__":
    main()
