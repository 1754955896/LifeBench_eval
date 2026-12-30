"""Compute source coverage offline, without an answer model or LLM judge."""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "datasets/lifebench_raw/question_id_to_evidence_mapping.json"
PILOT = ROOT / "lifebench_analysis/density_pilot_ids.json"


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def select_density(dataset, condition, users, manifest=PILOT):
    """Filter messages without rewriting content or timestamps; keep complete chat turns."""
    plan = json.loads(read(manifest))
    table = plan["per_user"]
    wanted = set(users or table)
    if not wanted or not wanted <= table.keys():
        raise ValueError(f"Unknown density users: {wanted - table.keys()}")
    selected = []
    for sample in dataset.samples:
        if not sample.qa_pairs:
            continue
        user = sample.qa_pairs[0].question_id.split("_")[2]
        if user not in wanted:
            continue
        ids = set(table[user]["record_ids"][condition])
        questions = set(table[user]["question_ids"])
        seen = set()
        for s in sample.sessions:
            s.messages = [m for m in s.messages if m.dia_id in ids]
            seen.update(m.dia_id for m in s.messages)
        sample.sessions = [s for s in sample.sessions if s.messages]
        sample.qa_pairs = [q for q in sample.qa_pairs if q.question_id in questions]
        if (seen != ids or {q.question_id for q in sample.qa_pairs} != questions
                or any(q.metadata["ask_time"] != plan["cutoff"] for q in sample.qa_pairs)):
            raise ValueError(f"Dataset differs from the pilot manifest for {user}")
        selected.append(sample)
    if len(selected) != len(wanted):
        raise ValueError("Missing users in the LifeBench dataset")
    dataset.samples = selected
    dataset.qa_pairs = [q for s in selected for q in s.qa_pairs]


def question_index(dataset):
    return {q.question_id: {"conversation_id": sample.conversation_id,
                            "ask_time": q.metadata["ask_time"][:10]}
            for sample in dataset.samples for q in sample.qa_pairs}


def record_id(item):
    return f"{item['session_date']}_{item['source']}{item['phone_id']}"


def score(rows, mapping, questions, ks=(5, 10, 20, 40)):
    """One unique gold dia_id per question. Unresolved units cannot contribute hits."""
    ks = sorted(set(ks))
    if not ks or ks[0] < 1:
        raise ValueError("Specify positive cutoffs")
    per_question, seen = [], set()
    status = Counter()
    scopes = Counter()
    ua = 0
    for row in rows:
        qid = row["question_id"]
        if qid in seen or qid not in questions or qid not in mapping:
            raise ValueError(f"Duplicate or unexpected question, or missing gold mapping: {qid}")
        seen.add(qid)
        query = questions[qid]
        if row["conversation_id"] != query["conversation_id"]:
            raise ValueError(f"Conversation mismatch for {qid}")
        retrieval = row.get("retrieval_metadata") or {}
        if retrieval.get("error") or (retrieval.get("metadata") or {}).get("error"):
            raise ValueError(f"Failed search for {qid}")
        cutoff = date.fromisoformat(query["ask_time"][:10])
        gold = {record_id(item) for item in mapping[qid]}
        if not gold:
            ua += 1
            continue
        if any(date.fromisoformat(r[:10]) > cutoff for r in gold):
            raise ValueError(f"Future gold record in {qid}")
        ranks = {}
        output = dict(question_id=qid, conversation_id=row["conversation_id"],
                      gold_count=len(gold), units=len(row["results"]), at={})
        unit_ids = set()
        for rank, result in enumerate(row["results"], 1):
            meta = result["metadata"]
            if "source_dia_ids" not in meta:
                raise ValueError(f"Missing source trace for {qid}, rank {rank}")
            state = meta["source_status"]
            status[state] += 1
            scopes[meta["source_scope"]] += 1
            uid = meta.get("unit_id")
            if uid and uid in unit_ids:
                continue
            unit_ids.add(uid)
            if state == "unmapped":
                continue
            for rid in meta["source_dia_ids"]:
                if date.fromisoformat(rid[:10]) > cutoff:
                    raise ValueError(f"Future source record in {qid}: {rid}")
                ranks.setdefault(rid, rank)
        for k in ks:
            retrieved = {rid for rid, rank in ranks.items() if rank <= k}
            hit = retrieved & gold
            output["at"][k] = dict(hits=len(hit), recall=len(hit)/len(gold),
                                    source_count=len(retrieved), missing=sorted(gold-hit))
        output["first_hit_ranks"] = {rid: ranks[rid] for rid in sorted(gold & ranks.keys())}
        per_question.append(output)
    if seen != questions.keys():
        raise ValueError(f"Search incomplete: {len(questions.keys()-seen)} questions missing")
    n = len(per_question)
    if not n:
        raise ValueError("No answerable questions to evaluate")
    total_gold = sum(row["gold_count"] for row in per_question)
    summary = dict(answerable=n, excluded_empty_gold=ua, unit_occurrences=dict(status),
                   scopes=dict(scopes), empty_searches=sum(not r["units"] for r in per_question),
                   incomplete_mappings=bool(status["partial"] or status["unmapped"]), at={})
    for k in ks:
        vals = [r["at"][k] for r in per_question]
        summary["at"][k] = dict(mean_source_recall=mean(m["recall"] for m in vals),
                                micro_source_recall=sum(m["hits"] for m in vals)/total_gold,
                                all_gold_covered=sum(m["recall"] == 1 for m in vals)/n,
                                mean_source_count=mean(m["source_count"] for m in vals),
                                fewer_than_k_units=sum(r["units"] < k for r in per_question))
    return summary, per_question


def review_items(rows, mapping):
    """Propose source hits for manual verification only after retrieval."""
    for row in rows:
        qid = row["question_id"]
        gold = {record_id(item): item.get("raw_data") for item in mapping[qid]}
        if not gold:
            continue
        candidates = {}
        for rank, result in enumerate(row["results"], 1):
            meta = result["metadata"]
            if meta["source_status"] == "unmapped":
                continue
            for rid in meta["source_dia_ids"]:
                if rid in gold:
                    candidates.setdefault(rid, []).append({
                        "rank": rank, "unit_id": meta["unit_id"], "content": result["content"]})
        for rid, units in candidates.items():
            yield dict(question_id=qid, query=row["query"], dia_id=rid, raw_data=gold[rid],
                       candidates=units, first_supported_rank=None)


def verified_summary(rows, mapping, details, review_file, ks):
    """Use the first unit retaining the required fact, or 0 for no support."""
    labels = {}
    for line in read(review_file).splitlines():
        item = json.loads(line)
        key = item["question_id"], item["dia_id"]
        if key in labels:
            raise ValueError(f"Duplicate review: {key}")
        labels[key] = item
    ranks = {}
    for expected in review_items(rows, mapping):
        key = expected["question_id"], expected["dia_id"]
        label = labels.pop(key, {})
        rank = label.get("first_supported_rank")
        allowed = {0} | {c["rank"] for c in expected["candidates"]}
        if (type(rank) is not int or rank not in allowed or
                label != dict(expected, first_supported_rank=rank)):
            raise ValueError(f"Missing, stale or invalid review: {key}")
        if rank:
            ranks.setdefault(key[0], {})[key[1]] = rank
    if labels:
        raise ValueError("Review contains unmatched source hits")
    for item in details:
        item["verified_ranks"] = ranks.get(item["question_id"], {})
    return {k: mean(sum(rank <= k for rank in r["verified_ranks"].values()) / r["gold_count"]
                    for r in details) for k in ks}


def inventory(directory):
    """Count input sources without any known stored unit, including buffered messages."""
    def load_index(name):
        path = directory / (name + ".jsonl")
        index = {}
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    item = json.loads(line)
                    index[item["conversation_id"], item["unit_id"]] = item
        return index

    inputs = load_index("source_inputs")
    units = load_index("source_units")

    def records(index):
        return {(r["conversation_id"], rid) for r in index.values() for rid in r["source_dia_ids"]}

    known = records(inputs)
    return dict(input_groups=len(inputs), mapped_input_records=len(known),
                unmapped_input_groups=sum(r["source_status"] == "unmapped" for r in inputs.values()),
                units_by_status=dict(Counter(r["source_status"] for r in units.values())),
                records_without_linked_unit=len(known - records(units)))


def report(directory, mapping_path=GOLD, ks=(5, 10, 20, 40), *, export_review=None, reviewed=None):
    directory = Path(directory)
    rows = json.loads(read(directory / "search_results.json"))
    mapping = json.loads(read(mapping_path))
    summary, detail = score(rows, mapping, json.loads(read(directory / "source_questions.json")), ks)
    summary["inventory"] = inventory(directory)
    if export_review:
        with Path(export_review).open("x", encoding="utf-8") as stream:
            for item in review_items(rows, mapping):
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    if reviewed:
        summary["mean_verified_recall"] = verified_summary(rows, mapping, detail, reviewed, ks)
    prefix = "verified_recall" if reviewed else "source_recall"
    for name, payload in [(prefix, summary), (prefix + "_by_question", detail)]:
        (directory / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["incomplete_mappings"] or summary["inventory"]["unmapped_input_groups"]:
        print("WARNING: Some source links are incomplete. Results count only known links.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20, 40])
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--export-review", type=Path, help="New JSONL file for manual support checks")
    review.add_argument("--reviewed", type=Path, help="Completed JSONL file with first_supported_rank")
    args = parser.parse_args()
    report(args.directory, args.gold, args.k, export_review=args.export_review, reviewed=args.reviewed)
