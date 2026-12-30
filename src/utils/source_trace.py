"""Local, opt-in lineage for retrieval experiments. No gold labels enter the index."""
import json
import uuid
from collections import defaultdict
from pathlib import Path


def unique(ids):
    return list(dict.fromkeys(str(x) for x in ids if x))


def describe(unit_id, scope, sources=(), missing=(), **links):
    ids = unique(sources)
    unresolved = unique(missing)
    status = "unmapped" if not ids else "partial" if unresolved else "mapped"
    return dict(unit_id=str(unit_id or ""), source_scope=scope, source_dia_ids=ids,
                source_status=status, unresolved_sources=unresolved, **links)


def join_sources(unit_id, scope, parents, lookup, **links):
    ids, missing = [], []
    if any(not key for key in parents):
        missing.append("<missing id>")
    for key in unique(parents):
        row = lookup(key)
        if row:
            ids.extend(row["source_dia_ids"])
        if not row or row["source_status"] != "mapped":
            missing.append(key)
    return describe(unit_id, scope, ids, missing, **links)


def chunk_sources(parts, chunks):
    """Align stored chunks to the original document in order, including partial lines.

    A repeated ambiguous fragment is never assigned to a day by guessing. A span
    covering a single message in a multi-turn chat still refers to one dia_id.
    """
    content = "\n".join(text for _, text in parts)
    spans = []
    start = 0
    for rid, text in parts:
        spans.append((start, start + len(text), rid))
        start += len(text) + 1
    cursor = 0
    for chunk in sorted(chunks, key=lambda c: c["chunk_index"]):
        cid = chunk["chunk_id"]
        text = (chunk.get("chunk_text") or "").strip()
        pos = content.find(text, cursor) if text else -1
        if pos < 0 or (content[cursor:pos].strip() and content.find(text, pos + 1) >= 0):
            yield describe(cid, "chunk", missing=[cid])
            continue
        end = pos + len(text)
        yield describe(cid, "chunk", [rid for lo, hi, rid in spans if lo < end and hi > pos])
        cursor = end


async def pages(method, **kwargs):
    items = []
    while True:
        page = await method(**kwargs, offset=len(items), limit=500)
        if not page:
            raise RuntimeError("Trace document missing after retention")
        rows = page["items"]
        items.extend(rows)
        if len(items) >= page["total"]:
            return items
        if not rows:
            raise RuntimeError("Incomplete source trace page")


class SourceTrace:
    """Append-only mappings, keyed by original conversation and backend unit ID.

    Cache writes happen synchronously on the pipeline event loop. The files are
    local to a single run and are replayed when resuming a checkpoint.
    """

    def __init__(self, directory, system, selection="all"):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "source_run.json"
        config = {"system": system, "selection": selection}
        if path.exists():
            run = json.loads(path.read_text(encoding="utf-8"))
            if any(run.get(k) != v for k, v in config.items()):
                raise ValueError("Different trace settings in this output directory")
        else:
            if any(self.root.glob("checkpoint*")) or (self.root / "search_results.json").exists():
                raise ValueError("Use a fresh output directory for a traced run")
            run = dict(config, namespace=uuid.uuid4().hex[:16])
            with path.open("x", encoding="utf-8") as stream:
                json.dump(run, stream)
        self.namespace = run["namespace"]
        self.inputs = {}
        self.units = {}
        self.cells = defaultdict(set)
        self.documents = {}
        for name in ("source_inputs", "source_units"):
            path = self.root / (name + ".jsonl")
            if path.exists():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        self._index(name, json.loads(line))

    def group(self, conversation):
        return f"lb_{self.namespace}_{conversation}"

    def input_id(self, conversation, session, text):
        return uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(
            [self.namespace, conversation, session, text], ensure_ascii=False)).hex

    def _index(self, name, row):
        conv, uid = row["conversation_id"], row["unit_id"]
        if name == "source_inputs":
            self.inputs[conv, uid] = row
        else:
            self.units[conv, uid] = row
            if row.get("memcell_ids") and row.get("document_id"):
                self.documents[conv, row["document_id"]] = uid
            for cid in row.get("memcell_ids", []):
                self.cells[conv, cid].add(uid)

    def write(self, name, conv, rows):
        index = self.inputs if name == "source_inputs" else self.units
        with (self.root / (name + ".jsonl")).open("a", encoding="utf-8") as stream:
            for row in rows:
                row = dict(row, conversation_id=conv)
                uid = row["unit_id"]
                if not uid or index.get((conv, uid)) == row:
                    continue
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._index(name, row)

    def record_message(self, conv, mid, ids):
        self.write("source_inputs", conv, [describe(mid, "message", ids)])

    def record_episodes(self, conv, response):
        if "source_units" not in response:
            raise RuntimeError("EverMemOS server lacks source tracing. Restart the updated V3 server.")
        rows = []
        for ep in response["source_units"]:
            mids = ep["message_ids"]
            row = join_sources(ep["unit_id"], "memcell", mids,
                               lambda mid: self.inputs.get((conv, mid)),
                               message_ids=mids, memcell_ids=ep["memcell_ids"])
            rows.append(dict(row, content=ep["episode"], document_id=ep.get("document_id")))
        self.write("source_units", conv, rows)

    def episode(self, conv, mem):
        uid = str(mem.get("id") or mem.get("event_id") or "")
        for key in unique([uid, mem.get("event_id")]):
            row = self.units.get((conv, self.documents.get((conv, key), key)))
            if row:
                return row
        # ES and Milvus may use different document IDs. Match their explicit
        # MemCell links only when the stored episode text also agrees.
        cells = unique(mem.get("memcell_event_id_list") or
                       (mem.get("metadata") or {}).get("memcell_event_id_list") or [])
        candidates = {i for c in cells for i in self.cells[conv, c]}
        matches = [self.units[conv, i] for i in candidates
                   if self.units[conv, i]["content"] == mem.get("episode")
                   and set(self.units[conv, i]["memcell_ids"]) == set(cells)]
        if len(matches) == 1:
            return matches[0]
        return describe(uid, "memcell", missing=cells or [uid], memcell_ids=cells)

    async def record_document(self, engine, bank, conv, doc, parts, request_context):
        params = dict(bank_id=bank, document_id=doc, request_context=request_context)
        chunks = await pages(engine.list_document_chunks, **params)
        facts = await pages(engine.list_memory_units, **params)
        self.write("source_inputs", conv, [
            dict(row, document_id=doc) for row in chunk_sources(parts, chunks)
        ])
        self.write("source_units", conv, [
            dict(self.fact(conv, fact), content=fact["text"], document_id=doc)
            for fact in facts
        ])

    def fact(self, conv, fact):
        uid = str(fact.get("id") or "")
        cid = fact.get("chunk_id")
        parents = fact.get("source_fact_ids") or []
        if parents or fact.get("fact_type") == "observation":
            return join_sources(uid, "observation", parents,
                                lambda key: self.units.get((conv, key)),
                                parent_fact_ids=parents)
        if (conv, uid) in self.units:
            stored = self.units[conv, uid]
            if not cid or str(cid) == str(stored.get("chunk_id")):
                return stored
        return join_sources(uid, "chunk", [cid], lambda key: self.inputs.get((conv, key)),
                            chunk_id=cid)


def source_metadata(row):
    return {key: value for key, value in row.items() if key not in ("content", "conversation_id")}
