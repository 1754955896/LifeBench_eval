"""Shared daily-history storage, embedding, and answering logic."""
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

import jieba
import numpy as np

from src.adapters.base import BaseAdapter
from src.models.search import RetrievedMemory, SearchResult
from src.utils.evidence_prompt import ANSWER_SYSTEM_PROMPT, ANSWER_USER_TEMPLATE


@lru_cache(maxsize=12000)
def tokens(text):
    return Counter(t for t in jieba.cut(text.lower().replace("_", " "), HMM=False)
                   if re.search(r"\w", t))


def bm25(texts, query):
    docs = [tokens(t) for t in texts]
    terms = set(tokens(query))
    df = Counter(w for doc in docs for w in terms.intersection(doc))
    avg = sum(doc.total() for doc in docs) / len(docs) or 1
    idf = {w: math.log1p((len(docs) - n + .5) / (n + .5)) for w, n in df.items()}
    scores = []
    for doc in docs:
        norm = 1.5 * (.25 + .75 * doc.total() / avg)
        scores.append(sum(idf[w] * doc[w] * 2.5 / (doc[w] + norm)
                          for w in sorted(terms.intersection(doc))))
    return scores


class RawHistoryBase(BaseAdapter):
    """SQLite-backed history with a date cutoff and pluggable ranking."""

    requires_as_of = True
    embed_on_add = False

    def __init__(self, config, output_dir=None, stats_collector=None):
        super().__init__(config)
        self.mode = config["name"]
        self.opts = config["search"]
        self.clients = {}
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(Path(output_dir) / "history.sqlite" if output_dir else ":memory:")
        self.db.execute("""CREATE TABLE IF NOT EXISTS history(
            person TEXT, day TEXT, rid TEXT, body TEXT, vector BLOB,
            PRIMARY KEY(person, day, rid))""")

    def get_system_info(self):
        return {"name": self.mode}

    def client(self, kind):
        if kind not in self.clients:
            from openai import AsyncOpenAI
            cfg = self.config["llm"]
            if kind == "embedding":
                cfg = dict(base_url=os.environ["VECTORIZE_BASE_URL"],
                           api_key=os.environ["VECTORIZE_API_KEY"])
            self.clients[kind] = AsyncOpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
        return self.clients[kind]

    async def embed(self, texts):
        size = int(os.getenv("VECTORIZE_BATCH_SIZE", "10"))
        dim = int(os.getenv("VECTORIZE_DIMENSIONS", "0"))
        vectors = []
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            response = await self.client("embedding").embeddings.create(
                model=os.environ["VECTORIZE_MODEL"], input=batch, encoding_format="float",
                **({"dimensions": dim} if dim else {}))
            data = sorted(response.data, key=lambda row: row.index)
            if [r.index for r in data] != list(range(len(batch))):
                raise ValueError("Incomplete embedding batch")
            for item in data:
                v = np.asarray(item.embedding, dtype=np.float32)
                norm = np.linalg.norm(v)
                if not np.isfinite(norm) or not norm:
                    raise ValueError("Invalid embedding")
                vectors.append(v / norm)
        return vectors

    async def rank(self, query, texts, rows, k, meta):
        raise NotImplementedError

    async def add_chunks(self, chunks, **kwargs):
        grouped = defaultdict(list)
        for chunk in chunks:
            for msg in chunk.messages:
                rid = msg.dia_id
                day = date.fromisoformat(rid.split("_")[0]).isoformat()
                grouped[chunk.conversation_id, day, rid].append(f"{msg.speaker_name}: {msg.content}")
        rows = [(*key, f"[{key[2]}] " + "\n".join(lines)) for key, lines in grouped.items()]
        vectors = [None] * len(rows)
        if rows and self.embed_on_add:
            vectors = [v.tobytes() for v in await self.embed([r[-1] for r in rows])]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO history VALUES(?,?,?,?,?)",
                                [(*r, v) for r, v in zip(rows, vectors)])
        return {"records": len(rows)}

    async def search(self, query, conversation_id, index=None, **kwargs):
        cutoff = date.fromisoformat(kwargs["as_of"]).isoformat()
        rows = self.db.execute("""SELECT day,rid,body,vector FROM history
            WHERE person=? AND day<=? ORDER BY day,rid""", (conversation_id, cutoff)).fetchall()
        opts = self.opts
        k = int(kwargs.get("top_k", opts["top_k"]))
        meta = dict(adapter=self.mode, top_k=k, as_of=cutoff,
                    question_id=kwargs.get("question_id", ""), conversation_id=conversation_id)
        result = SearchResult(kwargs.get("question_id", ""), query, conversation_id,
                              retrieval_metadata=meta)
        if not rows:
            return result
        texts = [r[2] for r in rows]
        ranking = await self.rank(query, texts, rows, k, meta)
        result.results = [RetrievedMemory(texts[i], float(score), {"dia_id": rows[i][1]})
                          for i, score in ranking[:k]]
        return result

    async def answer(self, query, context, conversation_id, **kwargs):
        response = await self.client("answer").chat.completions.create(
            model=self.config["llm"]["model"], temperature=0,
            messages=[{"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                      {"role": "user", "content": ANSWER_USER_TEMPLATE.format(
                          evidence=context, question=query)}])
        return response.choices[0].message.content

    async def close(self):
        self.db.close()
        for client in self.clients.values():
            await client.close()
