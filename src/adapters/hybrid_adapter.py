"""Hybrid BM25 + dense retrieval with reciprocal rank fusion."""
from collections import Counter

import numpy as np

from src.adapters.tools.raw_history_base import RawHistoryBase, bm25
from src.adapters.registry import register_adapter


def fuse(rankings, offset):
    scores = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (offset + rank)
    return scores.most_common()


@register_adapter("hybrid")
class HybridAdapter(RawHistoryBase):
    embed_on_add = True

    async def rank(self, query, texts, rows, k, meta):
        scores = bm25(texts, query)
        ranked = sorted((i for i, s in enumerate(scores) if s > 0),
                        key=scores.__getitem__, reverse=True)
        q, = await self.embed([query])
        matrix = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        dense = np.argsort(-(matrix @ q), kind="stable").tolist()
        depth = self.opts["depth"]
        return fuse([ranked[:depth], dense[:depth]], self.opts["rrf_k"])
