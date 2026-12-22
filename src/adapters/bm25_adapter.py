"""Pure BM25 lexical retrieval over raw daily history (no temporal expansion)."""
from src.adapters.tools.raw_history_base import RawHistoryBase, bm25
from src.adapters.registry import register_adapter


@register_adapter("bm25")
class Bm25Adapter(RawHistoryBase):
    async def rank(self, query, texts, rows, k, meta):
        scores = bm25(texts, query)
        ranked = sorted((i for i, s in enumerate(scores) if s > 0),
                        key=lambda i: (-scores[i], i))
        return [(i, scores[i]) for i in ranked]
