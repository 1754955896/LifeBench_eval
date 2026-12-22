"""Pure dense retrieval: cosine similarity between normalized embeddings."""
import numpy as np

from src.adapters.tools.raw_history_base import RawHistoryBase
from src.adapters.registry import register_adapter


@register_adapter("dense")
class DenseAdapter(RawHistoryBase):
    embed_on_add = True

    async def rank(self, query, texts, rows, k, meta):
        if any(r[3] is None for r in rows):
            raise ValueError("history rows have no embedding; run add with the dense adapter first")
        query_vec, = await self.embed([query])
        matrix = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        scores = matrix @ query_vec
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]
