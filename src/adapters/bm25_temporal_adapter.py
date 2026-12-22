"""BM25 retrieval expanded around top anchors in a temporal window."""
from datetime import date

from src.adapters.tools.raw_history_base import RawHistoryBase, bm25
from src.adapters.registry import register_adapter


def expand(days, scores, ranked, seeds, window):
    # Keep lexical anchors, then interleave their closest, best matching neighbors.
    anchors = ranked[:seeds]
    selected = dict.fromkeys(anchors)
    groups = []
    for i in anchors:
        candidates = [j for j, day in enumerate(days)
                      if j not in selected and abs(day - days[i]) <= window]
        candidates.sort(key=lambda j: (abs(days[j] - days[i]), -scores[j], j))
        groups.append(iter(candidates))
    while groups:
        active = []
        for group in groups:
            j = next((x for x in group if x not in selected), None)
            if j is not None:
                selected[j] = None
                active.append(group)
        groups = active
    for i in ranked:
        selected.setdefault(i, None)
    return [(i, scores[i]) for i in selected]


@register_adapter("bm25_temporal")
class Bm25TemporalAdapter(RawHistoryBase):
    async def rank(self, query, texts, rows, k, meta):
        scores = bm25(texts, query)
        ranked = sorted((i for i, s in enumerate(scores) if s > 0),
                        key=scores.__getitem__, reverse=True)
        days = [date.fromisoformat(r[0]).toordinal() for r in rows]
        return expand(days, scores, ranked, self.opts["seeds"], self.opts["window_days"])
