"""Retrieval and answering delegated to Claude Code with a restricted toolset."""
import hashlib
from pathlib import Path
import re

from src.adapters.tools.raw_history_base import RawHistoryBase
from src.adapters.registry import register_adapter


@register_adapter("claude_bash")
class ClaudeBashAdapter(RawHistoryBase):
    def __init__(self, config, output_dir=None, stats_collector=None):
        super().__init__(config, output_dir=output_dir, stats_collector=stats_collector)
        self._direct_answers = {}
        self.trace_dir = Path(output_dir) / "claude_traces" if output_dir else None

    def trace_path(self, query, meta):
        if not self.trace_dir:
            return None
        question_id = re.sub(r"[^\w.-]+", "_", str(meta.get("question_id") or "")).strip("._")
        name = question_id[:80] or hashlib.sha1(query.encode("utf8")).hexdigest()[:12]
        return self.trace_dir / f"{name}.json"

    async def rank(self, query, texts, rows, k, meta):
        from src.adapters.tools.claude_search import SearchConfigError, retrieve
        trace = self.trace_path(query, meta)
        try:
            ids, usage = await retrieve(query, texts, k, self.opts, trace_path=trace)
        except SearchConfigError:
            raise
        except Exception as exc:
            meta.update({"error": f"{type(exc).__name__}: {exc}",
                         "attempts": int(self.opts.get("retries", 5)),
                         "failed_attempts": getattr(exc, "failed_attempts", [])})
            if trace:
                meta["trace_path"] = trace.as_posix()
            return []
        if trace:
            usage["trace_path"] = trace.as_posix()
        meta.update(usage)
        if "direct_answer" in usage:
            self._direct_answers[query] = usage["direct_answer"]
        return [(i, 1 / rank) for rank, i in enumerate(ids, 1)]

    async def answer(self, query, context, conversation_id="", **kwargs):
        sr = kwargs.get("search_result")
        meta = getattr(sr, "retrieval_metadata", None) or {}
        direct = meta.get("direct_answer") or self._direct_answers.pop(query, None)
        if isinstance(direct, str) and direct.strip():
            return direct
        return await super().answer(query, context, conversation_id, **kwargs)
