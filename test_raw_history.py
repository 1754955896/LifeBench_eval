import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import numpy as np

from src.adapters.base import ChunkedMessage
from src.adapters.tools.bash_guard import evaluate, permitted
from src.adapters.tools.claude_search import detect_quota_error, parse_events, parse_output, parse_result
from src.adapters.registry import create_adapter
from src.adapters.bm25_temporal_adapter import expand
from src.adapters.hybrid_adapter import fuse
from src.models.message import Message
from src.utils.config import load_yaml


def make(mode, folder=None):
    cfg = load_yaml(f"config/systems/{mode}.yaml")
    return create_adapter(cfg["adapter"], cfg, output_dir=folder)


def chunk(person, day, *lines):
    return ChunkedMessage([Message("user", line, dia_id=f"2025-01-{day:02d}_agent_chat0")
                           for line in lines], person)


class RawTests(unittest.IsolatedAsyncioTestCase):
    def test_ranking(self):
        self.assertEqual(fuse([[1, 2], [3, 2]], 60)[0], (2, 2 / 62))
        self.assertEqual(expand([1, 2, 3, 7], [2, 0, 1, 0], [0, 2], 2, 1),
                         [(0, 2), (2, 1), (1, 0)])

    async def test_resume_boundaries(self):
        with TemporaryDirectory() as folder:
            a = make("bm25_temporal", folder)
            chunks = [chunk("u", 1, "coffee", "tea"), chunk("u", 2, "milk"),
                      chunk("u", 3, "coffee tomorrow"), chunk("v", 1, "coffee other")]
            await a.add_chunks(chunks)
            await a.add_chunks(chunks)
            await a.close()
            b = make("bm25_temporal", folder)
            try:
                result = await b.search("coffee", "u", as_of="2025-01-02")
                self.assertEqual(len(result.results), 2)
                self.assertIn("tea", result.results[0].content)
                self.assertIn("milk", result.results[1].content)
            finally:
                await b.close()

    async def test_bm25_pure(self):
        a = make("bm25")
        try:
            await a.add_chunks([chunk("a", 1, "coffee", "tea"), chunk("a", 2, "milk"),
                                chunk("a", 3, "coffee tomorrow")])
            r = await a.search("coffee", "a", as_of="2025-01-02")
            self.assertEqual(len(r.results), 1)
            self.assertIn("coffee", r.results[0].content)
            r2 = await a.search("coffee", "a", as_of="2025-01-03")
            self.assertEqual(len(r2.results), 2)
            self.assertTrue(all("coffee" in x.content for x in r2.results))
            self.assertTrue(all(x.score > 0 for x in r2.results))
        finally:
            await a.close()

    async def test_dense_pure(self):
        a = make("dense")
        v1 = np.array([1.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0], dtype=np.float32)
        a.embed = AsyncMock(side_effect=[[v1, v2], [v1]])
        try:
            await a.add_chunks([chunk("a", 1, "coffee"), chunk("a", 2, "tea")])
            r = await a.search("coffee", "a", as_of="2025-01-02")
            self.assertEqual(len(r.results), 2)
            self.assertIn("coffee", r.results[0].content)
            self.assertAlmostEqual(r.results[0].score, 1.0)
            self.assertAlmostEqual(r.results[1].score, 0.0)
        finally:
            await a.close()

    async def test_hybrid(self):
        a = make("hybrid")
        vec = np.eye(2, dtype=np.float32)
        a.embed = AsyncMock(side_effect=[vec, vec[1:]])
        try:
            await a.add_chunks([chunk("a", 1, "coffee"), chunk("a", 2, "tea")])
            r = await a.search("coffee", "a", as_of="2025-01-02")
            self.assertEqual(len(r.results), 2)
            self.assertAlmostEqual(r.results[0].score, 1/61 + 1/62)
        finally:
            await a.close()

    async def test_bash_scope(self):
        a = make("claude_bash")
        try:
            await a.add_chunks([chunk("a", 1, "coffee"), chunk("a", 2, "tea"), chunk("b", 1, "milk")])
            with patch("src.adapters.tools.claude_search.retrieve", return_value=([0], {})) as call:
                r = await a.search("coffee", "a", as_of="2025-01-01")
                self.assertEqual(call.call_args.args[1], [r.results[0].content])
        finally:
            await a.close()

    def test_guard_and_ids(self):
        command = "grep -inF -m 30 -- 'coffee' records.jsonl"
        self.assertTrue(permitted(command))
        self.assertTrue(permitted("sed -n '1,3p' records.jsonl"))
        for other in (command + " && pwd", "cat .env", "sed -n '1p' ../records.jsonl"):
            self.assertFalse(permitted(other))
        events = [
            {"type": "assistant", "message": {"content": [
                dict(id="id", type="tool_use", name="Grep", input={"pattern": "coffee"})]}},
            {"type": "user", "message": {"content": [{"tool_use_id": "id"}]}},
            {"type": "result", "subtype": "success", "result": '{"answer": "ok", "lines": [2,2,1]}'}]
        ids, meta = parse_events(json.dumps(events), 2, 2)
        self.assertEqual(ids, [1, 0])
        self.assertEqual(meta["direct_answer"], "ok")
        with self.assertRaises(ValueError):
            parse_events(json.dumps(events), 1, 2)
        with self.assertRaises(RuntimeError):
            parse_events(json.dumps(events[1:]), 2, 2)

    def test_lenient_result_parse(self):
        broken = '{"answer": "发现"海口酿酒厂 1987"的瓶子，\n标签泛黄", "lines": [269, 275]}'
        result = parse_result(broken)
        self.assertEqual(result["lines"], [269, 275])
        self.assertIn('"海口酿酒厂 1987"', result["answer"])
        self.assertIn("\n", result["answer"])
        fenced = '```json\n{"answer": "ok", "lines": []}\n```'
        self.assertEqual(parse_result(fenced), {"answer": "ok", "lines": []})
        with self.assertRaises(ValueError):
            parse_result("no json at all")

    def test_plain_text_output(self):
        text = '答案是“牡丹图”，演示了滚针和套针。\n第二行补充说明\n证据行号: 3, 5, 5'
        answer, ids = parse_output(text, 10)
        self.assertIn("牡丹图", answer)
        self.assertEqual(ids, [3, 5, 5])
        answer, ids = parse_output("记录中没有相关信息。\n证据行号: 无", 10)
        self.assertEqual(ids, [])
        self.assertIn("没有相关信息", answer)
        answer, ids = parse_output('{"answer": "ok", "lines": [2]}', 10)
        self.assertEqual((answer, ids), ("ok", [2]))
        embedded = 'I have enough evidence. Let me answer.\n\n{"answer": "回泉州休养", "lines": [2, 4]}'
        self.assertEqual(parse_output(embedded, 10), ("回泉州休养", [2, 4]))
        for bad in ("", "没有证据行号的一段话", "答案\n证据行号: 99"):
            with self.assertRaises(ValueError):
                parse_output(bad, 10)

    def test_quota_detection(self):
        events = [{"type": "result", "result": "API Error: 402 Sorry, your account balance is insufficient"}]
        self.assertIn("402", detect_quota_error(events, ""))
        self.assertEqual(detect_quota_error([{"type": "result", "result": "ok"}], ""), "")
        self.assertTrue(detect_quota_error(None, "insufficient_quota"))

    def test_guard_scope(self):
        with TemporaryDirectory() as folder:
            work = f"{folder}/search"
            inside = f"{work}/records.jsonl"
            config = f"{folder}/config"
            self.assertTrue(evaluate({"tool_name": "Read", "tool_input": {"file_path": inside}}, work, config))
            self.assertFalse(evaluate({"tool_name": "Read", "tool_input": {"file_path": "../x"}}, work, config))
            self.assertTrue(evaluate({"tool_name": "Grep", "tool_input": {"pattern": "x"}}, work, config))
            self.assertTrue(evaluate({"tool_name": "Glob", "tool_input": {"pattern": "*", "path": work}}, work, config))
            self.assertFalse(evaluate({"tool_name": "Glob", "tool_input": {"pattern": "*", "path": "C:/Windows"}}, work, config))
            self.assertFalse(evaluate({"tool_name": "Write", "tool_input": {"file_path": inside}}, work, config))
            spilled = f"{config}/projects/p/session/tool-results/abc.txt"
            other = f"{config}/projects/p/session/transcript.json"
            self.assertTrue(evaluate({"tool_name": "Read", "tool_input": {"file_path": spilled}}, work, config))
            self.assertFalse(evaluate({"tool_name": "Read", "tool_input": {"file_path": other}}, work, config))
            self.assertFalse(evaluate({"tool_name": "Read", "tool_input": {"file_path": spilled}}, work))
            self.assertFalse(evaluate({"tool_name": "Grep", "tool_input": {"pattern": "x", "path": f"{config}/projects/p/session/tool-results"}}, work, config))
