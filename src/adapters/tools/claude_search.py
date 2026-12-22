"""Use the Claude Code CLI with the active CC Switch Claude settings."""
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from dotenv import dotenv_values

TOOLS = ("Grep", "Glob", "Read")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROMPT_FILE = Path(__file__).with_name("claude_bash_prompt.md")


class SearchConfigError(RuntimeError):
    """Environment/setup problem; retrying per question cannot fix it."""


class QuotaError(SearchConfigError):
    """Provider account/quota exhausted; abort the whole run instead of retrying."""


def detect_quota_error(events, err_text):
    texts = [err_text or ""]
    if events and isinstance(events[-1], dict):
        texts.append(str(events[-1].get("result") or ""))
    for text in texts:
        low = text.lower()
        if ("api error: 402" in low or "balance is insufficient" in low
                or "insufficient balance" in low or "insufficient_quota" in low):
            return text.strip()[:200]
    return ""


def executable():
    binary = os.getenv("CLAUDE_CODE_BIN") or shutil.which("claude.exe" if os.name == "nt" else "claude")
    if binary:
        return binary
    extensions = Path.home() / ".vscode/extensions"
    found = list(extensions.glob("anthropic.claude-code-*/resources/native-binary/claude.exe"))
    if not found:
        raise SearchConfigError("Set CLAUDE_CODE_BIN to the Claude Code executable")
    return str(max(found, key=lambda p: p.stat().st_mtime))


def git_bash():
    git = shutil.which("git")
    bases = [Path(git).resolve().parent.parent, Path(git).resolve().parent.parent.parent] if git else []
    bases += [Path(r"C:/Program Files/Git"), Path(r"C:/Program Files (x86)/Git")]
    for base in bases:
        for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
            candidate = base / rel
            if candidate.exists():
                return str(candidate)
    return None


def experiment_llm_env():
    """LLM provider for Claude Code, read from LifeBench_eval/.env (LLM_* keys)."""
    path = Path(os.environ.get("LIFEBENCH_ENV_FILE", PROJECT_ROOT / ".env"))
    values = dotenv_values(path) if path.exists() else {}

    def get(name):
        value = values.get(name) or os.environ.get(name)
        return str(value).strip() if value else ""

    env = {}
    if get("LLM_BASE_URL"):
        env["ANTHROPIC_BASE_URL"] = get("LLM_BASE_URL")
    if get("LLM_API_KEY"):
        env["ANTHROPIC_AUTH_TOKEN"] = get("LLM_API_KEY")
    if get("LLM_MODEL"):
        model = get("LLM_MODEL")
        env["ANTHROPIC_MODEL"] = model
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
        env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
    return env


def environment():
    # Do not inherit API keys from the parent process; provider comes from .env, then ~/.claude/settings.json.
    keys = ("PATH", "SystemRoot", "COMSPEC", "PATHEXT", "TEMP", "TMP", "HOME",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "ProgramFiles", "LANG",
            "CLAUDE_CODE_GIT_BASH_PATH", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    settings = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "settings.json"
    config = json.loads(settings.read_text("utf-8-sig")).get("env", {}) if settings.exists() else {}
    provider = {k: str(v) for k, v in config.items()
                if k.startswith("ANTHROPIC_") or k == "API_TIMEOUT_MS"}
    provider.update(experiment_llm_env())
    env.update(provider)
    if not (env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY")):
        raise SearchConfigError("Set LLM_API_KEY in LifeBench_eval/.env or select a provider in CC Switch")
    if os.name == "nt" and "CLAUDE_CODE_GIT_BASH_PATH" not in env:
        bash = git_bash()
        if not bash:
            raise SearchConfigError("Set CLAUDE_CODE_GIT_BASH_PATH to Git Bash")
        env["CLAUDE_CODE_GIT_BASH_PATH"] = bash
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def repair_result(text):
    """Recover {"answer": ..., "lines": [...]} when unescaped quotes/newlines break JSON."""
    answer_key = re.search(r'"answer"\s*:\s*"', text)
    lines_keys = list(re.finditer(r'"lines"\s*:\s*\[', text))
    if not answer_key or not lines_keys:
        return None
    lines_key = lines_keys[-1]
    if lines_key.start() < answer_key.end():
        return None
    bracket = lines_key.end() - 1
    close = text.find("]", bracket)
    if close == -1:
        return None
    try:
        lines = json.loads(text[bracket:close + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(lines, list):
        return None
    raw = text[answer_key.end():lines_key.start()].rstrip()
    if raw.endswith(","):
        raw = raw[:-1].rstrip()
    if raw.endswith('"'):
        raw = raw[:-1]
    fixed, backslashes = [], 0
    for ch in raw:
        if ch == '"':
            fixed.append(ch if backslashes % 2 else '\\"')
            backslashes = 0
        elif ch == "\\":
            fixed.append(ch)
            backslashes += 1
        elif ch == "\n":
            fixed.append("\\n")
            backslashes = 0
        elif ch == "\r":
            backslashes = 0
        elif ch == "\t":
            fixed.append("\\t")
            backslashes = 0
        else:
            fixed.append(ch)
            backslashes = 0
    try:
        answer = json.loads('"' + "".join(fixed) + '"')
    except json.JSONDecodeError:
        answer = raw
    return {"answer": answer, "lines": lines}


def parse_result(text):
    text = (text or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        error = exc
    start, end = text.find("{"), text.rfind("}")
    candidate = text[start:end + 1] if start != -1 and end > start else text
    if candidate is not text:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            error = exc
    repaired = repair_result(candidate)
    if repaired is not None:
        return repaired
    raise error


MARKER = re.compile(
    r"^\s*(?:[-*]\s*)?(?:证据行号|证据|行号|evidence|lines?)\s*[:：=]\s*(.*)$", re.IGNORECASE)


def parse_text_result(text):
    lines = (text or "").splitlines()
    for index in range(len(lines) - 1, max(-1, len(lines) - 5), -1):
        match = MARKER.match(lines[index].strip())
        if not match:
            continue
        answer = "\n".join(lines[:index]).strip()
        if not answer:
            raise ValueError("Claude Code returned no answer")
        raw = match.group(1).strip().strip("[]() ")
        if raw.lower() in ("", "无", "none", "-"):
            return answer, []
        return answer, [int(n) for n in re.findall(r"\d+", raw)]
    raise ValueError("Claude Code returned no evidence marker")


def parse_output(text, count):
    stripped = (text or "").strip()
    if not stripped:
        raise ValueError("Claude Code returned no answer")
    try:
        result = parse_result(stripped)
    except json.JSONDecodeError:
        result = None
    if isinstance(result, dict) and isinstance(result.get("answer"), str):
        ids = result.get("lines", [])
        if not isinstance(ids, list) or any(type(i) is not int or not 1 <= i <= count for i in ids):
            raise ValueError("Claude Code returned invalid evidence line numbers")
        return result["answer"], ids
    answer, ids = parse_text_result(stripped)
    if any(type(i) is not int or not 1 <= i <= count for i in ids):
        raise ValueError("Claude Code returned invalid evidence line numbers")
    return answer, ids


def parse_events(output, count, k):
    events = json.loads(output)
    calls = {b["id"]: b for e in events if e["type"] == "assistant"
             for b in e["message"]["content"] if b.get("type") == "tool_use"
             and b.get("name") in TOOLS}
    successful = [b["tool_use_id"] for e in events if e["type"] == "user"
                  for b in e["message"]["content"] if isinstance(b, dict)
                  and b.get("tool_use_id") in calls and not b.get("is_error")]
    last = events[-1]
    if last.get("subtype") != "success" or last.get("is_error") or not successful:
        raise RuntimeError("Claude Code did not complete a successful search")
    answer, ids = parse_output(last["result"], count)
    used = sorted({calls[i].get("name") for i in successful})
    return [i - 1 for i in dict.fromkeys(ids)][:k], {
        "direct_answer": answer,
        "search_calls": len(successful), "tools_used": used,
        "turns": last.get("num_turns"), "usage": last.get("usage"),
        "models": list(last.get("modelUsage", {}))}


def summarize_events(events):
    trace = []
    for event in events or []:
        if not isinstance(event, dict) or event.get("type") not in ("assistant", "user"):
            continue
        content = (event.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            entry = {"role": event["type"], "type": kind}
            if event.get("timestamp"):
                entry["timestamp"] = event["timestamp"]
            if kind == "thinking":
                entry["text"] = block.get("thinking", "")
            elif kind == "text":
                entry["text"] = block.get("text", "")
            elif kind == "tool_use":
                entry.update(id=block.get("id"), name=block.get("name"), input=block.get("input"))
            elif kind == "tool_result":
                value = block.get("content")
                if not isinstance(value, str):
                    value = json.dumps(value, ensure_ascii=False)
                entry.update(tool_use_id=block.get("tool_use_id"),
                             is_error=bool(block.get("is_error")), content=value)
            else:
                continue
            trace.append(entry)
    return trace


def summarize_result(event):
    keys = ("subtype", "is_error", "num_turns", "duration_ms", "duration_api_ms",
            "total_cost_usd", "stop_reason", "usage", "modelUsage",
            "permission_denials", "result")
    return {key: event[key] for key in keys if isinstance(event, dict) and key in event}


def save_trace(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")


async def retrieve(query, texts, k, opts, trace_path=None):
    attempts = max(1, int(opts.get("retries", 3)))
    failures = []
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            ids, usage = await _retrieve_once(query, texts, k, opts, trace_path, attempt)
            usage["attempts"] = attempt
            if failures:
                usage["failed_attempts"] = failures
                attach_failures(trace_path, failures)
            return ids, usage
        except SearchConfigError:
            raise
        except Exception as exc:
            last_error = exc
            info = getattr(exc, "attempt_info", None) or {
                "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            failures.append(info)
            if attempt < attempts:
                await asyncio.sleep(2 * attempt)
    if last_error is not None:
        setattr(last_error, "failed_attempts", failures)
        attach_failures(trace_path, failures)
    raise last_error


def attach_failures(trace_path, failures):
    if not trace_path or not Path(trace_path).exists():
        return
    try:
        trace = json.loads(Path(trace_path).read_text("utf8"))
        trace["failed_attempts"] = failures
        save_trace(trace_path, trace)
    except (OSError, json.JSONDecodeError):
        pass


def build_prompt(query, count, k):
    template = PROMPT_FILE.read_text("utf8")
    return (template.replace("{{RECORDS}}", str(count))
            .replace("{{K}}", str(k))
            .replace("{{QUESTION}}", json.dumps(query, ensure_ascii=False)))


async def _retrieve_once(query, texts, k, opts, trace_path=None, attempt=1):
    started = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    guard = Path(__file__).with_name("bash_guard.py").resolve()
    prompt = build_prompt(query, len(texts), k)
    if attempt > 1:
        prompt += ("\n\nReminder: your previous attempt did not return the required JSON. "
                   'Return ONLY a single JSON object {"answer": ..., "lines": [...]} '
                   "as your final visible text message, with no other text and no markdown fences.")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = environment()
        config_dir = root / "config"
        env["CLAUDE_CONFIG_DIR"] = str(config_dir)
        work = root / "search"
        work.mkdir()
        (work / "records.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts), encoding="utf8")
        hook = (f'"{Path(sys.executable).as_posix()}" -I "{guard.as_posix()}" '
                f'"{work.resolve().as_posix()}" "{config_dir.resolve().as_posix()}"')
        settings = {"hooks": {"PreToolUse": [{"matcher": "|".join(TOOLS), "hooks": [
            {"type": "command", "command": hook}]}]}}
        proc = await asyncio.create_subprocess_exec(
            executable(), "-p", "--verbose", "--output-format", "json",
            "--tools", ",".join(TOOLS), "--permission-mode", "dontAsk",
            "--setting-sources", "", "--settings", json.dumps(settings),
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--no-session-persistence", "--disable-slash-commands",
            "--max-turns", str(opts["max_turns"]), cwd=work, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        events, err_text = None, ""
        try:
            try:
                out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), opts["timeout"])
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            err_text = err.decode("utf8", "replace")
            try:
                events = json.loads(out)
            except json.JSONDecodeError:
                events = None
            quota_text = detect_quota_error(events, err_text)
            if quota_text:
                raise QuotaError("Provider quota exhausted: " + quota_text)
            if proc.returncode:
                raise RuntimeError("Claude Code exit %s. Check provider, flags and turn limit.\n%s"
                                   % (proc.returncode, err_text[-2000:]))
            ids, usage = parse_events(out, len(texts), k)
        except Exception as exc:
            summary = summarize_result(events[-1]) if events else None
            if trace_path:
                save_trace(trace_path, {
                    "query": query, "started_at": started_at, "attempt": attempt,
                    "duration_s": round(time.time() - started, 3), "records": len(texts),
                    "error": str(exc), "stderr": err_text[-4000:],
                    "result": summary,
                    "events": summarize_events(events),
                })
            try:
                exc.attempt_info = {
                    "attempt": attempt,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "duration_s": round(time.time() - started, 3),
                    "result_preview": str((summary or {}).get("result") or "")[:300],
                    "stop_reason": (summary or {}).get("stop_reason"),
                    "num_turns": (summary or {}).get("num_turns"),
                    "output_tokens": ((summary or {}).get("usage") or {}).get("output_tokens"),
                }
            except Exception:
                pass
            raise
        if trace_path:
            save_trace(trace_path, {
                "query": query, "started_at": started_at, "attempt": attempt,
                "duration_s": round(time.time() - started, 3), "records": len(texts),
                "answer": usage.get("direct_answer"),
                "lines": [i + 1 for i in ids],
                "search_calls": usage.get("search_calls"),
                "tools_used": usage.get("tools_used"),
                "usage": usage.get("usage"), "models": usage.get("models"),
                "result": summarize_result(events[-1]) if events else None,
                "events": summarize_events(events),
            })
        return ids, usage
