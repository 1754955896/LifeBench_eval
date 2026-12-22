"""Claude Code PreToolUse permission hook. No project dependencies."""
import json
import os
import re
import sys

BASH_COMMAND = re.compile(
    r"(?:grep -inF -m 30 -- '[^'\r\n\x00]{1,150}'|sed -n '[1-9]\d{0,5}(?:,[1-9]\d{0,5})?p') records.jsonl")


def permitted(command):
    return bool(BASH_COMMAND.fullmatch(command))


def inside(path, root):
    if not root or not isinstance(path, str) or not path:
        return False
    try:
        real = os.path.normcase(os.path.realpath(path))
        base = os.path.normcase(os.path.realpath(root))
        return os.path.commonpath([real, base]) == base
    except (OSError, ValueError):
        return False


def in_tool_results(path, config_dir):
    """Allow reading Claude Code's own spilled tool-result files only."""
    if not config_dir or not inside(path, config_dir):
        return False
    try:
        rel = os.path.relpath(os.path.realpath(path), os.path.realpath(config_dir))
        return "tool-results" in rel.split(os.sep)
    except (OSError, ValueError):
        return False


def evaluate(event, root, tool_results_root=""):
    name = event.get("tool_name")
    args = event.get("tool_input") or {}
    if name == "Bash":
        return permitted(str(args.get("command", "")))
    if name == "Read":
        path = args.get("file_path")
        if tool_results_root and inside(path, tool_results_root):
            return in_tool_results(path, tool_results_root)
        return inside(path, root)
    if name in ("Grep", "Glob"):
        path = args.get("path")
        return path in (None, "") or inside(path, root)
    return False


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else ""
    tool_results_root = sys.argv[2] if len(sys.argv) > 2 else ""
    event = json.loads(sys.stdin.buffer.read())
    allowed = evaluate(event, root, tool_results_root)
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "allow" if allowed else "deny",
        "permissionDecisionReason": "Only searching and reading records.jsonl inside the search directory is permitted."
    }}))
