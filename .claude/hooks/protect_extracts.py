"""PreToolUse hook: keep the frozen register extracts unchanged.

Drafted with an AI assistant (asked: block any session from regenerating or editing
pv_fr, buildings_fr or roofs_fr, per the rule in TASKS.md), see docs/ai_log.md.

The registers change daily, so rewriting these files would move every number in the paper.
Blocked (exit code 2, reason on stderr, which Claude Code shows to the model):
- Edit, Write or NotebookEdit on one of the three files;
- `rm` or `mv` on one of them in a Bash command;
- `01_get_data.py` run with no source (= all) or with plants, buildings or roofs.
Allowed: `01_get_data.py plants_2026_09` and `01_get_data.py tariffs` (they write other files).
Reads the hook input as JSON on stdin. Standard library only.
"""

import json
import shlex
import sys
from pathlib import PurePath

FROZEN = {"pv_fr.parquet", "buildings_fr.parquet", "roofs_fr.parquet"}
SAFE_SOURCES = {"plants_2026_09", "tariffs"}
SEPARATORS = {";", "&&", "||", "|", "&", "(", ")"}


def split_commands(command):
    """Split a shell command line into simple commands (lists of words)."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:  # unbalanced quotes: fall back to a plain split
        tokens = command.split()
    commands, current = [], []
    for token in tokens:
        if token in SEPARATORS:
            if current:
                commands.append(current)
            current = []
        else:
            current.append(token)
    if current:
        commands.append(current)
    return commands


PREFIXES = {"time", "env", "nohup", "exec"}


def stage01_args(words):
    """Arguments after 01_get_data.py if this simple command runs it, else None.

    A run is the script as the command word, or as the first non-option argument of a
    python interpreter. Commands that only mention the file (cat, grep, git diff, ruff) are not.
    """
    i = 0
    while i < len(words) and (words[i] in PREFIXES or "=" in words[i].split("/")[0]):
        i += 1  # skip prefixes such as `time` and `VAR=value`
    if i >= len(words):
        return None
    head = PurePath(words[i]).name
    if head == "01_get_data.py":
        return words[i + 1 :]
    if head.startswith("python"):
        rest = words[i + 1 :]
        while rest and rest[0].startswith("-"):
            rest = rest[1:]
        if rest and PurePath(rest[0]).name == "01_get_data.py":
            return rest[1:]
    return None


def check_bash(command):
    """Return a reason to block the Bash command, or None."""
    for words in split_commands(command):
        names = [PurePath(w).name for w in words]
        args = stage01_args(words)
        if args is not None:
            sources = [w for w in args if w[:1] != "-"]
            if not sources or not set(sources) <= SAFE_SOURCES:
                return (
                    "stage 01 may only run with plants_2026_09 or tariffs; "
                    "plants, buildings and roofs (and the default, all) rewrite frozen extracts"
                )
        if words and PurePath(words[0]).name in {"rm", "mv"} and FROZEN & set(names[1:]):
            return "rm or mv on a frozen extract"
    return None


def check(payload):
    """Return a reason to block the tool call described by the hook payload, or None."""
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input") or {}
    if tool == "Bash":
        return check_bash(tool_input.get("command", ""))
    if tool in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if PurePath(path).name in FROZEN:
            return f"{PurePath(path).name} is a frozen extract"
    return None


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0  # not a hook payload: never block on a parse error
    reason = check(payload)
    if reason:
        print(f"Blocked by protect_extracts.py: {reason} (see TASKS.md).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
