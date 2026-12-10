"""Tests for the PreToolUse hook that protects the frozen register extracts.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "protect_extracts.py"


def run_hook(tool_name, tool_input):
    payload = json.dumps({"tool_name": tool_name, "tool_input": tool_input})
    result = subprocess.run(
        [sys.executable, str(HOOK)], input=payload, capture_output=True, text=True, check=False
    )
    return result.returncode


@pytest.mark.parametrize(
    "command",
    [
        "python code/01_get_data.py",
        "python code/01_get_data.py plants",
        "python code/01_get_data.py roofs",
        "python code/01_get_data.py tariffs buildings",
        "cd x && python code/01_get_data.py",
        "source .venv/bin/activate; python code/01_get_data.py plants_2026_09 roofs",
        "rm data/processed/pv_fr.parquet",
        "mv data/processed/roofs_fr.parquet /tmp/",
        ".venv/bin/python -u code/01_get_data.py",
        "time python3 code/01_get_data.py buildings",
        "./code/01_get_data.py",
    ],
)
def test_blocks_commands_that_rewrite_frozen_extracts(command):
    assert run_hook("Bash", {"command": command}) == 2


@pytest.mark.parametrize(
    "command",
    [
        "python code/01_get_data.py plants_2026_09",
        "python code/01_get_data.py tariffs",
        "python code/01_get_data.py plants_2026_09 tariffs",
        "pytest -q",
        "python -c \"import pandas as pd; pd.read_parquet('data/processed/pv_fr.parquet')\"",
        "git diff --stat data/processed/buildings_fr.parquet",
        "jupyter nbconvert --to notebook --execute code/02_clean.ipynb",
        "cat code/01_get_data.py",
        "grep -n SOURCES code/01_get_data.py",
        "git diff -- code/01_get_data.py",
        "ruff check code/01_get_data.py",
        "sed -n 1,20p code/01_get_data.py | head",
    ],
)
def test_allows_other_commands(command):
    assert run_hook("Bash", {"command": command}) == 0


@pytest.mark.parametrize("name", ["pv_fr.parquet", "buildings_fr.parquet", "roofs_fr.parquet"])
def test_blocks_edits_of_frozen_extracts(name):
    assert run_hook("Write", {"file_path": f"/repo/data/processed/{name}"}) == 2


def test_allows_edits_of_other_files():
    assert run_hook("Edit", {"file_path": "/repo/data/processed/tariffs_fr.parquet"}) == 0
    assert run_hook("Edit", {"file_path": "/repo/code/helpers.py"}) == 0


def test_never_blocks_on_bad_input():
    result = subprocess.run(
        [sys.executable, str(HOOK)], input="not json", capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
