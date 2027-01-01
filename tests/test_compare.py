"""Tests for the compare() CLI subcommand."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

from elliot_eval.main import compare


def _make_results_json(path: Path, results: list[dict]) -> Path:
    payload = {
        "version": "1.0",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "results": results,
    }
    path.write_text(json.dumps(payload))
    return path


def _capture_compare(result_a: str, result_b: str, **kwargs) -> str:
    buf = io.StringIO()
    console = Console(file=buf, highlight=False, markup=False)
    with patch("elliot_eval.utils._RICH_CONSOLE", console):
        compare(result_a, result_b, **kwargs)
    return buf.getvalue()


def test_compare_two_json_files(tmp_path: Path) -> None:
    a = _make_results_json(
        tmp_path / "a.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.70,
            },
        ],
    )
    b = _make_results_json(
        tmp_path / "b.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.75,
            },
        ],
    )
    # Should not raise
    _capture_compare(str(a), str(b))


def test_compare_shows_task(tmp_path: Path) -> None:
    a = _make_results_json(
        tmp_path / "a.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.70,
            },
        ],
    )
    b = _make_results_json(
        tmp_path / "b.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.75,
            },
        ],
    )
    output = _capture_compare(str(a), str(b))
    assert "mmlu" in output


def test_compare_shows_delta(tmp_path: Path) -> None:
    a = _make_results_json(
        tmp_path / "a.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.70,
            },
        ],
    )
    b = _make_results_json(
        tmp_path / "b.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.75,
            },
        ],
    )
    output = _capture_compare(str(a), str(b))
    # Delta = 0.05 → "+0.0500"
    assert "0.0500" in output


def test_compare_accepts_directory(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    _make_results_json(
        dir_a / "results.json",
        [
            {
                "model": "m",
                "task": "vqav2",
                "n_shot": 0,
                "metric": "vqa_score",
                "performance": 0.80,
            },
        ],
    )
    _make_results_json(
        dir_b / "results.json",
        [
            {
                "model": "m",
                "task": "vqav2",
                "n_shot": 0,
                "metric": "vqa_score",
                "performance": 0.82,
            },
        ],
    )
    output = _capture_compare(str(dir_a), str(dir_b))
    assert "vqav2" in output


def test_compare_missing_file_raises(tmp_path: Path) -> None:
    a = _make_results_json(tmp_path / "a.json", [])
    with pytest.raises(FileNotFoundError):
        compare(str(a), str(tmp_path / "nonexistent.json"))


def test_compare_missing_dir_results_json_raises(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_a.mkdir()
    # No results.json inside
    a = _make_results_json(tmp_path / "a.json", [])
    with pytest.raises(FileNotFoundError):
        compare(str(a), str(dir_a))


def test_compare_task_only_in_one_file(tmp_path: Path) -> None:
    a = _make_results_json(
        tmp_path / "a.json",
        [
            {
                "model": "m",
                "task": "mmlu",
                "n_shot": 5,
                "metric": "acc",
                "performance": 0.70,
            },
        ],
    )
    b = _make_results_json(
        tmp_path / "b.json",
        [
            {
                "model": "m",
                "task": "vqav2",
                "n_shot": 0,
                "metric": "vqa_score",
                "performance": 0.75,
            },
        ],
    )
    output = _capture_compare(str(a), str(b))
    assert "mmlu" in output
    assert "vqav2" in output
    # Em dash indicates missing value
    assert "\u2014" in output


def test_compare_empty_results(tmp_path: Path) -> None:
    a = _make_results_json(tmp_path / "a.json", [])
    b = _make_results_json(tmp_path / "b.json", [])
    # Should not raise, just print an empty table
    _capture_compare(str(a), str(b))


def _capture_wide(result_a: str, result_b: str) -> str:
    buf = io.StringIO()
    console = Console(file=buf, highlight=False, markup=False, width=200)
    with patch("elliot_eval.utils._RICH_CONSOLE", console):
        compare(result_a, result_b)
    return buf.getvalue()


def _gsm8k(performance: float, generation: dict | None = None) -> dict:
    return {
        "model": "m",
        "task": "gsm8k",
        "n_shot": 0,
        "metric": "exact_match",
        "performance": performance,
        "generation": generation,
    }


def test_compare_keeps_runs_with_other_settings_apart(tmp_path: Path) -> None:
    a = _make_results_json(
        tmp_path / "a.json",
        [_gsm8k(0.50, {"temperature": 0.0}), _gsm8k(0.30, {"temperature": 0.8})],
    )
    b = _make_results_json(tmp_path / "b.json", [_gsm8k(0.52, {"temperature": 0.0})])
    lines = _capture_wide(str(a), str(b)).splitlines()
    greedy = next(line for line in lines if "temperature=0 " in line)
    sampled = next(line for line in lines if "temperature=0.8" in line)
    assert "0.5000" in greedy and "0.5200" in greedy and "+0.0200" in greedy
    assert "0.3000" in sampled and "0.5200" not in sampled


def test_compare_matches_a_row_without_recorded_settings(tmp_path: Path) -> None:
    a = _make_results_json(tmp_path / "a.json", [_gsm8k(0.50)])
    b = _make_results_json(tmp_path / "b.json", [_gsm8k(0.52, {"temperature": 0.0})])
    output = _capture_wide(str(a), str(b))
    (line,) = [line for line in output.splitlines() if "gsm8k" in line]
    assert "temperature=0" in line and "+0.0200" in line


def test_compare_marks_quantized_and_limited_scores(tmp_path: Path) -> None:
    """Such a score is compared, but never without saying what it is."""
    a = _make_results_json(tmp_path / "a.json", [_gsm8k(0.80)])
    b = _make_results_json(
        tmp_path / "b.json", [{**_gsm8k(0.60), "quantization": "4bit", "limit": 24}]
    )
    output = _capture_wide(str(a), str(b))
    (line,) = [line for line in output.splitlines() if "gsm8k" in line]
    assert "0.8000 " in line and "0.6000 (4bit, limit 24)" in line
    assert "-0.2000" in line


def test_compare_pairs_like_with_like_first(tmp_path: Path) -> None:
    quantized = {"quantization": "4bit"}
    a = _make_results_json(
        tmp_path / "a.json", [{**_gsm8k(0.60), **quantized}, _gsm8k(0.80)]
    )
    b = _make_results_json(
        tmp_path / "b.json", [_gsm8k(0.81), {**_gsm8k(0.63), **quantized}]
    )
    output = _capture_wide(str(a), str(b))
    assert "+0.0100" in output and "+0.0300" in output


def test_compare_keeps_a_run_without_chat_template_apart(tmp_path: Path) -> None:
    # No chat_template_args means the run had no chat template, not that the
    # setting went unrecorded, so it must not be paired with a thinking run.
    thinking_off = _gsm8k(0.40, {"max_gen_toks": 256})
    thinking_off["chat_template_args"] = {"enable_thinking": False}
    a = _make_results_json(tmp_path / "a.json", [_gsm8k(0.50, {"max_gen_toks": 256})])
    b = _make_results_json(tmp_path / "b.json", [thinking_off])
    lines = [
        line for line in _capture_wide(str(a), str(b)).splitlines() if "gsm8k" in line
    ]
    assert len(lines) == 2
    assert not any("-0.1000" in line for line in lines)
    assert any("chat template enable_thinking=false" in line for line in lines)
