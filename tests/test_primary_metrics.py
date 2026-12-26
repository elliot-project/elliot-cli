"""Primary-metric resolution for `elliot-eval collect`.

The metric a task reports is declared alongside the task itself in
task-groups.yaml -- a group sets `metric:`, an individual task entry may
override it. These tests pin that contract, and the `fetch_all_metrics`
escape hatch that bypasses it.
"""

import json

import pandas as pd
import pytest

from elliot_eval.main import collect_results
from elliot_eval.task_groups import _load_task_groups_data, primary_metric_map


def test_group_metric_applies_to_every_templated_task():
    """A group's `metric:` reaches every task its {lang} template expands to,
    so adding a language needs no second edit."""
    metrics = primary_metric_map()
    groups = _load_task_groups_data()["task_groups"]
    for name, group in groups.items():
        declared = group.get("metric")
        if not declared:
            continue
        for task in group.get("tasks") or []:
            expected = task.get("metric", declared)
            assert metrics[task["task"]] == expected, (
                f"{name}: {task['task']} resolved to {metrics[task['task']]}, "
                f"expected {expected}"
            )


def test_task_entry_overrides_its_group():
    """dclm-core-22 defaults to acc but scores its generative tasks with
    exact_match and its span tasks with f1."""
    metrics = primary_metric_map()
    assert metrics["arc_easy"] == "acc_norm"
    assert metrics["coqa"] == "f1"
    assert metrics["squadv2"] == "f1"
    assert metrics["jeopardy"] == "exact_match"
    assert metrics["bigbench_operators_generate_until"] == "exact_match"
    assert metrics["boolq"] == "acc"  # falls through to the group default


def test_groups_without_a_metric_declare_nothing():
    """Groups that declare no metric leave their tasks out of the map, which is
    what makes collect fall back to keeping every metric."""
    metrics = primary_metric_map()
    groups = _load_task_groups_data()["task_groups"]
    for name, group in groups.items():
        if group.get("metric"):
            continue
        for task in group.get("tasks") or []:
            if "metric" in task:
                continue
            assert task["task"] not in metrics or metrics[task["task"]], name


def _write_result(tmp_path, task, metrics):
    run = tmp_path / "run"
    run.mkdir()
    (run / "jobs.csv").write_text(
        f"model_path,task_path,n_shot,eval_suite\nm,{task},0,lm-eval-harness\n"
    )
    (run / "r.json").write_text(
        json.dumps(
            {
                "results": {task: metrics},
                "configs": {task: {}},
                "n-shot": {task: 0},
                "model_name": "m",
            }
        )
    )
    return run


@pytest.mark.parametrize(
    "fetch_all, expected",
    [(False, {"acc_norm"}), (True, {"acc", "acc_norm", "acc_norm_stderr"})],
)
def test_fetch_all_metrics_flag(tmp_path, fetch_all, expected):
    """Default keeps only the declared primary metric; the flag keeps all.

    metric_name keeps the engine's ``,<filter>`` suffix (``acc_norm,none``),
    which is what the dashboard and the existing CSVs key on."""
    run = _write_result(
        tmp_path,
        "arc_easy",
        {"acc,none": 0.5, "acc_norm,none": 0.6, "acc_norm_stderr,none": 0.01},
    )
    out = tmp_path / "out.csv"
    collect_results(str(run), str(out), fetch_all_metrics=fetch_all)
    df = pd.read_csv(out)
    assert {m.split(",")[0] for m in df["metric_name"]} == expected


def test_missing_declared_metric_drops_the_task(tmp_path, caplog, monkeypatch):
    """If the declared metric is absent from a result the task is reported and
    left out, never silently replaced by another metric: a renamed engine key
    must surface, and ``collect --check`` then lists the job as missing."""
    # collect_results re-installs the rich root handler, which hides records
    # from caplog; keep pytest's handler in place for this test.
    monkeypatch.setattr("elliot_eval.results._setup_logging", lambda *a, **k: None)
    run = _write_result(tmp_path, "arc_easy", {"acc,none": 0.5})
    out = tmp_path / "out.csv"
    with caplog.at_level("WARNING"):
        collect_results(str(run), str(out), fetch_all_metrics=False)
    assert not out.exists()
    assert "No numeric metric for 'arc_easy'" in caplog.text


def test_bpb_corpus_reports_bits_per_byte(tmp_path):
    """wikitext reports three perplexity metrics. Only bits_per_byte is kept, and
    lm-eval's "N/A" stderr for it is not numeric, so it is skipped."""
    run = _write_result(
        tmp_path,
        "wikitext",
        {
            "word_perplexity,none": 40.0,
            "word_perplexity_stderr,none": "N/A",
            "byte_perplexity,none": 1.8,
            "byte_perplexity_stderr,none": "N/A",
            "bits_per_byte,none": 0.85,
            "bits_per_byte_stderr,none": "N/A",
        },
    )
    out = tmp_path / "out.csv"
    collect_results(str(run), str(out), fetch_all_metrics=False)
    df = pd.read_csv(out)
    assert list(df["metric_name"]) == ["bits_per_byte,none"]
    assert list(df["performance"]) == [0.85]
