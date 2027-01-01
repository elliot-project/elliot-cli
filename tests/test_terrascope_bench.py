"""Tests for the TerraScope-Bench contrib benchmark integration."""

import csv
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from elliot_eval.core.base_metric import BaseMetric
from elliot_eval.core.base_model_adapter import BaseModelAdapter
from elliot_eval.core.base_task import BaseTask
from elliot_eval.task_groups import (
    _collect_dataset_specs,
    _collect_hf_dataset_files,
    _expand_task_groups,
    get_all_task_group_names,
)

TS_GROUP = "image-terrascope-bench"
TS_TASK = "terrascope_bench"
TS_SUITE = "terrascope_bench"
TS_DATA_REPO = "sy1998/TerraScope-Bench"
TS_DATA_REVISION = "c00191b737bc01044e3de93fb4f18c5f33b83564"
TS_DATA_FILE = "data/TerraScope_bench.parquet"
TS_MODEL = "sy1998/TerraScope"


# ---------------------------------------------------------------------------
# Task group integration (registry → task_groups merge → scheduling helpers)
# ---------------------------------------------------------------------------


class TestTaskGroup:
    def test_task_group_listed(self):
        assert TS_GROUP in get_all_task_group_names()

    def test_expands_to_one_zero_shot_task(self):
        expanded = _expand_task_groups([TS_GROUP])
        assert [(r.task, r.n_shot, r.suite) for r in expanded] == [(TS_TASK, 0, TS_SUITE)]

    def test_benchmark_file_staged_at_pinned_revision(self):
        assert _collect_hf_dataset_files([TS_GROUP]) == [
            {
                "repo_id": TS_DATA_REPO,
                "patterns": [TS_DATA_FILE],
                "revision": TS_DATA_REVISION,
            }
        ]

    def test_no_load_dataset_pre_download(self):
        # The parquet is fetched as a file; nothing goes through load_dataset().
        assert _collect_dataset_specs([TS_GROUP]) == []

    def test_primary_metric_mapped(self):
        from elliot_eval.results import _load_task_metrics

        assert _load_task_metrics()[TS_TASK] == "avg_accuracy"

    def test_reported_accuracies_have_a_native_scale(self):
        """A metric without a scale entry renders a blank normalized column."""
        from elliot_eval.results import METRIC_NATIVE_SCALE

        assert METRIC_NATIVE_SCALE["avg_accuracy"] == 1.0
        assert METRIC_NATIVE_SCALE["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------


class TestTerraScopeBenchTask:
    @pytest.fixture
    def task(self):
        from elliot_eval.contrib.terrascope_bench.task import TerraScopeBenchTask

        return TerraScopeBenchTask()

    def test_is_base_task(self, task):
        assert isinstance(task, BaseTask)

    def test_name(self, task):
        assert task.name == TS_TASK

    def test_engine_task_name_defaults_to_name(self, task):
        assert task.engine_task_name == TS_TASK

    def test_suite(self, task):
        assert task.suite == TS_SUITE

    def test_n_shots_zero_only(self, task):
        assert task.n_shots == [0]

    def test_primary_metric(self, task):
        assert task.primary_metric == "avg_accuracy"

    def test_task_group_name(self, task):
        assert task.task_group_name == TS_GROUP

    def test_no_auxiliary_models(self, task):
        # TerraScope's SAM-2 grounding encoder ships inside the checkpoint.
        assert task.hf_models == []

    def test_dataset_specs_empty(self, task):
        assert task.dataset_specs == []

    def test_hf_dataset_files(self, task):
        assert task.hf_dataset_files == [
            {
                "repo_id": TS_DATA_REPO,
                "patterns": [TS_DATA_FILE],
                "revision": TS_DATA_REVISION,
            }
        ]

    def test_to_task_groups_dict_structure(self):
        from elliot_eval.contrib.terrascope_bench.task import TerraScopeBenchTask

        d = TerraScopeBenchTask.to_task_groups_dict()
        group = d["task_groups"][TS_GROUP]
        assert group["suite"] == TS_SUITE
        assert group["n_shots"] == [0]
        assert group["description"]
        assert [t["task"] for t in group["tasks"]] == [TS_TASK]
        assert group["tasks"][0]["hf_dataset_files"][0]["revision"] == TS_DATA_REVISION
        assert d["task_metrics"] == {TS_TASK: "avg_accuracy"}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _record(answer, response=None, predicted=..., task_type="boundary_detection"):
    """A record as infer_terrascope_bench.py writes it."""
    if response is None:
        response = f"<think>reasoning</think><answer>{answer}</answer>"
    if predicted is ...:
        predicted = _script_extract_answer(response)
    return {
        "image": "patch.png",
        "question": "q",
        "predicted_answer": predicted,
        "gt_answer": answer,
        "response": response,
        "task_type": task_type,
    }


def _script_extract_answer(response):
    """extract_answer() of infer_terrascope_bench.py, for the fake records."""
    if not response:
        return None
    block = re.search(
        r"<answer>\s*(.*?)\s*</answer>", response, flags=re.DOTALL | re.IGNORECASE
    )
    raw_ans = block.group(1).strip() if block else response.strip()
    letter = re.match(r"^\s*([A-Da-d])[\.\)]?\s*", raw_ans)
    return letter.group(1).upper() if letter else raw_ans


class TestAnswerNormalisation:
    """norm_ans / maybe_parse_from_response are TerraScope's scorer, unchanged."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("A", "A"),
            ("c", "C"),
            ("  B. 25%", "B"),
            ("D) 300 m", "D"),
            ("Yes", "YES"),
            # a leading A-D only counts as a letter when a word boundary follows
            ("Approximately 30%", "APPROXIMATELY 30%"),
            ("", ""),
            ({"option_id": " b "}, "B"),
            ({"text": "C. 40%"}, "C"),
            ({"text": "b) 20%"}, "B"),
            ({"text": "About 20%"}, "About 20%"),
            ({"text": "forest"}, "forest"),
            ({}, ""),
            (None, "NONE"),
            (3, "3"),
        ],
    )
    def test_norm_ans(self, value, expected):
        from elliot_eval.contrib.terrascope_bench.metrics import norm_ans

        assert norm_ans(value) == expected

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("<think>x</think><answer>C</answer>", "C"),
            ("<ANSWER>\n option b \n</ANSWER>", "B"),
            ("<answer>none of them</answer>", None),
            ("C", None),
            ("", None),
            (None, None),
        ],
    )
    def test_maybe_parse_from_response(self, response, expected):
        from elliot_eval.contrib.terrascope_bench.metrics import maybe_parse_from_response

        assert maybe_parse_from_response({"response": response}) == expected


class TestIsCorrect:
    def test_correct_letter(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert is_correct(_record("C"))

    def test_wrong_letter(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert not is_correct(_record("C", response="<answer>A</answer>"))

    def test_case_and_punctuation_are_normalised(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert is_correct(_record("C", predicted="c. 40%"))

    def test_missing_prediction_falls_back_to_answer_tag(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert is_correct(_record("B", response="<answer>B</answer>", predicted=None))

    def test_empty_response_is_wrong(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert not is_correct(_record("A", response=""))

    def test_unparsable_response_is_wrong(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        rec = _record("A", response="The answer is probably A")
        assert rec["predicted_answer"] == "The answer is probably A"
        assert not is_correct(rec)

    def test_option_text_instead_of_letter_is_wrong(self):
        """The original scorer compares letters: answering 'Yes' for 'A. Yes' is wrong."""
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert not is_correct(_record("A", response="<answer>Yes</answer>"))

    def test_missing_ground_truth_is_wrong(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert not is_correct(_record("", response="<answer></answer>", predicted=""))

    def test_non_dict_is_wrong(self):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        assert not is_correct(None)


class TestAccuracyMetrics:
    @pytest.fixture
    def samples(self):
        # BRD: 1/1 correct; CA: 1/3 correct
        return [
            _record("A", task_type="boundary_detection"),
            _record("B", task_type="coverage_percentage"),
            _record("B", response="<answer>A</answer>", task_type="coverage_percentage"),
            _record("C", response="", task_type="coverage_percentage"),
        ]

    def test_metric_classes_are_base_metrics(self):
        from elliot_eval.contrib.terrascope_bench.metrics import (
            Accuracy,
            AvgAccuracy,
            TaskAccuracy,
        )

        for metric in (Accuracy(), AvgAccuracy(), TaskAccuracy("absolute_area")):
            assert isinstance(metric, BaseMetric)

    def test_names(self):
        from elliot_eval.contrib.terrascope_bench.metrics import (
            Accuracy,
            AvgAccuracy,
            TaskAccuracy,
        )

        assert Accuracy().name == "accuracy"
        assert AvgAccuracy().name == "avg_accuracy"
        assert TaskAccuracy("coverage_percentage").name == "acc_CA"
        assert TaskAccuracy("absolute_area").name == "acc_AQ"
        assert TaskAccuracy("comparative_ranking").name == "acc_CR"
        assert TaskAccuracy("boundary_detection").name == "acc_BRD"
        assert TaskAccuracy("distance_measurement").name == "acc_DM"
        assert TaskAccuracy("building_change").name == "acc_building_change"

    def test_accuracy_is_micro(self, samples):
        from elliot_eval.contrib.terrascope_bench.metrics import Accuracy

        assert Accuracy().compute(samples) == pytest.approx(2 / 4)

    def test_avg_accuracy_is_macro(self, samples):
        from elliot_eval.contrib.terrascope_bench.metrics import AvgAccuracy

        assert AvgAccuracy().compute(samples) == pytest.approx((1 + 1 / 3) / 2)

    def test_task_accuracy_selects_its_task(self, samples):
        from elliot_eval.contrib.terrascope_bench.metrics import TaskAccuracy

        assert TaskAccuracy("coverage_percentage").compute(samples) == pytest.approx(
            1 / 3
        )
        assert TaskAccuracy("boundary_detection").compute(samples) == 1.0
        assert TaskAccuracy("absolute_area").compute(samples) == 0.0

    def test_empty_input_scores_zero(self):
        from elliot_eval.contrib.terrascope_bench.metrics import Accuracy, AvgAccuracy

        assert Accuracy().compute([]) == 0.0
        assert AvgAccuracy().compute([]) == 0.0

    def test_null_samples_count_as_wrong(self):
        from elliot_eval.contrib.terrascope_bench.metrics import Accuracy

        assert Accuracy().compute([_record("A"), None]) == pytest.approx(0.5)

    def test_aggregate(self, samples):
        from elliot_eval.contrib.terrascope_bench.metrics import aggregate

        metrics = aggregate(samples)
        assert list(metrics)[:2] == ["avg_accuracy", "accuracy"]
        assert metrics["avg_accuracy"] == pytest.approx((1 + 1 / 3) / 2)
        assert metrics["accuracy"] == pytest.approx(0.5)
        assert metrics["acc_CA"] == pytest.approx(1 / 3)
        assert metrics["acc_BRD"] == 1.0
        assert metrics["n_samples"] == 4
        assert metrics["n_correct"] == 2
        assert metrics["n_task_types"] == 2
        assert metrics["n_empty_response"] == 1
        assert metrics["n_samples_CA"] == 3
        assert metrics["n_samples_BRD"] == 1
        # Task types absent from the run are not reported as 0.
        assert "acc_AQ" not in metrics

    def test_aggregate_never_reports_iou(self, samples):
        from elliot_eval.contrib.terrascope_bench.metrics import aggregate

        assert not any("iou" in key.lower() for key in aggregate(samples))

    def test_task_columns_follow_paper_order(self):
        from elliot_eval.contrib.terrascope_bench.metrics import aggregate

        samples = [
            _record("A", task_type=t)
            for t in (
                "distance_measurement",
                "boundary_detection",
                "comparative_ranking",
                "absolute_area",
                "coverage_percentage",
            )
        ]
        acc_keys = [k for k in aggregate(samples) if k.startswith("acc_")]
        assert acc_keys == ["acc_CA", "acc_AQ", "acc_CR", "acc_BRD", "acc_DM"]


# ---------------------------------------------------------------------------
# Model adapter and flags
# ---------------------------------------------------------------------------


class TestModelAdapter:
    @pytest.fixture
    def adapter_cls(self):
        from elliot_eval.contrib.terrascope_bench.adapter import (
            TerraScopeBenchModelAdapter,
        )

        return TerraScopeBenchModelAdapter

    def test_is_base_model_adapter(self, adapter_cls):
        assert isinstance(adapter_cls(TS_MODEL), BaseModelAdapter)
        assert adapter_cls(TS_MODEL).model_path == TS_MODEL

    @pytest.mark.parametrize(
        "model_path",
        [TS_MODEL, "someone/terrascope-ft-v2", "/not/on/this/machine/TerraScope-8B/"],
    )
    def test_terrascope_names(self, adapter_cls, model_path):
        assert adapter_cls(model_path).to_contrib_flags() == "terrascope"

    @pytest.mark.parametrize(
        "model_path",
        ["OpenGVLab/InternVL3-2B", "ByteDance/Sa2VA-8B", "terrascope-org/Qwen2-VL"],
    )
    def test_other_models_use_vlm_backend(self, adapter_cls, model_path):
        assert adapter_cls(model_path).to_contrib_flags() == "vlm"

    def test_local_checkpoint_detected_by_remote_code(self, adapter_cls, tmp_path):
        ckpt = tmp_path / "my-finetune"
        ckpt.mkdir()
        (ckpt / "modeling_sa2va_chat.py").write_text(
            "class M:\n    def predict_forward_with_grounding(self, image=None):\n"
            "        pass\n"
        )
        assert adapter_cls(str(ckpt)).to_contrib_flags() == "terrascope"

    def test_local_checkpoint_without_grounding_api(self, adapter_cls, tmp_path):
        """A local directory is judged by its code, not by its name."""
        ckpt = tmp_path / "terrascope-but-not-really"
        ckpt.mkdir()
        (ckpt / "modeling_internvl.py").write_text("def predict_forward():\n    pass\n")
        assert adapter_cls(str(ckpt)).to_contrib_flags() == "vlm"

    def test_detect_model_flags_delegates_to_adapter(self):
        from elliot_eval.contrib.terrascope_bench.suite import detect_model_flags

        assert detect_model_flags(TS_MODEL) == "terrascope"
        assert detect_model_flags("OpenGVLab/InternVL3-2B") == "vlm"

    @pytest.mark.parametrize(
        ("model_path", "expected_suite"),
        [
            (TS_MODEL, "terrascope_bench:terrascope"),
            ("OpenGVLab/InternVL3-2B", "terrascope_bench:vlm"),
        ],
    )
    def test_runner_resolves_suite(self, model_path, expected_suite):
        from elliot_eval.constants import EvaluationJob
        from elliot_eval.runner import EvalRunner

        job = EvaluationJob(
            model_path=model_path, task_path=TS_TASK, n_shot=0, eval_suite=TS_SUITE
        )
        assert EvalRunner().resolve_suite(job) == expected_suite


# ---------------------------------------------------------------------------
# Suite protocol
# ---------------------------------------------------------------------------


class TestSuiteProtocol:
    @pytest.fixture
    def suite(self):
        from elliot_eval.contrib.terrascope_bench import suite

        return suite

    def test_discovered_by_registry(self, suite):
        from elliot_eval import registry

        assert registry.get_suite(TS_SUITE) is suite

    def test_suite_name(self, suite):
        assert suite.SUITE_NAME == TS_SUITE

    def test_cluster_env_vars(self, suite):
        # TERRASCOPE_DIR is checked by run() for TerraScope models only.
        assert suite.CLUSTER_ENV_VARS == []

    def test_task_groups_structure(self, suite):
        assert set(suite.TASK_GROUPS) == {"task_groups", "task_metrics"}
        assert suite.TASK_GROUPS["task_groups"][TS_GROUP]["suite"] == TS_SUITE
        assert suite.TASK_GROUPS["task_metrics"] == {TS_TASK: "avg_accuracy"}

    def test_parse_results_claims_own_output(self, suite):
        data = {
            "model_name_or_path": TS_MODEL,
            "results": {
                TS_TASK: {
                    "avg_accuracy": 0.72,
                    "accuracy": 0.74,
                    "acc_BRD": 0.8,
                    "n_samples": 3549,
                }
            },
            "configs": {TS_TASK: {"num_fewshot": 0, "limit": None}},
        }
        assert suite.parse_results(data) == (
            TS_MODEL,
            TS_TASK,
            0,
            {"avg_accuracy": 0.72, "accuracy": 0.74, "acc_BRD": 0.8, "n_samples": 3549.0},
        )

    def test_parse_results_without_configs(self, suite):
        data = {"model_name_or_path": "m", "results": {TS_TASK: {"avg_accuracy": 0.5}}}
        assert suite.parse_results(data) == ("m", TS_TASK, 0, {"avg_accuracy": 0.5})

    @pytest.mark.parametrize(
        "data",
        [
            {"results": {"regiondial_refcocog": {"gIoU": 0.4}}},
            {"results": {"vqav2_val": {"avg_accuracy": 0.7}}},
            # right prefix, but not the primary metric
            {"results": {TS_TASK: {"accuracy": 0.7}}},
            {"results": {}},
            {"results": [1, 2]},
            {},
        ],
    )
    def test_parse_results_rejects_foreign_output(self, suite, data):
        assert suite.parse_results(data) is None


# ---------------------------------------------------------------------------
# run(): sharding, merging, refusal paths (inference subprocess faked)
# ---------------------------------------------------------------------------

# (task_type, answer, number of options) for the 7 questions of the fixture.
_ROWS = [
    ("boundary_detection", "A", 2),
    ("boundary_detection", "B", 2),
    ("boundary_detection", "A", 2),
    ("distance_measurement", "C", 4),
    ("distance_measurement", "D", 4),
    ("coverage_percentage", "B", 4),
    ("coverage_percentage", "A", 4),
]

# Responses that are not simply right; every other question is answered correctly.
_RESPONSES = {
    "question 1": "<think>x</think><answer>A</answer>",  # wrong
    "question 2": "<think>x</think><answer>a</answer>",  # right, lower case
    "question 4": "",  # generation raised -> empty -> wrong
    "question 6": "The answer is probably A",  # no tag, no leading letter -> wrong
}
# BRD 2/3, DM 1/2, CA 1/2
_EXPECTED_ACCURACY = 4 / 7
_EXPECTED_AVG_ACCURACY = (2 / 3 + 1 / 2 + 1 / 2) / 3


def _write_bench(path: Path, rows=_ROWS) -> Path:
    candidates = {
        2: json.dumps({"A": "Yes", "B": "No"}),
        4: json.dumps({"A": "10%", "B": "20%", "C": "30%", "D": "40%"}),
    }
    table = pa.table(
        {
            "image": [
                {"bytes": b"\x89PNG fake", "path": f"img_{i}.png"}
                for i in range(len(rows))
            ],
            "question": [f"question {i}" for i in range(len(rows))],
            "candidates": [candidates[n] for _, _, n in rows],
            "answer": [answer for _, answer, _ in rows],
            "task_type": [task_type for task_type, _, _ in rows],
        }
    )
    pq.write_table(table, path)
    return path


class _FakeInferencePopen:
    """Stands in for infer_terrascope_bench.py.

    Reads --benchmark-parquet and writes --output-json in the script's format,
    answering from _RESPONSES (correctly otherwise). Class attributes, keyed
    by shard directory name, make a shard misbehave.
    """

    calls: list[dict] = []
    returncode_for: dict[str, int] = {}
    drop_last_for: set[str] = set()
    reverse_for: set[str] = set()
    no_output_for: set[str] = set()
    all_empty = False

    def __init__(self, cmd, env=None, cwd=None, stdout=None, stderr=None):
        cls = type(self)
        cls.calls.append({"cmd": list(cmd), "env": dict(env or {}), "cwd": cwd})
        out_json = Path(cmd[cmd.index("--output-json") + 1])
        shard = out_json.parent.name
        self.returncode = cls.returncode_for.get(shard, 0)
        if stdout is not None:
            stdout.write(f"fake inference for {shard}\n")
        if shard in cls.no_output_for:
            return

        table = pq.read_table(cmd[cmd.index("--benchmark-parquet") + 1])
        results = []
        for row in table.to_pylist():
            response = _RESPONSES.get(
                row["question"], f"<think>x</think><answer>{row['answer']}</answer>"
            )
            if cls.all_empty:
                response = ""
            results.append(
                {
                    "image": row["image"]["path"],
                    "question": row["question"],
                    "predicted_answer": _script_extract_answer(response),
                    "gt_answer": row["answer"],
                    "response": response,
                    "task_type": row["task_type"],
                }
            )
        if shard in cls.drop_last_for:
            results = results[:-1]  # the script skips rows it cannot decode
        if shard in cls.reverse_for:
            results = results[::-1]
        out_json.write_text(json.dumps({"model": "Sa2VA", "results": results}))

    def wait(self):
        return self.returncode

    def kill(self):
        pass


class TestRun:
    @pytest.fixture(autouse=True)
    def _reset_fake(self):
        _FakeInferencePopen.calls = []
        _FakeInferencePopen.returncode_for = {}
        _FakeInferencePopen.drop_last_for = set()
        _FakeInferencePopen.reverse_for = set()
        _FakeInferencePopen.no_output_for = set()
        _FakeInferencePopen.all_empty = False

    @pytest.fixture
    def ts_env(self, tmp_path):
        terrascope_dir = tmp_path / "TerraScope"
        script = (
            terrascope_dir / "projects/terrascope/evaluation/infer_terrascope_bench.py"
        )
        script.parent.mkdir(parents=True)
        script.write_text("# fake inference script\n")
        return {
            "TERRASCOPE_DIR": str(terrascope_dir),
            "TERRASCOPE_BENCH_PARQUET": str(_write_bench(tmp_path / "bench.parquet")),
            "GPUS_PER_NODE": "2",
            "CUDA_VISIBLE_DEVICES": "4,5",
            "HF_HOME": str(tmp_path / "hf"),
        }

    def _run(self, env, output_path, model_flags="terrascope", task=TS_TASK):
        from elliot_eval.contrib.terrascope_bench import suite

        with patch.object(suite.subprocess, "Popen", _FakeInferencePopen):
            suite.run(
                model_path=TS_MODEL,
                task=task,
                n_shot=0,
                output_path=output_path,
                model_flags=model_flags,
                env=env,
            )
        return output_path

    def test_result_json_format(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "results" / "abc.json")

        data = json.loads(out.read_text())
        assert set(data) == {"model_name_or_path", "results", "configs"}
        assert data["model_name_or_path"] == TS_MODEL
        assert list(data["results"]) == [TS_TASK]
        assert data["configs"] == {
            TS_TASK: {"num_fewshot": 0, "limit": None, "backend": "terrascope"}
        }

    def test_metrics_cover_every_question(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "abc.json")

        metrics = json.loads(out.read_text())["results"][TS_TASK]
        assert metrics["n_samples"] == len(_ROWS)
        assert metrics["accuracy"] == pytest.approx(_EXPECTED_ACCURACY)
        assert metrics["avg_accuracy"] == pytest.approx(_EXPECTED_AVG_ACCURACY)
        assert metrics["acc_BRD"] == pytest.approx(2 / 3)
        assert metrics["acc_DM"] == pytest.approx(1 / 2)
        assert metrics["acc_CA"] == pytest.approx(1 / 2)
        assert metrics["n_empty_response"] == 1
        assert not any("iou" in key.lower() for key in metrics)

    def test_one_process_per_gpu(self, ts_env, tmp_path):
        self._run(ts_env, tmp_path / "abc.json")

        calls = _FakeInferencePopen.calls
        assert len(calls) == 2
        assert [c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls] == ["4", "5"]
        script = Path(ts_env["TERRASCOPE_DIR"]) / (
            "projects/terrascope/evaluation/infer_terrascope_bench.py"
        )
        for call in calls:
            cmd = call["cmd"]
            assert cmd[:2] == [sys.executable, str(script)]
            assert cmd[cmd.index("--model-path") + 1] == TS_MODEL
            assert cmd[cmd.index("--device") + 1] == "cuda:0"
            assert cmd[cmd.index("--filter-task-type") + 1] == "None"
            assert call["cwd"] == ts_env["TERRASCOPE_DIR"]
        # separate inputs, outputs and remote-code caches per process
        for flag in ("--benchmark-parquet", "--output-json"):
            assert len({c["cmd"][c["cmd"].index(flag) + 1] for c in calls}) == 2
        assert len({c["env"]["HF_MODULES_CACHE"] for c in calls}) == 2

    def test_shards_are_contiguous_and_ordered(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "abc.json")

        samples_file = out.with_name("abc.samples.jsonl")
        samples = [json.loads(line) for line in samples_file.read_text().splitlines()]
        assert [s["row"] for s in samples] == list(range(len(_ROWS)))
        assert [s["question"] for s in samples] == [f"question {i}" for i in range(7)]
        expected_correct = [True, False, True, True, False, True, False]
        assert [s["correct"] for s in samples] == expected_correct
        assert samples[0]["task"] == "BRD"

    def test_shard_logs_kept(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "abc.json")

        logs = sorted(p.name for p in out.with_name("abc.logs").iterdir())
        assert logs == ["shard_0.log", "shard_1.log"]

    def test_limit_takes_first_rows(self, ts_env, tmp_path):
        out = self._run({**ts_env, "LIMIT": "3"}, tmp_path / "abc.json")

        data = json.loads(out.read_text())
        metrics = data["results"][TS_TASK]
        assert metrics["n_samples"] == 3
        assert metrics["n_task_types"] == 1  # the first rows are all BRD
        assert metrics["avg_accuracy"] == metrics["acc_BRD"] == pytest.approx(2 / 3)
        assert data["configs"][TS_TASK]["limit"] == 3

    @pytest.mark.parametrize("limit", ["", "0", "-1"])
    def test_no_limit(self, ts_env, tmp_path, limit):
        out = self._run({**ts_env, "LIMIT": limit}, tmp_path / "abc.json")

        assert json.loads(out.read_text())["results"][TS_TASK]["n_samples"] == len(_ROWS)

    def test_invalid_limit(self, ts_env, tmp_path):
        with pytest.raises(ValueError, match="LIMIT"):
            self._run({**ts_env, "LIMIT": "ten"}, tmp_path / "abc.json")

    def test_no_more_processes_than_questions(self, ts_env, tmp_path):
        env = {**ts_env, "LIMIT": "2", "GPUS_PER_NODE": "4", "CUDA_VISIBLE_DEVICES": ""}
        self._run(env, tmp_path / "abc.json")

        calls = _FakeInferencePopen.calls
        assert [c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls] == ["0", "1"]

    def test_single_gpu_by_default(self, ts_env, tmp_path):
        env = {k: v for k, v in ts_env.items() if k != "GPUS_PER_NODE"}
        self._run(env, tmp_path / "abc.json")

        assert len(_FakeInferencePopen.calls) == 1

    def test_too_few_visible_gpus(self, ts_env, tmp_path):
        with pytest.raises(RuntimeError, match="GPUS_PER_NODE"):
            self._run({**ts_env, "CUDA_VISIBLE_DEVICES": "0"}, tmp_path / "abc.json")
        assert _FakeInferencePopen.calls == []

    def test_skipped_question_is_refused(self, ts_env, tmp_path):
        _FakeInferencePopen.drop_last_for = {"shard_1"}
        out = tmp_path / "abc.json"
        with pytest.raises(RuntimeError, match="subset"):
            self._run(ts_env, out)
        assert not out.exists()

    def test_misaligned_records_are_refused(self, ts_env, tmp_path):
        _FakeInferencePopen.reverse_for = {"shard_0"}
        with pytest.raises(RuntimeError, match="misaligned"):
            self._run(ts_env, tmp_path / "abc.json")

    def test_missing_shard_output_is_refused(self, ts_env, tmp_path):
        _FakeInferencePopen.no_output_for = {"shard_0"}
        with pytest.raises(RuntimeError, match="wrote no output"):
            self._run(ts_env, tmp_path / "abc.json")

    def test_failed_shard_reported_after_all_finish(self, ts_env, tmp_path):
        _FakeInferencePopen.returncode_for = {"shard_1": 3}
        out = tmp_path / "abc.json"
        with pytest.raises(RuntimeError, match="shard 1 exited with code 3"):
            self._run(ts_env, out)
        assert len(_FakeInferencePopen.calls) == 2
        assert not out.exists()

    def test_all_empty_responses_fail_instead_of_scoring_zero(self, ts_env, tmp_path):
        _FakeInferencePopen.all_empty = True
        out = tmp_path / "abc.json"
        with pytest.raises(RuntimeError, match="All 7 responses are empty"):
            self._run(ts_env, out)
        assert not out.exists()

    def test_unknown_backend_refused_before_inference(self, ts_env, tmp_path):
        with pytest.raises(RuntimeError, match="expected one of terrascope, vlm"):
            self._run(ts_env, tmp_path / "abc.json", model_flags="sa2va")
        assert _FakeInferencePopen.calls == []

    def test_missing_flags_detected_from_model(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "abc.json", model_flags=None)
        assert json.loads(out.read_text())["configs"][TS_TASK]["backend"] == "terrascope"

    def test_vlm_backend_command(self, ts_env, tmp_path):
        env = {k: v for k, v in ts_env.items() if k != "TERRASCOPE_DIR"}
        out = self._run(env, tmp_path / "abc.json", model_flags="vlm")

        assert len(_FakeInferencePopen.calls) == 2
        for call in _FakeInferencePopen.calls:
            cmd = call["cmd"]
            assert cmd[:3] == [
                sys.executable,
                "-m",
                "elliot_eval.contrib.terrascope_bench.vlm",
            ]
            assert cmd[cmd.index("--model-path") + 1] == TS_MODEL
            assert cmd[cmd.index("--max-new-tokens") + 1] == "4096"
            assert call["cwd"] is None
        data = json.loads(out.read_text())
        assert data["configs"][TS_TASK]["backend"] == "vlm"
        metrics = data["results"][TS_TASK]
        assert metrics["max_new_tokens"] == 4096
        assert metrics["n_hit_token_limit"] == 0
        assert metrics["n_samples"] == 7

    def test_vlm_backend_max_new_tokens(self, ts_env, tmp_path):
        env = {**ts_env, "TERRASCOPE_BENCH_MAX_NEW_TOKENS": "64"}
        self._run(env, tmp_path / "abc.json", model_flags="vlm")
        cmd = _FakeInferencePopen.calls[0]["cmd"]
        assert cmd[cmd.index("--max-new-tokens") + 1] == "64"

    @pytest.mark.parametrize("value", ["0", "-3", "many"])
    def test_vlm_backend_invalid_max_new_tokens(self, ts_env, tmp_path, value):
        env = {**ts_env, "TERRASCOPE_BENCH_MAX_NEW_TOKENS": value}
        with pytest.raises(ValueError, match="TERRASCOPE_BENCH_MAX_NEW_TOKENS"):
            self._run(env, tmp_path / "abc.json", model_flags="vlm")

    def test_terrascope_metrics_have_no_token_limit_keys(self, ts_env, tmp_path):
        out = self._run(ts_env, tmp_path / "abc.json")
        metrics = json.loads(out.read_text())["results"][TS_TASK]
        assert "max_new_tokens" not in metrics

    def test_unknown_task(self, ts_env, tmp_path):
        with pytest.raises(ValueError, match="Unknown task"):
            self._run(ts_env, tmp_path / "abc.json", task="terrascope_bce")

    def test_terrascope_dir_required(self, ts_env, tmp_path):
        env = {k: v for k, v in ts_env.items() if k != "TERRASCOPE_DIR"}
        with pytest.raises(RuntimeError, match="TERRASCOPE_DIR"):
            self._run(env, tmp_path / "abc.json")

    def test_terrascope_dir_without_script(self, ts_env, tmp_path):
        with pytest.raises(FileNotFoundError, match="infer_terrascope_bench.py"):
            self._run({**ts_env, "TERRASCOPE_DIR": str(tmp_path)}, tmp_path / "abc.json")

    def test_missing_local_parquet(self, ts_env, tmp_path):
        env = {**ts_env, "TERRASCOPE_BENCH_PARQUET": str(tmp_path / "nope.parquet")}
        with pytest.raises(FileNotFoundError, match="TERRASCOPE_BENCH_PARQUET"):
            self._run(env, tmp_path / "abc.json")

    def test_parquet_without_required_columns(self, ts_env, tmp_path):
        bad = tmp_path / "bad.parquet"
        pq.write_table(pa.table({"question": ["q"], "answer": ["A"]}), bad)
        with pytest.raises(ValueError, match="candidates"):
            self._run(
                {**ts_env, "TERRASCOPE_BENCH_PARQUET": str(bad)}, tmp_path / "a.json"
            )

    def test_benchmark_file_from_hf_cache(self, ts_env, tmp_path):
        """Without the override, the pinned file is looked up in $HF_HOME/hub."""
        env = {k: v for k, v in ts_env.items() if k != "TERRASCOPE_BENCH_PARQUET"}
        cached = _write_bench(tmp_path / "cached.parquet")
        with patch("huggingface_hub.hf_hub_download", return_value=str(cached)) as dl:
            self._run(env, tmp_path / "abc.json")
        dl.assert_called_once_with(
            repo_id=TS_DATA_REPO,
            filename=TS_DATA_FILE,
            repo_type="dataset",
            revision=TS_DATA_REVISION,
            cache_dir=str(Path(ts_env["HF_HOME"]) / "hub"),
        )

    def test_output_collected_with_primary_metric(self, ts_env, tmp_path):
        """run() output → collect_results(): one row, avg_accuracy, sidecars ignored."""
        from elliot_eval.results import collect_results

        run_dir = tmp_path / "run"
        self._run(ts_env, run_dir / "results" / "abc.json")
        out_csv = tmp_path / "eval.csv"
        collect_results(str(run_dir), str(out_csv))

        with open(out_csv) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["task"] == TS_TASK
        assert rows[0]["metric_name"] == "avg_accuracy"
        assert float(rows[0]["performance"]) == pytest.approx(_EXPECTED_AVG_ACCURACY)
        assert rows[0]["model_name"] == TS_MODEL


# ---------------------------------------------------------------------------
# Dispatcher and scheduler integration
# ---------------------------------------------------------------------------


class TestDispatch:
    def test_vlm_model_needs_no_terrascope_dir(self, tmp_path):
        from elliot_eval.contrib import dispatch
        from elliot_eval.contrib.terrascope_bench import suite

        env = {k: v for k, v in os.environ.items() if k != "TERRASCOPE_DIR"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(suite, "run") as run,
        ):
            dispatch.main(
                [
                    "--suite",
                    "terrascope_bench:vlm",
                    "--model_path",
                    "Qwen/Qwen2.5-VL-7B-Instruct",
                    "--task",
                    TS_TASK,
                    "--n_shot",
                    "0",
                    "--output_path",
                    str(tmp_path / "out.json"),
                ]
            )
        assert run.call_args.kwargs["model_flags"] == "vlm"

    def test_model_flags_reach_run(self, tmp_path):
        from elliot_eval.contrib import dispatch
        from elliot_eval.contrib.terrascope_bench import suite

        with (
            patch.dict(os.environ, {"TERRASCOPE_DIR": str(tmp_path)}),
            patch.object(suite, "run") as run,
        ):
            dispatch.main(
                [
                    "--suite",
                    "terrascope_bench:terrascope",
                    "--model_path",
                    TS_MODEL,
                    "--task",
                    TS_TASK,
                    "--n_shot",
                    "0",
                    "--output_path",
                    str(tmp_path / "out.json"),
                ]
            )
        kwargs = run.call_args.kwargs
        assert kwargs["model_flags"] == "terrascope"
        assert kwargs["task"] == TS_TASK
        assert kwargs["env"]["TERRASCOPE_DIR"] == str(tmp_path)


class TestSchedule:
    def _schedule(self, tmp_path, models=TS_MODEL):
        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models=models,
                task_groups=TS_GROUP,
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )

    def test_dry_run_sbatch_uses_contrib_dispatch(self, tmp_path):
        self._schedule(tmp_path)

        sbatch_files = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert len(sbatch_files) == 1
        assert "elliot_eval.contrib.dispatch" in sbatch_files[0].read_text()

    def test_jobs_csv_rows(self, tmp_path):
        import pandas as pd

        self._schedule(tmp_path)

        csv_files = list(tmp_path.glob("**/jobs.csv"))
        assert len(csv_files) == 1
        df = pd.read_csv(csv_files[0])
        assert len(df) == 1
        assert df["task_path"].tolist() == [TS_TASK]
        assert df["n_shot"].tolist() == [0]
        assert df["eval_suite"].iloc[0].startswith(TS_SUITE)


# ---------------------------------------------------------------------------
# vlm backend (general VLMs, paper Appendix F.2)
# ---------------------------------------------------------------------------


class TestVlmBackend:
    @pytest.fixture
    def vlm(self):
        from elliot_eval.contrib.terrascope_bench import vlm

        return vlm

    def test_prompt_layout(self, vlm):
        prompt = vlm.format_prompt("Which is larger?", {"B": "grass", "A": "shrub"})
        assert prompt == (
            "Which is larger?\nA. shrub\nB. grass\n"
            "Please respond with only the option letter (A, B, C, or D) "
            "corresponding to your answer."
        )

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("B", "B"),
            ("B.", "B"),
            ("(C) 13%", "C"),
            ("The answer is D.", "D"),
            ("Answer: A, not B", "A"),  # first occurrence
            ("The area is about 13%", ""),  # no standalone letter
            ("", ""),
            (None, ""),
            ("BRD", ""),  # letters inside a word do not count
            ("<think>A or B? Option C fits.</think>The answer is D", "D"),
            ("<think>A?</think><think>B?</think> C", "C"),
            ("<think>still thinking about A", "A"),  # no closing tag: whole reply
        ],
    )
    def test_extract_option(self, vlm, response, expected):
        assert vlm.extract_option(response) == expected

    def test_parse_candidates(self, vlm):
        assert vlm.parse_candidates('{"A": "Yes", "B": "No"}') == {"A": "Yes", "B": "No"}
        assert vlm.parse_candidates({"A": 5}) == {"A": "5"}
        with pytest.raises(ValueError):
            vlm.parse_candidates("{}")

    def test_decode_image(self, vlm):
        import io

        Image = pytest.importorskip("PIL.Image")  # Pillow is not a core dependency

        buf = io.BytesIO()
        Image.new("L", (4, 4)).save(buf, format="PNG")
        image = vlm.decode_image({"bytes": buf.getvalue(), "path": "x.png"})
        assert image.mode == "RGB" and image.size == (4, 4)
        with pytest.raises(ValueError):
            vlm.decode_image({"bytes": b"", "path": "x.png"})

    def test_main_writes_script_compatible_records(self, vlm, tmp_path):
        from elliot_eval.contrib.terrascope_bench.metrics import is_correct

        bench = _write_bench(tmp_path / "bench.parquet")
        out = tmp_path / "results.json"
        prompts = []

        def fake_generate(model, processor, image, prompt, max_new_tokens):
            prompts.append((prompt, max_new_tokens))
            if "question 1" in prompt:
                raise RuntimeError("CUDA out of memory")
            if "question 2" in prompt:
                return "I cannot tell.", True
            return "The answer is A", False

        with (
            patch.object(vlm, "load_model", return_value=(None, None)),
            patch.object(vlm, "decode_image", return_value=None),
            patch.object(vlm, "generate", side_effect=fake_generate),
        ):
            assert (
                vlm.main(
                    [
                        "--model-path",
                        "some/vlm",
                        "--benchmark-parquet",
                        str(bench),
                        "--output-json",
                        str(out),
                        "--max-new-tokens",
                        "32",
                    ]
                )
                == 0
            )

        records = json.loads(out.read_text())["results"]
        assert [r["question"] for r in records] == [f"question {i}" for i in range(7)]
        assert set(records[0]) == {
            "image",
            "question",
            "predicted_answer",
            "gt_answer",
            "response",
            "task_type",
            "hit_token_limit",
        }
        assert records[1]["response"] == "" and records[1]["predicted_answer"] == ""
        assert records[2]["predicted_answer"] == "" and records[2]["hit_token_limit"]
        assert records[0]["predicted_answer"] == "A"
        assert all(n == 32 for _, n in prompts)
        # "" never falls back to TerraScope's <answer> parsing and is wrong.
        assert not is_correct(records[2])
