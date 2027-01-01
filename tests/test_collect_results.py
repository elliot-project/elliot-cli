"""Tests for collect_results() covering both lm-eval and lmms-eval output formats."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from elliot_eval.main import collect_results

# ── Helpers ───────────────────────────────────────────────────────────────────


def write_result(results_dir: Path, data: dict, filename: str = "result.json") -> None:
    (results_dir / filename).write_text(json.dumps(data))


def run_collect(tmp_path: Path, *json_payloads: dict) -> pd.DataFrame:
    """Write JSON result files and run collect_results; return CSV as DataFrame."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for i, data in enumerate(json_payloads):
        write_result(results_dir, data, filename=f"result_{i}.json")

    output_csv = str(tmp_path / "out.csv")
    collect_results(str(results_dir), output_csv=output_csv)

    csv_path = Path(output_csv)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


# ── lm-eval format (baseline — must remain unchanged) ────────────────────────


class TestCollectResultsLmEvalFormat:
    def test_standard_acc_metric(self, tmp_path):
        data = {
            "model_name": "/path/to/model",
            "results": {"mmlu": {"acc,none": 0.75}},
            "n-shot": {"mmlu": 5},
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 1
        row = df.iloc[0]
        assert row["model_name"] == "/path/to/model"
        assert row["task"] == "mmlu"
        assert row["performance"] == pytest.approx(0.75)
        assert row["n_shot"] == 5

    def test_acc_norm_metric(self, tmp_path):
        data = {
            "model_name": "/path/to/model",
            "results": {"arc_challenge": {"acc_norm,none": 0.60}},
            "n-shot": {"arc_challenge": 10},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.60)

    def test_multiple_tasks_in_one_file(self, tmp_path):
        data = {
            "model_name": "/models/llm",
            "results": {
                "hellaswag": {"acc_norm,none": 0.80},
                "arc_easy": {"acc_norm,none": 0.85},
            },
            "n-shot": {"hellaswag": 10, "arc_easy": 10},
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 2
        assert set(df["task"].tolist()) == {"hellaswag", "arc_easy"}

    def test_multiple_json_files_aggregated(self, tmp_path):
        data1 = {
            "model_name": "/model",
            "results": {"mmlu": {"acc,none": 0.75}},
            "n-shot": {"mmlu": 5},
        }
        data2 = {
            "model_name": "/model",
            "results": {"hellaswag": {"acc_norm,none": 0.80}},
            "n-shot": {"hellaswag": 10},
        }
        df = run_collect(tmp_path, data1, data2)
        assert len(df) == 2

    def test_no_results_returns_empty(self, tmp_path):
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        output_csv = str(tmp_path / "out.csv")
        collect_results(str(results_dir), output_csv=output_csv)
        assert not Path(output_csv).exists()

    def test_model_name_fallback_when_no_path_field(self, tmp_path):
        """lm-eval has no model_name_or_path; must fall back to model_name."""
        data = {
            "model_name": "/path/to/model",
            "results": {"hellaswag": {"acc_norm,none": 0.70}},
            "n-shot": {"hellaswag": 10},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["model_name"] == "/path/to/model"


# ── lmms-eval format (Phase 2 additions) ─────────────────────────────────────


class TestCollectResultsLmmsEvalFormat:
    def test_model_name_or_path_takes_priority_over_model_name(self, tmp_path):
        """lmms-eval sets model_name to adapter type; real path is in model_name_or_path."""
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/checkpoints/llava-1.5-7b",
            "results": {"vqav2_val": {"vqav2_val/exact_match,none": 0.82}},
            "n-shot": {"vqav2_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 1
        assert df.iloc[0]["model_name"] == "/checkpoints/llava-1.5-7b"

    def test_task_scoped_vqa_score_key_resolved(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"vqav2_val": {"vqav2_val/exact_match,none": 0.82}},
            "n-shot": {"vqav2_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.82)
        assert df.iloc[0]["task"] == "vqav2_val"

    def test_mmbench_gpt_eval_score_resolved(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"mmbench_en_dev": {"mmbench_en_dev/gpt_eval_score,none": 0.75}},
            "n-shot": {"mmbench_en_dev": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.75)
        assert df.iloc[0]["task"] == "mmbench_en_dev"

    def test_mmmu_task_scoped_key(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"mmmu_val": {"mmmu_val/mmmu_acc,none": 0.55}},
            "n-shot": {"mmmu_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.55)
        assert df.iloc[0]["task"] == "mmmu_val"

    def test_chartqa_relaxed_overall(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"chartqa": {"chartqa/relaxed_overall,none": 0.68}},
            "n-shot": {"chartqa": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.68)

    def test_docvqa_anls_metric(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"docvqa_val": {"docvqa_val/anls,none": 0.91}},
            "n-shot": {"docvqa_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.91)

    def test_ocrbench_accuracy_metric(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"ocrbench": {"ocrbench/ocrbench_accuracy,none": 512.0}},
            "n-shot": {"ocrbench": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(512.0)

    def test_mathvista_leaf_llm_judge_metric(self, tmp_path):
        """mathvista_testmini is a group upstream; only the three leaves
        (_cot / _format / _solution) emit the llm_as_judge_eval metric."""
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {
                "mathvista_testmini_cot": {
                    "mathvista_testmini_cot/llm_as_judge_eval,none": 0.49
                }
            },
            "n-shot": {"mathvista_testmini_cot": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.49)

    def test_mvbench_group_aggregates_from_subtasks(self, tmp_path):
        """lmms-eval before 0.7.4 emits MVBench as an empty-placeholder parent
        (``{" ": " ", "alias": "mvbench"}``) plus 20 metric-bearing
        children, with the parent listed in ``group_subtasks``. Without an
        aggregation fallback, both parent (empty placeholder) and children
        (group-subtask skip) get dropped from the output. This test pins
        the synthetic-row behavior — average of children's metrics."""
        data = {
            "model_name": "qwen2_vl",
            "model_name_or_path": "/models/Qwen2-VL-2B-Instruct",
            "results": {
                # Empty parent — what lmms-eval before 0.7.4 writes for MVBench.
                "mvbench": {" ": " ", "alias": "mvbench"},
                "mvbench_action_antonym": {
                    "mvbench_action_antonym/mvbench_accuracy,none": 75.0,
                },
                "mvbench_moving_direction": {
                    "mvbench_moving_direction/mvbench_accuracy,none": 100.0,
                },
                "mvbench_action_sequence": {
                    "mvbench_action_sequence/mvbench_accuracy,none": 0.0,
                },
                "mvbench_scene_transition": {
                    "mvbench_scene_transition/mvbench_accuracy,none": 25.0,
                },
            },
            "n-shot": {"mvbench": 0},
            "group_subtasks": {
                "mvbench": [
                    "mvbench_action_antonym",
                    "mvbench_moving_direction",
                    "mvbench_action_sequence",
                    "mvbench_scene_transition",
                ]
            },
        }
        df = run_collect(tmp_path, data)

        # One row for the mvbench group, none for its children.
        assert len(df) == 1
        row = df.iloc[0]
        assert row["task"] == "mvbench"
        # Mean of the 4 children: (75 + 100 + 0 + 25) / 4 = 50.
        assert row["performance"] == pytest.approx(50.0)
        # The metric_name should come from a child (mvbench_accuracy,none).
        assert "mvbench_accuracy" in row["metric_name"]

    def test_mvbench_group_with_its_own_score(self, tmp_path):
        """lmms-eval 0.7.4 writes the score of the whole MVBench group itself, on the
        parent and under ``groups``: one row with that score, none for the parts."""
        parent = {"mvbench_accuracy,none": 62.5, "alias": "mvbench"}
        parts = {
            "mvbench_action_antonym": 75.0,
            "mvbench_moving_direction": 50.0,
        }
        data = {
            "model_name": "qwen2_vl",
            "model_name_or_path": "/models/Qwen2-VL-2B-Instruct",
            "results": {
                "mvbench": parent,
                **{
                    part: {"mvbench_accuracy,none": score, "alias": f" - {part}"}
                    for part, score in parts.items()
                },
            },
            "groups": {"mvbench": parent},
            "n-shot": dict.fromkeys(parts, 0),
            "group_subtasks": {"mvbench": list(parts)},
        }
        df = run_collect(tmp_path, data)

        assert df["task"].tolist() == ["mvbench"]
        assert df.iloc[0]["performance"] == pytest.approx(62.5)
        assert df.iloc[0]["n_shot"] == 0

    def test_multiple_image_tasks_in_one_file(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {
                "vqav2_val": {"vqav2_val/exact_match,none": 0.82},
                "mmbench_en_dev": {"mmbench_en_dev/gpt_eval_score,none": 0.75},
                "chartqa": {"chartqa/relaxed_overall,none": 0.68},
            },
            "n-shot": {
                "vqav2_val": 0,
                "mmbench_en_dev": 0,
                "chartqa": 0,
            },
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 3
        assert set(df["task"].tolist()) == {"vqav2_val", "mmbench_en_dev", "chartqa"}

    def test_lmeval_and_lmms_eval_results_aggregated(self, tmp_path):
        """Both lm-eval and lmms-eval JSON files can coexist in the same results dir."""
        lm_eval_data = {
            "model_name": "/path/to/model",
            "results": {"mmlu": {"acc,none": 0.75}},
            "n-shot": {"mmlu": 5},
        }
        lmms_eval_data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/path/to/model",
            "results": {"vqav2_val": {"vqav2_val/exact_match,none": 0.82}},
            "n-shot": {"vqav2_val": 0},
        }
        df = run_collect(tmp_path, lm_eval_data, lmms_eval_data)
        assert len(df) == 2
        assert set(df["task"].tolist()) == {"mmlu", "vqav2_val"}

    def test_empty_model_name_or_path_falls_back_to_model_name(self, tmp_path):
        """Empty string for model_name_or_path should fall back to model_name."""
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "",
            "results": {"vqav2_val": {"vqav2_val/exact_match,none": 0.80}},
            "n-shot": {"vqav2_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["model_name"] == "llava_hf"

    def test_n_shot_zero_preserved(self, tmp_path):
        data = {
            "model_name": "llava_hf",
            "model_name_or_path": "/models/llava",
            "results": {"vqav2_val": {"vqav2_val/exact_match,none": 0.82}},
            "n-shot": {"vqav2_val": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["n_shot"] == 0


# ── lmms-eval audio tasks (Block A) ──────────────────────────────────────────


class TestCollectResultsLmmsEvalAudioFormat:
    """Verify the lmms-eval output → CSV path for audio tasks. Mirrors the
    image-task tests but pins the four metric families audio benchmarks use
    (WER / CER / BLEU / accuracy). Each case asserts that _resolve_metric
    strips the `task_name/` prefix that lmms-eval prepends to its metric keys
    and looks up the right `task_metrics` entry from task-groups.yaml."""

    def test_librispeech_wer_resolved(self, tmp_path):
        """ASR task with WER metric — covers the curated audio-understanding suite."""
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {
                "librispeech_test_clean": {"librispeech_test_clean/wer,none": 5.3}
            },
            "n-shot": {"librispeech_test_clean": 0},
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 1
        row = df.iloc[0]
        assert row["task"] == "librispeech_test_clean"
        assert row["performance"] == pytest.approx(5.3)
        assert row["metric_name"] == "wer,none"
        assert row["model_name"] == "/models/qwen2-audio"

    def test_wenet_speech_mer_resolved(self, tmp_path):
        """Chinese ASR uses MER (Mixed Error Rate) per lmms-eval upstream."""
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {
                "wenet_speech_test_meeting": {"wenet_speech_test_meeting/mer,none": 11.7}
            },
            "n-shot": {"wenet_speech_test_meeting": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(11.7)
        assert df.iloc[0]["metric_name"] == "mer,none"

    def test_error_rates_are_scaled_to_percent_once(self, tmp_path):
        """lmms-eval reports most speech-recognition error rates as percentages
        already, and VoxPopuli and AMI as 0–1 rates. The 0–100 column must hold
        a percentage for both, not a percentage times 100. 3.698 is a WER the
        dashboard showed as 369.8."""
        tasks = {
            "librispeech_test_clean": ("wer", 3.698, 3.698),
            "wenet_speech_test_meeting": ("mer", 11.7, 11.7),
            "voxpopuli_en": ("wer", 0.081, 8.1),
            "ami_test": ("wer", 0.254, 25.4),
        }
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {
                task: {f"{task}/{metric},none": raw}
                for task, (metric, raw, _) in tasks.items()
            },
            "n-shot": dict.fromkeys(tasks, 0),
        }
        df = run_collect(tmp_path, data).set_index("task")
        for task, (_, raw, percent) in tasks.items():
            assert df.loc[task, "performance"] == pytest.approx(raw)
            assert df.loc[task, "performance_normalized"] == pytest.approx(percent)

    def test_covost2_bleu_resolved(self, tmp_path):
        """Speech-translation task uses BLEU."""
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {"covost2_en_zh_test": {"covost2_en_zh_test/bleu,none": 24.8}},
            "n-shot": {"covost2_en_zh_test": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(24.8)
        assert df.iloc[0]["metric_name"] == "bleu,none"

    def test_muchomusic_accuracy_resolved(self, tmp_path):
        """Music-MCQ task uses plain accuracy."""
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {"muchomusic": {"muchomusic/accuracy,none": 0.41}},
            "n-shot": {"muchomusic": 0},
        }
        df = run_collect(tmp_path, data)
        assert df.iloc[0]["performance"] == pytest.approx(0.41)
        assert df.iloc[0]["metric_name"] == "accuracy,none"

    def test_full_audio_understanding_suite_output(self, tmp_path):
        """End-to-end: the 8 tasks in audio-understanding all resolve to
        numeric performance values in a single collect_results call. This is
        the regression guard that would have caught the original
        air_bench_chat group-expansion bug (a group task emits subset-level
        metric keys that don't match its task_path row in jobs.csv)."""
        data = {
            "model_name": "qwen2_audio",
            "model_name_or_path": "/models/qwen2-audio",
            "results": {
                "librispeech_test_clean": {"librispeech_test_clean/wer,none": 5.3},
                "fleurs_en": {"fleurs_en/wer,none": 6.1},
                "gigaspeech_test": {"gigaspeech_test/wer,none": 9.4},
                "tedlium_dev_test": {"tedlium_dev_test/wer,none": 7.2},
                "wenet_speech_test_meeting": {"wenet_speech_test_meeting/mer,none": 11.7},
                "covost2_en_zh_test": {"covost2_en_zh_test/bleu,none": 24.8},
                "vocalsound_test": {"vocalsound_test/accuracy,none": 0.81},
                "muchomusic": {"muchomusic/accuracy,none": 0.41},
            },
            "n-shot": dict.fromkeys(
                [
                    "librispeech_test_clean",
                    "fleurs_en",
                    "gigaspeech_test",
                    "tedlium_dev_test",
                    "wenet_speech_test_meeting",
                    "covost2_en_zh_test",
                    "vocalsound_test",
                    "muchomusic",
                ],
                0,
            ),
        }
        df = run_collect(tmp_path, data)
        assert len(df) == 8
        assert all(df["performance"].notna())
        assert set(df["task"].tolist()) == {
            "librispeech_test_clean",
            "fleurs_en",
            "gigaspeech_test",
            "tedlium_dev_test",
            "wenet_speech_test_meeting",
            "covost2_en_zh_test",
            "vocalsound_test",
            "muchomusic",
        }


# ── Sampling settings (envelope 1.4) ─────────────────────────────────────────


def collect_envelope(tmp_path: Path, *json_payloads: dict) -> list[dict]:
    """Run collect_results and return the result rows of the JSON envelope."""
    run_collect(tmp_path, *json_payloads)
    return json.loads((tmp_path / "out.json").read_text())["results"]


def generating_run(settings: dict, score: float, task: str = "gen_task") -> dict:
    return {
        "model_name": "/path/to/model",
        "results": {task: {"exact_match,none": score}},
        "configs": {
            task: {"output_type": "generate_until", "generation_kwargs": settings}
        },
    }


class TestCollectResultsSamplingSettings:
    def test_lm_eval_settings_recorded_without_stop_sequences(self, tmp_path):
        settings = {
            "until": ["\n\n"],
            "do_sample": False,
            "temperature": 0.0,
            "max_gen_toks": 256,
        }
        rows = collect_envelope(tmp_path, generating_run(settings, 0.5))
        assert rows[0]["generation"] == {
            "do_sample": False,
            "temperature": 0.0,
            "max_gen_toks": 256,
        }
        assert rows[0]["chat_template_args"] is None
        csv_settings = pd.read_csv(tmp_path / "out.csv")["generation"][0]
        assert json.loads(csv_settings) == rows[0]["generation"]

    def test_multiple_choice_task_has_settings_not_used(self, tmp_path):
        data = {
            "model_name": "/path/to/model",
            "results": {"copa": {"acc,none": 0.8}},
            "configs": {
                "copa": {"output_type": "multiple_choice", "generation_kwargs": None}
            },
        }
        rows = collect_envelope(tmp_path, data)
        assert rows[0]["generation"] == {}
        assert pd.read_csv(tmp_path / "out.csv")["generation"][0] == "{}"

    def test_lmms_eval_settings_recorded(self, tmp_path):
        data = {
            "model_name_or_path": "llava-hf/llava-interleave-qwen-0.5b-hf",
            "model_name": "llava_hf",
            "results": {"image_gen_task": {"exact_match,none": 0.25}},
            "configs": {
                "image_gen_task": {
                    "output_type": "generate_until",
                    "num_fewshot": 0,
                    "generation_kwargs": {
                        "max_new_tokens": 16,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "num_beams": 1,
                        "do_sample": False,
                        "until": ["\n\n"],
                    },
                }
            },
        }
        rows = collect_envelope(tmp_path, data)
        assert rows[0]["generation"] == {
            "max_new_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "num_beams": 1,
            "do_sample": False,
        }

    def test_lighteval_generative_and_logprob_tasks(self, tmp_path):
        data = {
            "config_general": {
                "model_name": "HuggingFaceTB/SmolLM2-135M",
                "model_config": {
                    "generation_parameters": {
                        "max_new_tokens": 256,
                        "temperature": 0,
                        "top_k": None,
                        "seed": None,
                    }
                },
            },
            "results": {
                "gen_lt|0": {"pass@k,k=1": 0.1},
                "mc_lt|0": {"acc_norm": 0.3},
                "all": {"acc_norm": 0.3},
            },
            "config_tasks": {
                "gen_lt|0": {
                    "generation_size": 32768,
                    "stop_sequence": [],
                    "metrics": [{"metric_name": "pass@k", "category": "GENERATIVE"}],
                },
                "mc_lt|0": {
                    "generation_size": None,
                    "stop_sequence": [],
                    "metrics": [{"metric_name": "acc_norm", "category": "LOGPROBS"}],
                },
            },
        }
        rows = {row["task"]: row for row in collect_envelope(tmp_path, data)}
        assert rows["gen_lt"]["generation"] == {
            "max_new_tokens": 256,
            "temperature": 0,
            "generation_size": 32768,
        }
        assert rows["mc_lt"]["generation"] == {}

    def test_group_row_takes_settings_shared_by_subtasks(self, tmp_path):
        settings = {"until": ["Q:"], "do_sample": False, "max_gen_toks": 512}
        data = {
            "model_name": "/path/to/model",
            "results": {
                "grp": {"exact_match,none": 0.4},
                "sub_a": {"exact_match,none": 0.3},
                "sub_b": {"exact_match,none": 0.5},
            },
            "groups": {"grp": {"exact_match,none": 0.4}},
            "group_subtasks": {"grp": ["sub_a", "sub_b"]},
            "configs": {
                "sub_a": {"output_type": "generate_until", "generation_kwargs": settings},
                "sub_b": {"output_type": "generate_until", "generation_kwargs": settings},
            },
            "n-shot": {"sub_a": 0, "sub_b": 0},
        }
        rows = collect_envelope(tmp_path, data)
        assert [row["task"] for row in rows] == ["grp"]
        assert rows[0]["generation"] == {"do_sample": False, "max_gen_toks": 512}

    def test_runs_with_different_settings_are_kept_apart(self, tmp_path):
        rows = collect_envelope(
            tmp_path,
            generating_run({"temperature": 0.0}, 0.5),
            generating_run({"temperature": 0.6}, 0.4),
            generating_run({"temperature": 0.6}, 0.45),
        )
        kept = sorted(
            (row["generation"]["temperature"], row["performance"]) for row in rows
        )
        assert kept == [(0.0, 0.5), (0.6, 0.45)]

    def test_lm_eval_chat_template_settings_recorded(self, tmp_path):
        run = generating_run({"max_gen_toks": 4096}, 0.5)
        run["chat_template"] = "{% for message in messages %}...{% endfor %}"
        run["config"] = {
            "model_args": {
                "pretrained": "Qwen/Qwen3-8B",
                "chat_template_args": {"reasoning_effort": "high"},
                "enable_thinking": True,
                "think_end_token": "</think>",
            }
        }
        rows = collect_envelope(tmp_path, run)
        assert rows[0]["chat_template_args"] == {
            "reasoning_effort": "high",
            "enable_thinking": True,
        }
        csv_settings = pd.read_csv(tmp_path / "out.csv")["chat_template_args"][0]
        assert json.loads(csv_settings) == rows[0]["chat_template_args"]

    def test_lm_eval_settings_ignored_without_chat_template(self, tmp_path):
        run = generating_run({"max_gen_toks": 256}, 0.5)
        run["chat_template"] = None
        run["config"] = {"model_args": {"pretrained": "m", "enable_thinking": False}}
        rows = collect_envelope(tmp_path, run)
        assert rows[0]["chat_template_args"] is None

    def test_lmms_eval_enable_thinking_recorded(self, tmp_path):
        run = generating_run({"max_new_tokens": 16}, 0.5)
        run["config"] = {
            "model_args": "pretrained=Qwen/Qwen3-VL-2B,enable_thinking=False"
        }
        rows = collect_envelope(tmp_path, run)
        assert rows[0]["chat_template_args"] == {"enable_thinking": False}

    def test_runs_with_other_chat_template_settings_are_kept_apart(self, tmp_path):
        def run(thinking: str, score: float) -> dict:
            data = generating_run({"max_new_tokens": 16}, score)
            data["config"] = {"model_args": f"pretrained=m,enable_thinking={thinking}"}
            return data

        rows = collect_envelope(tmp_path, run("True", 0.6), run("False", 0.4))
        kept = sorted(
            (row["chat_template_args"]["enable_thinking"], row["performance"])
            for row in rows
        )
        assert kept == [(False, 0.4), (True, 0.6)]

    def test_group_of_tasks_that_dont_generate_has_settings_not_used(self, tmp_path):
        data = {
            "model_name": "/path/to/model",
            "results": {
                "grp": {"acc,none": 0.4},
                "sub_a": {"acc,none": 0.3},
                "sub_b": {"acc,none": 0.5},
            },
            "groups": {"grp": {"acc,none": 0.4}},
            "group_subtasks": {"grp": ["sub_a", "sub_b"]},
            "configs": {
                "sub_a": {"output_type": "multiple_choice"},
                "sub_b": {"output_type": "loglikelihood"},
            },
            "n-shot": {"sub_a": 0, "sub_b": 0},
        }
        rows = collect_envelope(tmp_path, data)
        assert [row["task"] for row in rows] == ["grp"]
        assert rows[0]["generation"] == {}

    def test_markdown_shows_settings_only_when_rows_need_them(self, tmp_path):
        (tmp_path / "one").mkdir()
        collect_envelope(tmp_path / "one", generating_run({"temperature": 0.0}, 0.5))
        assert "Sampling settings" not in (tmp_path / "one" / "out.md").read_text()
        (tmp_path / "two").mkdir()
        collect_envelope(
            tmp_path / "two",
            generating_run({"temperature": 0.0}, 0.5),
            generating_run({"temperature": 0.6, "do_sample": True}, 0.4),
        )
        report = (tmp_path / "two" / "out.md").read_text()
        assert "| Sampling settings |" in report
        assert "| 50.00 | temperature=0 |" in report
        assert "| 40.00 | do_sample=true, temperature=0.6 |" in report


# ── Structured output (JSON + Markdown alongside CSV) ──────────────────────


class TestCollectResultsStructuredOutput:
    def test_json_file_written_alongside_csv(self, tmp_path):
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        data = {
            "model_name": "/path/to/model",
            "results": {"copa": {"acc,none": 0.80}},
            "n-shot": {"copa": 0},
        }
        write_result(results_dir, data)
        output_csv = str(tmp_path / "out.csv")
        collect_results(str(results_dir), output_csv=output_csv)

        json_path = tmp_path / "out.json"
        assert json_path.exists()
        envelope = json.loads(json_path.read_text())
        assert envelope["version"] == "1.4"
        assert len(envelope["results"]) == 1
        record = envelope["results"][0]
        assert record["task"] == "copa"
        # acc is a 0-1 scale metric in METRIC_NATIVE_SCALE, so the
        # normalized value is the raw value × 100.
        assert record["performance"] == pytest.approx(0.80)
        assert record["performance_normalized"] == pytest.approx(80.0)

    def test_markdown_file_written_alongside_csv(self, tmp_path):
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        data = {
            "model_name": "/path/to/model",
            "results": {"copa": {"acc,none": 0.80}},
            "n-shot": {"copa": 0},
        }
        write_result(results_dir, data)
        output_csv = str(tmp_path / "out.csv")
        collect_results(str(results_dir), output_csv=output_csv)

        md_path = tmp_path / "out.md"
        assert md_path.exists()
        content = md_path.read_text()
        assert "copa" in content
        assert "Model" in content

    def test_no_structured_output_when_no_results(self, tmp_path):
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        # Write a JSON with no extractable metrics
        data = {"model_name": "m", "results": {}}
        write_result(results_dir, data)
        output_csv = str(tmp_path / "out.csv")
        collect_results(str(results_dir), output_csv=output_csv)

        assert not (tmp_path / "out.json").exists()
        assert not (tmp_path / "out.md").exists()


# ── corrupt result files must not abort collection ───────────────────────────


class TestCorruptResultFiles:
    def test_truncated_json_is_skipped(self, tmp_path):
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        write_result(
            results_dir,
            {
                "model_name": "/path/to/model",
                "results": {"mmlu": {"acc,none": 0.75}},
                "n-shot": {"mmlu": 5},
            },
            filename="good.json",
        )
        # Simulate an OOM-killed job's torn write.
        (results_dir / "truncated.json").write_text('{"model_name": "/path/to/mo')

        output_csv = str(tmp_path / "out.csv")
        # NOTE: collect_results calls _setup_logging, which replaces root
        # handlers — caplog can't observe the skip warning. The behavioral
        # assertions below are the contract: the good file is collected,
        # the truncated one doesn't abort the run.
        collect_results(str(results_dir), output_csv=output_csv)

        df = pd.read_csv(output_csv)
        assert len(df) == 1
        assert df.iloc[0]["performance"] == pytest.approx(0.75)

    def test_top_level_list_json_is_skipped(self, tmp_path):
        # lmms-eval writes per-sample logs as a bare JSON array; the recursive
        # *.json scan picks them up. They must be skipped, not crash collect
        # with "'list' object has no attribute 'get'".
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        write_result(
            results_dir,
            {
                "model_name": "/path/to/model",
                "results": {"textvqa_val": {"exact_match,none": 0.6}},
                "n-shot": {"textvqa_val": 0},
            },
            filename="good.json",
        )
        # A bare JSON array, as lmms-eval emits for per-sample logs.
        (results_dir / "samples.json").write_text(
            json.dumps([{"doc_id": 0, "pred": "a"}, {"doc_id": 1, "pred": "b"}])
        )

        output_csv = str(tmp_path / "out.csv")
        collect_results(str(results_dir), output_csv=output_csv)

        df = pd.read_csv(output_csv)
        assert len(df) == 1
        assert df.iloc[0]["task"] == "textvqa_val"
        assert df.iloc[0]["performance"] == pytest.approx(0.6)

    def test_corrupt_json_counts_as_missing_in_check(self, tmp_path):
        (tmp_path / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n/models/pythia-160m,mmlu,5,lm_eval\n"
        )
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        (results_dir / "truncated.json").write_text("[not json")

        output_csv = str(tmp_path / "out.csv")
        collect_results(str(tmp_path), output_csv=output_csv, check=True)

        missing = pd.read_csv(tmp_path / "out_missing.csv")
        assert len(missing) == 1
        assert missing.iloc[0]["model_path"] == "/models/pythia-160m"

    def test_rerun_command_quotes_a_bracketed_run_dir(
        self, tmp_path, caplog, monkeypatch
    ):
        monkeypatch.setattr("elliot_eval.results._setup_logging", lambda *a, **k: None)
        run = tmp_path / "m_sib200-eu[deu_latn|fra_latn]_t"
        (run / "results").mkdir(parents=True)
        (run / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n/models/m,sib200_deu_Latn,0,lm_eval\n"
        )
        with caplog.at_level("INFO"):
            collect_results(str(run), output_csv=str(run / "out.csv"), check=True)
        missing = run / "out_missing.csv"
        assert missing.exists()
        assert f"--eval-csv-path {shlex.quote(str(missing))}" in caplog.text


# ── --check completion matching: exact/suffix, not substring ─────────────────


class TestCheckModeMatching:
    def _run_check(self, tmp_path, jobs_rows: list[str], result_payloads: list[dict]):
        (tmp_path / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n" + "".join(jobs_rows)
        )
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        for i, payload in enumerate(result_payloads):
            write_result(results_dir, payload, filename=f"r{i}.json")
        output_csv = str(tmp_path / "out.csv")
        collect_results(str(tmp_path), output_csv=output_csv, check=True)
        missing_path = tmp_path / "out_missing.csv"
        if not missing_path.exists():
            return pd.DataFrame()
        return pd.read_csv(missing_path)

    def test_check_keeps_revisions_separate(self, tmp_path):
        jobs = [f'"a/b,revision={rev}",mmlu,5,lm_eval\n' for rev in ("x", "y", "z")]
        payloads = [
            {
                "model_name": "a/b",
                "config": {"model_args": args},
                "results": {"mmlu": {"acc,none": score}},
                "n-shot": {"mmlu": 5},
            }
            for args, score in [
                ("pretrained=a/b,revision=x,trust_remote_code=True", 0.5),
                ({"pretrained": "a/b", "revision": "y"}, 0.75),
            ]
        ]
        missing = self._run_check(tmp_path, jobs, payloads)
        assert list(missing["model_path"]) == ["a/b,revision=z"]
        scores = pd.read_csv(tmp_path / "out.csv").set_index("model_name")
        assert scores["performance"].to_dict() == {
            "a/b,revision=x": 0.5,
            "a/b,revision=y": 0.75,
        }

    def test_lighteval_revision_stays_in_the_model_name(self, tmp_path):
        """lighteval records it apart from the name, and "main" when none was given."""
        task = "belebele_deu_Latn_cf"
        missing = self._run_check(
            tmp_path,
            [f'"a/b,revision=x",{task},0,lighteval\n', f"a/b,{task},0,lighteval\n"],
            [
                {
                    "config_general": {
                        "model_name": "a/b",
                        "model_config": {"model_name": "a/b", "revision": revision},
                    },
                    "results": {f"{task}|0": {"acc_norm": score}},
                }
                for revision, score in (("x", 0.5), ("main", 0.25))
            ],
        )
        assert missing.empty
        scores = pd.read_csv(tmp_path / "out.csv").set_index("model_name")
        assert scores["performance"].to_dict() == {"a/b,revision=x": 0.5, "a/b": 0.25}

    @pytest.mark.parametrize("check", [False, True])
    def test_lighteval_explicit_main_is_scoped_to_its_run(self, tmp_path, check):
        task = "belebele_deu_Latn_cf"
        for folder, model, score in [
            ("explicit", "a/b,revision=main", 0.75),
            ("default", "a/b", 0.25),
        ]:
            run = tmp_path / folder
            results = run / "results" / "nested"
            results.mkdir(parents=True)
            (run / "jobs.csv").write_text(
                f'model_path,task_path,n_shot,eval_suite\n"{model}",{task},0,lighteval\n'
            )
            write_result(
                results,
                {
                    "config_general": {
                        "model_name": "a/b",
                        "model_config": {"revision": "main"},
                    },
                    "results": {f"{task}|0": {"acc_norm": score}},
                },
            )

        collect_results(str(tmp_path), output_csv=str(tmp_path / "out.csv"), check=check)
        assert not (tmp_path / "out_missing.csv").exists()
        scores = pd.read_csv(tmp_path / "out.csv").set_index("model_name")
        assert scores["performance"].to_dict() == {"a/b,revision=main": 0.75, "a/b": 0.25}

    def test_revision_suffix_cannot_complete_another_model(self, tmp_path):
        missing = self._run_check(
            tmp_path,
            ['"a/b,revision=refs/pr/42",mmlu,5,lm_eval\n', "42,mmlu,5,lm_eval\n"],
            [
                {
                    "model_name": "a/b",
                    "config": {"model_args": {"revision": "refs/pr/42"}},
                    "results": {"mmlu": {"acc,none": 0.5}},
                    "n-shot": {"mmlu": 5},
                }
            ],
        )
        assert list(missing["model_path"].astype(str)) == ["42"]

    def test_shared_prefix_model_is_not_marked_complete(self, tmp_path):
        """A pythia-160m result must NOT complete the pythia-160m-deduped job."""
        missing = self._run_check(
            tmp_path,
            [
                "/models/pythia-160m,mmlu,5,lm_eval\n",
                "/models/pythia-160m-deduped,mmlu,5,lm_eval\n",
            ],
            [
                {
                    "model_name": "/models/pythia-160m",
                    "results": {"mmlu": {"acc,none": 0.75}},
                    "n-shot": {"mmlu": 5},
                }
            ],
        )
        assert len(missing) == 1
        assert missing.iloc[0]["model_path"] == "/models/pythia-160m-deduped"

    def test_basename_result_completes_full_path_job(self, tmp_path):
        """Result JSONs often record only a suffix of the scheduled path."""
        missing = self._run_check(
            tmp_path,
            ["/abs/checkpoints/pythia-160m,mmlu,5,lm_eval\n"],
            [
                {
                    "model_name": "pythia-160m",
                    "results": {"mmlu": {"acc,none": 0.75}},
                    "n-shot": {"mmlu": 5},
                }
            ],
        )
        assert len(missing) == 0

    def test_missing_csv_name_without_suffix(self, tmp_path):
        """An output name without .csv must not be overwritten by the missing list."""
        (tmp_path / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n/models/pythia-160m,mmlu,5,lm_eval\n"
        )
        results_dir = tmp_path / "results"
        results_dir.mkdir()

        output_csv = str(tmp_path / "outfile")
        collect_results(str(tmp_path), output_csv=output_csv, check=True)

        assert (tmp_path / "outfile_missing.csv").exists()
        assert not (tmp_path / "outfile").exists() or (
            (tmp_path / "outfile").read_text()
            != (tmp_path / "outfile_missing.csv").read_text()
        )


# ── --limit test runs, run details, counters ─────────────────────────────────

JOBS_CSV = (
    "model_path,task_path,n_shot,eval_suite\nEleutherAI/pythia-70m,copa,0,lm_eval\n"
)


def _lm_eval_result(task, acc, limit=None, date=None, model_args=""):
    return {
        "model_name": "EleutherAI/pythia-70m",
        "results": {task: {"alias": task, "sample_len": 100, "acc,none": acc}},
        "n-shot": {task: 0},
        "config": {"limit": limit, "model_args": model_args},
        **({"date": date} if date else {}),
    }


def _make_run(root, name, limit, payloads=(), jobs=False, provenance=True):
    run = root / name
    (run / "results").mkdir(parents=True)
    if provenance:
        (run / "provenance.json").write_text(json.dumps({"limit": limit}))
    for i, payload in enumerate(payloads):
        write_result(run / "results", payload, f"r{i}.json")
    if jobs:
        (run / "jobs.csv").write_text(JOBS_CSV)
    return run


def _envelope(tmp_path):
    return json.loads((tmp_path / "out.json").read_text())


class TestLimitedRuns:
    def test_full_evaluation_beats_newer_limited_run(self, tmp_path):
        runs = tmp_path / "runs"
        _make_run(runs, "full", None, [_lm_eval_result("copa", 0.57, date=1.7e9)])
        _make_run(runs, "smoke", 4, [_lm_eval_result("copa", 0.5, 4, 1.8e9)])

        collect_results(str(runs), output_csv=str(tmp_path / "out.csv"))

        env = _envelope(tmp_path)
        assert [(r["performance"], r["limit"], r["run"]) for r in env["results"]] == [
            (0.57, None, "full")
        ]
        assert [r["limit"] for r in env["runs"]] == [None]  # only runs with rows

    def test_evalchemy_run_scheduled_with_limit_is_a_test_run(self, tmp_path):
        evalchemy = {
            "results": {"AIME24": {"num_total": 30, "accuracy_avg": 0.13}},
            "config": {
                "model_args": "pretrained=/m",
                "limit": 2,
                "annotator_model": "auto",
            },
            "model_name": "/m",
        }
        _make_run(tmp_path / "runs", "smoke", 2, [evalchemy])

        collect_results(str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"))

        env = _envelope(tmp_path)
        assert [r["limit"] for r in env["results"]] == [2]
        assert [r["limit"] for r in env["runs"]] == [2]

    def test_limited_only_result_is_kept_and_marked(self, tmp_path):
        _make_run(tmp_path / "runs", "smoke", 4, [_lm_eval_result("copa", 0.5)])

        collect_results(str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"))

        assert _envelope(tmp_path)["results"][0]["limit"] == 4
        assert "† (limit 4)" in (tmp_path / "out.md").read_text()

    def test_limit_read_from_the_engine_without_provenance(self, tmp_path):
        df = run_collect(tmp_path, _lm_eval_result("copa", 0.5, limit=16.0))
        assert df.iloc[0]["limit"] == 16

    def test_newest_evaluation_wins_by_engine_date(self, tmp_path):
        results = tmp_path / "results"
        results.mkdir()
        write_result(results, _lm_eval_result("copa", 0.7, date=1.8e9), "newer.json")
        write_result(results, _lm_eval_result("copa", 0.6, date=1.7e9), "older.json")
        os.utime(results / "newer.json", (1_000_000, 1_000_000))  # copied first

        collect_results(str(results), output_csv=str(tmp_path / "out.csv"))

        assert _envelope(tmp_path)["results"][0]["performance"] == 0.7

    def test_check_needs_a_full_result_for_a_full_job(self, tmp_path):
        runs = tmp_path / "runs"
        _make_run(runs, "full", None, jobs=True)
        _make_run(runs, "smoke", 4, [_lm_eval_result("copa", 0.5, 4)], jobs=True)

        collect_results(str(runs), output_csv=str(tmp_path / "out.csv"), check=True)

        missing = pd.read_csv(tmp_path / "out_missing.csv")
        assert list(missing.columns) == [
            "model_path",
            "task_path",
            "n_shot",
            "eval_suite",
        ]
        assert list(missing["task_path"]) == ["copa"]

    @pytest.mark.parametrize("provenance", [True, False])
    def test_check_accepts_a_limited_result_for_a_limited_or_old_job(
        self, tmp_path, provenance
    ):
        result = _lm_eval_result("copa", 0.5, 4)
        run = _make_run(tmp_path, "r", 4, [result], jobs=True, provenance=provenance)

        collect_results(str(run), output_csv=str(tmp_path / "out.csv"), check=True)

        assert not (tmp_path / "out_missing.csv").exists()


class TestRunDetails:
    def test_quantization_comes_from_what_the_engine_loaded(self, tmp_path):
        lm = _lm_eval_result("copa", 0.6, model_args="pretrained=m,load_in_4bit=True")
        lighteval = {
            "config_general": {"model_name": "EleutherAI/pythia-70m"},
            "results": {"belebele_eng_Latn_cf|0": {"acc_norm": 0.4}},
        }
        run = _make_run(tmp_path / "runs", "q", None, [lm, lighteval])
        (run / "provenance.json").write_text(json.dumps({"quantization": "4bit"}))

        collect_results(str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"))

        rows = {r["task"]: r["quantization"] for r in _envelope(tmp_path)["results"]}
        assert rows == {"copa": "4bit", "belebele_eng_Latn_cf": None}

    def _full_and_4bit(self, root):
        """A full-precision run and a newer 4-bit run of the same task."""
        full = _lm_eval_result("copa", 0.8, date=1.7e9)
        quantized = _lm_eval_result(
            "copa", 0.6, date=1.8e9, model_args={"pretrained": "m", "load_in_4bit": True}
        )
        _make_run(root, "full", None, [full])
        _make_run(root, "quantized", None, [quantized])

    def test_quantized_and_full_precision_scores_are_both_kept(self, tmp_path):
        self._full_and_4bit(tmp_path / "runs")

        collect_results(str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"))

        rows = _envelope(tmp_path)["results"]
        assert {r["quantization"]: r["performance"] for r in rows} == {
            None: 0.8,
            "4bit": 0.6,
        }
        table = (tmp_path / "out.md").read_text()
        assert "| 80.00 |" in table and "| 60.00 ‡ (4bit) |" in table
        assert "not full precision" in table
        assert "Sampling settings" not in table  # the same in both rows

    def test_pivot_gives_a_quantized_model_its_own_row(self, tmp_path):
        self._full_and_4bit(tmp_path / "runs")
        collect_results(str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"))

        script = Path(__file__).parents[1] / "scripts" / "pivot_results.py"
        board = tmp_path / "board.csv"
        subprocess.run(
            [sys.executable, script, tmp_path / "out.csv", "-o", board], check=True
        )

        scores = pd.read_csv(board).set_index("model_name").iloc[:, 0].to_dict()
        assert scores == {
            "EleutherAI/pythia-70m": 80.0,
            "EleutherAI/pythia-70m (4bit)": 60.0,
        }

    @pytest.mark.parametrize("scheduled, missing", [(None, True), ("4bit", False)])
    def test_check_wants_full_precision_only_where_it_was_scheduled(
        self, tmp_path, scheduled, missing
    ):
        result = _lm_eval_result("copa", 0.6, model_args="pretrained=m,load_in_4bit=True")
        run = _make_run(tmp_path / "runs", "r", None, [result], jobs=True)
        (run / "provenance.json").write_text(json.dumps({"quantization": scheduled}))

        collect_results(str(run), output_csv=str(tmp_path / "out.csv"), check=True)

        assert (tmp_path / "out_missing.csv").exists() is missing

    def test_lmms_eval_dates_are_utc_plus_8(self, tmp_path):
        data = {
            "model_name": "m",
            "results": {"realworldqa": {"exact_match,none": 0.5}},
            "configs": {"realworldqa": {"num_fewshot": 0}},
            "date": "20260922_165022",
        }
        run_collect(tmp_path, data)
        assert (
            _envelope(tmp_path)["results"][0]["evaluated_at"]
            == "2026-09-22T08:50:22+00:00"
        )

    @pytest.mark.parametrize("where", ["results", "."])
    def test_relative_paths_keep_the_run(self, tmp_path, monkeypatch, where):
        run = _make_run(tmp_path, "smoke", 8, [_lm_eval_result("copa", 0.5)])
        monkeypatch.chdir(run / where)

        collect_results(".", output_csv=str(tmp_path / "out.csv"))

        row = _envelope(tmp_path)["results"][0]
        assert (row["run"], row["limit"]) == ("smoke", 8)


class TestCheckTellsSettingsApart:
    """A finished run must not hide a failed one with other settings."""

    THINKING = {"chat_template_args": {"enable_thinking": True}}

    def _run(self, runs, name, *, done, suite="lm_eval", **settings):
        run = _make_run(runs, name, None, jobs=True)
        (run / "jobs.csv").write_text(JOBS_CSV.replace("lm_eval", suite))
        (run / "provenance.json").write_text(json.dumps(settings))
        if done:
            engine_args = settings.get("lmms_model_args", "")
            result = _lm_eval_result("copa", 0.5, model_args=engine_args)
            write_result(run / "results", result)

    def _check(self, tmp_path, caplog, monkeypatch):
        """The missing tasks and the log of `collect --check` over all runs."""
        monkeypatch.setattr("elliot_eval.results._setup_logging", lambda *a, **k: None)
        caplog.clear()
        with caplog.at_level("INFO"):
            collect_results(
                str(tmp_path / "runs"), output_csv=str(tmp_path / "out.csv"), check=True
            )
        missing = tmp_path / "out_missing.csv"
        return list(pd.read_csv(missing)["task_path"]) if missing.exists() else []

    @pytest.mark.parametrize(
        "settings, command",
        [
            (
                THINKING,
                "elliot-eval schedule --chat-template-args '{\"enable_thinking\": true}'",
            ),
            ({"quantization": "4bit"}, "elliot-eval schedule --load-in-4bit"),
            (
                {"gen_kwargs": "temperature=0.6"},
                "elliot-eval schedule --gen-kwargs temperature=0.6",
            ),
            (
                {
                    "suite": "lmms_eval:qwen3_vl",
                    "eval_suites": ["lmms_eval:qwen3_vl"],
                    "lmms_model_args": "max_pixels=1,enable_thinking=True",
                },
                "LMMS_MODEL_ARGS=max_pixels=1,enable_thinking=True elliot-eval schedule",
            ),
            (
                {
                    "suite": "lmms_eval:qwen3_vl",
                    "eval_suites": ["lmms_eval:qwen3_vl"],
                    "lmms_model_args": "load_in_4bit=True",
                },
                "LMMS_MODEL_ARGS=load_in_4bit=True elliot-eval schedule",
            ),
        ],
        ids=["thinking", "4bit", "sampling", "lmms-eval-thinking", "lmms-eval-4bit"],
    )
    def test_a_failed_run_is_reported_with_its_settings(
        self, tmp_path, caplog, monkeypatch, settings, command
    ):
        self._run(tmp_path / "runs", "default", done=True)
        self._run(tmp_path / "runs", "failed", done=False, **settings)

        assert self._check(tmp_path, caplog, monkeypatch) == ["copa"]
        assert "Total scheduled jobs: 2" in caplog.text
        missing = shlex.quote(str(tmp_path / "out_missing.csv"))
        assert f"run these with: {command} --eval-csv-path {missing}" in caplog.text

        self._run(tmp_path / "runs", "repeated", done=True, **settings)
        assert self._check(tmp_path, caplog, monkeypatch) == []

    def test_different_settings_are_listed_one_by_one(
        self, tmp_path, caplog, monkeypatch
    ):
        self._run(tmp_path / "runs", "default", done=False)
        self._run(tmp_path / "runs", "thinking", done=False, **self.THINKING)

        assert self._check(tmp_path, caplog, monkeypatch) == ["copa"]  # one row for both
        assert "Missing jobs: 2" in caplog.text
        assert "1 job(s): elliot-eval schedule\n" in caplog.text
        assert "1 job(s): elliot-eval schedule --chat-template-args" in caplog.text

    @pytest.mark.parametrize("suites", [["lm_eval"], ["lm_eval", "lmms_eval:llava"]])
    def test_lmms_settings_dont_count_for_the_tasks_of_other_engines(
        self, tmp_path, caplog, monkeypatch, suites
    ):
        exported = {
            "eval_suites": suites,
            "lmms_model_args": "enable_thinking=True",
        }
        self._run(tmp_path / "runs", "failed", done=False, **exported)
        self._run(tmp_path / "runs", "repeated", done=True)

        assert self._check(tmp_path, caplog, monkeypatch) == []

    @pytest.mark.parametrize(
        "failed, repeated",
        [
            (
                {"gen_kwargs": '{"top_p": 0.9, "temperature": 0.6}'},
                {"gen_kwargs": '{"temperature": 0.6, "top_p": 0.9}'},
            ),
            (
                {"gen_kwargs": '{"top_p": 1.0, "do_sample": true}'},
                {"gen_kwargs": "do_sample=True,top_p=1"},
            ),
            ({"gen_kwargs": "temperature=0.6,"}, {"gen_kwargs": "temperature=0.6,"}),
            (
                {
                    "suite": "lmms_eval:qwen3_vl",
                    "eval_suites": ["lmms_eval:qwen3_vl"],
                    "lmms_model_args": "enable_thinking=False",
                },
                {"suite": "lmms_eval:qwen3_vl"},
            ),
            (
                {"suite": "lighteval", "quantization": "4bit", **THINKING},
                {"suite": "lighteval"},
            ),
            (
                {"suite": "judgearena", "quantization": "4bit"},
                {"suite": "judgearena"},
            ),
            (
                {"suite": "regiondial_bench"},
                {"suite": "regiondial_bench", "quantization": "4bit"},
            ),
        ],
        ids=[
            "order",
            "form",
            "not-pairs",
            "lmms-eval-default",
            "lighteval-gets-none",
            "judgearena-gets-none",
            "contrib-gets-none",
        ],
    )
    def test_settings_that_make_no_difference(
        self, tmp_path, caplog, monkeypatch, failed, repeated
    ):
        self._run(tmp_path / "runs", "failed", done=False, **failed)
        self._run(tmp_path / "runs", "repeated", done=True, **repeated)

        assert self._check(tmp_path, caplog, monkeypatch) == []

    @pytest.mark.parametrize(
        "recorded, failed, missing",
        [
            ({}, {}, []),
            ({}, {"quantization": "4bit"}, ["copa"]),
            ({}, THINKING, ["copa"]),
            ({}, {"gen_kwargs": "temperature=0.6"}, ["copa"]),
            ({"model_args": {"enable_thinking": True}}, {}, ["copa"]),
            ({"model_args": {"enable_thinking": True}}, THINKING, []),
            ({"model_args": {"load_in_4bit": True}}, {"quantization": "4bit"}, []),
            ({"gen_kwargs": {"top_p": 0.9}}, {"gen_kwargs": "top_p=0.9"}, []),
            ({"gen_kwargs": ["odd"], "model_args": ["odd"]}, {}, []),
            (
                {"model_args": "pretrained=m,enable_thinking=True"},
                {"suite": "lmms_eval:qwen3_vl"},
                ["copa"],
            ),
        ],
    )
    def test_without_provenance_the_settings_come_from_the_result_file(
        self, tmp_path, caplog, monkeypatch, recorded, failed, missing
    ):
        result = {**_lm_eval_result("copa", 0.5), "chat_template": "{{ messages }}"}
        result["config"].update(recorded)
        _make_run(tmp_path / "runs", "old", None, [result], jobs=True, provenance=False)
        self._run(tmp_path / "runs", "failed", done=False, **failed)

        assert self._check(tmp_path, caplog, monkeypatch) == missing

    def test_a_test_run_is_repeated_as_a_test_run(self, tmp_path, caplog, monkeypatch):
        self._run(tmp_path / "runs", "smoke", done=False, limit=4)

        assert self._check(tmp_path, caplog, monkeypatch) == ["copa"]
        assert "elliot-eval schedule --limit 4 --eval-csv-path" in caplog.text

    def test_a_run_without_provenance_adds_no_job(self, tmp_path, caplog, monkeypatch):
        _make_run(tmp_path / "runs", "old", None, jobs=True, provenance=False)
        self._run(tmp_path / "runs", "thinking", done=True, **self.THINKING)

        assert self._check(tmp_path, caplog, monkeypatch) == []
        assert "Total scheduled jobs: 1" in caplog.text

    def test_the_list_of_an_earlier_check_is_removed(self, tmp_path, caplog, monkeypatch):
        self._run(tmp_path / "runs", "failed", done=False)
        assert self._check(tmp_path, caplog, monkeypatch) == ["copa"]

        self._run(tmp_path / "runs", "repeated", done=True)
        assert self._check(tmp_path, caplog, monkeypatch) == []


class TestNotANumber:
    """NaN is what a failed evaluation leaves behind, not a score."""

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_the_job_is_reported_as_missing(self, tmp_path, value):
        run = _make_run(
            tmp_path / "runs", "r", None, [_lm_eval_result("copa", value)], jobs=True
        )
        collect_results(str(run), output_csv=str(tmp_path / "out.csv"), check=True)

        assert list(pd.read_csv(tmp_path / "out_missing.csv")["task_path"]) == ["copa"]
        assert not (tmp_path / "out.csv").exists()

    def test_other_metrics_dont_take_its_place(self, tmp_path):
        result = _lm_eval_result("copa", float("nan"))
        result["results"]["copa"]["f1,none"] = 0.4
        assert run_collect(tmp_path, result).empty

    def test_a_group_is_not_replaced_by_its_parts(self, tmp_path):
        part, whole = {"acc,none": 0.3}, {"acc,none": float("nan")}
        data = {
            "model_name": "m",
            "results": {"mmlu_stem": part, "mmlu": whole, "mmlu_physics": part},
            "groups": {"mmlu_stem": part, "mmlu": whole},
            "group_subtasks": {"mmlu": ["mmlu_stem"], "mmlu_stem": ["mmlu_physics"]},
            "n-shot": {"mmlu_physics": 5},
        }
        assert run_collect(tmp_path, data).empty

    @pytest.mark.parametrize("all_metrics", [False, True])
    @pytest.mark.parametrize("part", [{"acc,none": float("nan")}, {}])
    def test_a_group_with_a_failed_part_is_missing(self, tmp_path, part, all_metrics):
        """lmms-eval before 0.7.4 leaves the mean of MVBench's parts to `collect`."""
        data = {
            "model_name": "EleutherAI/pythia-70m",
            "results": {"copa": {"alias": "copa"}, "a": {"acc,none": 75.0}, "b": part},
            "group_subtasks": {"copa": ["a", "b"]},
            "n-shot": {"a": 0, "b": 0},
        }
        run = _make_run(tmp_path / "runs", "r", None, [data], jobs=True)
        out = tmp_path / "out.csv"
        collect_results(
            str(run), output_csv=str(out), check=True, fetch_all_metrics=all_metrics
        )
        assert not out.exists()
        assert list(pd.read_csv(tmp_path / "out_missing.csv")["task_path"]) == ["copa"]

    def test_the_other_metrics_are_still_listed(self, tmp_path):
        result = _lm_eval_result("copa", float("nan"))
        result["results"]["copa"]["f1,none"] = 0.4
        run = _make_run(tmp_path / "runs", "r", None, [result], jobs=True)
        collect_results(
            str(run),
            output_csv=str(tmp_path / "out.csv"),
            check=True,
            fetch_all_metrics=True,
        )
        rows = _envelope(tmp_path)["results"]
        assert [(r["metric"], r["performance"]) for r in rows] == [("f1,none", 0.4)]
        assert list(pd.read_csv(tmp_path / "out_missing.csv")["task_path"]) == ["copa"]


class TestCounters:
    def test_sample_len_is_not_the_score(self, tmp_path):
        data = {
            "model_name": "m",
            "results": {"humaneval": {"sample_len": 164, "pass@1,create_test": 0.12}},
            "n-shot": {"humaneval": 0},
        }
        row = run_collect(tmp_path, data).iloc[0]
        assert (row["metric_name"], row["performance"]) == ("pass@1,create_test", 0.12)

    def test_a_result_with_only_counters_gives_no_row(self, tmp_path):
        counters = {"sample_len": 10, "samples": 499, "gpt_eval_score,none": None}
        data = {"model_name": "m", "results": {"x": counters}, "n-shot": {"x": 0}}
        assert run_collect(tmp_path, data).empty


def test_evalchemy_output_metric_nshot_and_limit(tmp_path):
    """evalchemy: accuracy_avg not num_total, zero-shot, and --limit marks a test run."""
    df = run_collect(
        tmp_path,
        {
            "results": {
                "AIME24": {
                    "num_total": 30,
                    "solved_avg": 4.0,
                    "accuracy_avg": 0.1333,
                    "num_repeat": 10,
                },
                "MATH500": {"num_total": 500, "num_solved": 329, "accuracy": 0.658},
            },
            "config": {
                "model": "vllm",
                "model_args": "pretrained=/m",
                "limit": 2,
                "annotator_model": "auto",
            },
            "model_name": "/m",
        },
    )
    rows = df.set_index("task")
    assert rows.loc["AIME24", "performance"] == pytest.approx(0.1333)
    assert rows.loc["AIME24", "performance_normalized"] == pytest.approx(13.33)
    assert rows.loc["MATH500", "performance"] == pytest.approx(0.658)
    assert set(rows["n_shot"].astype(str)) == {"0"}
    assert (rows["limit"] == 2).all()


class TestJudgeArenaResults:
    def test_metadata_is_collected_without_reading_artifact_json(self, tmp_path):
        model = "EleutherAI/pythia-70m"
        metadata = {
            "schema_version": "judgearena-run-metadata/v1",
            "run": {
                "task": "arena-hard-v2.0",
                "model": {"name": f"VLLM/{model}"},
                "judge": {"model": "OpenRouter/example-judge"},
            },
            "results": {
                "task": "arena-hard-v2.0",
                "metrics": {
                    "arena_hard_v20": {
                        "winrate": 0.625,
                        "num_battles": 500,
                        "elo": float("nan"),
                    }
                },
            },
        }
        run = tmp_path / "run"
        result_dir = run / "results" / "0a1b2c3d4e"
        (result_dir / "run").mkdir(parents=True)
        (result_dir / "run" / "run-metadata.v1.json").write_text(json.dumps(metadata))
        # JudgeArena's other JSON output is not a result
        (result_dir / "results-native.json").write_text(json.dumps(metadata["results"]))
        (run / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n"
            f"{model},arena-hard-v2.0,0,judgearena\n"
        )

        collect_results(str(run), output_csv=str(tmp_path / "out.csv"), check=True)

        df = pd.read_csv(tmp_path / "out.csv")
        assert set(df["model_name"]) == {model}
        assert dict(zip(df["metric_name"], df["performance"], strict=True)) == {
            "arena_hard_v20.winrate": 0.625,
            "arena_hard_v20.num_battles": 500,
        }
        assert not (tmp_path / "out_missing.csv").exists()
