"""Tests for the CLIP_benchmark audio contrib suite (MAEB, MSEB, HEAR)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from oellm.contrib.clip_benchmark_audio import suite as audio_suite
from oellm.contrib.clip_benchmark_audio.adapter import ClipBenchmarkAudioAdapter
from oellm.contrib.clip_benchmark_audio.task import (
    CLIP_BENCHMARK_AUDIO_TASKS,
    SMOKE_TASK_NAMES,
    SUITE_NAME,
    ClipBenchmarkAudioTask,
    get_task_spec,
)
from oellm.main import collect_results, schedule_evals
from oellm.registry import get_all_task_groups, get_suite
from oellm.results import _normalize_to_100
from oellm.task_groups import (
    _collect_hf_dataset_files,
    _expand_task_groups,
    _lookup_hf_dataset_files_for_tasks,
)


class TestAudioRegistry:
    def test_suite_discovered_by_registry(self):
        mod = get_suite(SUITE_NAME)
        assert mod.SUITE_NAME == "clip_benchmark_audio"
        assert mod.CLUSTER_ENV_VARS == []

    def test_task_counts_and_splits(self):
        assert len(CLIP_BENCHMARK_AUDIO_TASKS) == 104
        names = [t.name for t in CLIP_BENCHMARK_AUDIO_TASKS]
        assert len(names) == len(set(names))
        assert all(n.startswith("clip_benchmark_audio_") for n in names)

        maeb = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "maeb"]
        mseb = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "mseb"]
        hear = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "hear"]
        assert len(maeb) == 30
        assert len(mseb) == 57
        assert len(hear) == 17
        assert len({t.split for t in maeb}) == 28
        assert len({t.split for t in mseb}) == 12
        assert len({t.split for t in hear}) == 17

    def test_metric_scales(self):
        for spec in CLIP_BENCHMARK_AUDIO_TASKS:
            if spec.primary_metric == "Corpus_Mean_CED":
                # Unbounded distance (0..inf): must remain unscaled.
                assert _normalize_to_100(1.23, spec.primary_metric, spec.name) is None
            else:
                assert _normalize_to_100(
                    0.5, spec.primary_metric, spec.name
                ) == pytest.approx(50.0)

    def test_base_task_wrapper(self):
        spec = get_task_spec("clip_benchmark_audio_maeb_beijingopera")
        task = ClipBenchmarkAudioTask(spec)
        assert task.suite == SUITE_NAME
        assert task.n_shots == [0]
        assert task.primary_metric == "main_score"
        assert task.hf_dataset_files == [
            {
                "repo_id": "laion/clap-benchmark",
                "patterns": ["maeb/beijing_opera/*.tar"],
            }
        ]
        assert task.description

    def test_task_groups_expansion(self):
        merged = get_all_task_groups()
        for group_name, expected_count in (
            ("clip-benchmark-audio", 104),
            ("clip-benchmark-maeb", 30),
            ("clip-benchmark-mseb", 57),
            ("clip-benchmark-hear", 17),
            ("clip-benchmark-audio-smoke", len(SMOKE_TASK_NAMES)),
        ):
            assert group_name in merged["task_groups"]
            expanded = _expand_task_groups([group_name])
            assert len(expanded) == expected_count
            assert all(t.suite == SUITE_NAME and t.n_shot == 0 for t in expanded)

    def test_single_task_stages_only_its_split(self):
        specs = _lookup_hf_dataset_files_for_tasks(
            ["clip_benchmark_audio_maeb_beijingopera"]
        )
        assert specs == [
            {
                "repo_id": "laion/clap-benchmark",
                "patterns": ["maeb/beijing_opera/*.tar"],
            }
        ]

    def test_group_staging_merges_patterns_into_single_repo_spec(self):
        specs = _collect_hf_dataset_files(["clip-benchmark-audio-smoke"])
        assert len(specs) == 1
        assert specs[0]["repo_id"] == "laion/clap-benchmark"
        assert set(specs[0]["patterns"]) == {
            "maeb/beijing_opera/*.tar",
            "mseb/birdset_NBP/*.tar",
            "hear/beijing_opera_v1.0_hear2021_full/*.tar",
        }

    def test_unknown_task_raises(self):
        with pytest.raises(ValueError, match="Unknown clip_benchmark_audio task"):
            get_task_spec("clip_benchmark_audio_nonexistent")


class TestAudioAdapter:
    def test_clap2_routing(self, tmp_path):
        a = ClipBenchmarkAudioAdapter("laion/clap2-xxs-audioxl-s1B")
        assert a.to_contrib_flags() == "clap2"
        assert a.to_model_and_pretrained() == ("hf-hub:laion/clap2-xxs-audioxl-s1B", "")
        assert audio_suite.detect_model_flags("laion/clap2-xxs-audioxl-s1B") == "clap2"

        local = ClipBenchmarkAudioAdapter(str(tmp_path))
        assert local.to_contrib_flags() == "clap2"
        assert local.to_model_and_pretrained() == (f"local-dir:{tmp_path}", "")

    def test_htsat_clap_routing(self):
        unfused = ClipBenchmarkAudioAdapter("laion/clap-htsat-unfused")
        assert unfused.to_contrib_flags() == "clap"
        assert unfused.to_model_and_pretrained() == (
            "CLAP-HTSAT-tiny-Roberta-base",
            "laion",
        )
        assert audio_suite.detect_model_flags("laion/clap-htsat-unfused") == "clap"

        fused = ClipBenchmarkAudioAdapter("laion/clap-htsat-fused")
        assert fused.to_contrib_flags() == "clap"
        assert fused.to_model_and_pretrained() == (
            "CLAP-HTSAT-tiny-Roberta-base-fused",
            "laion",
        )

        explicit = ClipBenchmarkAudioAdapter("CLAP-HTSAT-tiny-Roberta-base,laion")
        assert explicit.to_contrib_flags() == "clap"
        assert explicit.to_model_and_pretrained() == (
            "CLAP-HTSAT-tiny-Roberta-base",
            "laion",
        )


class TestAudioMetricExtraction:
    def test_extract_maeb_metrics_averages_splits(self, tmp_path):
        res_file = (
            tmp_path
            / "native_mteb_2.21.0"
            / "results"
            / "open_clap__model"
            / "no_revision_available"
            / "BeijingOpera.json"
        )
        res_file.parent.mkdir(parents=True)
        res_file.write_text(
            json.dumps(
                {
                    "task_name": "BeijingOpera",
                    "scores": {
                        "train": [
                            {"main_score": 0.80, "accuracy": 0.80, "f1": 0.78},
                            {"main_score": 0.90, "accuracy": 0.90, "f1": 0.88},
                        ]
                    },
                }
            )
        )
        metrics = audio_suite.extract_maeb_metrics(tmp_path, "BeijingOpera")
        assert metrics["main_score"] == pytest.approx(0.85)
        assert metrics["accuracy"] == pytest.approx(0.85)
        assert metrics["f1"] == pytest.approx(0.83)

    def test_extract_mseb_metrics_overall_and_noise_conditions(self, tmp_path):
        jsonl = tmp_path / "SVQEnUsPassageInLangRetrieval.jsonl"
        records = [
            {
                "sub_task_name": "passage_retrieval_in_lang",
                "task_metadata": {"main_score": "MRR"},
                "scores": [
                    {"metric": "MRR", "value": 0.42},
                    {"metric": "NDCG@10", "value": 0.51},
                    {"metric": "mean_encoding_size_bytes", "value": 2048.0},
                    {"metric": "flops", "value": 1e9},
                ],
            },
            {
                "sub_task_name": "passage_retrieval_in_lang:clean",
                "task_metadata": {"main_score": "MRR"},
                "scores": [{"metric": "MRR", "value": 0.48}],
            },
            {
                "sub_task_name": "passage_retrieval_in_lang:traffic_noise",
                "task_metadata": {"main_score": "MRR"},
                "scores": [{"metric": "MRR", "value": 0.35}],
            },
        ]
        jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        metrics = audio_suite.extract_mseb_metrics(
            tmp_path, "SVQEnUsPassageInLangRetrieval"
        )
        assert metrics == {
            "MRR": pytest.approx(0.42),
            "NDCG@10": pytest.approx(0.51),
            "MRR__clean": pytest.approx(0.48),
            "MRR__traffic_noise": pytest.approx(0.35),
        }

    def test_extract_hear_metrics_kfold_and_drops_infinity(self, tmp_path):
        (tmp_path / "test.predicted-scores.json").write_text(
            json.dumps(
                {
                    "fold00": {
                        "test_score": 0.90,
                        "test_top1_acc": 0.90,
                        "test_d_prime": math.inf,
                        "epoch": 20,
                        "time_in_min": 0.1,
                    },
                    "fold01": {
                        "test_score": 0.80,
                        "test_top1_acc": 0.80,
                        "test_d_prime": math.inf,
                        "epoch": 30,
                        "time_in_min": 0.2,
                    },
                }
            )
        )
        metrics = audio_suite.extract_hear_metrics(tmp_path)
        assert metrics == {
            "test_score": pytest.approx(0.85),
            "test_top1_acc": pytest.approx(0.85),
        }

    def test_extract_hear_metrics_single_test_split(self, tmp_path):
        (tmp_path / "test.predicted-scores.json").write_text(
            json.dumps(
                {
                    "test": {
                        "test_score": 0.88,
                        "test_event_onset_200ms_fms": 0.88,
                        "epoch": 100,
                    },
                    "hparams": {"batch_size": 1024},
                }
            )
        )
        metrics = audio_suite.extract_hear_metrics(tmp_path)
        assert metrics == {
            "test_score": pytest.approx(0.88),
            "test_event_onset_200ms_fms": pytest.approx(0.88),
        }


class TestAudioParseCollectAndSchedule:
    def test_parse_results_matches_own_and_ignores_image(self):
        own = {
            "model_name_or_path": "laion/clap2-xxs-audioxl-s1B",
            "results": {
                "clip_benchmark_audio_maeb_beijingopera": {
                    "main_score": 0.91,
                    "accuracy": 0.91,
                }
            },
            "configs": {"clip_benchmark_audio_maeb_beijingopera": {"num_fewshot": 0}},
        }
        assert audio_suite.parse_results(own) == (
            "laion/clap2-xxs-audioxl-s1B",
            "clip_benchmark_audio_maeb_beijingopera",
            0,
            {"main_score": 0.91, "accuracy": 0.91},
        )

        img = {
            "model_name_or_path": "laion/CLIP-ViT-B-32",
            "results": {"clip_benchmark_image_vtab_cifar10": {"acc1": 0.9}},
            "configs": {"clip_benchmark_image_vtab_cifar10": {"num_fewshot": 0}},
        }
        assert audio_suite.parse_results(img) is None

    def test_collect_results_across_maeb_mseb_hear(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n"
            "laion/clap2-xxs-audioxl-s1B,clip_benchmark_audio_maeb_beijingopera,0,clip_benchmark_audio:clap2\n"
            "laion/clap2-xxs-audioxl-s1B,clip_benchmark_audio_mseb_birdsetnbpclassification,0,clip_benchmark_audio:clap2\n"
            "laion/clap2-xxs-audioxl-s1B,clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full,0,clip_benchmark_audio:clap2\n"
        )
        for idx, (task, metrics) in enumerate(
            [
                (
                    "clip_benchmark_audio_maeb_beijingopera",
                    {"main_score": 0.92, "f1": 0.9},
                ),
                (
                    "clip_benchmark_audio_mseb_birdsetnbpclassification",
                    {"mAP": 0.31, "Macro F1": 0.25},
                ),
                (
                    "clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full",
                    {"test_score": 0.94, "test_aucroc": 0.99},
                ),
            ]
        ):
            (run_dir / f"r{idx}.json").write_text(
                json.dumps(
                    {
                        "model_name_or_path": "laion/clap2-xxs-audioxl-s1B",
                        "results": {task: metrics},
                        "configs": {task: {"num_fewshot": 0}},
                    }
                )
            )
        out_csv = tmp_path / "collected.csv"
        collect_results(str(run_dir), str(out_csv))
        df = pd.read_csv(out_csv)
        by_task = dict(zip(df["task"], df["metric_name"], strict=True))
        norm = dict(zip(df["task"], df["performance_normalized"], strict=True))
        assert by_task == {
            "clip_benchmark_audio_maeb_beijingopera": "main_score",
            "clip_benchmark_audio_mseb_birdsetnbpclassification": "mAP",
            "clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full": "test_score",
        }
        assert norm["clip_benchmark_audio_maeb_beijingopera"] == pytest.approx(92.0)
        assert norm[
            "clip_benchmark_audio_mseb_birdsetnbpclassification"
        ] == pytest.approx(31.0)
        assert norm[
            "clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full"
        ] == pytest.approx(94.0)

    def test_dry_run_schedule_encodes_model_flags(self, tmp_path):
        with (
            patch("oellm.scheduler._load_cluster_env"),
            patch("oellm.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="laion/clap2-xxs-audioxl-s1B,laion/clap-htsat-unfused",
                task_groups="clip-benchmark-audio-smoke",
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )
        sbatch = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert len(sbatch) == 1
        assert "oellm.contrib.dispatch" in sbatch[0].read_text()

        csvs = list(tmp_path.glob("**/jobs.csv"))
        df = pd.read_csv(csvs[0])
        assert len(df) == 6
        suites_by_model = dict(zip(df["model_path"], df["eval_suite"], strict=True))
        assert (
            suites_by_model["laion/clap2-xxs-audioxl-s1B"] == "clip_benchmark_audio:clap2"
        )
        assert suites_by_model["laion/clap-htsat-unfused"] == "clip_benchmark_audio:clap"
