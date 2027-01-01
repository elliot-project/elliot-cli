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

from elliot_eval.contrib.clip_benchmark_audio import suite as audio_suite
from elliot_eval.contrib.clip_benchmark_audio.adapter import ClipBenchmarkAudioAdapter
from elliot_eval.contrib.clip_benchmark_audio.task import (
    AUX_HF_MODELS,
    CLAP_BENCHMARK_REVISION,
    CLIP_BENCHMARK_AUDIO_TASKS,
    SMOKE_TASK_NAMES,
    SUITE_NAME,
    get_task_spec,
)
from elliot_eval.contrib.clip_benchmark_image.suite import write_result_json
from elliot_eval.main import collect_results, schedule_evals
from elliot_eval.registry import get_all_task_groups, get_suite
from elliot_eval.results import _normalize_to_100
from elliot_eval.task_groups import (
    _collect_hf_dataset_files,
    _collect_hf_model_repos,
    _expand_task_groups,
    _lookup_hf_dataset_files_for_tasks,
)


class TestAudioRegistry:
    def test_suite_discovered_and_counts(self):
        mod = get_suite(SUITE_NAME)
        assert mod.SUITE_NAME == "clip_benchmark_audio"
        assert mod.CLUSTER_ENV_VARS == []
        assert len(CLIP_BENCHMARK_AUDIO_TASKS) == 104
        assert len({t.name for t in CLIP_BENCHMARK_AUDIO_TASKS}) == 104

        by_sub = {
            s: [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == s]
            for s in ("maeb", "mseb", "hear")
        }
        assert (len(by_sub["maeb"]), len(by_sub["mseb"]), len(by_sub["hear"])) == (
            30,
            57,
            17,
        )
        assert (
            len({t.split for t in by_sub["maeb"]}),
            len({t.split for t in by_sub["mseb"]}),
            len({t.split for t in by_sub["hear"]}),
        ) == (28, 12, 17)

    def test_metric_scales(self):
        for spec in CLIP_BENCHMARK_AUDIO_TASKS:
            if spec.primary_metric == "Corpus_Mean_CED":
                assert _normalize_to_100(1.23, spec.primary_metric, spec.name) is None
            else:
                assert _normalize_to_100(
                    0.5, spec.primary_metric, spec.name
                ) == pytest.approx(50.0)

    def test_task_groups_and_per_split_staging(self):
        merged = get_all_task_groups()
        for group_name, expected in (
            ("audio-clip-benchmark", 104),
            ("audio-clip-benchmark-maeb", 30),
            ("audio-clip-benchmark-mseb", 57),
            ("audio-clip-benchmark-hear", 17),
            ("audio-clip-benchmark-smoke", len(SMOKE_TASK_NAMES)),
        ):
            assert group_name in merged["task_groups"]
            expanded = _expand_task_groups([group_name])
            assert len(expanded) == expected
            assert all(t.suite == SUITE_NAME and t.n_shot == 0 for t in expanded)

        assert _lookup_hf_dataset_files_for_tasks(
            ["clip_benchmark_audio_maeb_beijingopera"]
        ) == [
            {
                "repo_id": "laion/clap-benchmark",
                "patterns": ["maeb/beijing_opera/*"],
                "revision": CLAP_BENCHMARK_REVISION,
            }
        ]
        smoke_specs = _collect_hf_dataset_files(["audio-clip-benchmark-smoke"])
        assert len(smoke_specs) == 1
        assert smoke_specs[0]["repo_id"] == "laion/clap-benchmark"
        assert smoke_specs[0]["revision"] == CLAP_BENCHMARK_REVISION
        assert set(smoke_specs[0]["patterns"]) == {
            "maeb/beijing_opera/*",
            "mseb/birdset_NBP/*",
            "hear/beijing_opera_v1.0_hear2021_full/*",
        }
        assert _collect_hf_model_repos(["audio-clip-benchmark-smoke"]) == list(
            AUX_HF_MODELS
        )

    def test_unknown_task_asserts(self):
        with pytest.raises(AssertionError, match="Unknown clip_benchmark_audio task"):
            get_task_spec("clip_benchmark_audio_nonexistent")


class TestAudioAdapter:
    def test_clap2_and_htsat_routing(self, tmp_path):
        clap2 = ClipBenchmarkAudioAdapter("laion/clap2-xxs-audioxl-s1B")
        assert clap2.to_contrib_flags() == "clap2"
        assert clap2.to_model_and_pretrained() == (
            "hf-hub:laion/clap2-xxs-audioxl-s1B",
            "",
        )
        assert audio_suite.detect_model_flags("laion/clap2-xxs-audioxl-s1B") == "clap2"

        local = ClipBenchmarkAudioAdapter(str(tmp_path))
        assert local.to_contrib_flags() == "clap2"
        assert local.to_model_and_pretrained() == (f"local-dir:{tmp_path}", "")

        unfused = ClipBenchmarkAudioAdapter("laion/clap-htsat-unfused")
        assert unfused.to_contrib_flags() == "clap"
        assert unfused.to_model_and_pretrained() == (
            "CLAP-HTSAT-tiny-Roberta-base",
            "laion",
        )
        fused = ClipBenchmarkAudioAdapter("laion/clap-htsat-fused")
        assert fused.to_contrib_flags() == "clap"
        assert fused.to_model_and_pretrained() == (
            "CLAP-HTSAT-tiny-Roberta-base-fused",
            "laion",
        )


class TestAudioMetricExtraction:
    def test_extract_maeb_metrics(self, tmp_path):
        res_file = (
            tmp_path
            / "native_mteb_2.21.0"
            / "results"
            / "open_clap__model"
            / "no_rev"
            / "BeijingOpera.json"
        )
        res_file.parent.mkdir(parents=True)
        res_file.write_text(
            json.dumps(
                {
                    "scores": {
                        "train": [
                            {"main_score": 0.80, "f1": 0.78},
                            {"main_score": 0.90, "f1": 0.88},
                        ]
                    }
                }
            )
        )
        metrics = audio_suite.extract_maeb_metrics(tmp_path, "BeijingOpera")
        assert metrics == {
            "main_score": pytest.approx(0.85),
            "f1": pytest.approx(0.83),
        }

    def test_extract_mseb_metrics(self, tmp_path):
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
        ]
        jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        assert audio_suite.extract_mseb_metrics(
            tmp_path, "SVQEnUsPassageInLangRetrieval"
        ) == {
            "MRR": pytest.approx(0.42),
            "NDCG@10": pytest.approx(0.51),
            "MRR__clean": pytest.approx(0.48),
        }

    def test_extract_hear_metrics_kfold_and_single_test(self, tmp_path):
        (tmp_path / "test.predicted-scores.json").write_text(
            json.dumps(
                {
                    "fold00": {
                        "test_score": 0.90,
                        "test_d_prime": math.inf,
                        "epoch": 20,
                    },
                    "fold01": {
                        "test_score": 0.80,
                        "test_d_prime": math.inf,
                        "epoch": 30,
                    },
                }
            )
        )
        assert audio_suite.extract_hear_metrics(tmp_path) == {
            "test_score": pytest.approx(0.85)
        }

        single = tmp_path / "single"
        single.mkdir()
        (single / "test.predicted-scores.json").write_text(
            json.dumps({"test": {"test_score": 0.88, "epoch": 100}})
        )
        assert audio_suite.extract_hear_metrics(single) == {
            "test_score": pytest.approx(0.88)
        }


class TestAudioSubprocessParseCollectSchedule:
    def test_resolve_clip_benchmark_bin(self, tmp_path):
        fake_bin = tmp_path / "clip_benchmark"
        fake_bin.write_text("#!/bin/sh\n")
        assert audio_suite._resolve_clip_benchmark_bin(
            {"CLIP_BENCHMARK_BIN": str(fake_bin)}
        ) == str(fake_bin)
        with patch.object(sys, "executable", str(tmp_path / "python")):
            assert audio_suite._resolve_clip_benchmark_bin({}) == str(fake_bin)

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with (
            patch.object(sys, "executable", str(empty_dir / "python")),
            patch("shutil.which", return_value=None),
            pytest.raises(AssertionError, match="clip_benchmark not found"),
        ):
            audio_suite._resolve_clip_benchmark_bin({"PATH": ""})

    def test_run_invokes_subprocess_and_writes_json(self, tmp_path):
        fake_bin = tmp_path / "clip_benchmark"
        fake_bin.write_text("#!/bin/sh\n")
        output_path = tmp_path / "result.json"

        def _fake_run(cmd, env, check):
            out_arg = cmd[cmd.index("--output") + 1]
            assert out_arg.endswith(".json")
            res_file = (
                Path(out_arg.removesuffix(".json"))
                / "native_mteb_2.21.0"
                / "results"
                / "m"
                / "rev"
                / "BeijingOpera.json"
            )
            res_file.parent.mkdir(parents=True)
            res_file.write_text(json.dumps({"scores": {"train": [{"main_score": 0.88}]}}))
            return type("CP", (), {"returncode": 0})()

        with patch("subprocess.run", side_effect=_fake_run):
            audio_suite.run(
                model_path="laion/clap2-xxs-audioxl-s1B",
                task="clip_benchmark_audio_maeb_beijingopera",
                n_shot=0,
                output_path=output_path,
                model_flags="clap2",
                env={"CLIP_BENCHMARK_BIN": str(fake_bin), "HF_HOME": str(tmp_path)},
            )

        written = json.loads(output_path.read_text())
        assert written["results"]["clip_benchmark_audio_maeb_beijingopera"][
            "main_score"
        ] == pytest.approx(0.88)

    def test_parse_collect_and_dry_run_schedule(self, tmp_path):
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
                ("clip_benchmark_audio_maeb_beijingopera", {"main_score": 0.92}),
                ("clip_benchmark_audio_mseb_birdsetnbpclassification", {"mAP": 0.31}),
                (
                    "clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full",
                    {"test_score": 0.94},
                ),
            ]
        ):
            write_result_json(
                run_dir / f"r{idx}.json",
                "laion/clap2-xxs-audioxl-s1B",
                task,
                0,
                metrics,
            )
        out_csv = tmp_path / "collected.csv"
        collect_results(str(run_dir), str(out_csv))
        df = pd.read_csv(out_csv)
        assert dict(zip(df["task"], df["metric_name"], strict=True)) == {
            "clip_benchmark_audio_maeb_beijingopera": "main_score",
            "clip_benchmark_audio_mseb_birdsetnbpclassification": "mAP",
            "clip_benchmark_audio_hear_beijing_opera_v1_0_hear2021_full": "test_score",
        }
        assert (
            audio_suite.parse_results(
                {
                    "model_name_or_path": "m",
                    "results": {"clip_benchmark_image_vtab_cifar10": {"acc1": 0.9}},
                }
            )
            is None
        )

        sched_dir = tmp_path / "sched"
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(sched_dir)}),
        ):
            schedule_evals(
                models="laion/clap2-xxs-audioxl-s1B,laion/clap-htsat-unfused",
                task_groups="audio-clip-benchmark-smoke",
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )
        df_jobs = pd.read_csv(next(sched_dir.glob("**/jobs.csv")))
        suites = dict(zip(df_jobs["model_path"], df_jobs["eval_suite"], strict=True))
        assert suites == {
            "laion/clap2-xxs-audioxl-s1B": "clip_benchmark_audio:clap2",
            "laion/clap-htsat-unfused": "clip_benchmark_audio:clap",
        }
