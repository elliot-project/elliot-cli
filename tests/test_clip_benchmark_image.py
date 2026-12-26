"""Tests for the CLIP_benchmark image contrib suite."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from elliot_eval.contrib.clip_benchmark_image import suite as img_suite
from elliot_eval.contrib.clip_benchmark_image.adapter import ClipBenchmarkImageAdapter
from elliot_eval.contrib.clip_benchmark_image.task import (
    CLIP_BENCHMARK_IMAGE_TASKS,
    CORE_TASK_NAMES,
    SUITE_NAME,
    get_task_spec,
)
from elliot_eval.main import collect_results, schedule_evals
from elliot_eval.registry import get_all_task_groups, get_suite
from elliot_eval.results import _normalize_to_100
from elliot_eval.task_groups import _collect_hf_dataset_files, _expand_task_groups


class TestImageRegistry:
    def test_suite_discovered_by_registry(self):
        mod = get_suite(SUITE_NAME)
        assert mod.SUITE_NAME == "clip_benchmark_image"
        assert mod.CLUSTER_ENV_VARS == []

    def test_task_counts_and_metrics(self):
        assert len(CLIP_BENCHMARK_IMAGE_TASKS) == 41
        names = [t.name for t in CLIP_BENCHMARK_IMAGE_TASKS]
        assert len(names) == len(set(names))
        for spec in CLIP_BENCHMARK_IMAGE_TASKS:
            assert spec.name.startswith("clip_benchmark_image_")
            assert spec.hf_repo.startswith("clip-benchmark/wds_")
            assert spec.wds_name.startswith("wds/")
            assert _normalize_to_100(
                0.5, spec.primary_metric, spec.name
            ) == pytest.approx(50.0)

    def test_task_groups_expansion_and_staging(self):
        merged = get_all_task_groups()
        for group_name, expected in (
            ("image-clip-benchmark", 41),
            ("image-clip-benchmark-core", len(CORE_TASK_NAMES)),
            ("image-clip-benchmark-retrieval", 3),
            ("image-clip-benchmark-imagenet", 7),
            ("image-clip-benchmark-vtab", 20),
        ):
            assert group_name in merged["task_groups"]
            expanded = _expand_task_groups([group_name])
            assert len(expanded) == expected
            assert all(t.suite == SUITE_NAME and t.n_shot == 0 for t in expanded)

        repos = {
            s["repo_id"]
            for s in _collect_hf_dataset_files(["image-clip-benchmark-retrieval"])
        }
        assert repos == {
            "clip-benchmark/wds_mscoco_captions",
            "clip-benchmark/wds_flickr8k",
            "clip-benchmark/wds_flickr30k",
        }

    def test_unknown_task_asserts(self):
        with pytest.raises(AssertionError, match="Unknown clip_benchmark_image task"):
            get_task_spec("clip_benchmark_image_does_not_exist")


class TestImageAdapterAndHelpers:
    def test_adapter_model_resolution(self, tmp_path):
        assert ClipBenchmarkImageAdapter(
            "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
        ).to_model_and_pretrained() == (
            "hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
            "",
        )
        assert ClipBenchmarkImageAdapter(
            "hf-hub:laion/CLIP-ViT-B-32"
        ).to_model_and_pretrained() == ("hf-hub:laion/CLIP-ViT-B-32", "")
        assert ClipBenchmarkImageAdapter(str(tmp_path)).to_model_and_pretrained() == (
            f"local-dir:{tmp_path}",
            "",
        )
        assert ClipBenchmarkImageAdapter("ViT-B-32,openai").to_model_and_pretrained() == (
            "ViT-B-32",
            "openai",
        )
        assert img_suite.detect_model_flags("laion/CLIP-ViT-B-32") is None

    def test_limited_dataloader_truncates_and_preserves_dataset(self):
        class _FakeDS:
            classes = ["cat", "dog"]

        class _FakeLoader:
            dataset = _FakeDS()

            def __iter__(self):
                yield ([1, 2, 3, 4], [0, 1, 0, 1])
                yield ([5, 6, 7, 8], [1, 0, 1, 0])

        limited = img_suite._LimitedDataLoader(_FakeLoader(), limit=6)
        assert limited.dataset.classes == ["cat", "dog"]
        assert list(limited) == [([1, 2, 3, 4], [0, 1, 0, 1]), ([5, 6], [1, 0])]

    def test_finite_metrics_drops_nan_inf_bool_str(self):
        assert img_suite.finite_metrics(
            {
                "acc1": 0.9,
                "acc5": float("nan"),
                "bad": math.inf,
                "flag": True,
                "label": "x",
            }
        ) == {"acc1": 0.9}


class TestImageParseCollectSchedule:
    def test_parse_results_matches_own_and_ignores_others(self):
        own = {
            "model_name_or_path": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
            "results": {
                "clip_benchmark_image_vtab_cifar10": {"acc1": 0.93, "acc5": 0.99}
            },
            "configs": {"clip_benchmark_image_vtab_cifar10": {"num_fewshot": 0}},
        }
        assert img_suite.parse_results(own) == (
            "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
            "clip_benchmark_image_vtab_cifar10",
            0,
            {"acc1": 0.93, "acc5": 0.99},
        )
        other = {
            "model_name_or_path": "laion/clap2-xxs-audioxl-s1B",
            "results": {"clip_benchmark_audio_maeb_beijingopera": {"main_score": 0.88}},
        }
        assert img_suite.parse_results(other) is None

    def test_collect_results_picks_primary_metric(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "jobs.csv").write_text(
            "model_path,task_path,n_shot,eval_suite\n"
            "laion/CLIP-ViT-B-32,clip_benchmark_image_vtab_cifar10,0,clip_benchmark_image\n"
            "laion/CLIP-ViT-B-32,clip_benchmark_image_flickr8k,0,clip_benchmark_image\n"
        )
        img_suite.write_result_json(
            run_dir / "r1.json",
            "laion/CLIP-ViT-B-32",
            "clip_benchmark_image_vtab_cifar10",
            0,
            {"acc1": 0.91, "acc5": 0.99},
        )
        img_suite.write_result_json(
            run_dir / "r2.json",
            "laion/CLIP-ViT-B-32",
            "clip_benchmark_image_flickr8k",
            0,
            {"image_retrieval_recall@5": 0.82, "text_retrieval_recall@5": 0.95},
        )
        out_csv = tmp_path / "collected.csv"
        collect_results(str(run_dir), str(out_csv))
        df = pd.read_csv(out_csv)
        assert dict(zip(df["task"], df["metric_name"], strict=True)) == {
            "clip_benchmark_image_vtab_cifar10": "acc1",
            "clip_benchmark_image_flickr8k": "image_retrieval_recall@5",
        }
        assert dict(zip(df["task"], df["performance_normalized"], strict=True)) == {
            "clip_benchmark_image_vtab_cifar10": pytest.approx(91.0),
            "clip_benchmark_image_flickr8k": pytest.approx(82.0),
        }

    def test_dry_run_schedule_routes_to_contrib_dispatch(self, tmp_path):
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                task_groups="image-clip-benchmark-retrieval",
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )
        sbatch = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert (
            len(sbatch) == 1 and "elliot_eval.contrib.dispatch" in sbatch[0].read_text()
        )
        df = pd.read_csv(next(tmp_path.glob("**/jobs.csv")))
        assert set(df["task_path"]) == {
            "clip_benchmark_image_mscoco_captions",
            "clip_benchmark_image_flickr8k",
            "clip_benchmark_image_flickr30k",
        }
        assert set(df["eval_suite"]) == {"clip_benchmark_image"}
