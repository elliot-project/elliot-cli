import os
import sys
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from elliot_eval.constants import JUDGE_REQUIRED_TASKS
from elliot_eval.results import TASK_METRIC_SCALE_OVERRIDES, _normalize_to_100
from elliot_eval.task_groups import (
    _collect_dataset_specs,
    _expand_task_groups,
    get_all_task_group_names,
    primary_metric_map,
)

AUDIO_TASK_GROUP = "audio-understanding"

# Metric names of the error rates collect treats as 0–1 by default.
ERROR_RATES = ("wer", "mer")

# Tasks in the curated audio-understanding suite. All must be *leaf* tasks in
# lmms-eval (no group names that expand to subtasks at runtime) and must use
# deterministic metrics (no LLM-as-judge) so the suite runs end-to-end on a
# compute node without OPENAI_API_KEY. Judge-model and group-expanding
# benchmarks are exposed via individual audio-* groups further down.
EXPECTED_TASKS = {
    "librispeech_test_clean",
    "fleurs_en",
    "gigaspeech_test",
    "tedlium_dev_test",
    "wenet_speech_test_meeting",
    "covost2_en_zh_test",
    "vocalsound_test",
    "muchomusic",
}

EXPECTED_DATASETS = {
    "lmms-lab-audio/librispeech",
    "lmms-lab-audio/fleurs",
    "lmms-lab-audio/gigaspeech",
    "lmms-lab-audio/tedlium",
    "lmms-lab-audio/WenetSpeech",
    "lmms-lab-audio/covost2_en-zh",
    "lmms-lab-audio/vocalsound",
    "lmms-lab-audio/muchomusic",
}

# All individual audio-* groups that must be registered so users can target
# a single benchmark from the CLI.
INDIVIDUAL_AUDIO_GROUPS = [
    "audio-librispeech",
    "audio-librispeech-all",
    "audio-common-voice-15",
    "audio-gigaspeech",
    "audio-tedlium",
    "audio-people-speech",
    "audio-voxpopuli",
    "audio-ami",
    "audio-open-asr",
    "audio-wenet-speech",
    "audio-covost2",
    "audio-fleurs",
    "audio-alpaca-audio",
    "audio-clotho-aqa",
    "audio-openhermes",
    "audio-wavcaps",
    "audio-air-bench-chat",
    "audio-air-bench-foundation",
    "audio-muchomusic",
    "audio-vocalsound",
    "audio-step2-paralinguistic",
    "audio-cn-college-listen-mcq",
    "audio-dream-tts-mcq",
    "audio-voicebench",
    "audio-voicebench-no-judge",
    "audio-mmau",
    "audio-mmar",
]


class TestAudioTaskGroupInRegistry:
    def test_audio_understanding_present_in_yaml(self):
        all_groups = get_all_task_group_names()
        assert AUDIO_TASK_GROUP in all_groups

    def test_audio_understanding_suite_is_lmms_eval(self):
        data = yaml.safe_load(
            (files("elliot_eval.resources") / "task-groups.yaml").read_text()
        )
        suite = data["task_groups"][AUDIO_TASK_GROUP]["suite"]
        assert suite == "lmms_eval"

    def test_audio_understanding_has_eight_tasks(self):
        data = yaml.safe_load(
            (files("elliot_eval.resources") / "task-groups.yaml").read_text()
        )
        tasks = data["task_groups"][AUDIO_TASK_GROUP]["tasks"]
        assert len(tasks) == 8

    def test_individual_audio_groups_present(self):
        all_groups = get_all_task_group_names()
        for name in INDIVIDUAL_AUDIO_GROUPS:
            assert name in all_groups, f"{name} not in task group registry"


class TestAudioTaskGroupExpansion:
    def test_expands_to_correct_task_names(self):
        results = _expand_task_groups([AUDIO_TASK_GROUP])
        task_names = {r.task for r in results}
        assert task_names == EXPECTED_TASKS

    def test_all_tasks_have_zero_shot(self):
        results = _expand_task_groups([AUDIO_TASK_GROUP])
        for r in results:
            assert r.n_shot == 0, f"{r.task} has n_shot={r.n_shot}, expected 0"

    def test_all_tasks_route_to_lmms_eval(self):
        results = _expand_task_groups([AUDIO_TASK_GROUP])
        for r in results:
            assert r.suite == "lmms_eval", (
                f"{r.task} has suite='{r.suite}', expected 'lmms_eval'"
            )

    def test_expand_individual_audio_group(self):
        results = _expand_task_groups(["audio-librispeech"])
        assert len(results) == 1
        assert results[0].task == "librispeech_test_clean"
        assert results[0].suite == "lmms_eval"

    def test_expand_librispeech_all_has_four_splits(self):
        results = _expand_task_groups(["audio-librispeech-all"])
        task_names = {r.task for r in results}
        assert task_names == {
            "librispeech_dev_clean",
            "librispeech_dev_other",
            "librispeech_test_clean",
            "librispeech_test_other",
        }

    def test_expand_air_bench_chat_has_four_subsets(self):
        results = _expand_task_groups(["audio-air-bench-chat"])
        task_names = {r.task for r in results}
        assert task_names == {
            "air_bench_chat_sound",
            "air_bench_chat_music",
            "air_bench_chat_speech",
            "air_bench_chat_mixed",
        }

    def test_expand_common_voice_15_has_three_languages(self):
        """common_voice_15 is a group task in lmms-eval; we must list the
        three language leaves explicitly so jobs.csv rows match the leaf
        metric keys emitted in the output JSON."""
        results = _expand_task_groups(["audio-common-voice-15"])
        task_names = {r.task for r in results}
        assert task_names == {
            "common_voice_15_en",
            "common_voice_15_fr",
            "common_voice_15_zh-CN",
        }

    def test_expand_open_asr_has_four_test_sets(self):
        results = _expand_task_groups(["audio-open-asr"])
        assert {r.task for r in results} == {
            "open_asr_earnings22",
            "open_asr_gigaspeech",
            "open_asr_spgispeech",
            "open_asr_common_voice",
        }
        specs = _collect_dataset_specs(["audio-open-asr"])
        assert {s.subset for s in specs} == {
            "earnings22",
            "gigaspeech",
            "spgispeech",
            "common_voice",
        }

    def test_voicebench_without_a_judge_needs_no_api_key(self):
        tasks = {r.task for r in _expand_task_groups(["audio-voicebench-no-judge"])}
        assert len(tasks) == 14
        assert not tasks & JUDGE_REQUIRED_TASKS

    def test_audio_understanding_uses_only_leaf_tasks(self):
        """Regression guard: audio-understanding must not list any lmms-eval
        group task (air_bench_chat, common_voice_15, fleurs, air_bench_foundation, …)
        because those expand to subtask metric keys at runtime, breaking the
        jobs.csv ↔ results.json match in _resolve_metric."""
        known_group_task_names = {
            "air_bench_chat",
            "air_bench_foundation",
            "common_voice_15",
            "fleurs",
            "wenet_speech",
            "tedlium",
            "gigaspeech",
        }
        results = _expand_task_groups([AUDIO_TASK_GROUP])
        task_names = {r.task for r in results}
        collisions = task_names & known_group_task_names
        assert not collisions, (
            f"audio-understanding contains lmms-eval group tasks: {collisions}. "
            "Replace with leaf subtasks (e.g. fleurs_en, wenet_speech_test_meeting)."
        )

    def test_audio_understanding_has_no_judge_tasks(self):
        """Regression guard: curated smoke suite must stay runnable without
        OPENAI_API_KEY on the compute node. Any task whose declared metric
        is gpt_eval* is a judge-model task and belongs in an individual
        audio-* group, not the curated suite."""
        task_metrics = primary_metric_map()
        results = _expand_task_groups([AUDIO_TASK_GROUP])
        judge_tasks = [
            r.task
            for r in results
            if str(task_metrics.get(r.task, "")).startswith("gpt_eval")
        ]
        assert not judge_tasks, (
            f"audio-understanding contains judge-model tasks: {judge_tasks}. "
            "Move them to an individual audio-* group."
        )


# How lmms-eval reports each error-rate task in task-groups.yaml, read from its
# source at the version docs/VENV.md installs (0.7.4). "percent": the task's
# aggregation returns the corpus WER times 100, or for WenetSpeech the
# per-sample MER is a percentage. "rate": a 0–1 rate, averaged over samples.
ERROR_RATE_REPORTED_AS = {
    "librispeech_dev_clean": "percent",
    "librispeech_dev_other": "percent",
    "librispeech_test_clean": "percent",
    "librispeech_test_other": "percent",
    "fleurs_en": "percent",
    "fleurs_cmn_hans_cn": "percent",
    "fleurs_yue_hant_hk": "percent",
    "gigaspeech_test": "percent",
    "tedlium_dev_test": "percent",
    "common_voice_15_en": "percent",
    "common_voice_15_fr": "percent",
    "common_voice_15_zh-CN": "percent",
    "people_speech_val": "percent",
    "open_asr_earnings22": "percent",
    "open_asr_gigaspeech": "percent",
    "open_asr_spgispeech": "percent",
    "open_asr_common_voice": "percent",
    "wenet_speech_test_meeting": "percent",
    "wenet_speech_test_net": "percent",
    "voxpopuli_en": "rate",
    "ami_test": "rate",
}


class TestErrorRateScales:
    """lmms-eval reports word and mixed error rates on two scales under the
    same metric name. Collect scales a metric named wer or mer from 0–1 to a
    percentage unless the task has an override, so a task that already reports
    a percentage and has none shows up 100 times too large."""

    def test_every_error_rate_task_has_a_checked_scale(self):
        in_yaml = {
            task for task, metric in primary_metric_map().items() if metric in ERROR_RATES
        }
        assert in_yaml == set(ERROR_RATE_REPORTED_AS), (
            "Tasks scored by wer or mer in task-groups.yaml and the checked list "
            "differ. Read in the lmms-eval source whether a new task reports a "
            "percentage or a 0–1 rate, add it to ERROR_RATE_REPORTED_AS, and "
            "give a percentage a scale of 100 in TASK_METRIC_SCALE_OVERRIDES."
        )

    @pytest.mark.parametrize("task, reported_as", sorted(ERROR_RATE_REPORTED_AS.items()))
    def test_error_rate_is_normalized_once(self, task, reported_as):
        metric = primary_metric_map()[task]
        reported = 5.3 if reported_as == "percent" else 0.053
        assert _normalize_to_100(reported, f"{metric},none", task) == pytest.approx(5.3)

    def test_only_percent_tasks_have_an_override(self):
        with_override = {
            task
            for (task, metric), scale in TASK_METRIC_SCALE_OVERRIDES.items()
            if metric in ERROR_RATES and scale == 100.0
        }
        percent = {t for t, how in ERROR_RATE_REPORTED_AS.items() if how == "percent"}
        assert with_override == percent


class TestAudioTaskGroupDatasetSpecs:
    def test_all_expected_datasets_present(self):
        specs = _collect_dataset_specs([AUDIO_TASK_GROUP])
        repo_ids = {s.repo_id for s in specs}
        assert repo_ids == EXPECTED_DATASETS

    def test_no_duplicate_dataset_specs(self):
        specs = _collect_dataset_specs([AUDIO_TASK_GROUP])
        keys = [(s.repo_id, s.subset) for s in specs]
        assert len(keys) == len(set(keys)), "Duplicate dataset specs found"

    def test_needs_snapshot_download_flag_set_on_specs(self):
        """audio-* groups must mark their DatasetSpecs as
        needs_snapshot_download=True so _pre_download_datasets_from_specs
        mirrors the whole repo (load_dataset alone doesn't materialize the
        loose .flac / .wav blobs that lmms-eval reads at runtime)."""
        specs = _collect_dataset_specs([AUDIO_TASK_GROUP])
        assert specs, "No dataset specs returned"
        for s in specs:
            assert s.needs_snapshot_download, (
                f"DatasetSpec for {s.repo_id} missing needs_snapshot_download=True flag"
            )

    def test_librispeech_dataset_included(self):
        specs = _collect_dataset_specs([AUDIO_TASK_GROUP])
        repo_ids = {s.repo_id for s in specs}
        assert "lmms-lab-audio/librispeech" in repo_ids


class TestAudioTaskGroupScheduleEvals:
    """Verify audio-understanding integrates with the schedule_evals dry-run path."""

    def test_schedule_evals_dry_run_audio(self, tmp_path):
        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch(
                "elliot_eval.runner.detect_lmms_model_type",
                return_value="qwen2_audio",
            ),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="Qwen/Qwen2-Audio-7B-Instruct",
                task_groups=AUDIO_TASK_GROUP,
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )

        sbatch_files = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert len(sbatch_files) == 1
        sbatch_content = sbatch_files[0].read_text()
        assert "lmms_eval" in sbatch_content

    def test_schedule_evals_jobs_csv_has_lmms_eval_suite(self, tmp_path):
        import pandas as pd

        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch(
                "elliot_eval.runner.detect_lmms_model_type",
                return_value="qwen2_audio",
            ),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="Qwen/Qwen2-Audio-7B-Instruct",
                task_groups=AUDIO_TASK_GROUP,
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
            )

        csv_files = list(tmp_path.glob("**/jobs.csv"))
        assert len(csv_files) == 1
        df = pd.read_csv(csv_files[0])
        assert all(s.startswith("lmms_eval") for s in df["eval_suite"].unique())
        assert set(df["task_path"].unique()) == EXPECTED_TASKS


class TestAudioModelAdapters:
    """Verify audio-specific model adapter detection."""

    def test_qwen2_audio_detected(self):
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("Qwen/Qwen2-Audio-7B-Instruct") == "qwen2_audio"

    def test_qwen2_5_omni_detected(self):
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("Qwen/Qwen2.5-Omni-7B") == "qwen2_5_omni"

    def test_video_salmonn_detected(self):
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("tsinghua-ee/video-SALMONN-2") == "video_salmonn_2"

    def test_audio_flamingo_3_detected(self):
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("nvidia/audio-flamingo-3") == "audio_flamingo_3"

    def test_families_without_an_lmms_adapter_raise(self):
        """lmms-eval has no adapter for Ultravox or Audio Flamingo 2; failing at
        schedule time beats loading the wrong adapter on the node."""
        from elliot_eval.constants import detect_lmms_model_type

        for model in ("fixie-ai/ultravox-v0_4", "nvidia/audio-flamingo-2"):
            with pytest.raises(ValueError):
                detect_lmms_model_type(model)

    def test_phi4_multimodal_detected(self):
        from elliot_eval.constants import detect_lmms_model_type

        assert (
            detect_lmms_model_type("microsoft/Phi-4-multimodal-instruct")
            == "phi4_multimodal"
        )

    def test_qwen2_audio_does_not_route_to_qwen_vl(self):
        """qwen2-audio must resolve to the audio adapter, not the generic qwen_vl
        catch-all. This guards against ordering regressions in LMMS_MODEL_ADAPTERS."""
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("Qwen/Qwen2-Audio-7B") == "qwen2_audio"

    def test_vision_adapters_still_work(self):
        """Adding audio patterns must not regress existing vision adapter detection."""
        from elliot_eval.constants import detect_lmms_model_type

        assert detect_lmms_model_type("Qwen/Qwen2.5-VL-7B-Instruct") == "qwen2_5_vl"
        assert detect_lmms_model_type("llava-hf/llava-1.5-7b-hf") == "llava_hf"
        assert detect_lmms_model_type("lmms-lab/llava-onevision-7b") == "llava_onevision"
