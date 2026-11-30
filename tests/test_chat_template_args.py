"""Tests for --chat-template-args and --gen-kwargs (thinking mode)."""

import json
import subprocess
from unittest.mock import patch

import pytest

from oellm.scheduler import _parse_settings


def _schedule(tmp_path, monkeypatch, **kw):
    from oellm.scheduler import schedule_evals

    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(tmp_path))
    with (
        patch("oellm.scheduler._load_cluster_env"),
        patch("oellm.scheduler._num_jobs_in_queue", return_value=0),
    ):
        schedule_evals(dry_run=True, skip_checks=True, **kw)
    sbatch = next(tmp_path.glob("**/submit_evals.sbatch")).read_text()
    prov = json.loads(next(tmp_path.glob("**/provenance.json")).read_text())
    return sbatch, prov


def _lm_eval_args(sbatch: str, model_path: str) -> str:
    """The --model_args the job script passes to lm-eval for one model."""
    start = sbatch.index("LM_EVAL_MODEL_ARGS=")
    end = sbatch.index("esac", start) + len("esac")
    script = 'model_path="$1"\n' + sbatch[start:end] + '\nprintf %s "$LM_EVAL_MODEL_ARGS"'
    out = subprocess.run(
        ["bash", "-c", script, "_", model_path],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


class TestParseSettings:
    def test_key_value_pairs(self):
        assert _parse_settings(
            "enable_thinking=False,thinking_budget=8192,reasoning_effort=high", "x"
        ) == {
            "enable_thinking": False,
            "thinking_budget": 8192,
            "reasoning_effort": "high",
        }

    def test_json_object(self):
        assert _parse_settings('{"enable_thinking": true}', "x") == {
            "enable_thinking": True
        }

    def test_empty_and_bad_input(self):
        assert _parse_settings("", "x") is None
        with pytest.raises(ValueError, match="key=value"):
            _parse_settings("enable_thinking", "--chat-template-args")


class TestChatTemplateScheduling:
    def test_without_settings_lm_eval_runs_as_before(self, tmp_path, monkeypatch):
        sbatch, prov = _schedule(
            tmp_path, monkeypatch, models="org/m", tasks="gsm8k", n_shot=0
        )
        assert (
            _lm_eval_args(sbatch, "/models/m")
            == "pretrained=/models/m,trust_remote_code=True"
        )
        assert "--apply_chat_template" not in sbatch
        assert prov["chat_template_args"] is None and prov["gen_kwargs"] is None

    def test_thinking_reaches_lm_eval_and_provenance(self, tmp_path, monkeypatch):
        sbatch, prov = _schedule(
            tmp_path,
            monkeypatch,
            models="Qwen/Qwen3-8B",
            tasks="gsm8k",
            n_shot=0,
            chat_template_args="enable_thinking=true",
            gen_kwargs="max_gen_toks=4096,temperature=0.6",
        )
        assert (
            '--apply_chat_template --gen_kwargs "max_gen_toks=4096,temperature=0.6"'
            in sbatch
        )
        assert prov["chat_template_args"] == {"enable_thinking": True}
        assert prov["gen_kwargs"] == "max_gen_toks=4096,temperature=0.6"
        assert json.loads(_lm_eval_args(sbatch, "/models/Qwen 3")) == {
            "pretrained": "/models/Qwen 3",
            "trust_remote_code": True,
            "enable_thinking": True,
            "think_end_token": "</think>",
        }

    def test_gpt_oss_reasoning_is_cut_at_its_message_token(self, tmp_path, monkeypatch):
        sbatch, _ = _schedule(
            tmp_path,
            monkeypatch,
            models="openai/gpt-oss-20b",
            tasks="gsm8k",
            n_shot=0,
            chat_template_args="reasoning_effort=high",
            load_in_4bit=True,
        )
        assert json.loads(_lm_eval_args(sbatch, "/models/openai/GPT-OSS-20b")) == {
            "pretrained": "/models/openai/GPT-OSS-20b",
            "trust_remote_code": True,
            "load_in_4bit": True,
            "chat_template_args": {"reasoning_effort": "high"},
            "think_end_token": 200008,
        }
        assert "think_end_token" not in json.loads(_lm_eval_args(sbatch, "/models/m"))

    def test_lmms_eval_takes_enable_thinking_only(self, tmp_path, monkeypatch):
        sbatch, _ = _schedule(
            tmp_path,
            monkeypatch,
            models="Qwen/Qwen3-VL-2B-Instruct",
            task_groups="image-vqa",
            chat_template_args="enable_thinking=false",
            gen_kwargs="max_new_tokens=64",
        )
        assert ",enable_thinking=False" in sbatch
        assert '--gen_kwargs "max_new_tokens=64"' in sbatch
        with pytest.raises(ValueError, match="only enable_thinking"):
            _schedule(
                tmp_path / "again",
                monkeypatch,
                models="Qwen/Qwen3-VL-2B-Instruct",
                task_groups="image-vqa",
                chat_template_args="reasoning_effort=high",
            )

    def test_lighteval_tasks_are_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="lm-eval and lmms-eval tasks only"):
            _schedule(
                tmp_path,
                monkeypatch,
                models="Qwen/Qwen3-8B",
                task_groups="belebele-eu-cf",
                chat_template_args="enable_thinking=false",
            )
