"""Per-sample output logging (LOG_SAMPLES) reaches every engine call."""

import subprocess
from unittest.mock import patch

import pytest

from elliot_eval.scheduler import _resolve_log_samples


def _schedule(tmp_path, monkeypatch, **kw):
    from elliot_eval.scheduler import schedule_evals

    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(tmp_path))
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
    ):
        schedule_evals(dry_run=True, skip_checks=True, **kw)
    return next(tmp_path.glob("**/submit_evals.sbatch"))


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("LOG_SAMPLES", raising=False)
    assert _resolve_log_samples() == "1"


@pytest.mark.parametrize("value", ["0", "false", "No", "off"])
def test_can_be_disabled(monkeypatch, value):
    monkeypatch.setenv("LOG_SAMPLES", value)
    assert _resolve_log_samples() == ""


def test_every_engine_call_gets_the_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("LOG_SAMPLES", raising=False)
    script = _schedule(
        tmp_path,
        monkeypatch,
        models="org/m",
        tasks="hellaswag",
        n_shot=0,
        log_samples=True,
    )
    sbatch = script.read_text()
    assert 'LOG_SAMPLES="true"' in sbatch
    # lm_eval (3 branches) + 4 lmms_eval launch paths (evalchemy crashes with it); lighteval venv + container.
    assert sbatch.count("${LOG_SAMPLES:+--log_samples}") == 7
    assert sbatch.count("${LOG_SAMPLES:+--save-details}") == 2
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_disabled_renders_empty_so_flags_expand_to_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_SAMPLES", "0")
    sbatch = _schedule(
        tmp_path, monkeypatch, models="org/m", tasks="hellaswag", n_shot=0
    ).read_text()
    assert 'LOG_SAMPLES=""' in sbatch
    out = subprocess.run(
        ["bash", "-c", 'LOG_SAMPLES=""; echo "[${LOG_SAMPLES:+--log_samples}]"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "[]"
