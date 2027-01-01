"""HF_HUB_OFFLINE baked into the job script: the submitting shell's value must
not leak onto air-gapped SLURM workers."""

import pytest

from elliot_eval.scheduler import _resolve_hf_hub_offline


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("COMPUTE_HF_HUB_OFFLINE", raising=False)


def test_defaults():
    assert _resolve_hf_hub_offline(local=False) == 1
    assert _resolve_hf_hub_offline(local=True) == 0


def test_login_shell_online_does_not_leak_into_slurm_job(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert _resolve_hf_hub_offline(local=False) == 1


def test_local_run_follows_shell(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert _resolve_hf_hub_offline(local=True) == 1


@pytest.mark.parametrize("local", [True, False])
def test_compute_override_wins(monkeypatch, local):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("COMPUTE_HF_HUB_OFFLINE", "0")
    assert _resolve_hf_hub_offline(local=local) == 0


def test_invalid_value_falls_back(monkeypatch):
    monkeypatch.setenv("COMPUTE_HF_HUB_OFFLINE", "nope")
    assert _resolve_hf_hub_offline(local=False) == 1
