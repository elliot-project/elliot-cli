"""Shared test setup."""

import pytest

from elliot_eval.constants import _checkpoint_model_type


@pytest.fixture(autouse=True)
def _no_hub_config_lookups(monkeypatch):
    """Choosing an lmms-eval class fetches a hub model's config.json; tests
    stay offline and choose by name unless they provide a config."""
    monkeypatch.setattr("elliot_eval.constants._hub_config_file", lambda model: None)
    _checkpoint_model_type.cache_clear()


@pytest.fixture(autouse=True)
def _no_shell_startup_files(monkeypatch):
    """Job-script tests start bash with stub commands first on PATH. A
    BASH_ENV from the host (Lmod sets one that calls uname) would run in every
    such bash, the stubs included, and never stop."""
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
