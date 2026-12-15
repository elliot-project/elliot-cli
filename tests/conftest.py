"""Shared test setup."""

import pytest

from oellm.constants import _checkpoint_model_type


@pytest.fixture(autouse=True)
def _no_hub_config_lookups(monkeypatch):
    """Choosing an lmms-eval class fetches a hub model's config.json; tests
    stay offline and choose by name unless they provide a config."""
    monkeypatch.setattr("oellm.constants._hub_config_file", lambda model: None)
    _checkpoint_model_type.cache_clear()
