"""ELLIOT Eval command and environment names during the migration from oellm."""

from __future__ import annotations

import logging
import os
import sys
from functools import cache
from pathlib import Path


def cli_name() -> str:
    """An old editable install may only have the original command on PATH."""
    if sys.argv and Path(sys.argv[0]).stem == "oellm-eval":
        return "oellm-eval"
    return "elliot-eval"


def read_env(
    *names: str, prefixes: tuple[str, ...] = ("ELLIOT_", "OELLM_")
) -> tuple[str, str]:
    """(name, value) of the first of *names* that is set, ("", "") if none is.

    By default the old prefix is considered only after all the new names.
    Callers can restrict the search to one dashboard's credentials.
    """
    for prefix in prefixes:
        for name in names:
            value = os.environ.get(prefix + name, "").strip()
            if value:
                if prefix == "OELLM_":
                    _warn_renamed(name)
                return name, value
    return "", ""


@cache
def _warn_renamed(name: str) -> None:
    logging.warning(
        f"OELLM_{name} is now called ELLIOT_{name}; the old name will be removed in a "
        "later release"
    )
