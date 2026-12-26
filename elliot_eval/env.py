"""ELLIOT Eval's own environment variables, ``ELLIOT_<name>``."""

from __future__ import annotations

import logging
import os
from functools import cache


def read_env(*names: str, old: bool = True) -> tuple[str, str]:
    """(name, value) of the first of *names* that is set, ("", "") if none is.

    The old prefix, ``OELLM_``, counts only when none is set with the new one, and
    not at all without *old*.
    """
    for prefix in ("ELLIOT_", "OELLM_") if old else ("ELLIOT_",):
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
