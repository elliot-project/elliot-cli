"""ELLIOT Eval's own environment variables, ``ELLIOT_<name>``."""

from __future__ import annotations

import logging
import os
from functools import cache


def read_env(*names: str) -> tuple[str, str]:
    """(name, value) of the first of *names* that is set, ("", "") if none is.

    ``OELLM_<name>``, the prefix from before the rename, still works, but only when
    none of *names* is set with the new prefix.
    """
    for prefix in ("ELLIOT_", "OELLM_"):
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
