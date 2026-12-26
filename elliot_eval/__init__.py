"""ELLIOT Eval (import package ``elliot_eval``, distribution ``elliot-eval``)."""

from importlib import metadata


def installed_distribution() -> metadata.Distribution | None:
    """This package as it was installed, None for a source tree that never was."""
    # An editable install from before the rename is still registered as oellm-eval.
    for name in ("elliot-eval", "oellm-eval"):
        try:
            return metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    return None


# The version lives only in pyproject.toml, so it follows upstream's version
# bumps on every merge.
_installed = installed_distribution()
__version__ = _installed.version if _installed else "unknown"
