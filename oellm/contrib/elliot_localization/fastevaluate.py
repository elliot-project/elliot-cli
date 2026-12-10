"""Rex-Omni's FastEvaluate C++ scorer (official COCO/LVIS box AP), built on first use.

The sources are vendored unchanged in ``_vendor/fastevaluate/``. They are
compiled as Rex-Omni's ``evaluation/fastevaluate/setup.py`` compiles them: one
C++ extension module named ``fastevaluate`` from every ``.cpp`` and ``.c``
file, with ``-O3 -lpthread``. The build goes to a cache directory named after
the sources, the Python version and the platform
(``$ELLIOT_LOC_FASTEVAL_DIR``, else ``$HF_HOME/elliot_localization/fastevaluate``,
else ``~/.cache/elliot_localization/fastevaluate``), once; concurrent jobs wait
for the first build. It needs a C++ compiler, the Python headers and
setuptools.

``fastevaluate`` below is the built module; importing this file builds it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import sys
from pathlib import Path

SOURCES = Path(__file__).parent / "_vendor" / "fastevaluate"


def _sources() -> list[Path]:
    # As setup.py: glob("fastevaluate/*.cpp") + glob("fastevaluate/*.c")
    return sorted(SOURCES.glob("*.cpp")) + sorted(SOURCES.glob("*.c"))


def _cache_dir() -> Path:
    explicit = os.environ.get("ELLIOT_LOC_FASTEVAL_DIR", "").strip()
    if explicit:
        root = Path(explicit)
    elif os.environ.get("HF_HOME", "").strip():
        root = Path(os.environ["HF_HOME"]) / "elliot_localization" / "fastevaluate"
    else:
        root = Path.home() / ".cache" / "elliot_localization" / "fastevaluate"
    digest = hashlib.sha256()
    for path in sorted(SOURCES.iterdir()):
        if path.suffix in (".c", ".cpp", ".h"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
    digest.update(f"{sys.version}|{platform.platform()}".encode())
    return root / digest.hexdigest()[:16]


def _built(out: Path) -> Path | None:
    found = sorted(out.glob("fastevaluate*.so")) + sorted(out.glob("fastevaluate*.pyd"))
    return found[0] if found else None


def _build(out: Path) -> None:
    from setuptools import Distribution, Extension

    extension = Extension(
        "fastevaluate",
        language="c++",
        sources=[str(p) for p in _sources()],
        extra_compile_args=["-O3", "-lpthread"],
    )
    dist = Distribution({"name": "fastevaluate", "ext_modules": [extension]})
    command = dist.get_command_obj("build_ext")
    command.build_lib = str(out)
    command.build_temp = str(out / "build")
    command.ensure_finalized()
    command.run()


def load():
    """The compiled ``fastevaluate`` module, building it if needed."""
    import fcntl

    out = _cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    so = _built(out)
    if so is None:
        with open(out / ".build.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            so = _built(out)
            if so is None:
                _build(out)
                so = _built(out)
    if so is None:
        raise ImportError(f"FastEvaluate did not build in {out}")
    spec = importlib.util.spec_from_file_location("fastevaluate", so)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fastevaluate = load()
