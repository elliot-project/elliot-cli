"""Benchmarks, one file each.

A benchmark file defines a class derived from Benchmark (base.py) that says what
the benchmark is: its dataset names, the task type of its questions and how it is
scored. Whatever it does differently from the shared behaviour is written in that
file, by overriding prompt(), parse() or score(). Every file in this folder is
loaded automatically; adding a benchmark is adding a file.
"""
import importlib
import pkgutil

from .base import Benchmark

for _module in pkgutil.iter_modules(__path__):
    if _module.name != "base":
        importlib.import_module(f"{__name__}.{_module.name}")


def _all_benchmarks(cls=Benchmark):
    for sub in cls.__subclasses__():
        yield sub
        yield from _all_benchmarks(sub)


# One instance per benchmark, shared by all of its dataset names.
BENCHMARKS = {}
for _cls in _all_benchmarks():
    _benchmark = _cls()
    for _name in _cls.names:
        if _name in BENCHMARKS:
            raise ValueError(f"benchmark {_name!r} is defined twice")
        BENCHMARKS[_name] = _benchmark

_UNKNOWN = Benchmark()


def benchmark_for(dataset):
    """The benchmark a dataset name belongs to; unknown names get the shared behaviour."""
    return BENCHMARKS.get(dataset, _UNKNOWN)
