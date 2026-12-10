"""RefCOCO and RefCOCO+ (unc splits): one expression, one target box. Rows that
carry their own evaluation metric are scored by it (evaluator/score.py)."""
from ..kinds import referring
from ..scorers import accuracy_at_iou05, rex_f1

from .base import Benchmark, Protocol


class RefCOCO(Benchmark):
    names = ("RefCOCO_val", "RefCOCO_testA", "RefCOCO_testB")
    box = Protocol(referring, rex_f1, accuracy_at_iou05)


class RefCOCOPlus(Benchmark):
    names = ("RefCOCO+_val", "RefCOCO+_testA", "RefCOCO+_testB")
    box = Protocol(referring, rex_f1, accuracy_at_iou05)
