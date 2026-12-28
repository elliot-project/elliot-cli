"""RefCOCO and RefCOCO+ (unc splits): one expression, one target box, scored by
whether the first predicted box has IoU >= 0.5 with it."""
from ..kinds import referring
from ..scorers import accuracy_at_iou05

from .base import Benchmark, Protocol


class RefCOCO(Benchmark):
    names = ("RefCOCO_val", "RefCOCO_testA", "RefCOCO_testB")
    box = Protocol(referring, accuracy_at_iou05)


class RefCOCOPlus(Benchmark):
    names = ("RefCOCO+_val", "RefCOCO+_testA", "RefCOCO+_testB")
    box = Protocol(referring, accuracy_at_iou05)
