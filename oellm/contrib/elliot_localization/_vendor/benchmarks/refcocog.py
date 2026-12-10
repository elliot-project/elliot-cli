"""RefCOCOg (umd splits; Rex-Omni box_eval and point_eval): one expression, one target."""
from ..kinds import pointing, referring
from ..scorers import accuracy_at_iou05, rex_f1

from .base import Benchmark, Protocol


class RefCOCOg(Benchmark):
    names = ("RefCOCOg", "RefCOCOg_val", "RefCOCOg_test")
    box = Protocol(referring, rex_f1, accuracy_at_iou05)
    point = Protocol(pointing, rex_f1)
