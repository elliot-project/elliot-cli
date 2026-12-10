"""VisDrone drone imagery, dense small objects (Rex-Omni box_eval and point_eval)."""
from ..kinds import detection, pointing
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class VisDrone(Benchmark):
    names = ("VisDrone",)
    box = Protocol(detection, rex_f1)
    point = Protocol(pointing, rex_f1)
