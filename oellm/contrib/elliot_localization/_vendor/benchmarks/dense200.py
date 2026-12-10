"""Dense-object detection, 200 categories (Rex-Omni box_eval and point_eval)."""
from ..kinds import detection, pointing
from ..scorers import rex_f1

from .base import Benchmark, Protocol


class Dense200(Benchmark):
    names = ("Dense200",)
    box = Protocol(detection, rex_f1)
    point = Protocol(pointing, rex_f1)
