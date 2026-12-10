"""COCO val2017 (Rex-Omni box_eval and point_eval)."""
from ..kinds import detection, pointing
from ..scorers import official_ap, rex_f1

from .base import Benchmark, Protocol


class COCO(Benchmark):
    names = ("COCO",)
    box = Protocol(detection, official_ap("coco/instances_val2017.json"))
    point = Protocol(pointing, rex_f1)
