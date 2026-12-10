"""LVIS v1 val (Rex-Omni box_eval and point_eval)."""
from ..kinds import detection, pointing
from ..scorers import official_ap, rex_f1

from .base import Benchmark, Protocol


class LVIS(Benchmark):
    names = ("LVIS",)
    box = Protocol(detection, official_ap("missing_annotaitons/lvis_v1_val_with_filename2.json"))
    point = Protocol(pointing, rex_f1)


class LVISFullVal(Benchmark):
    """The name the original LVIS point annotations carry; no box ground-truth
    file is configured for it."""
    names = ("LVIS_fullval",)
    box = Protocol(detection, official_ap(None))
    point = Protocol(pointing, rex_f1)
