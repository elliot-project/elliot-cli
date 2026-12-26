"""ScreenSpot-Pro GUI grounding. The legacy runner (eval.py) scores it with
ScreenSpot-Pro's own vendored scorer."""
from ..kinds import gui
from ..scorers import gui_hit_rate

from .base import Benchmark, Protocol


class ScreenSpotPro(Benchmark):
    names = ("sspro",)
    gui = Protocol(gui, gui_hit_rate)
    legacy_scorer = "sspro"
