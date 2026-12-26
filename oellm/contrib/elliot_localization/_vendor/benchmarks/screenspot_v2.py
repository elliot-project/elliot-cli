"""ScreenSpot-v2 GUI grounding."""
from ..kinds import gui
from ..scorers import gui_hit_rate

from .base import Benchmark, Protocol


class ScreenSpotV2(Benchmark):
    names = ("screenspot_v2",)
    gui = Protocol(gui, gui_hit_rate)
