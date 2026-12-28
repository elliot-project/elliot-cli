"""What every benchmark has.

A benchmark says, for each kind of data it has, which kind of question it is
(kinds/) and how it is scored (scorers.py):

    box    box questions (Rex-Omni box_eval)
    point  point questions (Rex-Omni point_eval)
    gui    GUI clicks (ScreenSpot)

    box = Protocol(detection, official_ap("coco/instances_val2017.json"))

Where it does something of its own, it overrides prompt(), parse() or score();
each receives standard, the behaviour its Protocol gives, to call or replace. A
benchmark with a score over all its datasets (ODinW13, RefSpatialBench) defines
summary().
"""


class Protocol:
    """One kind of data of a benchmark: its kind of question and its scorers."""

    def __init__(self, kind, *scorers):
        self.kind = kind
        self.scorers = scorers


class Benchmark:
    # dataset_name values of this benchmark's rows (one benchmark may have splits)
    names = ()
    box = None
    point = None
    gui = None
    # The legacy single-process runner (eval.py) scores this benchmark with its
    # own scorer ("sspro": ScreenSpot-Pro's vendored scorer).
    legacy_scorer = None

    def protocol(self, name):
        """The Protocol for "box", "point" or "gui" rows, or None."""
        return getattr(self, name) if name in ("box", "point", "gui") else None

    @property
    def task(self):
        """Task type of rows that do not say theirs: the first task type of the
        box or GUI kind of question."""
        declared = self.box or self.gui
        return declared.kind.TASKS[0] if declared else None

    def prompt(self, entry, family, standard):
        """The question sent for one row. standard() asks it the Protocol's way: by
        its kind of question (kinds/), in the family's wording (prompts/)."""
        return standard()

    def parse(self, raw, entry, family, standard):
        """The model's answer as {label: [box or point, ...]} in pixels. standard()
        reads it the Protocol's way, by its kind of question (kinds/)."""
        return standard()

    def score(self, rows, standard):
        """Metrics for all rows of one protocol. standard() runs the Protocol's
        scorers (scorers.py)."""
        return standard()

    def summary(self, results):
        """Scores over the whole benchmark, as {name: {...}}, from the scored
        results of its datasets ({"<protocol>/<dataset>": result} as in
        scores.json). Most benchmarks have none."""
        return {}
