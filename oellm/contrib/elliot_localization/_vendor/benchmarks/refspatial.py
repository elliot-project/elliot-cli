"""RefSpatialBench (Location, Placement, Unseen): point at a region described in
words; a point counts if it lands inside the region's mask
(scorers.mask_hit_accuracy). The question comes with the data and the prompt
family only adds its answer instruction. The RefSpatialBench score weights the
three splits by their number of questions."""
from ..kinds import pointing
from ..prompts import FAMILIES
from ..scorers import mask_hit_accuracy

from .base import Benchmark, Protocol


class RefSpatialBench(Benchmark):
    names = ("RefSpatialBench_Location", "RefSpatialBench_Placement", "RefSpatialBench_Unseen")
    point = Protocol(pointing, mask_hit_accuracy)

    def prompt(self, entry, family, standard):
        return FAMILIES[family].refspatial(entry["evaluation"]["question"].strip())

    def summary(self, results):
        """Accuracy over the questions of all three splits, once all three are scored."""
        if len(results) != len(self.names):
            return {}
        total = sum(result["diagnostics"]["samples"] for result in results.values())
        return {"RefSpatialBench": {
            "metric": "accuracy",
            "samples": total,
            "score": sum(
                result["metrics"]["accuracy"] * result["diagnostics"]["samples"]
                for result in results.values()
            ) / total,
        }}
