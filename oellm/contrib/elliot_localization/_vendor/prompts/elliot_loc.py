"""Localization-trained Elliot checkpoints: wording that names the target but not the
answer format. The format comes from the output format (spatial-token grouped,
native JSON, or a composable spec from output_formats.py), appended here."""
from ..task_types import TaskType

from ._shared import plain_ocr_items

NAME = "elliot-loc"
COORD = {"style": "int_0_1000", "scale": 1000.0, "range_text": "integers from 0 to 1000"}
FORMAT_NEUTRAL = True

TEMPLATES = {
    TaskType.DETECTION: ("Locate every {categories} in the image. Output a separate tight box "
                         "for each matching instance; do not merge instances."),
    TaskType.REFERRING: "Locate every region matching the description: {expression}.",
    TaskType.REFERRING_PEOPLE: "Locate every region matching the description: {expression}.",
    TaskType.POINTING: "Point to all targets matching the description: {categories}.",
    TaskType.GUI_DETECTION: "Locate every region matching the description: {expression}.",
}
EVAL_TEMPLATES = {}

ocr_items = plain_ocr_items


def refspatial(question):
    return question


MIXED_SPECIAL_XYXY_GROUPED = "mixed_special_xyxy_grouped_all_instances_v2"
NATIVE_XYXY_GROUPED = "native_xyxy_grouped_all_instances_v1"
OUTPUT_FORMATS = (MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED)


def grouped_instructions(entry, prompt):
    """Append the trained grouped contract without revealing answer cardinality."""
    point = entry.get("benchmark_protocol") == "point"
    if point:
        instructions = (
            "Return a separate point for ALL matching instances. "
            "Group all points under their matching label; do not merge instances.\n"
            "Return each point as [x,y]."
        )
    else:
        instructions = (
            "Return a separate tight box for ALL matching instances of every requested label. "
            "Group ALL boxes for the same label in its coordinate list; "
            "do not merge instances or limit the answer to one box per label.\n"
            "Return each box as [x_min,y_min,x_max,y_max]."
        )
    return (prompt + "\n" + instructions
            + "\nRespond only with the requested JSON-like structure grouped by label.")


def with_output_format(entry, prompt, output_format):
    """The prompt with one of this family's own output formats appended."""
    grouped = grouped_instructions(entry, prompt)
    if output_format == MIXED_SPECIAL_XYXY_GROUPED:
        return grouped
    grouped = grouped.replace("requested JSON-like structure", "requested valid JSON object")
    return (grouped + "\nUse ordinary integer coordinates from 0 to 1000. "
            "Each JSON key is a label and its value is a list of coordinate arrays.")


def parse_answer(raw, scale, w, h):
    """Spatial-token answers, <ref>label</ref><box><x1><y1><x2><y2></box>..., for
    every kind of question: {label: [box, ...]} in pixels."""
    from .. import localization_parsing as P
    preds = {}
    for reference, boxes in P.extract_spatial_boxes(raw):
        preds.setdefault(reference, []).extend(
            P.normalize_box(box, scale, w, h) for box in boxes)
    return preds
