"""Composable output formats: one spec gives the prompt instructions and the decoder.

A spec is a comma-separated list of ``key=value`` parts, for example
``box=xywh,coords=unit,layout=grouped``. Omitted parts take the defaults below.

    box     xyxy    [x_min, y_min, x_max, y_max]
            xywh    [x_min, y_min, width, height]
            cxcywh  [x_center, y_center, width, height]
            quad    [x1, y1, x2, y2, x3, y3, x4, y4], four corners
    coords  int1000 integers from 0 to 1000 (default)
            int<N>  integers from 0 to N, e.g. int999
            unit    decimals from 0 to 1
            pixels  pixels of the original image
    layout  lines   one line per instance: ``label: [...]`` (default)
            json    a JSON list of {"bbox_2d" | "point_2d": [...], "label": ...}
            grouped a JSON object mapping each label to its list of coordinate arrays
    tokens  plain   ordinary numbers (default)
            special each coordinate as a special token such as <123>

Points are always ``[x, y]`` in the same coordinates and layout. Every
decoded target is returned in absolute pixels of the original image as
``[x1, y1, x2, y2]`` or ``[x, y]``, which is what the scorers read, so scores
are comparable across formats.

The named formats that existed before (``ref_box``, the grouped special-token
and native formats) keep their own prompts and decoders; this module only
handles spec strings, recognised by containing ``=``.
"""

import json
import math
import re
from dataclasses import dataclass


BOXES = {
    "xyxy": ("[x_min, y_min, x_max, y_max]", 4),
    "xywh": ("[x_min, y_min, width, height]", 4),
    "cxcywh": ("[x_center, y_center, width, height]", 4),
    "quad": ("[x1, y1, x2, y2, x3, y3, x4, y4], the four corners of the box", 8),
}
LAYOUTS = ("lines", "json", "grouped")
TOKENS = ("plain", "special")
DEFAULTS = {"box": "xyxy", "coords": "int1000", "layout": "lines", "tokens": "plain"}


@dataclass(frozen=True)
class OutputFormat:
    box: str
    coords: str
    layout: str
    tokens: str

    @property
    def spec(self):
        """Canonical spec string: every part, in a fixed order."""
        return (f"box={self.box},coords={self.coords},"
                f"layout={self.layout},tokens={self.tokens}")

    def scale(self, width, height):
        """Coordinate range per axis, for converting to original-image pixels."""
        if self.coords == "unit":
            return 1.0, 1.0
        if self.coords == "pixels":
            return float(width), float(height)
        value = float(self.coords[3:])
        return value, value


def is_spec(output_format):
    return isinstance(output_format, str) and "=" in output_format


def parse_format(spec):
    """Validate a spec string; unknown keys or values raise."""
    parts = dict(DEFAULTS)
    for item in spec.split(","):
        key, sep, value = item.strip().partition("=")
        key, value = key.strip(), value.strip()
        if not sep or key not in DEFAULTS:
            raise ValueError(f"Bad output-format part {item!r} in {spec!r}; keys: {sorted(DEFAULTS)}")
        parts[key] = value
    if parts["box"] not in BOXES:
        raise ValueError(f"Unknown box {parts['box']!r}; use one of {sorted(BOXES)}")
    coords = parts["coords"]
    if not (coords in ("unit", "pixels")
            or (re.fullmatch(r"int[1-9]\d*", coords))):
        raise ValueError(f"Unknown coords {coords!r}; use int1000, int<N>, unit or pixels")
    if parts["layout"] not in LAYOUTS:
        raise ValueError(f"Unknown layout {parts['layout']!r}; use one of {list(LAYOUTS)}")
    if parts["tokens"] not in TOKENS:
        raise ValueError(f"Unknown tokens {parts['tokens']!r}; use one of {list(TOKENS)}")
    if parts["tokens"] == "special" and not coords.startswith("int"):
        raise ValueError("Special-token coordinates need integer coords (int<N>)")
    return OutputFormat(**parts)


# ---------------------------------------------------------------- prompt side

def _coords_text(fmt):
    if fmt.coords == "unit":
        return "decimal coordinates from 0 to 1, relative to the image width and height"
    if fmt.coords == "pixels":
        return "integer pixel coordinates of the image"
    return (f"integer coordinates from 0 to {fmt.coords[3:]}, "
            "relative to the image width and height")


def instructions(fmt, point):
    """The text appended to a task's base prompt."""
    target = "point" if point else "box"
    shape = "[x, y]" if point else BOXES[fmt.box][0]
    # Format only: how many instances to return is the base wording's job.
    lines = [f"Write each {target} as {shape}, using {_coords_text(fmt)}."]
    if fmt.tokens == "special":
        lines.append("Write every coordinate as a special token, for example <123>.")
    key = "point_2d" if point else "bbox_2d"
    lines.append({
        "lines": f"Output one line per instance in the format label: {shape}.",
        "json": (f'Output a JSON list with one object per instance, each with "{key}" '
                 'and "label".'),
        "grouped": ("Output a JSON object mapping each label to the list of its "
                    "coordinate arrays."),
    }[fmt.layout])
    return "\n".join(lines)


# ---------------------------------------------------------------- decoder side

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_GROUP = re.compile(r"[\[\(]([^\[\]\(\)]*)[\]\)]")
_LINE_LABEL = re.compile(r'([^\n\[\]{}:,]{1,60}?)\s*:\s*$')
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|<(\d+)>')


def _clean(raw):
    text = raw.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.startswith("<think>"):
        return ""
    for ending in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(ending, "")
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    return text.replace("−", "-").replace("，", ",")


def _from_tokens(text):
    """Replace <n> coordinate tokens by numbers outside JSON string labels."""
    return _TOKEN.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(0), text)


def _numbers(values):
    if not isinstance(values, (list, tuple)):
        return None
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value):
            return None
        out.append(float(value))
    return out


def _json_targets(data, key):
    """(label | None, values) pairs from a parsed JSON answer, or None."""
    pairs = []
    if isinstance(data, dict):
        if key in data or "label" in data:
            data = [data]
        else:
            for label, targets in data.items():
                if not isinstance(targets, list):
                    continue
                if targets and not isinstance(targets[0], (list, tuple)):
                    targets = [targets]
                pairs += [(str(label), t) for t in targets]
            return pairs
    if not isinstance(data, list):
        return None
    if data and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
        return [(None, data)]  # one bare coordinate array
    for item in data:
        if isinstance(item, dict):
            values = next((item[k] for k in (key, "bbox", "box", "point", "coordinates")
                           if k in item), None)
            pairs.append((item.get("label"), values))
        else:
            pairs.append((None, item))
    return pairs


def _text_targets(text, size):
    """(label | None, values) per bracketed group of `size` numbers, with a
    ``label:`` prefix on the same line when there is one."""
    pairs = []
    for match in _GROUP.finditer(text):
        values = re.findall(_NUMBER, match.group(1))
        if len(values) != size:
            continue
        label = None
        prefix = _LINE_LABEL.search(text[max(0, match.start() - 70):match.start()])
        if prefix:
            label = prefix.group(1).strip().strip('"\'-*• ')
        pairs.append((label or None, [float(v) for v in values]))
    return pairs


def _to_xyxy(fmt, values):
    if fmt.box == "xyxy":
        return values
    if fmt.box == "xywh":
        x, y, w, h = values
        return [x, y, x + w, y + h]
    if fmt.box == "cxcywh":
        cx, cy, w, h = values
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    xs, ys = values[0::2], values[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _clamp(value, limit):
    return min(limit, max(0.0, value))


def decode(raw, fmt, width, height, point, fallback_label):
    """Model answer -> {label: [target, ...]} in original-image pixels."""
    if isinstance(fmt, str):
        fmt = parse_format(fmt)
    text = _clean(raw)
    if fmt.tokens == "special":
        text = _from_tokens(text)
    size = 2 if point else BOXES[fmt.box][1]
    candidates = []
    if text[:1] in ("[", "{"):
        try:
            candidates.append(_json_targets(json.loads(text), "point_2d" if point else "bbox_2d"))
        except ValueError:
            pass
    candidates.append(_text_targets(text, size))
    for pairs in candidates:
        predictions = _convert(pairs or [], fmt, size, width, height, point, fallback_label)
        if predictions:
            return predictions
    return {}


def _convert(pairs, fmt, size, width, height, point, fallback_label):
    sx, sy = fmt.scale(width, height)
    predictions = {}
    for label, values in pairs:
        values = _numbers(values)
        if values is None or len(values) != size:
            continue
        if point:
            x, y = values
            target = [_clamp(x / sx * width, width), _clamp(y / sy * height, height)]
        else:
            x1, y1, x2, y2 = _to_xyxy(fmt, values)
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            target = [_clamp(x1 / sx * width, width), _clamp(y1 / sy * height, height),
                      _clamp(x2 / sx * width, width), _clamp(y2 / sy * height, height)]
        label = label.strip() if isinstance(label, str) and label.strip() else fallback_label
        predictions.setdefault(label, []).append(target)
    return predictions


# ---------------------------------------------------------------- test helper

def encode(targets, fmt, width, height, point):
    """Write pixel targets {label: [...]} as a model answer in this format.

    Used by the tests to check that decode(encode(x)) == x for every format.
    """
    if isinstance(fmt, str):
        fmt = parse_format(fmt)
    sx, sy = fmt.scale(width, height)

    def number(value):
        if fmt.coords == "unit":
            return round(value, 6)
        return int(round(value))

    def convert(target):
        if point:
            x, y = target
            values = [x / width * sx, y / height * sy]
        else:
            x1, y1, x2, y2 = (target[0] / width * sx, target[1] / height * sy,
                              target[2] / width * sx, target[3] / height * sy)
            values = {
                "xyxy": [x1, y1, x2, y2],
                "xywh": [x1, y1, x2 - x1, y2 - y1],
                "cxcywh": [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1],
                "quad": [x1, y1, x2, y1, x2, y2, x1, y2],
            }[fmt.box]
        return [number(v) for v in values]

    def show(values):
        if fmt.tokens == "special":
            return "[" + ", ".join(f"<{v}>" for v in values) + "]"
        return json.dumps(values)

    key = "point_2d" if point else "bbox_2d"
    items = [(label, convert(t)) for label, ts in targets.items() for t in ts]
    if fmt.layout == "lines":
        return "\n".join(f"{label}: {show(v)}" for label, v in items)
    if fmt.layout == "json":
        return "[" + ", ".join('{"%s": %s, "label": %s}' % (key, show(v), json.dumps(label))
                               for label, v in items) + "]"
    grouped = {}
    for label, v in items:
        grouped.setdefault(label, []).append(show(v))
    return "{" + ", ".join(f"{json.dumps(label)}: [{', '.join(vs)}]"
                           for label, vs in grouped.items()) + "}"
