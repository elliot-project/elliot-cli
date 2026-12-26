"""TerraScope-Bench inference for general vision-language models (``vlm`` backend).

TerraScope's repository ships inference for TerraScope only. The paper's other
models (Table 1) were run with each model's own inference code under one
protocol (Appendix F.2), which this module implements for any checkpoint that
transformers loads with ``AutoModelForImageTextToText``:

- one user turn: the image, the question, one ``"{key}. {option}"`` line per
  option (the layout of TerraScope's script), then the paper's instruction
  :data:`ANSWER_INSTRUCTION`;
- the model's own chat template, greedy decoding;
- the answer is the first standalone letter A-D in the reply (the paper's
  ``\\b[A-D]\\b``); a reply without one is wrong.

Reasoning models write their thinking before the answer. When the reply holds
``</think>``, only the text after the last one is searched, so a letter
mentioned while thinking is not taken for the answer (the paper does not say
how it handled this).

Run as a module, once per GPU shard, by :mod:`elliot_eval.contrib.terrascope_bench.suite`::

    python -m elliot_eval.contrib.terrascope_bench.vlm --model-path M \\
        --benchmark-parquet shard.parquet --output-json results.json

The output has the same per-question fields as ``infer_terrascope_bench.py``,
so both backends are merged and scored by the same code.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
from typing import Any

logger = logging.getLogger(__name__)

# Appendix F.2 of the paper, verbatim.
ANSWER_INSTRUCTION = (
    "Please respond with only the option letter (A, B, C, or D) "
    "corresponding to your answer."
)

DEFAULT_MAX_NEW_TOKENS = 4096

_OPTION_LETTER = re.compile(r"\b[A-D]\b")
_THINK_END = "</think>"


def format_prompt(question: str, candidates: dict[str, str]) -> str:
    """Question, options in key order, then the answer instruction."""
    text = f"{question}\n"
    for key in sorted(candidates):
        text += f"{key}. {candidates[key]}\n"
    return text + ANSWER_INSTRUCTION


def extract_option(response: str) -> str:
    """First standalone option letter of the final answer, or ``""``."""
    if not isinstance(response, str):
        return ""
    if _THINK_END in response:
        response = response.rsplit(_THINK_END, 1)[1]
    match = _OPTION_LETTER.search(response)
    return match.group(0) if match else ""


def parse_candidates(raw: Any) -> dict[str, str]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Expected a non-empty dict of options, got {raw!r}")
    return {str(k): str(v) for k, v in raw.items()}


def decode_image(cell: Any):
    """PIL image from a parquet image cell (``{"bytes", "path"}`` or raw bytes)."""
    from PIL import Image

    data = cell.get("bytes") if isinstance(cell, dict) else cell
    if not isinstance(data, bytes | bytearray) or not data:
        raise ValueError("image cell holds no bytes")
    return Image.open(io.BytesIO(data)).convert("RGB")


def image_name(cell: Any, idx: int) -> str:
    if isinstance(cell, dict) and cell.get("path"):
        return str(cell["path"])
    return f"row_{idx}"


def load_model(model_path: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    return model, processor


def generate(
    model, processor, image, prompt: str, max_new_tokens: int
) -> tuple[str, bool]:
    """Greedy reply to one question and whether it hit *max_new_tokens*."""
    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    reply = processor.decode(new_tokens, skip_special_tokens=True)
    return reply, new_tokens.shape[0] >= max_new_tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--benchmark-parquet", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    import pandas as pd

    df = pd.read_parquet(args.benchmark_parquet)
    logger.info("Loading %s", args.model_path)
    model, processor = load_model(args.model_path)

    results = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        hit_limit = False
        try:
            prompt = format_prompt(row["question"], parse_candidates(row["candidates"]))
            response, hit_limit = generate(
                model, processor, decode_image(row["image"]), prompt, args.max_new_tokens
            )
        except Exception:  # recorded as an empty, wrong answer, like TerraScope's script
            logger.exception("Generation failed for row %d", idx)
            response = ""
        results.append(
            {
                "image": image_name(row["image"], idx),
                "question": row["question"],
                "predicted_answer": extract_option(response),
                "gt_answer": row["answer"],
                "response": response,
                "task_type": row.get("task_type", "unknown"),
                "hit_token_limit": hit_limit,
            }
        )
        if (idx + 1) % 50 == 0 or idx + 1 == len(df):
            logger.info("Processing: %d/%d", idx + 1, len(df))

    with open(args.output_json, "w") as f:
        json.dump(
            {"model_path": args.model_path, "results": results}, f, ensure_ascii=False
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
