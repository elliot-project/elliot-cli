"""One offline vLLM phase in its own process: answers or judge verdicts.

Usage: ``python -m elliot_eval.contrib.polarity_blindness.vllm_phase IN.json OUT.json``.
Started by ``inference.run_vllm_phase``; exits when the phase is done, which
frees the GPU memory before the next phase.
"""

from __future__ import annotations

import json
import logging
import os
import sys

from elliot_eval.contrib.polarity_blindness.inference import (
    load_vllm,
    vllm_generate,
    vllm_judge,
)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    in_path, out_path = argv if argv is not None else sys.argv[1:3]
    with open(in_path, encoding="utf-8") as f:
        spec = json.load(f)

    llm = load_vllm(spec["model"], os.environ)
    if spec["kind"] == "answer":
        records, sampling = vllm_generate(
            llm,
            spec["items"],
            max_tokens=int(spec["max_tokens"]),
            enable_thinking=False,
        )
    elif spec["kind"] == "judge":
        records, sampling = vllm_judge(
            llm, spec["items"], temperature=spec.get("temperature")
        )
    else:
        raise ValueError(f"Unknown phase {spec['kind']!r}.")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records, "sampling": sampling}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
