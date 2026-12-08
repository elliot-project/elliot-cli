"""Run one shard of the evaluator's ``run.py`` loop.

``runner.run_inference`` starts one of these per GPU group as
``python -m oellm.contrib.elliot_localization.shard_worker <args.json>``.
vLLM starts its engine with the ``spawn`` method, which re-imports the main
module, so the shard must run from an importable module like this one rather
than from code passed on stdin.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def run_shard(args: dict) -> dict:
    """Call the vendored ``run.run`` with the evaluator's own arguments."""
    from oellm.contrib.elliot_localization._vendor import run as evaluator_run

    namespace = argparse.Namespace(
        manifest=Path(args["manifest"]),
        output=Path(args["output"]),
        adapter=args["adapter"],
        adapter_config=Path(args["adapter_config"]),
        prompt_family=args["prompt_family"],
        batch_size=args["batch_size"],
        max_new_tokens=args["max_new_tokens"],
        retry_max_new_tokens=args["retry_max_new_tokens"],
        shard_index=args["shard_index"],
        num_shards=args["num_shards"],
        limit=args["limit"],
        fail_fast=False,
        expected_manifest_sha256=None,
        expected_group_count=None,
    )
    return evaluator_run.run(namespace)


def main(argv: list[str] | None = None) -> None:
    (args_path,) = argv if argv is not None else sys.argv[1:]
    summary = run_shard(json.loads(Path(args_path).read_text()))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
