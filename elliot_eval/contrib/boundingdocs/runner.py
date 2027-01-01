"""Generation for BoundingDocs: one prompt per question, its answer page attached."""

from __future__ import annotations

from elliot_eval.contrib.boundingdocs.prompts import SYSTEM_MESSAGE, build_prompt

DEFAULT_MAX_NEW_TOKENS = 512
MAX_NEW_TOKENS_VAR = "BOUNDINGDOCS_MAX_NEW_TOKENS"


def read_max_new_tokens(env: dict[str, str]) -> int:
    raw = env.get(MAX_NEW_TOKENS_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_NEW_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"{MAX_NEW_TOKENS_VAR} must be an integer >= 1, got {raw!r}"
        ) from None
    if value < 1:
        raise ValueError(f"{MAX_NEW_TOKENS_VAR} must be >= 1, got {value!r}")
    return value


def build_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": build_prompt(question)},
            ],
        },
    ]


def generate_reply(
    model, processor, question: str, image, device: str, max_new_tokens: int
) -> tuple[str, bool]:
    """Greedy reply to one question and whether the token cap cut it off."""
    import torch

    text = processor.apply_chat_template(
        build_messages(question), add_generation_prompt=True
    )
    inputs = processor(text=text, images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    new_tokens = generated[0][inputs["input_ids"].shape[1] :]
    hit_limit = new_tokens.shape[0] >= max_new_tokens
    return processor.decode(new_tokens, skip_special_tokens=True), hit_limit


def parse_suite_results(
    data: dict, task_prefix: str
) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it carries this suite's task and metric shape."""
    results = data.get("results", {})
    for task_name, task_results in results.items():
        if not task_name.startswith(task_prefix) or not isinstance(task_results, dict):
            continue
        if "mean_iou" not in task_results:
            continue
        model_id = data.get("model_name_or_path") or data.get("model_name", "unknown")
        n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
        return (model_id, task_name, int(n_shot), dict(task_results))
    return None
