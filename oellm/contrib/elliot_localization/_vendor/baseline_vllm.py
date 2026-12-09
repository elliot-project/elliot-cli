# Copied from https://github.com/oshapio/elliot-localization-eval
# at 5ba66e30e1b217a90aa37513891ca87bcfa83d10,
# evaluator/adapters/baselines/baseline_vllm.py.
# Licensed under the Apache License 2.0; see LICENSE-elliot-localization-eval
# in this directory. Changed lines are listed in SOURCES in __init__.py.

"""Stock vLLM Qwen3.5, using the existing benchmark parsers."""

from PIL import Image


def create_adapter(config):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from .localization_parsing import _parse

    family = config["family"]
    if family != "qwen":
        raise ValueError(f"Unsupported stock baseline: {family}")
    processor_path = config.get("tokenizer_path", config["model_path"])
    processor_kwargs = config.get("mm_processor_kwargs", {})
    processor = AutoProcessor.from_pretrained(processor_path, **processor_kwargs)

    engine = LLM(
        model=config["model_path"], tokenizer=processor_path,
        dtype="bfloat16", trust_remote_code=True,
        max_model_len=int(config["max_model_len"]),
        tensor_parallel_size=int(config.get("tensor_parallel_size", 1)),
        gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.85)),
        max_num_seqs=int(config.get("max_num_seqs", 16)),
        enforce_eager=bool(config.get("enforce_eager", False)),
        limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_kwargs=processor_kwargs,
        enable_prefix_caching=False, async_scheduling=False,
    )

    def predict_batch(records, prompts, max_new_tokens):
        images = []
        try:
            requests = []
            for record, prompt in zip(records, prompts):
                with Image.open(record["image_file"]) as source:
                    image = source.convert("RGB")
                images.append(image)
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image}, {"type": "text", "text": prompt},
                ]}]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                requests.append({"prompt": text, "multi_modal_data": {"image": image}})
            generated = engine.generate(requests, SamplingParams(
                temperature=0, max_tokens=max_new_tokens,
                repetition_penalty=float(config.get("repetition_penalty", 1.05)),
                skip_special_tokens=False,
            ), use_tqdm=False)
            results = []
            for record, image, result in zip(records, images, generated):
                output = result.outputs[0]
                raw = output.text
                predictions = _parse(raw.split("</think>")[-1], record, family,
                                     image.width, image.height)
                results.append({"raw_response": raw, "predictions": predictions,
                                "hit_token_cap": output.finish_reason == "length",
                                "token_ids": list(output.token_ids),
                                "generated_tokens": len(output.token_ids),
                                "prompt_token_ids": list(result.prompt_token_ids)})
            return results
        finally:
            for image in images:
                image.close()

    return {"name": config["name"], "predict_batch": predict_batch}
