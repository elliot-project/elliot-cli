"""The zero-shot prompt of the BoundingDocs v2.0 benchmark, verbatim.

Source: letxbe/research, ``doc-explainer`` (Apache-2.0), files
``src/dataset/prompt.py`` (``ZERO_SHOT_PROMPT``) and
``src/doc_explainer/models/constants.py`` (``SYSTEM_MESSAGE``) at commit
7fd70cc — the prompt behind the zero-shot rows of Chen et al. 2025,
"Towards Reliable and Interpretable Document Question Answering via VLMs"
(arXiv:2509.10129). Do not reformat: the strings are the benchmark.
"""

SYSTEM_MESSAGE = """You are a Vision Language Model specialized in extracting information from document images.
Your task is to analyze the provided document image and extract relevant information accurately.
Documents may contain text, tables, forms, and structured or unstructured data.
Ensure responses are precise and concise, without additional explanations unless required for clarity."""

ZERO_SHOT_PROMPT = """Based only on the document image, answer the following question:

Question: {QUESTION}

Provide ONLY a JSON response in the following format:
{{
  "content": "answer",
  "position": [x, y, w, h]
}}

Each position value MUST be in the range [0, 1000]."""


def build_prompt(question: str) -> str:
    return ZERO_SHOT_PROMPT.format(QUESTION=question)
