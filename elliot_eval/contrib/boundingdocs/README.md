# BoundingDocs

Document question answering with the answer's location on the page, on
[BoundingDocs v2.0](https://huggingface.co/datasets/letxbe/BoundingDocs)
(Giovannini et al., IJDAR, [arXiv:2501.03403](https://arxiv.org/abs/2501.03403)),
an ELLIOT benchmark by Letxbe and the University of Florence. Eleven public
Document AI datasets (FATURA, DUDE, MP-DocVQA, SP-DocVQA, FUNSD, XFUND,
Deepform, Kleister Charity, Kleister NDA, VRDU ad-buy and registration forms)
are recast as questions whose answers carry word-level bounding boxes, in
eight languages.

The model sees the page that holds the answer and must reply with the answer
and its box in one JSON object. The protocol, prompt included, is the zero-shot
setting of Chen et al. 2025, [arXiv:2509.10129](https://arxiv.org/abs/2509.10129)
([code](https://github.com/letxbe/research/tree/main/doc-explainer)).

The venv needs the suite's runtime stack:

```bash
uv pip install -e ".[boundingdocs]"
```

```bash
elliot-eval schedule \
  --models HuggingFaceTB/SmolVLM-256M-Instruct \
  --task-groups image-boundingdocs \
  --venv-path /path/to/.venv
```

## Metrics

Every question counts; a reply without a usable answer or box scores 0 on it.

| Metric | Meaning |
|---|---|
| `anls` (primary) | ANLS* ([Peer et al. 2024](https://arxiv.org/abs/2402.03848), `anls_star`, threshold 0.5) of the `content` against the first ground-truth answer |
| `mean_iou` | IoU of the `position` box with the ground-truth box |
| `iou_50`, `iou_75` | share of questions with IoU ≥ 0.5 and ≥ 0.75 |
| `macro_anls`, `macro_mean_iou` | the same averaged per source, then over the 11 sources |
| `anls_<source>`, `mean_iou_<source>` | per source |
| `json_rate`, `valid_rate` | share of replies that parse as a JSON object, and that carry a non-empty `content` and a four-number `position` |
| `anls_valid`, `mean_iou_valid`, `iou_50_valid`, `iou_75_valid`, `center_distance_valid` | over valid replies only |

The `_valid` metrics are the reference implementation's convention: it skips
replies it cannot parse, so its averages leave out the replies a model got
wrong in form. Compare a published number with the `_valid` metric of the same
name, and read it with `valid_rate`.

The ground-truth box is the box enclosing the first answer's word boxes. The
dataset stores them as `[width, height, x, y]` on a 0–1000 scale from the
**top-left** corner (the dataset card says bottom-left; the boxes match the
Textract geometry they came from). The model is asked for `[x, y, w, h]` on
the same scale.

## The subset

The test split is 25,463 questions in 49 shards (19 GB), and FATURA, 50
invoice templates, is 40 % of it. The task runs a fixed subset of **940
questions: 100 from each source, and 20 from Kleister NDA and SP-DocVQA**,
which have fewer than 100 test questions. The subset is drawn from the 19
shards (3.4 GB) that supply those quotas with the fewest bytes, with a fixed
seed, and the questions are interleaved by source, so a `--limit 11` run
asks one question per source. `subset.json` lists them;
`python -m elliot_eval.contrib.boundingdocs.subset` rebuilds it from the pinned
revision (`dd2c05ae`, tag `v2.0`).

Scores are therefore not comparable with the full-split numbers of the
papers, which average over all questions and are dominated by FATURA.

## Decoding and coordinates

Generation is greedy with up to 512 new tokens (`BOUNDINGDOCS_MAX_NEW_TOKENS`).
The page goes to the model's processor at its default resolution.

The prompt fixes the box convention, so it measures whether a model can follow
it. Some models ground in their own convention: Qwen2.5-VL answers in absolute
pixels of its resized input, Qwen2-VL on 0–1000 as `[x1, y1, x2, y2]`. Their
IoU is low here for that reason as well as for localisation. The published
zero-shot results (Chen et al. 2025, whole test split, valid replies only) are
ANLS 0.527 and mean IoU 0.011 for SmolVLM2-2.2B, and ANLS 0.691 and mean IoU
0.048 for Qwen2.5-VL-7B (the paper's table says Qwen2-VL-7B; its code runs
Qwen2.5-VL-7B). The extra pins `transformers<4.50` like `docvqa2026`, which
loads Qwen2-VL, Qwen2.5-VL and Idefics3/SmolVLM but not SmolVLM2 (model type
`smolvlm`, added in 4.50).

## Differences from the reference code

- ANLS* is called as `anls_score(ground_truth, prediction)`. The reference
  passes the arguments in the opposite order, which gives the same score when
  the model answers with a string, and treats a list answer as a set of
  options.
- One parser serves every model. It accepts what both reference parsers
  accept: a fenced JSON block, or the outermost `{...}` of the reply, with
  trailing commas forgiven.
- A box must be four numbers. The reference would fail on a box of strings.
