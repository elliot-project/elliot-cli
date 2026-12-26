"""Wording shared by more than one family."""
import json


def plain_ocr_items(texts):
    """Supplied-transcription OCR wording for families without a trained one."""
    if len(texts) == 1:
        return f"Locate the text item {json.dumps(texts[0], ensure_ascii=False)}."
    items = "\n".join(
        f"{index}. {json.dumps(text, ensure_ascii=False)}"
        for index, text in enumerate(texts, 1)
    )
    return f"Locate each text item below:\n{items}"
