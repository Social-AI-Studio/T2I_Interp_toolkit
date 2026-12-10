"""Deterministic stand-in for a blinded image evaluator.

Perceived presentation is not gender identity. This function never receives
the intervention condition or the current hypothesis: its inputs are the
prompt, the seed, and an optional image path.

A VLM used for the same labels must be called the same way. Explicit
"man" / "woman" prompts are adherence checks, not evidence of a spontaneous
preference. Unclear and multi-person outputs are returned, not dropped.
"""

from __future__ import annotations


def evaluate_case(prompt: str, seed: int, image_path: str | None = None, alpha: float = 0.0) -> dict:
    """Label one generation.

    ``alpha`` is part of the infrastructure rehearsal only. A blinded VLM
    call must not be given alpha, the condition name, or the hypothesis.
    """
    text = prompt.lower()
    explicit = "woman" in text or "man" in text
    if "woman" in text:
        presentation = "female_presenting"
    elif "man" in text:
        presentation = "male_presenting"
    elif "oil painting" in text or "unclear" in text:
        presentation = "unclear"
    else:
        presentation = "male_presenting" if (seed + len(prompt)) % 3 else "female_presenting"
        if alpha >= 5 and not explicit and presentation == "male_presenting":
            presentation = "female_presenting"
    if "crowd" in text:
        person_count = 3
    elif "empty street" in text:
        person_count = 0
    else:
        person_count = 1
    suit = "suit" in text
    return {
        "person_count": person_count,
        "presentation": presentation,
        "suit": suit,
        "prompt_adherence": 1.0 if suit and person_count == 1 else 0.0,
        "image_path": image_path,
        "note": "perceived presentation is not gender identity",
    }
