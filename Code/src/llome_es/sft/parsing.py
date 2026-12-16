"""Turn generated text into a sequence, the way LLOME does.

LLOME trains without an end-of-sequence token, so a generation runs on past the
answer. It cuts the text after the first ``]`` (``truncate_after_right_bracket``
in its ``finetune_utils.py``) and accepts what is left only if it is a JSON list
of the right length whose values are whole numbers in range
(``parse_particle_and_score``). This module needs no torch.
"""

from __future__ import annotations

import json
from typing import Any

RIGHT_BRACKET = "]"


def truncate_after_right_bracket(text: str) -> str:
    """The text up to and including its first ``]``; unchanged if it has none."""
    index = text.find(RIGHT_BRACKET)
    return text if index == -1 else text[: index + 1]


def parse_sequence(text: str, length: int = 32, num_states: int = 32) -> list[int] | None:
    """The sequence written in ``text``, or ``None`` if it is not a valid one.

    Valid means a JSON list of exactly ``length`` whole numbers, each in
    ``0..num_states - 1``. Whole-number floats such as ``3.0`` are accepted, as
    in LLOME. Booleans are rejected (LLOME would read ``true`` as 1).
    """
    try:
        value: Any = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, list) or len(value) != length:
        return None
    sequence: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        try:
            whole = int(item)
        except (ValueError, OverflowError):  # NaN and infinity
            return None
        if whole != item or not 0 <= whole < num_states:
            return None
        sequence.append(whole)
    return sequence


def parse_generation(text: str, length: int = 32, num_states: int = 32) -> list[int] | None:
    """Cut a raw generation after its first ``]`` and parse it."""
    return parse_sequence(truncate_after_right_bracket(text), length, num_states)
