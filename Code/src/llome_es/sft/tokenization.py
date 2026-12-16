"""Tokenize edit pairs and mask the loss to the completion.

The text of an example is LLOME's, unchanged:
``"<inc> " + json.dumps(input) + "\\n" + json.dumps(target)``, with no
end-of-sequence token.

LLOME masks the loss with trl's ``DataCollatorForCompletionOnlyLM``, given the
token ids of ``"\\n"`` as the response template: every label up to and including
the template is set to -100, and so is every padding position. We do the same.
Two deliberate differences: an example whose template is missing or occurs more
than once is an error here (trl warns and drops the example from the loss), and
an example longer than ``max_length`` is an error instead of being truncated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

RESPONSE_TEMPLATE = "\n"
IGNORE_INDEX = -100


@dataclass(frozen=True)
class Encoded:
    """One tokenized example. ``input_ids[prompt_length:]`` is the completion."""

    input_ids: tuple[int, ...]
    prompt_length: int


def encode_text(tokenizer: Any, text: str, max_length: int | None = None) -> list[int]:
    """Token ids of ``text`` with no special tokens. Never truncates."""
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if max_length is not None and len(ids) > max_length:
        raise ValueError(f"example has {len(ids)} tokens, more than max_length={max_length}; it is not truncated")
    return ids


def response_template_ids(tokenizer: Any) -> list[int]:
    """Token ids of the delimiter between prompt and completion."""
    return encode_text(tokenizer, RESPONSE_TEMPLATE)


def completion_start(input_ids: Sequence[int], template_ids: Sequence[int]) -> int:
    """Index of the first completion token: just after the response template.

    The template must occur exactly once.
    """
    n, k = len(input_ids), len(template_ids)
    if k == 0:
        raise ValueError("empty response template")
    template = list(template_ids)
    starts = [i for i in range(n - k + 1) if list(input_ids[i : i + k]) == template]
    if len(starts) != 1:
        raise ValueError(f"response template {template} occurs {len(starts)} times in the example, expected once")
    start = starts[0] + k
    if start >= n:
        raise ValueError("example has no completion tokens after the response template")
    return start


def encode_example(tokenizer: Any, text: str, template_ids: Sequence[int], max_length: int | None = None) -> Encoded:
    ids = encode_text(tokenizer, text, max_length)
    return Encoded(tuple(ids), completion_start(ids, template_ids))


def collate(examples: Sequence[Encoded], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch and build its labels.

    ``labels`` is -100 on prompt tokens (the delimiter included) and on padding,
    and the token id on completion tokens.
    """
    width = max(len(e.input_ids) for e in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE_INDEX, dtype=torch.long)
    for row, example in enumerate(examples):
        n = len(example.input_ids)
        ids = torch.tensor(example.input_ids, dtype=torch.long)
        input_ids[row, :n] = ids
        attention_mask[row, :n] = 1
        labels[row, example.prompt_length : n] = ids[example.prompt_length :]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def left_pad(prompts: Sequence[Sequence[int]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Left-pad prompts for generation, so every prompt ends at the last position."""
    width = max(len(p) for p in prompts)
    input_ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        n = len(prompt)
        input_ids[row, width - n :] = torch.tensor(list(prompt), dtype=torch.long)
        attention_mask[row, width - n :] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}
