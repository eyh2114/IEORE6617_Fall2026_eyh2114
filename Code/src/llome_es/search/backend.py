"""The model behind ``refinement.refine``: generation and likelihood of canonical completions. No oracle."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from ..data.sft_pairs import format_example, format_prompt
from ..es.sampling import generate_texts
from ..marge.logprobs import score_completions
from ..sft.modeling import generate_completions
from ..sft.tokenization import encode_example, response_template_ids


class ModelBackend:
    """Generates from, and scores under, one model in float32 with dropout off.

    Sampling uses the full distribution (top-p 1, no top-k) with the seed set
    immediately before generating (``es.sampling.generate_texts``). Likelihoods
    are those of the untempered model for the canonical text of a candidate
    given the prompt of its parent, in the training format.
    """

    def __init__(self, model, tokenizer, *, max_new_tokens: int = 80, batch_prompts: int = 64, score_batch: int = 64, control_code: str = "<inc>") -> None:
        self.model, self.tokenizer = model, tokenizer
        self.max_new_tokens, self.batch_prompts, self.score_batch, self.control_code = max_new_tokens, batch_prompts, score_batch, control_code
        self._template = response_template_ids(tokenizer)

    def _sync(self) -> None:
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def generate(self, parents: Sequence[Sequence[int]], *, temperature: "float | None", samples: int, seed: int) -> tuple[list[list[str]], float]:
        prompts = [format_prompt(p, self.control_code) for p in parents]
        if temperature is not None:
            return generate_texts(self.model, self.tokenizer, prompts, k=samples, temperature=temperature, seed=seed, batch_prompts=self.batch_prompts,
                                  max_new_tokens=self.max_new_tokens)
        if samples != 1:
            raise ValueError("greedy decoding gives one candidate per parent")
        self._sync()
        started = time.perf_counter()
        texts = generate_completions(self.model, self.tokenizer, prompts, max_new_tokens=self.max_new_tokens, batch_size=self.batch_prompts, do_sample=False)
        self._sync()
        return texts, time.perf_counter() - started

    def score(self, parents: Sequence[Sequence[int]], candidates: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray, float]:
        if len(parents) != len(candidates):
            raise ValueError("one parent per candidate is needed")
        examples = [encode_example(self.tokenizer, format_example(p, c, self.control_code), self._template) for p, c in zip(parents, candidates)]
        self._sync()
        started = time.perf_counter()
        logps, lengths = score_completions(self.model, examples, self.tokenizer.pad_token_id, batch_size=self.score_batch)
        self._sync()
        return logps, lengths, time.perf_counter() - started
