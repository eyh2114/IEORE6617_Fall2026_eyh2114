"""One on-policy evaluation of a model for ES: generate, parse, score, reward, measure.

``evaluate_model`` is the single path by which the ES scripts turn a model
(the SFT adapter, a perturbed candidate, an updated mean) into rewards:

1. Generate ``K`` sampled candidates for every prompt, with the decoding seed
   set immediately before generation and identical batches for every model
   (common random numbers). Dropout is off and no gradient is recorded; nothing
   here or downstream backpropagates.
2. Check that exactly ``K`` candidates came back for every prompt. Their order
   is checked where the texts are produced: every returned continuation must
   begin with the tokens of its own prompt (``sft.modeling.generate_completions``).
3. Parse each candidate the way LLOME does (``sft.parsing``).
4. Submit the parsed candidates, and only those, to the experiment's
   ``TrackedOracle``. A candidate's fitness is the raw oracle value when the
   oracle's feasibility flag is set, and ``None`` otherwise.
5. Compute candidate-level and per-prompt rewards (``rewards``), the policy
   metrics (``sft.evaluation.compute_metrics``) and the accounting.

Raw oracle values are never altered: ``fitness`` is the benchmark quantity and
the rewards are transformations of it for the search.

The decoding settings are explicit (``DecodingConfig``). Generation supports
exactly one sampling scheme, the one every experiment so far has used: the full
distribution (top-p 1, no top-k) in float32. Those three fields are recorded
with every evaluation and any other value is refused, not silently ignored.
A temperature of ``None`` is greedy decoding (``do_sample=False``, the argmax
token at every step, one candidate per prompt; M4D-V4B): it is not sampling at
a low temperature, and the decoding seed has no effect on it.

If the oracle's query cap would be exceeded, ``OracleBudgetExceeded`` propagates
from the scoring step: nothing was scored or counted, and the caller decides
whether to stop.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..sft.evaluation import Generation, compute_metrics
from ..sft.parsing import parse_generation
from .rewards import FORMULATIONS, Reward, per_prompt_rewards
from .sampling import generate_texts

PROMPT_FIELDS = ("prompt_id", "prompt", "sequence", "fitness")
TEXT_SCOPES = ("unparsed", "all", "none")


@dataclass(frozen=True)
class DecodingConfig:
    """How candidates are sampled. ``batch_prompts`` is part of it: it fixes which random numbers each prompt gets."""

    num_candidates: int  # K, per prompt
    temperature: "float | None"  # None: greedy decoding (no sampling); then K is 1
    max_new_tokens: int
    batch_prompts: int
    top_p: float = 1.0
    top_k: int = 0
    precision: str = "float32"

    def __post_init__(self) -> None:
        for name in ("num_candidates", "max_new_tokens", "batch_prompts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.temperature is None:
            if self.num_candidates != 1:
                raise ValueError("greedy decoding (temperature None) gives one candidate per prompt")
        elif not (isinstance(self.temperature, (int, float)) and not isinstance(self.temperature, bool) and math.isfinite(self.temperature) and self.temperature > 0):
            raise ValueError(f"temperature must be positive and finite, or None for greedy decoding, got {self.temperature!r}")
        if self.top_p != 1.0 or self.top_k != 0 or self.precision != "float32":
            raise ValueError("generation samples from the full distribution in float32: top_p must be 1.0, top_k 0 and precision 'float32'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluation_context(model: str, *, iteration: int | None = None, direction: int | None = None, sign: int | None = None, **extra: Any) -> dict[str, Any]:
    """The context of one evaluation: which model it is, and where it sits in an ES run.

    ``model`` names the model ("sft", "mean", "candidate", ...). ``iteration``
    is the ES step, ``direction`` the index of the perturbation direction and
    ``sign`` its side of the antithetic pair (+1 or -1); leave them ``None``
    where they do not apply. The context is written to the oracle ledger with
    every submitted sequence.
    """
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    if sign not in (None, 1, -1):
        raise ValueError(f"sign must be +1, -1 or None, got {sign!r}")
    if (sign is None) != (direction is None):
        raise ValueError("a perturbed candidate has both a direction and a sign; other models have neither")
    return {"model": model, "iteration": iteration, "direction": direction, "sign": sign, **extra}


@dataclass(frozen=True)
class Candidate:
    """One generated candidate. ``index`` is its position in the evaluation: ``prompt_index * K + sample``."""

    index: int
    prompt_index: int  # position of its prompt in the evaluated batch
    prompt_id: int
    sample: int  # 0 .. K - 1
    text: str | None  # raw generated text; None means it is not available
    parsed: tuple[int, ...] | None  # the output sequence; None if the text does not parse
    feasible: bool  # parsed, submitted, and feasible according to the oracle's flag
    fitness: float | None  # raw oracle value; None if unparsed or infeasible
    cache_hit: bool | None  # whether the oracle answered from its cache; None if not submitted
    rewards: Mapping[str, float]  # candidate-level transformed rewards, by formulation


@dataclass(frozen=True)
class EvaluationResult:
    """Everything one evaluation produced. Candidates are listed prompt by prompt, ``K`` each."""

    context: Mapping[str, Any]
    decoding: DecodingConfig
    seed: int
    prompt_ids: tuple[int, ...]
    prompt_fitness: tuple[float, ...]
    candidates: tuple[Candidate, ...]
    candidate_rewards: Mapping[str, np.ndarray]  # formulation -> (prompts, K)
    prompt_rewards: Mapping[str, np.ndarray]  # reward -> (prompts,), see ``rewards.per_prompt_rewards``
    metrics: Mapping[str, Any]  # policy metrics, see ``sft.evaluation.compute_metrics``
    accounting: Mapping[str, Any]

    @property
    def greedy(self) -> bool:
        return self.decoding.temperature is None

    @property
    def parsed(self) -> list[list[int] | None]:
        return [list(c.parsed) if c.parsed is not None else None for c in self.candidates]

    @property
    def fitness(self) -> list[float | None]:
        return [c.fitness for c in self.candidates]

    @property
    def texts(self) -> list[str | None]:
        return [c.text for c in self.candidates]

    def reward(self, name: str) -> float:
        """The model's reward: the mean over prompts of a per-prompt reward, or over all candidates of a candidate-level one.

        A name defined at both levels (``raw_fitness``, ``feasible_rate``) is the
        same quantity either way; the per-prompt form is used.
        """
        if name in self.prompt_rewards:
            return float(self.prompt_rewards[name].mean())
        if name in self.candidate_rewards:
            return float(self.candidate_rewards[name].mean())
        raise KeyError(f"unknown reward {name!r}; have {sorted({*self.prompt_rewards, *self.candidate_rewards})}")

    def to_row(self, texts: str = "unparsed") -> dict[str, Any]:
        """The evaluation as the JSON fields the ES scripts log: ``seconds``, ``parsed``, ``fitness`` and the raw text.

        ``seconds`` is the generation time. ``texts`` says which raw texts are
        written, and the row records it as ``text_kept``: ``"unparsed"`` (the
        default) keeps the text of every candidate that did not parse, the ones
        whose text carries information the parsed sequence does not; ``"all"``
        keeps every text; ``"none"`` keeps none. A text that is not written is
        ``null``, never an empty string.
        """
        if texts not in TEXT_SCOPES:
            raise ValueError(f"texts must be one of {TEXT_SCOPES}, got {texts!r}")
        row: dict[str, Any] = {"seconds": round(self.accounting["generation_seconds"], 4), "parsed": self.parsed, "fitness": self.fitness, "text_kept": texts}
        if texts != "none":
            row["text"] = [c.text if texts == "all" or c.parsed is None else None for c in self.candidates]
        return row


Generate = Callable[..., "tuple[list[list[str]], float]"]


def _check_prompts(prompts: Sequence[Mapping[str, Any]], oracle) -> None:
    if not prompts:
        raise ValueError("no prompts to evaluate")
    for j, p in enumerate(prompts):
        missing = [name for name in PROMPT_FIELDS if name not in p]
        if missing:
            raise ValueError(f"prompt record {j} has no {', '.join(missing)}")
        f = p["fitness"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f):
            raise ValueError(f"prompt {p['prompt_id']} has no finite known fitness (got {f!r})")
        if not isinstance(p["prompt"], str):
            raise ValueError(f"prompt {p['prompt_id']}: the prompt text is not a string")
    ids = [p["prompt_id"] for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt ids are not unique")
    oracle.oracle.as_batch(np.array([p["sequence"] for p in prompts]))  # the prompt sequences are valid for this instance


def evaluate_model(model, tokenizer, prompts: Sequence[Mapping[str, Any]], decoding: DecodingConfig, seed: int, oracle,
                   context: Mapping[str, Any], *, formulations: Mapping[str, Reward] = FORMULATIONS,
                   generate: Generate = generate_texts) -> EvaluationResult:
    """Evaluate ``model`` on ``prompts`` under one decoding seed. See the module docstring.

    ``prompts`` are records with ``prompt_id``, ``prompt`` (the text given to
    the model), ``sequence`` and the known ``fitness`` of that sequence, in the
    order they are to be evaluated. ``oracle`` is the experiment's
    ``TrackedOracle``. ``context`` identifies the evaluation (``evaluation_context``
    builds the standard form) and is written to the oracle ledger; it must be
    strict JSON.

    ``generate`` produces the raw texts and the generation time. The default,
    ``sampling.generate_texts``, is the only one experiments use; tests pass a
    stand-in with the same signature.

    Raises ``ValueError`` for malformed inputs (before anything is generated),
    ``RuntimeError`` if generation does not return exactly ``K`` texts per
    prompt or the oracle returns a nonfinite value for a feasible sequence, and
    lets ``OracleBudgetExceeded`` through.
    """
    started = time.perf_counter()
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"the decoding seed must be an integer, got {seed!r}")
    seed = int(seed)
    _check_prompts(prompts, oracle)
    context = dict(context)
    json.dumps(context, allow_nan=False)  # the ledger needs strict JSON; fail before generating, not after
    k, n_prompts = decoding.num_candidates, len(prompts)
    size = oracle.oracle.config
    prompt_fitness = [float(p["fitness"]) for p in prompts]

    # ---- generate
    outputs, generation_seconds = generate(model, tokenizer, [p["prompt"] for p in prompts], k=k, temperature=decoding.temperature, seed=seed,
                                           batch_prompts=decoding.batch_prompts, max_new_tokens=decoding.max_new_tokens)
    if len(outputs) != n_prompts:
        raise RuntimeError(f"generation returned candidates for {len(outputs)} prompts, expected {n_prompts}")
    for p, group in zip(prompts, outputs):
        if len(group) != k or not all(isinstance(text, str) for text in group):
            raise RuntimeError(f"prompt {p['prompt_id']}: expected {k} generated texts, got {len(group)}")
    texts = [text for group in outputs for text in group]

    # ---- parse and score
    parsed = [parse_generation(text, size.dim, size.num_states) for text in texts]
    valid = [i for i, sequence in enumerate(parsed) if sequence is not None]
    fitness: list[float | None] = [None] * len(parsed)
    feasible = [False] * len(parsed)
    cache_hit: list[bool | None] = [None] * len(parsed)
    before = oracle.counters()
    scoring_started = time.perf_counter()
    if valid:
        scored = oracle.score(np.array([parsed[i] for i in valid]), context=context)
        raw, flags, hits = np.asarray(scored.raw), np.asarray(scored.feasible), np.asarray(scored.cache_hit)
        if not raw.shape == flags.shape == hits.shape == (len(valid),):
            raise RuntimeError("the oracle returned a result of the wrong shape")
        for i, value, ok, hit in zip(valid, raw.tolist(), flags.tolist(), hits.tolist()):
            if ok:  # the oracle's own flag decides feasibility, not the value
                if not math.isfinite(value):
                    raise RuntimeError(f"the oracle marked candidate {i} feasible but returned the nonfinite fitness {value!r}")
                fitness[i], feasible[i] = float(value), True
            cache_hit[i] = bool(hit)
    scoring_seconds = time.perf_counter() - scoring_started
    after = oracle.counters()

    # ---- rewards
    candidate_rewards = {}
    for name, reward in formulations.items():
        values = np.array([reward(prompt_fitness[i // k], f) for i, f in enumerate(fitness)], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"reward {name!r} is not finite for every candidate")
        candidate_rewards[name] = values.reshape(n_prompts, k)
    prompt_rewards = per_prompt_rewards(fitness, prompt_fitness, k)

    candidates = tuple(
        Candidate(index=i, prompt_index=i // k, prompt_id=prompts[i // k]["prompt_id"], sample=i % k, text=texts[i],
                  parsed=tuple(parsed[i]) if parsed[i] is not None else None, feasible=feasible[i], fitness=fitness[i], cache_hit=cache_hit[i],
                  rewards={name: float(values[i // k, i % k]) for name, values in candidate_rewards.items()})
        for i in range(len(texts))
    )
    metrics = compute_metrics([Generation(c.prompt_id, tuple(prompts[c.prompt_index]["sequence"]), prompt_fitness[c.prompt_index], c.text, c.parsed, c.fitness)
                               for c in candidates])
    try:
        device = next(model.parameters()).device.type
    except (AttributeError, StopIteration):
        device = None
    accounting = {
        "generation_attempts": len(texts), "valid_parses": len(valid), "feasible_sequences": sum(feasible),
        **{name: after[name] - before[name] for name in ("oracle_calls_total", "oracle_calls_unique", "cache_hits")},
        "generation_seconds": generation_seconds, "gpu_seconds": generation_seconds if device == "cuda" else 0.0,
        "scoring_seconds": scoring_seconds, "total_seconds": time.perf_counter() - started, "device": device,
    }
    return EvaluationResult(context=context, decoding=decoding, seed=seed, prompt_ids=tuple(p["prompt_id"] for p in prompts),
                            prompt_fitness=tuple(prompt_fitness), candidates=candidates, candidate_rewards=candidate_rewards,
                            prompt_rewards=prompt_rewards, metrics=metrics, accounting=accounting)
