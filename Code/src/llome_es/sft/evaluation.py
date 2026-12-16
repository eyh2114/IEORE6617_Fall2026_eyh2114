"""Metrics for generated edits. Pure Python: no model, no oracle.

A *generation* is one output for one prompt. Every rate has two forms where
they differ: the overall one, whose denominator is **all** generations
(unparseable and infeasible ones included), and a conditional one, named
``..._of_parsed`` or ``..._of_feasible``.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from .parsing import RIGHT_BRACKET, parse_sequence, truncate_after_right_bracket


@dataclass(frozen=True)
class Generation:
    prompt_id: int
    prompt: tuple[int, ...]  # the input sequence
    prompt_fitness: float  # evaluation prompts are all feasible
    text: str | None  # raw generated text, before the cut; None if it was not kept (never a placeholder string)
    parsed: tuple[int, ...] | None  # the output sequence, if the text parses
    fitness: float | None  # oracle value of the output; None if unparseable or infeasible

    @property
    def feasible(self) -> bool:
        return self.fitness is not None


def invalid_reason(text: str, length: int = 32, num_states: int = 32) -> str | None:
    """Why a generation does not parse, or ``None`` if it does."""
    if parse_sequence(truncate_after_right_bracket(text), length, num_states) is not None:
        return None
    if RIGHT_BRACKET not in text:
        return "no closing bracket"
    try:
        value = json.loads(truncate_after_right_bracket(text))
    except (ValueError, RecursionError):
        return "not JSON"
    if not isinstance(value, list):
        return "not a list"
    if len(value) != length:
        return "wrong length"
    return "value not a state"


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(x != y for x, y in zip(a, b))


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def per_prompt_best_gain(generations: Sequence[Generation]) -> dict[int, float]:
    """For each prompt, max(0, best feasible output - input): the input is the fallback."""
    gain = {g.prompt_id: 0.0 for g in generations}
    for g in generations:
        if g.feasible:
            gain[g.prompt_id] = max(gain[g.prompt_id], g.fitness - g.prompt_fitness)
    return gain


def movement_stats(generations: Sequence[Generation], reference: Sequence[int]) -> dict[str, Any]:
    """Hamming(output, reference) - Hamming(input, reference) over the given generations.

    Negative means the output is nearer the reference than its input was. Pass
    only generations that have a parsed output.
    """
    changes = [hamming(g.parsed, reference) - hamming(g.prompt, reference) for g in generations]
    return {
        "outputs": len(changes),
        "mean": statistics.fmean(changes) if changes else None,
        "median": statistics.median(changes) if changes else None,
        "toward": sum(c < 0 for c in changes),
        "same": sum(c == 0 for c in changes),
        "away": sum(c > 0 for c in changes),
        "toward_rate": _rate(sum(c < 0 for c in changes), len(changes)),
    }


def bootstrap_mean_ci(values: Sequence[float], *, resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """Percentile bootstrap interval for the mean of ``values``, resampling them with replacement.

    With one value per prompt this is a prompt-level bootstrap. For a paired
    comparison pass per-prompt differences.
    """
    import numpy as np

    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(resamples, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(x.mean()), "low": float(lo), "high": float(hi), "level": level, "resamples": resamples, "n": int(len(x))}


def movement_toward(generations: Sequence[Generation], reference: Sequence[int]) -> dict[str, Any]:
    """How parsed outputs move relative to a reference sequence (the GA's starting sequence).

    For each parsed output, compares its Hamming distance to ``reference`` with
    its prompt's. Rates are of parsed outputs; ``closer_rate_of_all`` is of all
    generations.
    """
    parsed = [g for g in generations if g.parsed is not None]
    changes = [hamming(g.parsed, reference) - hamming(g.prompt, reference) for g in parsed]
    closer = sum(c < 0 for c in changes)
    return {
        "parsed": len(parsed),
        "closer": closer,
        "closer_rate_of_parsed": _rate(closer, len(parsed)),
        "closer_rate_of_all": _rate(closer, len(generations)),
        "farther": sum(c > 0 for c in changes),
        "same_distance": sum(c == 0 for c in changes),
        "mean_distance_change": statistics.fmean(changes) if changes else None,
        "mean_prompt_distance": statistics.fmean(hamming(g.prompt, reference) for g in parsed) if parsed else None,
        "mean_output_distance": statistics.fmean(hamming(g.parsed, reference) for g in parsed) if parsed else None,
    }


def invalid_reason_counts(generations: Sequence[Generation]) -> dict[str, int] | None:
    """How often each reason for not parsing occurs, or ``None`` if that cannot be known.

    The reason is read from the raw text. If an unparsed generation has no raw
    text (``text is None``), the counts are unavailable and ``None`` is returned
    rather than a count built from a stand-in.
    """
    if any(g.parsed is None and g.text is None for g in generations):
        return None
    return dict(Counter(r for g in generations if g.text is not None and (r := invalid_reason(g.text)) is not None))


def compute_metrics(generations: Sequence[Generation]) -> dict[str, Any]:
    """Policy metrics of a set of generations. ``invalid_reasons`` is ``None`` when raw text is missing for an unparsed one."""
    n = len(generations)
    parsed = [g for g in generations if g.parsed is not None]
    feasible = [g for g in parsed if g.feasible]
    improved = [g for g in feasible if g.fitness > g.prompt_fitness]
    worse = [g for g in feasible if g.fitness < g.prompt_fitness]
    copies = [g for g in parsed if g.parsed == g.prompt]
    changes = [g.fitness - g.prompt_fitness for g in feasible]
    # Overall change: an output with no finite fitness counts as fitness 0, the
    # paper's convention for infeasible sequences in its reward (Eq. 9).
    changes_all = [(g.fitness if g.feasible else 0.0) - g.prompt_fitness for g in generations]
    distances = [hamming(g.parsed, g.prompt) for g in parsed]
    prompts = {g.prompt_id for g in generations}
    per_prompt_distinct = Counter()
    for prompt_id, sequence in {(g.prompt_id, g.parsed) for g in parsed}:
        per_prompt_distinct[prompt_id] += 1
    best = max(feasible, key=lambda g: g.fitness, default=None)
    # Search-oriented, per prompt. A prompt's best gain keeps the input as a
    # fallback, so it is never negative: max(0, best feasible output - input).
    best_gain = {p: 0.0 for p in prompts}
    non_copies: dict[int, set] = {p: set() for p in prompts}
    for g in feasible:
        best_gain[g.prompt_id] = max(best_gain[g.prompt_id], g.fitness - g.prompt_fitness)
        if g.parsed != g.prompt:
            non_copies[g.prompt_id].add(g.parsed)
    return {
        "generations": n,
        "prompts": len(prompts),
        "parsed": len(parsed),
        "parse_rate": _rate(len(parsed), n),
        "invalid_reasons": invalid_reason_counts(generations),
        "feasible": len(feasible),
        "feasible_rate": _rate(len(feasible), n),
        "feasible_rate_of_parsed": _rate(len(feasible), len(parsed)),
        "improved": len(improved),
        "improvement_rate": _rate(len(improved), n),
        "improvement_rate_of_feasible": _rate(len(improved), len(feasible)),
        "prompts_with_an_improvement": len({g.prompt_id for g in improved}),
        "prompts_with_an_improvement_rate": _rate(len({g.prompt_id for g in improved}), len(prompts)),
        "candidates_per_prompt": n / len(prompts) if prompts else None,
        "mean_best_improvement_with_fallback": statistics.fmean(best_gain.values()) if prompts else None,
        "distinct_improving_sequences": len({g.parsed for g in improved}),
        "mean_distinct_feasible_non_copies_per_prompt": statistics.fmean(len(s) for s in non_copies.values()) if prompts else None,
        "distinct_feasible_non_copies": len({g.parsed for g in feasible if g.parsed != g.prompt}),
        "worse": len(worse),
        "worse_rate": _rate(len(worse), n),
        "mean_fitness_change_all": statistics.fmean(changes_all) if changes_all else None,
        "mean_fitness_change_of_feasible": statistics.fmean(changes) if changes else None,
        "mean_prompt_fitness": statistics.fmean(g.prompt_fitness for g in generations) if n else None,
        "mean_output_fitness_of_feasible": statistics.fmean(g.fitness for g in feasible) if feasible else None,
        "copies": len(copies),
        "copy_rate": _rate(len(copies), n),
        "copy_rate_of_parsed": _rate(len(copies), len(parsed)),
        "unique_outputs": len({g.parsed for g in parsed}),
        "unique_feasible_outputs": len({g.parsed for g in feasible}),
        "unique_outputs_per_generation": _rate(len({g.parsed for g in parsed}), n),
        "mean_unique_outputs_per_prompt": sum(per_prompt_distinct.values()) / len(prompts) if prompts else None,
        "best_fitness": best.fitness if best else None,
        "best_fitness_prompt_fitness": best.prompt_fitness if best else None,
        "best_prompt_fitness": max((g.prompt_fitness for g in generations), default=None),
        "hamming": {
            "of": "parsed outputs, against their prompt",
            "mean": statistics.fmean(distances) if distances else None,
            "median": statistics.median(distances) if distances else None,
            "max": max(distances, default=None),
            "histogram": {str(d): c for d, c in sorted(Counter(distances).items())},
        },
    }
