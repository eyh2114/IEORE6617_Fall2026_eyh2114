"""Screening of SFT checkpoints on the development prompts: extra metrics and the selection rule.

Pure Python: no model, no oracle. Everything here is computed from stored
generations (``evaluation.Generation``), the development prompts and the GA's
starting sequence. Used by ``scripts/model_capacity.py``.

**Metrics.** ``attempt_metrics`` adds to ``evaluation.compute_metrics`` what the
model-capacity instruction asks for (docs/LLOME_MODEL_CAPACITY_INSTRUCTIONS.md,
9.2): the mean positive improvement over all attempts, occurrence-level and
distinct-sequence-level counts side by side, distances to the GA's starting
sequence, and two views of whether outputs depend on their input.

**Selection rule** (9.3), fixed before any Pythia-1B result existed:

1. *Viability.* A checkpoint is viable when its mean number of distinct
   feasible non-copies per prompt is at least ``VIABILITY_FRACTION`` of the
   160M reference's at temperature 0.2 or at temperature 0.4 (same script, same
   batch layout, decoding seed 0).
2. *First stage* (decoding seed 0). Viable checkpoints are ordered by the
   primary metric: the mean over prompts of the best-of-four positive
   improvement with the input as fallback, averaged over the two temperatures.
   Exact ties are broken by ``STAGE1_TIE_BREAKERS`` in order, then by the
   smaller step, then by the smaller learning rate. The first two go on.
3. *Second stage* (the stage's decoding seeds, per-prompt values averaged over
   seeds and temperatures), between the two finalists, ``select_final``:
   a. if the 95% paired bootstrap interval over prompts of the difference in
      the primary metric excludes zero, the higher one is selected;
   b. otherwise the supplementary criteria are compared in the order of
      ``SUPPLEMENTARY``, each by the same kind of interval; the first whose
      interval excludes zero decides;
   c. otherwise, for two checkpoints of one training run, the earlier one is
      selected if the later one's outputs move toward the GA's starting
      sequence more often (the collapse measure), else the one with the higher
      primary metric (the earlier one on an exact tie);
   d. otherwise, for checkpoints of different runs, the one with the higher
      primary metric (on an exact tie the smaller step, then the smaller
      learning rate).

Validation loss is not an input of the rule.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any, Mapping, Sequence

from .evaluation import Generation, bootstrap_mean_ci, hamming, per_prompt_best_gain

RULE_VERSION = 1
VIABILITY_FRACTION = 0.5
PRIMARY = "best_gain"
#: (per-prompt quantity, +1 if higher is better, -1 if lower is better), in the order they are consulted.
SUPPLEMENTARY: tuple[tuple[str, int], ...] = (
    ("improved", 1),
    ("distinct_feasible_non_copies", 1),
    ("feasible_fraction", 1),
    ("parse_fraction", 1),
    ("own_input_nearest_fraction", 1),
    ("toward_ga_start_fraction", -1),
)
STAGE1_TIE_BREAKERS: tuple[tuple[str, int], ...] = SUPPLEMENTARY[:4]
COLLAPSE = "toward_ga_start_fraction"
QUANTITY_LABELS = {
    "best_gain": "Best-of-four positive improvement, input as fallback",
    "improved": "Share of prompts with an improving candidate",
    "distinct_feasible_non_copies": "Distinct feasible non-copies per prompt",
    "feasible_fraction": "Feasible share of a prompt's attempts",
    "parse_fraction": "Parsed share of a prompt's attempts",
    "own_input_nearest_fraction": "Share of a prompt's attempts whose output is nearer its own input than any other prompt",
    "toward_ga_start_fraction": "Share of a prompt's attempts whose output is nearer the GA start than its input",
    "positive_improvement": "Positive improvement per attempt",
}


def generations_from_rows(rows: Sequence[Mapping[str, Any]], prompts_by_id: Mapping[int, Mapping[str, Any]]) -> list[Generation]:
    """Stored generation rows (``generations_*.jsonl``) as ``Generation`` objects; the input sequence comes from the prompt file."""
    out = []
    for row in rows:
        prompt = prompts_by_id[row["prompt_id"]]
        parsed = tuple(row["parsed"]) if row["parsed"] is not None else None
        fitness = row["fitness"] if row.get("feasible") else None
        out.append(Generation(row["prompt_id"], tuple(prompt["sequence"]), float(prompt["fitness"]), row.get("text"), parsed, fitness))
    return out


def positive_improvement(g: Generation) -> float:
    """max(0, f(y) - f(x)); an unparseable or infeasible output counts as zero."""
    return max(0.0, g.fitness - g.prompt_fitness) if g.feasible else 0.0


def _mean(values) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _other_distances(g: Generation, prompt_sequences: Mapping[int, Sequence[int]]) -> list[int]:
    return [hamming(g.parsed, s) for p, s in prompt_sequences.items() if p != g.prompt_id]


def attempt_metrics(generations: Sequence[Generation], ga_start: Sequence[int], prompt_sequences: Mapping[int, Sequence[int]]) -> dict[str, Any]:
    """Metrics of one (checkpoint, decoding mode) set of attempts that ``compute_metrics`` does not give.

    Rates named ``..._of_attempts`` have every attempt in the denominator, the
    unparseable and infeasible ones included. "Distinct" means distinct output
    sequences over all prompts unless it says "pairs" (distinct prompt and
    output together).
    """
    n = len(generations)
    parsed = [g for g in generations if g.parsed is not None]
    feasible = [g for g in parsed if g.feasible]
    non_copies = [g for g in feasible if g.parsed != g.prompt]
    improving = [g for g in feasible if g.fitness > g.prompt_fitness]
    gains = [positive_improvement(g) for g in generations]
    pairs = {(g.prompt_id, g.parsed): g for g in parsed}
    counts = Counter(g.parsed for g in parsed)
    toward = [g for g in parsed if hamming(g.parsed, ga_start) < hamming(g.prompt, ga_start)]
    toward_non_copies = [g for g in non_copies if hamming(g.parsed, ga_start) < hamming(g.prompt, ga_start)]
    own = [hamming(g.parsed, g.prompt) for g in parsed]
    others = [_other_distances(g, prompt_sequences) for g in parsed]
    nearest_own = sum(1 for d, o in zip(own, others) if not o or d < min(o))
    best_by_sequence: dict[tuple, float] = {}
    for g in improving:
        best_by_sequence[g.parsed] = max(best_by_sequence.get(g.parsed, 0.0), g.fitness - g.prompt_fitness)
    most_common = counts.most_common(1)[0][1] if counts else 0
    return {
        "attempts": n,
        "occurrences": {
            "parsed": len(parsed), "feasible": len(feasible), "copies": sum(g.parsed == g.prompt for g in parsed),
            "feasible_non_copies": len(non_copies), "improving": len(improving),
            "mean_positive_improvement_of_attempts": _mean(gains),
            "mean_positive_improvement_of_improving": _mean(g.fitness - g.prompt_fitness for g in improving),
            "mean_hamming_to_input_of_parsed": _mean(own),
            "mean_hamming_to_input_of_feasible_non_copies": _mean(hamming(g.parsed, g.prompt) for g in non_copies),
        },
        "distinct": {
            "outputs": len(counts), "feasible_outputs": len({g.parsed for g in feasible}),
            "feasible_non_copy_outputs": len({g.parsed for g in non_copies}), "improving_outputs": len(best_by_sequence),
            "prompt_output_pairs": len(pairs),
            "feasible_non_copy_pairs": len({(g.prompt_id, g.parsed) for g in non_copies}),
            "improving_pairs": len({(g.prompt_id, g.parsed) for g in improving}),
            "mean_positive_improvement_of_improving_outputs": _mean(best_by_sequence.values()),
            "mean_hamming_to_input_of_pairs": _mean(hamming(g.parsed, g.prompt) for g in pairs.values()),
            "outputs_per_parsed_attempt": _rate(len(counts), len(parsed)),
            "most_frequent_output_share_of_parsed": _rate(most_common, len(parsed)),
            "prompts_sharing_the_most_frequent_output": max((len({g.prompt_id for g in parsed if g.parsed == s}) for s, _ in counts.most_common(1)), default=0),
        },
        "ga_start": {
            "mean_input_distance": _mean(hamming(s, ga_start) for s in prompt_sequences.values()),
            "mean_output_distance_of_parsed": _mean(hamming(g.parsed, ga_start) for g in parsed),
            "mean_output_distance_of_distinct_outputs": _mean(hamming(s, ga_start) for s in counts),
            "mean_distance_change_of_parsed": _mean(hamming(g.parsed, ga_start) - hamming(g.prompt, ga_start) for g in parsed),
            "toward": len(toward), "toward_rate_of_parsed": _rate(len(toward), len(parsed)), "toward_rate_of_attempts": _rate(len(toward), n),
            "toward_rate_of_feasible_non_copies": _rate(len(toward_non_copies), len(non_copies)),
            "mean_distance_change_of_feasible_non_copies": _mean(hamming(g.parsed, ga_start) - hamming(g.prompt, ga_start) for g in non_copies),
            "outputs_equal_to_the_ga_start": sum(tuple(g.parsed) == tuple(ga_start) for g in parsed),
        },
        "input_dependence": {
            "mean_hamming_to_own_input": _mean(own),
            "mean_hamming_to_other_inputs": _mean(statistics.fmean(o) for o in others if o),
            "own_input_nearest": nearest_own, "own_input_nearest_rate_of_parsed": _rate(nearest_own, len(parsed)),
            "own_input_nearest_rate_of_attempts": _rate(nearest_own, n),
        },
    }


def per_prompt_values(generations: Sequence[Generation], prompt_ids: Sequence[int], ga_start: Sequence[int],
                      prompt_sequences: Mapping[int, Sequence[int]]) -> dict[str, list[float]]:
    """One value per prompt, in ``prompt_ids`` order, for every quantity the selection rule uses.

    Fractions are of a prompt's attempts (unparseable and infeasible ones stay in the denominator).
    """
    gain = per_prompt_best_gain(generations)
    count = {p: 0 for p in prompt_ids}
    tallies = {name: {p: 0.0 for p in prompt_ids} for name in ("feasible", "parsed", "own", "toward", "positive")}
    non_copies: dict[int, set] = {p: set() for p in prompt_ids}
    for g in generations:
        p = g.prompt_id
        count[p] += 1
        tallies["positive"][p] += positive_improvement(g)
        if g.parsed is None:
            continue
        tallies["parsed"][p] += 1
        tallies["feasible"][p] += g.feasible
        if g.feasible and g.parsed != g.prompt:
            non_copies[p].add(g.parsed)
        others = _other_distances(g, prompt_sequences)
        tallies["own"][p] += not others or hamming(g.parsed, g.prompt) < min(others)
        tallies["toward"][p] += hamming(g.parsed, ga_start) < hamming(g.prompt, ga_start)
    if any(count[p] == 0 for p in prompt_ids):
        raise ValueError("a prompt has no attempt")
    return {
        "best_gain": [gain[p] for p in prompt_ids],
        "improved": [float(gain[p] > 0) for p in prompt_ids],
        "distinct_feasible_non_copies": [float(len(non_copies[p])) for p in prompt_ids],
        "feasible_fraction": [tallies["feasible"][p] / count[p] for p in prompt_ids],
        "parse_fraction": [tallies["parsed"][p] / count[p] for p in prompt_ids],
        "own_input_nearest_fraction": [tallies["own"][p] / count[p] for p in prompt_ids],
        "toward_ga_start_fraction": [tallies["toward"][p] / count[p] for p in prompt_ids],
        "positive_improvement": [tallies["positive"][p] / count[p] for p in prompt_ids],
    }


def average_vectors(vectors: Sequence[Mapping[str, Sequence[float]]]) -> dict[str, list[float]]:
    """Per-prompt values averaged over several runs (temperatures, decoding seeds) of one checkpoint."""
    return {name: [statistics.fmean(column) for column in zip(*(v[name] for v in vectors))] for name in vectors[0]}


def is_viable(non_copies_by_temperature: Mapping[str, float], reference_by_temperature: Mapping[str, float], fraction: float = VIABILITY_FRACTION) -> dict[str, Any]:
    """The screening safeguard: at least ``fraction`` of the reference's distinct feasible non-copies per prompt at one temperature."""
    rows = {t: {"value": non_copies_by_temperature[t], "reference": reference_by_temperature[t], "threshold": fraction * reference_by_temperature[t],
                "met": non_copies_by_temperature[t] >= fraction * reference_by_temperature[t]} for t in reference_by_temperature}
    return {"viable": any(r["met"] for r in rows.values()), "fraction": fraction, "by_temperature": rows}


def _mean_of(candidate: Mapping[str, Any], quantity: str) -> float:
    return statistics.fmean(candidate["vectors"][quantity])


def rank_first_stage(candidates: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Order the checkpoints of the first stage; the first two viable ones are the finalists.

    ``candidates[label]`` holds ``step``, ``learning_rate``, ``viable`` and
    ``vectors`` (per-prompt values averaged over the temperatures).
    """
    def key(label: str):
        c = candidates[label]
        return (-_mean_of(c, PRIMARY), *(-sign * _mean_of(c, q) for q, sign in STAGE1_TIE_BREAKERS), c["step"], c["learning_rate"], label)

    ordered = sorted(candidates, key=key)
    rows, rank = [], 0
    for label in ordered:
        c = candidates[label]
        if c["viable"]:
            rank += 1
        rows.append({"label": label, "step": c["step"], "learning_rate": c["learning_rate"], "viable": bool(c["viable"]),
                     "rank_among_viable": rank if c["viable"] else None, "primary": _mean_of(c, PRIMARY),
                     "tie_breakers": {q: _mean_of(c, q) for q, _ in STAGE1_TIE_BREAKERS}, "finalist": bool(c["viable"] and rank <= 2)})
    return rows


def paired_difference(a: Sequence[float], b: Sequence[float], *, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Bootstrap interval over prompts of mean(a - b), and whether it excludes zero."""
    ci = bootstrap_mean_ci([x - y for x, y in zip(a, b)], resamples=resamples, seed=seed)
    return {**ci, "excludes_zero": bool(ci["low"] > 0 or ci["high"] < 0)}


def select_final(a: Mapping[str, Any], b: Mapping[str, Any], *, resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Choose between two finalists by the rule in the module docstring (3a to 3d).

    Each finalist holds ``label``, ``run``, ``step``, ``learning_rate`` and
    ``vectors`` (per-prompt values averaged over decoding seeds and temperatures).
    Differences are ``a`` minus ``b``.
    """
    comparisons = {q: paired_difference(a["vectors"][q], b["vectors"][q], resamples=resamples, seed=seed) for q in (PRIMARY, *(q for q, _ in SUPPLEMENTARY))}
    means = {x["label"]: {q: statistics.fmean(x["vectors"][q]) for q in comparisons} for x in (a, b)}
    out: dict[str, Any] = {"rule_version": RULE_VERSION, "candidates": [a["label"], b["label"]], "differences_first_minus_second": comparisons, "means": means}

    def decide(winner: Mapping[str, Any], step: str, reason: str) -> dict[str, Any]:
        return {**out, "selected": winner["label"], "decided_by": step, "reason": reason}

    primary = comparisons[PRIMARY]
    if primary["excludes_zero"]:
        return decide(a if primary["mean"] > 0 else b, "3a", "the interval of the difference in the primary metric excludes zero")
    for quantity, sign in SUPPLEMENTARY:
        c = comparisons[quantity]
        if c["excludes_zero"]:
            return decide(a if sign * c["mean"] > 0 else b, "3b", f"the primary metric does not separate them; the interval of the difference in '{quantity}' excludes zero")
    pa, pb = means[a["label"]][PRIMARY], means[b["label"]][PRIMARY]
    if a["run"] == b["run"] and a["step"] != b["step"]:
        earlier, later = (a, b) if a["step"] < b["step"] else (b, a)
        if means[later["label"]][COLLAPSE] > means[earlier["label"]][COLLAPSE]:
            return decide(earlier, "3c", "no criterion separates them and the later checkpoint of the run moves toward the GA start more often: the earlier one")
        higher = earlier if means[earlier["label"]][PRIMARY] >= means[later["label"]][PRIMARY] else later
        return decide(higher, "3c", "no criterion separates them and the later checkpoint does not move toward the GA start more often: the higher primary metric")
    if pa != pb:
        return decide(a if pa > pb else b, "3d", "no criterion separates them; checkpoints of different runs: the higher primary metric")
    less_trained = min((a, b), key=lambda x: (x["step"], x["learning_rate"], x["label"]))
    return decide(less_trained, "3d", "no criterion separates them and the primary metric is equal: the smaller step, then the smaller learning rate")
