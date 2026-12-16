"""Likelihood-guided multi-step refinement of seed sequences, without oracle feedback.

Adapts the algorithm of ``run_iterative_generation`` in the authors' code
(prescient-design/llome, commit c15ef89; see THIRD_PARTY_NOTICES.md) and the
paper's Algorithm 3. For every decoding mode (greedy, or sampling at one
temperature) and every seed there is one *trajectory*, which starts at the
seed. At each of ``depth`` steps, for every trajectory of the mode:

1. generate ``samples`` candidates from the trajectory's current parent;
2. cut each at the first ``]`` and parse it (``sft.parsing``);
3. record every candidate as an occurrence; the parseable ones form the pool;
4. compute ``log pi(y | parent)`` of every parseable candidate under the
   untempered model, and divide by its number of completion tokens;
5. choose the next parent by the *continuation rule* (below). If nothing
   parsed, the parent stays.

Continuation rules (``RefinementSettings.continuation``):

``max_likelihood`` (the default, and the rule of the B3 design)
    The parseable candidate with the highest normalized likelihood becomes the
    next parent (the first of equals). A candidate that copies its parent is a
    candidate like any other: it can become the next parent, which then does
    not change, and the trajectory goes on.
``max_noncopy_likelihood`` (an adaptation, not in the paper or the authors' code)
    The parseable candidate with the highest normalized likelihood *among
    those that differ from the current parent* becomes the next parent. If
    every parseable candidate is a copy of the parent, the parent stays. The
    comparison is with the current parent only: a trajectory may return to a
    sequence it left earlier (counted as a revisit).
``restart_from_seed`` (a control, not a refinement)
    The parent never advances: every step generates from the original seed
    again, with that step's decoding seed. It spends the same generation
    allowance on one-step sampling, which separates the value of refining a
    trajectory from the value of generating more candidates. Likelihoods are
    still computed, because the candidate pool keeps one per sequence.

Under every rule all parseable candidates stay in the pool, the likelihood is
that of the untempered model, and the generation schedule is the same.

**No oracle.** This module does not import the oracle and ``refine`` receives
no oracle object: only syntax, length, the range of values and the model's own
likelihood decide anything. A parseable sequence that is in fact infeasible can
become a parent, because nothing here knows. Occurrence records carry no
fitness and no feasibility. Scoring happens afterwards, on the sequences
``candidate_selection`` picks, in ``acquisition``.

Differences from the authors' code: it scores every parseable output with the
test function as it is generated; it picks the next parent among *all* outputs
of the trajectory so far, each conditioned on a different parent, by the mean
of the temperature-scaled token scores; and its seeds may repeat. Here the
ranking is over the current step only, with the model's own (temperature 1)
likelihood conditioned on the current parent.

The model is reached through a *backend* with two methods (``backend.ModelBackend``
is the real one; tests use stand-ins):

``generate(parents, *, temperature, samples, seed) -> (texts, seconds)``
    ``samples`` raw continuations for each parent sequence, in order.
    ``temperature`` is ``None`` for greedy decoding.
``score(parents, candidates) -> (logps, lengths, seconds)``
    ``log pi(candidate | parent)`` of the canonical text of each candidate
    (``json.dumps`` of the sequence, what ``data.sft_pairs.format_completion``
    writes) and its number of completion tokens.

The canonical text is rescored, not the generated token ids: a parseable
generation and its canonical text are the same sequence, and almost always the
same string, but the canonical form is what training uses and it makes the
value a function of (parent, sequence) alone.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..sft.parsing import parse_generation

TEXT_SCOPES = ("unparsed", "all", "none")
#: How a trajectory's next parent is chosen; see the module docstring.
CONTINUATIONS = ("max_likelihood", "max_noncopy_likelihood", "restart_from_seed")


@dataclass(frozen=True)
class DecodingMode:
    """One way of generating: greedy (``temperature`` is ``None``, one sample) or sampling."""

    name: str
    temperature: "float | None"
    samples: int

    def __post_init__(self) -> None:
        if isinstance(self.samples, bool) or not isinstance(self.samples, int) or self.samples < 1:
            raise ValueError(f"samples must be a positive integer, got {self.samples!r}")
        if self.temperature is None:
            if self.samples != 1:
                raise ValueError("greedy decoding gives one candidate; set samples to 1")
        elif not (isinstance(self.temperature, (int, float)) and not isinstance(self.temperature, bool) and 0 < self.temperature < float("inf")):
            raise ValueError(f"temperature must be positive and finite, or None for greedy, got {self.temperature!r}")

    @property
    def greedy(self) -> bool:
        return self.temperature is None


@dataclass(frozen=True)
class RefinementSettings:
    depth: int
    modes: tuple[DecodingMode, ...]
    length: int = 32  # of a sequence
    num_states: int = 32
    keep_text: str = "unparsed"  # which raw generations are stored with their occurrence
    continuation: str = "max_likelihood"  # one of CONTINUATIONS

    def __post_init__(self) -> None:
        if self.continuation not in CONTINUATIONS:
            raise ValueError(f"continuation must be one of {CONTINUATIONS}, got {self.continuation!r}")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError(f"depth must be a positive integer, got {self.depth!r}")
        if not self.modes or len({m.name for m in self.modes}) != len(self.modes):
            raise ValueError("at least one decoding mode is needed, and their names must differ")
        if self.keep_text not in TEXT_SCOPES:
            raise ValueError(f"keep_text must be one of {TEXT_SCOPES}")

    def attempts(self, seeds: int) -> dict[str, int]:
        """Scheduled generation attempts, by mode and in total."""
        out = {m.name: seeds * self.depth * m.samples for m in self.modes}
        out["total"] = sum(out.values())
        return out

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "modes": [asdict(m) for m in self.modes]}


class Backend(Protocol):
    def generate(self, parents: Sequence[Sequence[int]], *, temperature: "float | None", samples: int, seed: int) -> "tuple[list[list[str]], float]": ...

    def score(self, parents: Sequence[Sequence[int]], candidates: Sequence[Sequence[int]]) -> "tuple[Sequence[float], Sequence[int], float]": ...


@dataclass
class RefinementResult:
    occurrences: list[dict[str, Any]]  # one per generation attempt, in the order generated
    trajectories: list[dict[str, Any]]  # one per (mode, seed): the parent after every step
    steps: list[dict[str, Any]]  # diagnostics per (mode, depth)
    attempts: int
    generation_seconds: float
    rescoring_seconds: float

    def parsed(self) -> list[dict[str, Any]]:
        return [o for o in self.occurrences if o["parsed"]]


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(x != y for x, y in zip(a, b))


def _key(sequence: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(s) for s in sequence)


def refine(seeds: Sequence[Sequence[int]], settings: RefinementSettings, backend: Backend, decoding_seed: Callable[[int, int], int], *,
           context: "Mapping[str, Any] | None" = None) -> RefinementResult:
    """Run every trajectory for ``settings.depth`` steps. See the module docstring.

    ``seeds`` are the starting sequences; they must be distinct.
    ``decoding_seed(mode_index, depth)`` gives the seed of one generation call
    (depth counts from 1); greedy calls receive it too and ignore it.
    ``context`` (for example the round and the checkpoint's identity) is copied
    into every occurrence record.

    Raises ``ValueError`` for malformed seeds and ``RuntimeError`` if the
    backend does not return exactly the requested candidates or likelihoods.
    """
    seeds = [_key(s) for s in seeds]
    if not seeds:
        raise ValueError("no seed sequences")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed sequences must be distinct")
    for s in seeds:
        if len(s) != settings.length or not all(0 <= v < settings.num_states for v in s):
            raise ValueError("a seed is not a sequence of this benchmark")
    context = dict(context or {})
    n = len(seeds)
    occurrences: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()  # distinct parseable outputs so far, over all modes
    generation_seconds = rescoring_seconds = 0.0

    for m, mode in enumerate(settings.modes):
        parents = list(seeds)
        paths = [[list(s)] for s in seeds]
        for depth in range(1, settings.depth + 1):
            seed = int(decoding_seed(m, depth))
            texts, seconds = backend.generate(parents, temperature=mode.temperature, samples=mode.samples, seed=seed)
            generation_seconds += seconds
            if len(texts) != n or any(len(group) != mode.samples or not all(isinstance(t, str) for t in group) for group in texts):
                raise RuntimeError(f"mode {mode.name}, depth {depth}: the backend did not return {mode.samples} texts for each of {n} parents")

            first = len(occurrences)
            for j, group in enumerate(texts):
                for c, text in enumerate(group):
                    sequence = parse_generation(text, settings.length, settings.num_states)
                    keep = settings.keep_text == "all" or (settings.keep_text == "unparsed" and sequence is None)
                    occurrences.append({
                        **context,
                        "trajectory": m * n + j, "mode": mode.name, "temperature": mode.temperature, "seed_index": j, "depth": depth, "candidate": c,
                        "decoding_seed": seed, "seed_sequence": list(seeds[j]), "parent": list(parents[j]),
                        "parsed": sequence is not None, "sequence": sequence, "text": text if keep else None,
                        "logp": None, "completion_tokens": None, "normalized_logp": None,
                        "copy_of_parent": sequence is not None and _key(sequence) == parents[j],
                        "hamming_to_parent": hamming(sequence, parents[j]) if sequence is not None else None,
                        "hamming_to_seed": hamming(sequence, seeds[j]) if sequence is not None else None,
                        "selected_as_parent": False,
                    })
            step = occurrences[first:]
            valid = [o for o in step if o["parsed"]]

            # Likelihood of every parseable candidate, conditioned on the parent it was generated from.
            if valid:
                logps, lengths, seconds = backend.score([o["parent"] for o in valid], [o["sequence"] for o in valid])
                rescoring_seconds += seconds
                if len(logps) != len(valid) or len(lengths) != len(valid):
                    raise RuntimeError(f"mode {mode.name}, depth {depth}: the backend returned {len(logps)} likelihoods for {len(valid)} candidates")
                for o, lp, length in zip(valid, logps, lengths):
                    lp, length = float(lp), int(length)
                    if length < 1 or lp != lp or lp in (float("inf"), float("-inf")):
                        raise RuntimeError("the backend returned a likelihood that is not finite, or a completion without tokens")
                    o["logp"], o["completion_tokens"], o["normalized_logp"] = lp, length, lp / length

            # The next parent, by the continuation rule; nothing parseable (or nothing eligible) keeps the parent.
            unchanged = without_candidates = only_copies = revisits = 0
            new_distinct = 0
            for o in valid:
                key = _key(o["sequence"])
                if key not in seen:
                    seen.add(key)
                    new_distinct += 1
            for j in range(n):
                mine = [o for o in step[j * mode.samples : (j + 1) * mode.samples] if o["parsed"]]
                if settings.continuation == "max_likelihood":
                    eligible = mine
                elif settings.continuation == "max_noncopy_likelihood":
                    eligible = [o for o in mine if not o["copy_of_parent"]]
                else:  # restart_from_seed: the parent never advances
                    eligible = []
                if not mine:
                    without_candidates += 1
                elif not eligible and settings.continuation == "max_noncopy_likelihood":
                    only_copies += 1
                if not eligible:
                    unchanged += 1
                else:
                    best = max(eligible, key=lambda o: o["normalized_logp"])  # max keeps the first of equals
                    best["selected_as_parent"] = True
                    chosen = _key(best["sequence"])
                    if chosen == parents[j]:
                        unchanged += 1
                    elif list(chosen) in paths[j]:
                        revisits += 1  # back at a sequence this trajectory left earlier
                    parents[j] = chosen
                paths[j].append(list(parents[j]))

            chosen_logps = [o["normalized_logp"] for o in valid if o["selected_as_parent"]]
            parent_distances = [hamming(parents[j], seeds[j]) for j in range(n)]
            steps.append({
                "mode": mode.name, "temperature": mode.temperature, "depth": depth, "decoding_seed": seed,
                "generation_attempts": len(step), "parsed": len(valid), "parse_rate": len(valid) / len(step),
                "distinct_outputs": len({_key(o["sequence"]) for o in valid}), "new_distinct_outputs": new_distinct,
                "copies_of_parent": sum(o["copy_of_parent"] for o in valid), "copy_rate": sum(o["copy_of_parent"] for o in valid) / len(step),
                "mean_hamming_to_parent": statistics.fmean(o["hamming_to_parent"] for o in valid) if valid else None,
                "mean_hamming_to_seed": statistics.fmean(o["hamming_to_seed"] for o in valid) if valid else None,
                "mean_normalized_logp": statistics.fmean(o["normalized_logp"] for o in valid) if valid else None,
                "mean_parent_normalized_logp": statistics.fmean(chosen_logps) if chosen_logps else None,
                "trajectories_without_parseable_output": without_candidates, "trajectories_with_unchanged_parent": unchanged,
                "mean_parent_hamming_to_seed": statistics.fmean(parent_distances),
                "continuation": settings.continuation, "trajectories_that_changed_parent": n - unchanged,
                "trajectories_with_only_copies": only_copies,  # max_noncopy_likelihood: parseable outputs, none different from the parent
                "trajectories_that_revisited_a_parent": revisits, "distinct_parents": len(set(parents)),
                "max_parent_hamming_to_seed": max(parent_distances),
            })
        trajectories += [{"trajectory": m * n + j, "mode": mode.name, "seed_index": j, "path": paths[j],
                          "changed_from_seed": paths[j][-1] != paths[j][0], "continuation": settings.continuation} for j in range(n)]

    scheduled = settings.attempts(n)["total"]
    if len(occurrences) != scheduled:
        raise RuntimeError(f"{len(occurrences)} generation attempts were made, {scheduled} were scheduled")
    return RefinementResult(occurrences=occurrences, trajectories=trajectories, steps=steps, attempts=len(occurrences),
                            generation_seconds=generation_seconds, rescoring_seconds=rescoring_seconds)
