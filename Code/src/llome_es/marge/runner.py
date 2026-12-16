"""The iterative MargE baseline: rounds of oracle-free search, deferred scoring, pair construction and one MargE epoch.

A round, with the adapter as the previous round left it (the SFT adapter in
round 1):

1. **Seeds.** The fittest distinct feasible sequences of the latest scored
   dataset, topped up from the cumulative archive (``search.select_seeds``).
   Before round 1 the latest dataset is the initial GA archive.
2. **Refinement.** ``search.refine`` from the seeds with the current adapter:
   every decoding mode, ``depth`` steps, the configured continuation rule. No
   oracle object is passed.
3. **Selection.** The distinct parseable pool, and up to ``candidates`` of it
   (``search.select_candidates``). No oracle.
4. **Acquisition.** The selected sequences, and nothing else, go to the run's
   oracle in one call (``search.acquire``). They are the round's scored
   dataset, cache hits included.
5. **Pairs.** ``pairs.round_pairs`` on that dataset only. No oracle.
6. **Training.** One MargE epoch on the pairs (``trainer.train_round``): the
   reference is the adapter that generated the round's candidates, cached on
   the training schedule; a new AdamW. Fewer than two pairs: no training, the
   adapter is kept and the round says so.
7. The scored dataset is committed to the archive and becomes the latest
   dataset; the adapter is saved.

The first round generates with the SFT adapter; no MargE epoch is run on the
GA pairs first. The last round ends after training: its adapter has not
generated anything.

**Seeds.** Everything random derives from one master seed through independent
substreams (``derive_seed``), one per purpose and round: tie-breaking among
equally fit seeds, decoding (one seed per mode and depth), candidate
selection, tie-breaking and the infeasible cap in the pair construction, and
the training batch schedule.

**Checkpoint and resume.** A round's stages write their outputs into the
round's folder and are then recorded in its ``progress.json``; a completed
round is recorded in ``run.json`` and its adapter is saved. On resume the
archive is rebuilt from the completed rounds' scored datasets, the adapter of
the last completed round is loaded and its digest checked, and an interrupted
round continues after its last recorded stage: recorded stages are read back,
never repeated, so the oracle is not asked twice and a round's new evaluations
are counted once. Training is not resumable inside an epoch; it restarts from
the round's starting adapter. If the ledger holds evaluations that neither a
completed round nor a recorded acquisition accounts for (an interruption
between the oracle call and its record), the run stops with an error instead
of guessing.

**Extending a finished run** (``extend_run``). A run that finished its rounds
is continued for more by forking it: its ledger, round folders and saved
adapters are copied into new folders (every copy verified, the parent never
written), its record is rewritten with the longer horizon, and the fork is
then resumed like any run. Nothing but the number of rounds may differ from
the parent's settings. Because a round's seeds depend on the master seed, the
purpose and the round only, and a round starts from files (the archive, the
latest scored dataset, the saved adapter), the extended run is the run the
longer horizon would have given from the start (tested on the miniature
model). The oracle count continues on the parent's ledger, so a cap is
measured from the first round.

**The frozen-adapter control** (``mode="frozen"``). The same rounds with the
same seeds, search, selection, acquisition and archive, and no training: the
adapter is the initial one in every round. It separates what the search finds
because the archive and the seeds move from what it finds because the adapter
was trained. The pairs of each scored dataset are still built and recorded
(they are what a MargE round would have trained on), but no optimizer exists,
nothing is saved, and the round stops with an error if the adapter's digest
is not the initial one before generation, after generation and at its end, or
if any parameter of the model differs from its value at the start.
With the same master seed the two arms use the same substreams, so their
first round, which generates with the same adapter from the same seeds, is
the same round.

**Search variants** (docs/DIVERSITY_HYBRID.md). Three settings change the
search and leave the rest of a round as it is; their defaults are the original
search, whose records and ledger fingerprints do not mention them.

- ``seed_policy`` (``search.seeds.SEED_POLICIES``): ``latest_fitness`` (the
  original), ``cumulative_fitness`` or ``cumulative_diverse`` (fitness tiers of
  the whole cumulative archive, farthest-point selection in the tier that
  does not fit). The cumulative archive is used for the seeds only: pairs are
  still built from the round's scored dataset.
- *Channels* (``llm_candidates`` set): the round's acquisition list is built by
  ``search.channels.select_by_channel``: the first ``llm_candidates`` of the
  model's pool in priority order, ``single_mutations`` and
  ``double_mutations`` uniform substitutions of the round's seeds, backfill as
  described there, and one seeded evaluation order for the whole list. All
  selected sequences, whatever their channel, are scored in one call and form
  the round's scored dataset, from which the pairs are built by the unchanged
  rule. Every mutation proposal is kept in ``mutations.jsonl``.
- ``stop_at_fitness``: the run ends after the round in which the best known
  fitness reaches this value (the round is completed; nothing is scored after
  it).

The new random streams (``SEARCH_STREAMS``) are derived like the others, one
per purpose and round, so a channel's draws do not move the decoding seeds or
each other.

The model is reached through a *handle* (``LoraModel`` is the real one; tests
use stand-ins): ``backend`` (generation and likelihood, for ``refine``),
``digest()``, ``train(records, rewards, config, log)``, ``save(folder)``,
``load(folder)``, ``change_from_start()`` and, optionally, ``memory()``,
``freeze()`` (called once in the frozen mode: ``train`` and ``load`` refuse
from then on), ``frozen_intact()`` (has any parameter changed since) and
``source_intact()`` (is the adapter file the handle was built from unchanged
on disk).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..data.sft_pairs import PairConfig
from ..search import (ACQUISITION_VERSION, CHANNELS, CONTINUATIONS, DIVERSE_SELECTOR_VERSION, MUTATION_VERSION, SEED_POLICIES, SELECTION_METHODS, Allowances, DecodingMode,
                      RefinementSettings, Selection, acquire, choose_seeds, refine, select_by_channel, select_candidates, select_seeds)
from .archive import ScoredArchive
from .pairs import round_pairs
from .trainer import MargeTrainConfig

#: Substreams of the master seed. The position in this tuple is part of the derivation: never reorder, only append.
SEED_STREAMS = ("seed_selection", "decoding", "candidate_selection", "pair_ties", "pair_filter", "training")
#: Substreams of the search variants, numbered after the ones above: tie-breaking of the diverse seed selection, the two mutation channels, the evaluation order of an
#: acquisition list. Never reorder, only append. A run that does not use one does not list it in its seed schedule.
SEARCH_STREAMS = ("diverse_seed_selection", "mutation_single", "mutation_double", "evaluation_order")
#: The stages of a round, in order. Each is recorded in the round's progress file when its outputs are on disk.
STAGES = ("seeds", "refinement", "selection", "acquisition", "pairs", "training")
#: What a run does with its adapter: ``marge`` trains it every round; ``frozen`` never changes it (the control arm).
MODES = ("marge", "frozen")
PROVENANCE = ("normalized_logp", "pool_occurrences", "seed_indices", "modes", "min_depth")
#: What a scored row of a run with proposal channels carries besides: the channel that acquired it, whether in its allowance or as backfill, and the other channels that produced it.
CHANNEL_PROVENANCE = ("channel", "slot", "mutation_distance", "also_generated_by")


def provenance_of(row: Mapping[str, Any]) -> dict[str, Any]:
    """What the archive keeps of a scored row besides its label."""
    return {**{k: row[k] for k in PROVENANCE}, **{k: row[k] for k in CHANNEL_PROVENANCE if k in row}}


class Stopped(Exception):
    """Raised by ``run`` when it reaches the point it was asked to stop at (``stop_after``). The files on disk are those of an interrupted run."""


def derive_seed(master_seed: int, stream: str, round: int, index: int = 0) -> int:
    """The seed of one substream: a function of ``(master_seed, stream, round, index)`` only (``numpy.random.SeedSequence`` with a spawn key)."""
    return int(np.random.SeedSequence(entropy=master_seed, spawn_key=((SEED_STREAMS + SEARCH_STREAMS).index(stream), round, index)).generate_state(1)[0])


@dataclass(frozen=True)
class MargeRunSettings:
    """The fixed hyperparameters of a run. Nothing here changes between rounds."""

    rounds: int
    seeds: int  # starting sequences per round
    depth: int
    samples: int  # candidates per stochastic step
    temperatures: tuple[float, ...]
    greedy: bool  # one greedy trajectory per seed next to the stochastic ones
    continuation: str
    candidates: int  # selected for scoring per round, at most
    selection_method: str
    likelihood_quantile: "float | None"
    max_distance: float
    n_neighbors: int
    max_proportion_infeasible: float
    learning_rate: float
    lambda_reg: float
    alpha: float
    batch_size: int  # the normalization batch
    weight_decay: float
    max_grad_norm: float
    decomposition_every: "int | None"
    master_seed: int
    max_new_tokens: int = 80
    batch_prompts: int = 64
    score_batch: int = 64
    mode: str = "marge"  # one of MODES
    # ---- search variants; the defaults are the original search
    seed_policy: str = "latest_fitness"  # one of search.seeds.SEED_POLICIES
    llm_candidates: "int | None" = None  # None: the original selection. Otherwise the model's allowance of the round's acquisition list (proposal channels)
    single_mutations: int = 0  # uniform single substitutions of the seeds in the acquisition list
    double_mutations: int = 0
    num_states: "int | None" = None  # states of a position; needed by a mutation channel
    mutation_attempts_per_slot: int = 100  # proposals a mutation channel may make per sequence it is to select
    stop_at_fitness: "float | None" = None  # the run ends after the round in which the best known fitness reaches this

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.seed_policy not in SEED_POLICIES:
            raise ValueError(f"seed_policy must be one of {SEED_POLICIES}, got {self.seed_policy!r}")
        if self.llm_candidates is None:
            if self.single_mutations or self.double_mutations:
                raise ValueError("mutation channels need llm_candidates: the model's share of the acquisition list")
        else:
            allowances = self.allowances()  # validates the three allowances
            if allowances.total != self.candidates:
                raise ValueError(f"the channels' allowances add up to {allowances.total}, the round selects {self.candidates}")
            if self.selection_method != "priority" or self.likelihood_quantile is not None:
                raise ValueError("proposal channels take the model's candidates in priority order, without a likelihood filter")
            if allowances.mutations and (isinstance(self.num_states, bool) or not isinstance(self.num_states, int) or self.num_states < 2):
                raise ValueError("a mutation channel needs num_states, the number of states of a position")
        if self.stop_at_fitness is not None and not (isinstance(self.stop_at_fitness, (int, float)) and not isinstance(self.stop_at_fitness, bool) and self.stop_at_fitness > 0):
            raise ValueError("stop_at_fitness must be a positive number or None")
        for name in ("rounds", "seeds", "depth", "samples", "candidates", "n_neighbors", "batch_size", "max_new_tokens", "batch_prompts", "score_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {self.master_seed!r}")
        if self.continuation not in CONTINUATIONS or self.selection_method not in SELECTION_METHODS:
            raise ValueError(f"continuation must be one of {CONTINUATIONS} and selection_method one of {SELECTION_METHODS}")
        if not self.temperatures and not self.greedy:
            raise ValueError("at least one decoding mode is needed")
        if len(set(self.temperatures)) != len(self.temperatures):
            raise ValueError("the temperatures must differ")
        self.refinement()  # validates the modes
        self.train_config(1)  # validates the training settings
        self.pair_config(1)
        seeds = list(self.seed_schedule().values())
        if len(set(seeds)) != len(seeds):  # 32-bit seeds: practically never, but two purposes must not share their random numbers
            raise ValueError(f"two substreams of master seed {self.master_seed} have the same seed; use another master seed")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "MargeRunSettings":
        s, sel, p, t = config["search"], config["selection"], config["pairs"], config["training"]
        return cls(rounds=config["rounds"], seeds=s["seeds"], depth=s["depth"], samples=s["samples"], temperatures=tuple(float(x) for x in s["temperatures"]), greedy=s["greedy"],
                   continuation=s["continuation"], candidates=sel["candidates"], selection_method=sel["method"], likelihood_quantile=sel["likelihood_quantile"],
                   max_distance=p["max_distance"], n_neighbors=p["n_neighbors"], max_proportion_infeasible=p["max_proportion_infeasible"],
                   learning_rate=t["learning_rate"], lambda_reg=t["lambda_reg"], alpha=t["alpha"], batch_size=t["batch_size"], weight_decay=t["weight_decay"],
                   max_grad_norm=t["max_grad_norm"], decomposition_every=t["decomposition_every"], master_seed=config["seed"]["master"],
                   max_new_tokens=s["max_new_tokens"], batch_prompts=s["batch_prompts"], score_batch=s["score_batch"], mode=t.get("mode", "marge"), **cls.variant_settings(config))

    @staticmethod
    def variant_settings(config: Mapping[str, Any]) -> dict[str, Any]:
        """The search-variant settings of a configuration: its optional ``seed_selection``, ``acquisition`` and ``stopping`` blocks. Empty for the original search."""
        out: dict[str, Any] = {}
        if "seed_selection" in config:
            out["seed_policy"] = config["seed_selection"]["policy"]
        if "acquisition" in config:
            channels, mutation = config["acquisition"]["channels"], config["acquisition"].get("mutation", {})
            if set(channels) - {"llm", "single_substitution", "double_substitution"}:
                raise ValueError("the channels are llm, single_substitution and double_substitution")
            out.update(llm_candidates=channels["llm"], single_mutations=channels.get("single_substitution", 0), double_mutations=channels.get("double_substitution", 0))
            if "states" in mutation:
                out["num_states"] = mutation["states"]
            if "max_proposal_attempts_per_slot" in mutation:
                out["mutation_attempts_per_slot"] = mutation["max_proposal_attempts_per_slot"]
        if "stopping" in config:
            out["stop_at_fitness"] = config["stopping"]["fitness"]
        return out

    # ---- search

    def modes(self) -> tuple[DecodingMode, ...]:
        greedy = (DecodingMode("greedy", None, 1),) if self.greedy else ()
        return greedy + tuple(DecodingMode(f"T{t:g}", t, self.samples) for t in self.temperatures)

    def refinement(self) -> RefinementSettings:
        return RefinementSettings(depth=self.depth, modes=self.modes(), continuation=self.continuation, keep_text="unparsed")

    def attempts_per_round(self) -> int:
        return self.refinement().attempts(self.seeds)["total"]

    def _slots(self) -> tuple[int, ...]:
        """The decoding-seed slot of each mode: 0 for greedy, 1 + i for the i-th temperature, whether or not greedy is on."""
        return ((0,) if self.greedy else ()) + tuple(1 + i for i in range(len(self.temperatures)))

    def decoding_seed(self, round: int) -> Callable[[int, int], int]:
        slots = self._slots()
        return lambda mode_index, depth: derive_seed(self.master_seed, "decoding", round, 100 * slots[mode_index] + depth)

    # ---- seeds, pairs, training

    def seed(self, stream: str, round: int) -> int:
        if stream not in SEED_STREAMS + SEARCH_STREAMS or stream == "decoding":
            raise ValueError(f"unknown seed stream {stream!r}")
        return derive_seed(self.master_seed, stream, round)

    # ---- search variants

    @property
    def channelled(self) -> bool:
        """Does the round build its acquisition list from proposal channels (``search.channels``)?"""
        return self.llm_candidates is not None

    def allowances(self) -> Allowances:
        return Allowances(llm=self.llm_candidates, single=self.single_mutations, double=self.double_mutations, attempts_per_slot=self.mutation_attempts_per_slot)

    def search_streams(self) -> tuple[str, ...]:
        """The streams of ``SEARCH_STREAMS`` this run draws from."""
        used = (("diverse_seed_selection",) if self.seed_policy == "cumulative_diverse" else ()) + \
            (("mutation_single", "mutation_double") if self.channelled and self.allowances().mutations else ()) + (("evaluation_order",) if self.channelled else ())
        return tuple(s for s in SEARCH_STREAMS if s in used)

    def seed_selection_seed(self, round: int) -> int:
        """The seed of the round's seed selection: the diverse policy has a stream of its own, the two fitness policies share the original one."""
        return self.seed("diverse_seed_selection" if self.seed_policy == "cumulative_diverse" else "seed_selection", round)

    def variant(self) -> "dict[str, Any] | None":
        """The implementation versions a run with a search variant records; ``None`` for the original search."""
        if self.seed_policy == "latest_fitness" and not self.channelled and self.stop_at_fitness is None:
            return None
        return {"seed_policy": self.seed_policy, "seed_selector_version": DIVERSE_SELECTOR_VERSION if self.seed_policy == "cumulative_diverse" else None,
                "acquisition_version": ACQUISITION_VERSION if self.channelled else None,
                "mutation_version": MUTATION_VERSION if self.channelled and self.allowances().mutations else None,
                "channels": self.allowances().to_dict() if self.channelled else None, "stop_at_fitness": self.stop_at_fitness}

    def seed_schedule(self) -> dict[tuple, int]:
        """Every seed the run uses, by ``(stream, round, index)``."""
        streams = [s for s in SEED_STREAMS if s != "decoding"] + list(self.search_streams())
        out = {(stream, t, 0): derive_seed(self.master_seed, stream, t) for t in range(1, self.rounds + 1) for stream in streams}
        for t in range(1, self.rounds + 1):
            fn = self.decoding_seed(t)
            out.update({("decoding", t, 100 * slot + depth): fn(m, depth) for m, slot in enumerate(self._slots()) for depth in range(1, self.depth + 1)})
        return out

    def pair_config(self, round: int) -> PairConfig:
        return PairConfig(max_distance=self.max_distance, n_neighbors=self.n_neighbors, max_proportion_infeasible=self.max_proportion_infeasible,
                          tie_seed=derive_seed(self.master_seed, "pair_ties", round), filter_seed=derive_seed(self.master_seed, "pair_filter", round))

    def train_config(self, round: int) -> MargeTrainConfig:
        return MargeTrainConfig(learning_rate=self.learning_rate, objective="marge", rewards="true", alpha=self.alpha, lambda_reg=self.lambda_reg, batch_size=self.batch_size,
                                weight_decay=self.weight_decay, max_grad_norm=self.max_grad_norm, epochs=1, seed=derive_seed(self.master_seed, "training", round),
                                decomposition_every=self.decomposition_every)

    @property
    def frozen(self) -> bool:
        return self.mode == "frozen"

    def to_dict(self) -> dict[str, Any]:
        out = {**asdict(self), "temperatures": list(self.temperatures)}
        if self.mode == "marge":  # the default is left out, so that the records and ledger fingerprints of runs made before the mode existed stay valid
            del out["mode"]
        for name, default in (("seed_policy", "latest_fitness"), ("llm_candidates", None), ("single_mutations", 0), ("double_mutations", 0), ("num_states", None),
                              ("mutation_attempts_per_slot", 100), ("stop_at_fitness", None)):  # the same for the search variants
            if out[name] == default:
                del out[name]
        return out


# ---------------------------------------------------------------- files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, text: str) -> None:
    """Write through a temporary file and a rename, so an interruption leaves the old file or the new one, never half of one."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path: Path, value: Any) -> None:
    _write(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    _write(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def round_folder(out_dir: Path, round: int) -> Path:
    return out_dir / f"round_{round:02d}"


# ---------------------------------------------------------------- a round


def _summary(values: Sequence[float]) -> "dict[str, float] | None":
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)} if values else None


def _memory(handle) -> "float | None":
    fn = getattr(handle, "memory", None)
    return fn() if fn is not None else None


def channel_accounting(rows: Sequence[Mapping[str, Any]], info: Mapping[str, Any], generation_attempts: int, distinct_pool: int, incumbent: float,
                       seed_fitness: Sequence[float]) -> dict[str, Any]:
    """What each proposal channel of a round was given and what it acquired. ``incumbent`` is the best fitness known when the round began.

    A sequence counts for the channel that acquired it. ``frontier_yield`` is
    its new sequences above the incumbent per new oracle evaluation, measured
    against the incumbent at the start of the round, so that it does not
    depend on the order of evaluation within the round.
    """
    out = {}
    for channel in CHANNELS:
        mine = [r for r in rows if r["channel"] == channel]
        new = [r for r in mine if r["label"] == "new"]
        feasible = [r for r in new if r["feasible"]]
        above = sum(r["raw_score"] > incumbent for r in feasible)
        spec = info[channel]
        out[channel] = {
            "allowance": spec["allowance"], "proposal_attempts": generation_attempts if channel == "llm" else spec["proposal_attempts"],
            "distinct_candidates": distinct_pool if channel == "llm" else spec["selected"], "selected": len(mine), "selected_as_backfill": sum(r["slot"] == "backfill" for r in mine),
            "shortfall": spec["shortfall"], "new_oracle_evaluations": len(new), "cache_hits": len(mine) - len(new), "new_feasible": len(feasible),
            "feasible_rate_of_new": len(feasible) / len(new) if new else None, "mean_fitness_of_new_feasible": statistics.fmean(r["raw_score"] for r in feasible) if feasible else None,
            "new_improving_on_a_seed_they_came_from": sum(any(r["raw_score"] > seed_fitness[j] for j in r["seed_indices"]) for r in feasible),
            "new_above_the_incumbent": above, "new_at_the_incumbent": sum(r["raw_score"] == incumbent for r in feasible),
            "best_new_fitness": max((r["raw_score"] for r in feasible), default=None), "frontier_yield": above / len(new) if new else None,
            "also_generated_by_another_channel": sum(bool(r["also_generated_by"]) for r in mine),
        }
    return out


def run_round(t: int, settings: MargeRunSettings, handle, oracle, archive: ScoredArchive, out_dir: Path, checkpoint_dir: Path, *, accounted_unique: int,
              initial_adapter: str, log: Callable[[str], None] = print, stop_after: "tuple[int, str | None] | None" = None,
              guard: "Callable[[], None] | None" = None) -> dict[str, Any]:
    """Run round ``t``, or what is left of it, and commit it to the archive. Returns the round's record.

    ``accounted_unique`` is the number of new oracle evaluations the completed
    rounds made; the oracle must hold exactly those (plus this round's, if its
    acquisition is recorded). ``initial_adapter`` is the digest of the adapter
    the run started from: round 1 must generate with it. ``guard``, if given,
    is called before the round's oracle call and raises if the run must not go
    on (the run script uses it to stop if a file outside the run's inputs was
    opened).
    """
    folder = round_folder(out_dir, t)
    folder.mkdir(parents=True, exist_ok=True)
    progress_path = folder / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {"round": t, "stages": {}}
    if progress["round"] != t or any(s not in STAGES for s in progress["stages"]):
        raise RuntimeError(f"{progress_path} does not belong to round {t}")
    resumed_stages = list(progress["stages"])

    def done(stage: str) -> bool:
        return stage in progress["stages"]

    def mark(stage: str, info: Mapping[str, Any]) -> None:
        progress["stages"][stage] = dict(info)
        write_json(progress_path, progress)
        if stop_after == (t, stage):
            raise Stopped(f"stopped after stage {stage} of round {t}, as requested")

    def unique() -> int:
        return oracle.counters()["oracle_calls_unique"]

    generation_adapter = handle.digest()
    if settings.frozen and generation_adapter != initial_adapter:
        raise RuntimeError(f"round {t}: the frozen arm's adapter is not the initial adapter")
    incumbent_before = archive.best().fitness
    archive_before = len(archive)

    # 1. Seeds: from labels that already exist.
    if done("seeds"):
        saved = json.loads((folder / "seeds.json").read_text(encoding="utf-8"))
        seeds, seed_info = [tuple(s) for s in saved["seeds"]], saved["info"]
    else:
        before = oracle.counters()
        if settings.seed_policy == "latest_fitness":
            seeds, seed_info = select_seeds(archive.pool_feasible(), archive.feasible(), settings.seeds, settings.seed("seed_selection", t))
        else:
            seeds, seed_info = choose_seeds(settings.seed_policy, archive.pool_feasible(), archive.feasible(), settings.seeds, settings.seed_selection_seed(t))
        if oracle.counters() != before:
            raise RuntimeError("the oracle was used during seed selection")
        write_json(folder / "seeds.json", {"round": t, "seeds": [list(s) for s in seeds], "info": seed_info})
        mark("seeds", {"sha256": _sha256(folder / "seeds.json")})
    seed_fitness = seed_info["fitness"]

    # 2. Refinement: generation and likelihoods only. The oracle is not passed, and its counters must not move.
    if done("refinement"):
        info = progress["stages"]["refinement"]
        if info["generation_adapter"] != generation_adapter or _sha256(folder / "occurrences.jsonl") != info["occurrences_sha256"]:
            raise RuntimeError(f"round {t}: the saved candidates were not generated by the adapter in memory, or their file changed")
        occurrences = read_jsonl(folder / "occurrences.jsonl")
        refinement = json.loads((folder / "refinement.json").read_text(encoding="utf-8"))
    else:
        before = oracle.counters()
        result = refine(seeds, settings.refinement(), handle.backend, settings.decoding_seed(t), context={"round": t, "checkpoint": generation_adapter[:16]})
        if oracle.counters() != before:
            raise RuntimeError("the oracle was used during refinement")
        if handle.digest() != generation_adapter:
            raise RuntimeError(f"round {t}: generation changed the adapter")
        occurrences = result.occurrences
        refinement = {"round": t, "generation_adapter": generation_adapter, "attempts": result.attempts, "steps": result.steps, "trajectories": result.trajectories,
                      "generation_seconds": result.generation_seconds, "rescoring_seconds": result.rescoring_seconds, "peak_gpu_memory_mib": _memory(handle)}
        write_jsonl(folder / "occurrences.jsonl", occurrences)
        write_json(folder / "refinement.json", refinement)
        mark("refinement", {"generation_adapter": generation_adapter, "occurrences_sha256": _sha256(folder / "occurrences.jsonl")})
    if refinement["attempts"] != settings.attempts_per_round():
        raise RuntimeError(f"round {t}: {refinement['attempts']} generation attempts were made, {settings.attempts_per_round()} are scheduled")

    # 3. Selection: deterministic in the pool and the seed, so it is recomputed and compared with the record.
    before = oracle.counters()
    channel_rows: dict[tuple, dict[str, Any]] = {}
    if settings.channelled:
        # The whole pool in its priority order; the channels take what their allowances and the backfill rules give, and the list gets its own evaluation order.
        ordering = select_candidates(occurrences, max(1, len(occurrences)), settings.seed("candidate_selection", t), method="priority")
        mutations = settings.allowances().mutations
        chosen = select_by_channel(ordering.selected, seeds, settings.allowances(), settings.num_states, single_seed=settings.seed("mutation_single", t) if mutations else None,
                                   double_seed=settings.seed("mutation_double", t) if mutations else None, order_seed=settings.seed("evaluation_order", t))
        channel_rows = {tuple(r["sequence"]): r for r in chosen.rows}
        for entry in ordering.pool:
            entry["selected"] = tuple(entry["sequence"]) in channel_rows
        selection = Selection(selected=chosen.selected, pool=ordering.pool,
                              info={**ordering.info, "requested": settings.candidates, "selected": len(chosen.selected),
                                    "all_eligible_selected": len(ordering.pool) <= settings.llm_candidates, "channels": chosen.info})
    else:
        selection = select_candidates(occurrences, settings.candidates, settings.seed("candidate_selection", t), likelihood_quantile=settings.likelihood_quantile,
                                      method=settings.selection_method)
    if oracle.counters() != before:
        raise RuntimeError("the oracle was used during candidate selection")
    pool = {tuple(e["sequence"]): e for e in selection.pool}
    selected_digest = hashlib.sha256(json.dumps([list(s) for s in selection.selected]).encode()).hexdigest()
    if done("selection"):
        if progress["stages"]["selection"]["selected_sha256"] != selected_digest:
            raise RuntimeError(f"round {t}: the selection recomputed from the saved candidates is not the recorded one")
    else:
        if settings.channelled:
            write_jsonl(folder / "selected.jsonl", [{"rank": r["evaluation_rank"], **{k: v for k, v in r.items() if k != "evaluation_rank"}} for r in chosen.rows])
            if chosen.proposals:
                write_jsonl(folder / "mutations.jsonl", chosen.proposals)
        else:
            write_jsonl(folder / "selected.jsonl", [{"rank": i, "sequence": list(s)} for i, s in enumerate(selection.selected)])
        mark("selection", {"selected_sha256": selected_digest, **selection.info})

    # 4. Acquisition: the one place where the oracle is used. Recorded at once, and never repeated.
    if done("acquisition"):
        accounting = progress["stages"]["acquisition"]["accounting"]
        rows = read_jsonl(folder / "scored.jsonl")
        if [tuple(r["sequence"]) for r in rows] != selection.selected or _sha256(folder / "scored.jsonl") != progress["stages"]["acquisition"]["sha256"]:
            raise RuntimeError(f"round {t}: the saved scored dataset is not the selection's")
        if unique() != accounted_unique + accounting["new_oracle_evaluations"]:
            raise RuntimeError(f"round {t}: the ledger holds {unique()} evaluations, the completed rounds and this round's recorded acquisition account for "
                               f"{accounted_unique + accounting['new_oracle_evaluations']}")
    else:
        if unique() != accounted_unique:
            raise RuntimeError(f"round {t}: the ledger holds {unique()} evaluations but the completed rounds account for {accounted_unique}. The round was interrupted between its "
                               "oracle call and its record; it cannot be continued without guessing which labels it acquired.")
        if guard is not None:
            guard()
        started = time.perf_counter()
        rows, accounting = acquire(oracle, selection.selected, context={"phase": "marge_round", "round": t})
        oracle_seconds = time.perf_counter() - started
        for row in rows:
            entry = pool.get(tuple(row["sequence"]))
            meta = channel_rows.get(tuple(row["sequence"]))
            if meta is None or meta["channel"] == "llm":
                row.update(parent=occurrences[entry["first_occurrence"]]["parent"], normalized_logp=entry["normalized_logp"], pool_occurrences=entry["occurrences"],
                           seed_indices=entry["seed_indices"], modes=entry["modes"], min_depth=entry["min_depth"])
            else:  # acquired by a mutation channel: its parent is the seed it was drawn from; what the model's pool knows of it, if anything, is kept beside
                row.update(parent=list(seeds[meta["parent_index"]]), normalized_logp=entry["normalized_logp"] if entry else None, pool_occurrences=entry["occurrences"] if entry else 0,
                           seed_indices=[meta["parent_index"]], modes=[], min_depth=None)
                if entry:
                    row["llm_pool"] = {"parent": occurrences[entry["first_occurrence"]]["parent"], "seed_indices": entry["seed_indices"], "modes": entry["modes"],
                                       "min_depth": entry["min_depth"]}
            if meta is not None:
                row.update(channel=meta["channel"], slot=meta["slot"], mutation_distance=meta["mutation_distance"], also_generated_by=meta["also_generated_by"],
                           acquired_in_round=t, in_archive_before_round=row["label"] != "new")
        write_jsonl(folder / "scored.jsonl", rows)
        mark("acquisition", {"accounting": accounting, "sha256": _sha256(folder / "scored.jsonl"), "seconds": oracle_seconds})
    for row in rows:
        archive.stage_scored(round=t, row=row, parent=row["parent"], provenance=provenance_of(row))

    # 5. Pairs: from the round's scored dataset only. Deterministic, so recomputed and compared with the record.
    before = oracle.counters()
    dataset = {tuple(r["sequence"]): r["raw_score"] for r in rows}
    new = [tuple(r["sequence"]) for r in rows if r["label"] == "new"]
    started = time.perf_counter()
    pairs = round_pairs(dataset, settings.pair_config(t), new=new)
    pairs_seconds = time.perf_counter() - started
    pairs_digest = hashlib.sha256(json.dumps([[r["input"], r["target"]] for r in pairs.records]).encode()).hexdigest()
    if done("pairs"):
        if progress["stages"]["pairs"]["pairs_sha256"] != pairs_digest:
            raise RuntimeError(f"round {t}: the pairs recomputed from the saved scored dataset are not the recorded ones")
    else:
        write_jsonl(folder / "pairs.jsonl", pairs.records)
        mark("pairs", {"pairs": len(pairs), "pairs_sha256": pairs_digest, "seconds": pairs_seconds})

    # 6. Training: one MargE epoch against the adapter that generated the candidates. No oracle.
    saved_to = f"round_{t:02d}"
    if done("training"):
        info = progress["stages"]["training"]
        training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        if info["trained"]:
            handle.load(checkpoint_dir / saved_to)
        if handle.digest() != info["adapter_after"]:
            raise RuntimeError(f"round {t}: the saved adapter is not the one the round's training produced")
    else:
        leftover = checkpoint_dir / saved_to
        if leftover.exists():  # an earlier session was interrupted after saving the adapter and before recording the stage: keep it aside, train again
            aside = next(checkpoint_dir / f"{saved_to}.interrupted-{i}" for i in range(1, 1000) if not (checkpoint_dir / f"{saved_to}.interrupted-{i}").exists())
            leftover.rename(aside)
            log(f"round {t}: an unrecorded adapter of an interrupted session was moved to {aside.name}")
        if settings.frozen:
            training = {"trained": False, "frozen": True, "reason": "frozen-adapter control: this arm never trains; the adapter is the initial one in every round", "oracle_calls_unique": 0}
        elif len(pairs) >= 2:
            training = {"trained": True, **handle.train(pairs.records, pairs.rewards, settings.train_config(t), log)}
            if training["adapter_sha256"]["start"] != generation_adapter:
                raise RuntimeError("the reference of the round is not the adapter that generated its candidates")
            handle.save(checkpoint_dir / saved_to)
        else:
            training = {"trained": False, "reason": f"{len(pairs)} training pair(s): a normalization batch needs at least two. The adapter and the archive are kept; nothing was broadened.",
                        "oracle_calls_unique": 0}
            log(f"round {t}: no training data ({len(pairs)} pairs); the adapter is kept")
        if oracle.counters() != before:
            raise RuntimeError("the oracle was used during pair construction or training")
        write_json(folder / "training.json", training)
        mark("training", {"trained": training["trained"], "adapter_after": handle.digest()})
    adapter_after = handle.digest()
    if training["trained"] == (adapter_after == generation_adapter):
        raise RuntimeError("the adapter changed without training, or did not change with it")
    if settings.frozen and (training["trained"] or adapter_after != initial_adapter):
        raise RuntimeError(f"round {t}: the frozen arm trained, or its adapter is not the initial adapter")
    source_intact = getattr(handle, "source_intact", lambda: None)()
    if source_intact is False:
        raise RuntimeError(f"round {t}: the adapter file the run started from has changed on disk")
    frozen_intact = getattr(handle, "frozen_intact", lambda: None)() if settings.frozen else None
    if frozen_intact is False:
        raise RuntimeError(f"round {t}: a parameter of the frozen model changed")

    # 7. Commit: the scored dataset becomes the latest dataset.
    archive.commit_round(t)
    parsed = [o for o in occurrences if o["parsed"]]
    feasible_rows = [r for r in rows if r["feasible"]]
    new_rows = [r for r in rows if r["label"] == "new"]
    new_feasible = [r for r in new_rows if r["feasible"]]
    improving = [r for r in new_feasible if any(r["raw_score"] > seed_fitness[j] for j in r["seed_indices"])]
    improving_on_all = [r for r in new_feasible if all(r["raw_score"] > seed_fitness[j] for j in r["seed_indices"])]
    history = training.get("history", [])
    train_seconds = training.get("seconds") or {}
    seconds = {"generation": refinement["generation_seconds"], "rescoring": refinement["rescoring_seconds"], "oracle": progress["stages"]["acquisition"].get("seconds"),
               "pairs": progress["stages"]["pairs"].get("seconds"), "reference": train_seconds.get("reference"), "training": train_seconds.get("training")}
    record = {
        "round": t, "mode": settings.mode, "resumed_with_stages_done": resumed_stages,
        "adapter": {"generation": generation_adapter, "reference": training["adapter_sha256"]["start"] if training["trained"] else None, "after": adapter_after,
                    "saved_to": saved_to if training["trained"] else None, "change_from_the_initial_adapter": handle.change_from_start()},
        "seeds": {"count": len(seeds), "fitness_mean": statistics.fmean(seed_fitness), "fitness_max": max(seed_fitness), "fitness_min": min(seed_fitness),
                  "fitness_median": statistics.median(seed_fitness), "fitness_counts": {f"{v:.6g}": c for v, c in sorted(Counter(seed_fitness).items())},
                  "from_latest_dataset": seed_info["from_latest_pool"], "from_cumulative_archive": seed_info["from_cumulative_archive"], "selection_seed": seed_info["seed"],
                  **({"policy": settings.seed_policy, "eligible": seed_info.get("eligible"), "tiers": seed_info.get("tiers")} if settings.seed_policy != "latest_fitness" else {})},
        "generation": {"attempts": refinement["attempts"], "parseable_occurrences": len(parsed), "parse_rate": len(parsed) / len(occurrences), "distinct_pool": len(pool),
                       "distinct_pool_not_in_the_archive": sum(s not in archive.entries or archive.entries[s].first_round == t for s in pool),
                       "copies_of_the_parent": sum(o["copy_of_parent"] for o in parsed), "copy_rate": sum(o["copy_of_parent"] for o in parsed) / len(occurrences),
                       "trajectories_that_left_their_seed": sum(x["changed_from_seed"] for x in refinement["trajectories"]),
                       "trajectories": len(refinement["trajectories"]), "by_mode_and_depth": refinement["steps"], "generation_seconds": refinement["generation_seconds"],
                       "rescoring_seconds": refinement["rescoring_seconds"], "peak_gpu_memory_mib": refinement["peak_gpu_memory_mib"]},
        "selection": {k: v for k, v in selection.info.items()},
        "acquisition": {**accounting, "cumulative_new_oracle_evaluations": accounted_unique + accounting["new_oracle_evaluations"], "ledger_oracle_calls_unique": unique(),
                        "scored_feasible": len(feasible_rows), "new_feasible": len(new_feasible),
                        **({"channels": channel_accounting(rows, selection.info["channels"], refinement["attempts"], len(pool), incumbent_before, seed_fitness)} if settings.channelled else {})},
        "dataset": {"sequences": len(rows), "pairs": len(pairs), **{k: pairs.stats.get(k) for k in (
            "candidate_pairs", "distinct_inputs", "distinct_targets", "infeasible_input_fraction", "pairs_with_infeasible_input", "reward", "zero_reward_pairs", "reward_counts", "hamming",
            "input_fitness", "target_fitness", "pairs_with_a_new_sequence", "fraction_of_pairs_with_a_new_sequence", "pairs_with_a_new_target", "pairs_between_new_sequences")},
            "pair_seeds": {"ties": settings.pair_config(t).tie_seed, "filter": settings.pair_config(t).filter_seed}},
        "seconds": {**seconds, "gpu": sum(seconds[k] or 0.0 for k in ("generation", "rescoring", "reference", "training")),
                    "note": "gpu = generation + rescoring + reference + training; the oracle and the pair construction run on the CPU"},
        "training": {
            "trained": training["trained"], "frozen": bool(training.get("frozen", False)), "reason": training.get("reason"), "optimizer_steps": training.get("steps", 0), "config": training.get("config"),
            "schedule": training.get("schedule"), "reference": training.get("reference"), "weights": training.get("weights"), "update": training.get("update"),
            "clipped_steps": training.get("clipped_steps"), "seconds": training.get("seconds"), "gpu_peak_memory_mib": training.get("gpu_peak_memory_mib"),
            "loss_first": history[0]["marge_loss"] if history else None, "loss_last": history[-1]["marge_loss"] if history else None,
            "relative_ess_by_step": [h["weights"]["relative_ess"] for h in history], "max_weight_times_batch_by_step": [h["weights"]["max_weight_times_batch"] for h in history],
            "grad_norm_by_step": [h["grad_norm"] for h in history], "step_update_norm_by_step": [h["step_update_norm"] for h in history],
            "target_term_by_step": [h["target_term"] for h in history], "regularization_term_by_step": [h["regularization_term"] for h in history],
            "gradient_parts": [{"step": h["step"], **h["gradient_parts"]} for h in history if "gradient_parts" in h],
        },
        "optimization": {
            "incumbent_before": incumbent_before, "best_fitness_in_scored_dataset": max((r["raw_score"] for r in feasible_rows), default=None),
            "best_new_fitness": max((r["raw_score"] for r in new_feasible), default=None), "new_sequences_above_the_incumbent": sum(r["raw_score"] > incumbent_before for r in new_feasible),
            "new_sequences_improving_on_a_seed_they_came_from": len(improving), "new_sequences_improving_on_every_seed_they_came_from": len(improving_on_all),
            "seeds_with_an_improving_new_sequence": len({j for r in improving for j in r["seed_indices"] if r["raw_score"] > seed_fitness[j]}),
            "cumulative_best_fitness": archive.best().fitness,
            "fitness_of_new": {**{f"{v:.6g}": c for v, c in sorted(Counter(r["raw_score"] for r in new_feasible).items())}, "infeasible": len(new_rows) - len(new_feasible)},
        },
        "archive": {"size_before": archive_before, "size": len(archive), "latest_dataset": len(archive.pool), "latest_dataset_feasible": len(archive.pool_feasible())},
        "checks": {"no_oracle_call_in_refinement_selection_pairs_or_training": True, "new_evaluations_equal_new_labels": accounting["new_oracle_evaluations"] == len(new_rows),
                   "the_reference_is_the_generating_adapter": (not training["trained"]) or training["adapter_sha256"]["start"] == generation_adapter,
                   "only_selected_candidates_were_scored": accounting["selected"] == len(selection.selected) and unique() == accounted_unique + accounting["new_oracle_evaluations"],
                   "archive_grew_by_the_new_evaluations": len(archive) - archive_before == len(new_rows),
                   "the_first_round_generates_with_the_initial_adapter": t > 1 or generation_adapter == initial_adapter,
                   **({"the_frozen_adapter_is_the_initial_adapter_before_and_after_the_round": generation_adapter == initial_adapter == adapter_after and not training["trained"]}
                      if settings.frozen else {}),
                   **({"every_parameter_of_the_frozen_model_is_unchanged": True} if frozen_intact is True else {}),
                   **({"the_initial_adapter_file_is_unchanged_on_disk": True} if source_intact is True else {})},
    }
    if not all(v is True for v in record["checks"].values()):
        raise RuntimeError(f"round {t}: an accounting check failed: {record['checks']}")
    return record


# ---------------------------------------------------------------- the run


def run(settings: MargeRunSettings, handle, oracle, archive: ScoredArchive, out_dir: "str | Path", checkpoint_dir: "str | Path", *, header: "Mapping[str, Any] | None" = None,
        session: "Mapping[str, Any] | None" = None, resume: bool = False, log: Callable[[str], None] = print,
        stop_after: "tuple[int, str | None] | None" = None, guard: "Callable[[], None] | None" = None) -> dict[str, Any]:
    """Run every round that is not complete yet and return the run's record (also written to ``run.json`` after each round).

    ``oracle`` is the run's oracle (a ``SeededOracle`` over its ``TrackedOracle``,
    opened with ``resume`` when resuming); ``archive`` a new ``ScoredArchive`` of
    the initial labels; ``handle`` the model with the *initial* adapter. On
    resume the archive is rebuilt and the last saved adapter is loaded here.
    ``header`` (configuration, provenance) is copied into the record when the
    run starts; ``session`` (commit, command, device) is appended to the
    record's ``session_log`` every time the run is started or resumed.
    ``stop_after=(round, stage)`` raises ``Stopped`` once that stage is
    recorded; ``(round, None)`` once that round is complete.
    """
    out_dir, checkpoint_dir = Path(out_dir), Path(checkpoint_dir)
    run_path = out_dir / "run.json"
    if run_path.exists() != resume:
        raise FileExistsError(f"{run_path} exists; pass resume=True to continue it") if run_path.exists() else FileNotFoundError(f"nothing to resume in {out_dir}")
    if settings.frozen and getattr(handle, "freeze", None) is not None:
        handle.freeze()
    initial_adapter = handle.digest()
    oracle_info = dict((header or {}).get("oracle", {}))
    if resume:
        state = json.loads(run_path.read_text(encoding="utf-8"))
        if state["settings"] != settings.to_dict() or state["initial_adapter"] != initial_adapter or state["initial_archive_size"] != len(archive):
            raise ValueError("the run on disk was made with other settings, another initial adapter or another initial archive")
        rounds = state["rounds"]
        for record in rounds:  # rebuild the archive from the scored datasets, in order
            for row in read_jsonl(round_folder(out_dir, record["round"]) / "scored.jsonl"):
                archive.stage_scored(round=record["round"], row=row, parent=row["parent"], provenance=provenance_of(row))
            archive.commit_round(record["round"])
            if len(archive) != record["archive"]["size"] or len(archive.pool) != record["archive"]["latest_dataset"]:
                raise RuntimeError(f"the archive rebuilt from round {record['round']} is not the one the round recorded")
        trained = [r for r in rounds if r["adapter"]["saved_to"] is not None]
        if trained:
            handle.load(checkpoint_dir / trained[-1]["adapter"]["saved_to"])
        if rounds and handle.digest() != rounds[-1]["adapter"]["after"]:
            raise RuntimeError("the saved adapter is not the one the last completed round ended with")
        log(f"resuming after round {len(rounds)}: archive {len(archive)}, adapter {handle.digest()[:16]}")
    else:
        if out_dir.exists() and any(out_dir.glob("round_*")):
            raise FileExistsError(f"{out_dir} holds rounds of another run")
        out_dir.mkdir(parents=True, exist_ok=True)
        rounds = []
        state = {**dict(header or {}), "mode": settings.mode, "settings": settings.to_dict(), **({"search_variant": settings.variant()} if settings.variant() else {}),
                 "seed_schedule": {f"{s}:{t}:{i}": v for (s, t, i), v in settings.seed_schedule().items()},
                 "initial_adapter": initial_adapter, "initial_archive_size": len(archive), "initial_best_fitness": archive.best().fitness,
                 "attempts_per_round": settings.attempts_per_round(), "rounds": rounds, "completed_rounds": 0, "finished": False, "sessions": 0}
    state["sessions"] += 1
    state.setdefault("session_log", []).append({"session": state["sessions"], "resumed": resume, "completed_rounds_at_start": len(rounds), **dict(session or {})})

    def save(between_rounds: bool) -> None:
        new = sum(r["acquisition"]["new_oracle_evaluations"] for r in rounds)
        state.update(rounds=rounds, completed_rounds=len(rounds), finished=len(rounds) == settings.rounds or "stopped_early" in state,
                     totals={"generation_attempts": sum(r["generation"]["attempts"] for r in rounds), "new_oracle_evaluations": new,
                             "selected": sum(r["acquisition"]["selected"] for r in rounds), "cache_hits": sum(r["acquisition"]["cache_hits"] for r in rounds),
                             "training_pairs": sum(r["dataset"]["pairs"] for r in rounds), "optimizer_steps": sum(r["training"]["optimizer_steps"] for r in rounds),
                             "rounds_without_training": sum(not r["training"]["trained"] for r in rounds),
                             "best_fitness": rounds[-1]["optimization"]["cumulative_best_fitness"] if rounds else state["initial_best_fitness"],
                             "archive_size": rounds[-1]["archive"]["size"] if rounds else state["initial_archive_size"]},
                     # An adapter has been evaluated by search only if a later round generated with it: the last round's adapter has not.
                     adapters=[{"adapter": initial_adapter, "produced_by": "the initial (SFT) adapter", "generated_the_candidates_of_rounds": [r["round"] for r in rounds if r["adapter"]["generation"] == initial_adapter]}]
                     + [{"adapter": r["adapter"]["after"], "produced_by": f"training in round {r['round']}",
                         "generated_the_candidates_of_rounds": [q["round"] for q in rounds if q["round"] > r["round"] and q["adapter"]["generation"] == r["adapter"]["after"]]}
                        for r in rounds if r["training"]["trained"]],
                     # the header's description of the oracle (experiment, fingerprint, ledger) is kept; the counters are added to it
                     oracle={**oracle_info, **state.get("oracle", {}), "oracle_calls_unique": oracle.counters()["oracle_calls_unique"], "budget": oracle.budget})
        if between_rounds and oracle.counters()["oracle_calls_unique"] != new:
            raise RuntimeError("the ledger does not hold exactly the new evaluations of the completed rounds")
        write_json(run_path, state)

    save(between_rounds=False)  # an interrupted round may have a recorded acquisition; run_round checks the ledger against it
    for t in range(len(rounds) + 1, settings.rounds + 1):
        if "stopped_early" in state:  # a resumed session of a run that reached its stopping fitness: nothing is left to do
            break
        previous = rounds[-1]["adapter"]["after"] if rounds else initial_adapter
        if handle.digest() != previous:
            raise RuntimeError(f"round {t} would not start from the adapter round {t - 1} ended with")
        record = run_round(t, settings, handle, oracle, archive, out_dir, checkpoint_dir, accounted_unique=sum(r["acquisition"]["new_oracle_evaluations"] for r in rounds),
                           initial_adapter=initial_adapter, log=log, stop_after=stop_after, guard=guard)
        rounds.append(record)
        if settings.stop_at_fitness is not None and record["optimization"]["cumulative_best_fitness"] >= settings.stop_at_fitness and t < settings.rounds:
            state["stopped_early"] = {"after_round": t, "rounds_not_run": settings.rounds - t, "best_fitness": record["optimization"]["cumulative_best_fitness"],
                                      "stop_at_fitness": settings.stop_at_fitness,
                                      "note": "the best known fitness reached the stopping value; the round in which it did was completed and no later round was run"}
        save(between_rounds=True)
        log(f"round {t}: {record['generation']['attempts']} attempts, pool {record['generation']['distinct_pool']}, selected {record['acquisition']['selected']}, "
            f"new evaluations {record['acquisition']['new_oracle_evaluations']}, pairs {record['dataset']['pairs']}, steps {record['training']['optimizer_steps']}, "
            f"best {record['optimization']['cumulative_best_fitness']:.6g}")
        if stop_after == (t, None):
            raise Stopped(f"stopped after round {t}, as requested")
    return state


# ---------------------------------------------------------------- extending a finished run


#: The only setting an extension may change: the number of rounds. (The oracle cap is not a setting of the runner; the script validates it.)
EXTENSION_MAY_CHANGE = ("rounds",)


def extend_run(parent_dir: "str | Path", parent_checkpoint_dir: "str | Path", out_dir: "str | Path", checkpoint_dir: "str | Path", settings: MargeRunSettings, *,
               header: "Mapping[str, Any] | None" = None, lineage: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
    """Fork a finished run into ``out_dir`` so that ``run(..., resume=True)`` continues it for more rounds. Returns the lineage record.

    An extension is the parent run continued: the same settings, seeds, initial
    adapter and initial archive, and more rounds. Nothing of the parent is
    changed or moved. Its final state is copied and every copy is verified:

    - the oracle ledger (the extension's ledger begins with the parent's, byte
      for byte, and the run's tracker goes on counting from the parent's
      count: the oracle cap of an extension is measured from the first round);
    - every round folder (the scored datasets rebuild the archive and the
      latest pool; seeds, attempts, selections, pairs and training records are
      kept with them);
    - the adapters the rounds saved (the last one is where the next round
      starts; a frozen run has none).

    The record is the parent's with the extension's settings, seed schedule and
    ``header`` in place of the parent's; the completed rounds are kept as the
    parent recorded them. Refused unless the parent finished all its rounds,
    ``settings`` equal the parent's in everything but a larger ``rounds``, and
    the seeds of the parent's rounds are the same under the longer horizon.
    """
    parent_dir, parent_checkpoint_dir, out_dir, checkpoint_dir = Path(parent_dir), Path(parent_checkpoint_dir), Path(out_dir), Path(checkpoint_dir)
    for folder in (out_dir, checkpoint_dir):
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} is not empty: an extension is forked into new folders")
    if out_dir.resolve() == parent_dir.resolve() or checkpoint_dir.resolve() == parent_checkpoint_dir.resolve():
        raise ValueError("an extension has its own folders; the parent run is left as it is")
    parent_record = parent_dir / "run.json"
    record_hash = _sha256(parent_record)
    state = json.loads(parent_record.read_text(encoding="utf-8"))
    rounds = state["rounds"]
    if not state["finished"] or state["completed_rounds"] != state["settings"]["rounds"] or len(rounds) != state["completed_rounds"]:
        raise ValueError("only a run that finished all its rounds is extended; an interrupted run is resumed")
    wanted = settings.to_dict()
    differing = sorted(k for k in set(wanted) | set(state["settings"]) if wanted.get(k) != state["settings"].get(k))
    if any(k not in EXTENSION_MAY_CHANGE for k in differing) or state.get("mode", "marge") != settings.mode:
        raise ValueError(f"an extension changes the number of rounds only; these settings differ from the parent's: {[k for k in differing if k not in EXTENSION_MAY_CHANGE]}")
    if settings.rounds <= state["settings"]["rounds"]:
        raise ValueError(f"an extension has more rounds than its parent ({state['settings']['rounds']}), not {settings.rounds}")
    schedule = {f"{s}:{t}:{i}": v for (s, t, i), v in settings.seed_schedule().items()}
    if any(schedule.get(key) != value for key, value in state["seed_schedule"].items()):
        raise ValueError("the seeds of the parent's rounds are not the same under the longer horizon")

    def copy(source: Path, target: Path) -> str:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = _sha256(source)
        if _sha256(target) != digest:
            raise RuntimeError(f"{target} is not a faithful copy of {source}")
        return digest

    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_name = state["oracle"]["ledger"]
    ledger_hash = copy(parent_dir / ledger_name, out_dir / ledger_name)
    copied = {"ledger": {"file": ledger_name, "sha256": ledger_hash, "lines": sum(1 for _ in (parent_dir / ledger_name).open(encoding="utf-8"))}, "rounds": {}, "adapters": {}}
    for record in rounds:
        folder = round_folder(parent_dir, record["round"])
        files = {f.name: copy(f, round_folder(out_dir, record["round"]) / f.name) for f in sorted(folder.iterdir()) if f.is_file()}
        copied["rounds"][f"round_{record['round']:02d}"] = {"files": len(files), "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        saved = record["adapter"]["saved_to"]
        if saved is not None:
            files = {f.name: copy(f, checkpoint_dir / saved / f.name) for f in sorted((parent_checkpoint_dir / saved).iterdir()) if f.is_file()}
            copied["adapters"][saved] = {"files": len(files), "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "adapter": record["adapter"]["after"]}
    if _sha256(parent_record) != record_hash:
        raise RuntimeError("the parent's record changed while it was being copied")
    record = {
        **dict(lineage or {}), "parent_run": state["run"] if "run" in state else parent_dir.name, "parent_rounds": len(rounds), "rounds": settings.rounds,
        "parent_run_json_sha256": record_hash, "parent_new_oracle_evaluations": state["oracle"]["oracle_calls_unique"], "parent_best_fitness": state["totals"]["best_fitness"],
        "parent_final_adapter": rounds[-1]["adapter"]["after"], "parent_sessions": state["sessions"], "parent_created_utc": state.get("created_utc"),
        "parent_git": state.get("git"), "parent_config_name": state.get("config_name"), "parent_oracle": state["oracle"],
        "settings_changed": {k: [state["settings"].get(k), wanted.get(k)] for k in differing}, "copied": copied,
        "note": "the completed rounds, the ledger and the adapters are verified copies of the parent's; the rounds after them were run here, from the parent's final state",
    }
    forked = {**state, **dict(header or {}), "mode": settings.mode, "settings": wanted, "seed_schedule": schedule, "finished": False, "extends": record}
    write_json(out_dir / "run.json", forked)
    return record


# ---------------------------------------------------------------- the real model


class LoraModel:
    """A frozen base model with a trainable LoRA adapter: the handle ``run`` drives. Float32, dropout off.

    ``encode(records)`` turns pair records into tokenized examples and
    ``backend`` generates and scores; both are passed in so that tests can use
    a small model. ``from_adapter`` builds the real thing.
    """

    def __init__(self, model, backend, encode: Callable[[Sequence[Mapping[str, Any]]], list], pad_token_id: int, identity: "Mapping[str, Any] | None" = None) -> None:
        from .trainer import trainable_state

        self.model, self.backend, self.encode, self.pad_token_id, self.identity = model, backend, encode, int(pad_token_id), dict(identity or {})
        self.frozen, self.source = False, None  # source: (adapter file, its sha256) when built by from_adapter
        for name, p in model.named_parameters():
            p.requires_grad_("lora_" in name)
        model.eval()
        self._start = trainable_state(model)
        if not self._start:
            raise ValueError("the model has no LoRA tensors to train")

    @classmethod
    def from_adapter(cls, adapter_dir: "str | Path", run_config: Mapping[str, Any], device, *, max_new_tokens: int, batch_prompts: int, score_batch: int,
                     identity: "Mapping[str, Any] | None" = None) -> "LoraModel":
        """The base model named in ``run_config`` with the adapter saved in ``adapter_dir`` (read, never written)."""
        from ..search.backend import ModelBackend
        from ..sft.modeling import load_tokenizer, load_trained
        from ..sft.training import encode_records

        tokenizer = load_tokenizer(run_config["model_name"], run_config["revision"])
        model = load_trained(adapter_dir, dict(run_config)).to(device)
        backend = ModelBackend(model, tokenizer, max_new_tokens=max_new_tokens, batch_prompts=batch_prompts, score_batch=score_batch)
        handle = cls(model, backend, lambda records: encode_records(tokenizer, records, None), tokenizer.pad_token_id, identity)
        from ..sft.training import weights_file

        handle.source = (Path(weights_file(Path(adapter_dir))), _sha256(Path(weights_file(Path(adapter_dir)))))
        return handle

    def freeze(self) -> None:
        """The frozen-adapter control: from here on ``train`` and ``load`` refuse, and ``frozen_intact`` compares every parameter with its value now.

        ``requires_grad`` is left as it is: the adapter's digest is defined over
        the tensors that have it (``reference.trainable_digest``), and must stay
        the digest the trained arm starts from. No optimizer is ever created for
        a frozen handle, and generation and rescoring run without gradients.
        """
        self.model.eval()
        self.frozen = True
        self._frozen_parameters = self.full_digest()

    def full_digest(self) -> str:
        """SHA-256 over the name and value of every parameter of the model, the base model's included."""
        digest = hashlib.sha256()
        for name, p in self.model.named_parameters():
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def frozen_intact(self) -> "bool | None":
        """Has no parameter changed since ``freeze``? ``None`` for a handle that is not frozen."""
        return (self.full_digest() == self._frozen_parameters) if self.frozen else None

    def source_intact(self) -> "bool | None":
        """Is the adapter file this handle was built from still the same file? ``None`` if it was not built from one."""
        return None if self.source is None else (self.source[0].exists() and _sha256(self.source[0]) == self.source[1])

    def digest(self) -> str:
        from .reference import trainable_digest

        return trainable_digest(self.model)

    def train(self, records: Sequence[Mapping[str, Any]], rewards, config: MargeTrainConfig, log: Callable[[str], None] = print) -> dict[str, Any]:
        from .numerics import settings as numerics_settings
        from .trainer import train_round

        if self.frozen:
            raise RuntimeError("a frozen handle is never trained")
        record = train_round(self.model, self.encode(records), rewards, config, self.pad_token_id, identity=self.identity, log=log)
        record["numerics"] = numerics_settings(self.model)
        if record["numerics"]["dropout_modules_active"]:
            raise RuntimeError("dropout was on during a MargE round")
        return record

    def save(self, folder: "str | Path") -> None:
        folder = Path(folder)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} already holds an adapter; nothing is overwritten")
        self.model.save_pretrained(str(folder))

    def load(self, folder: "str | Path") -> None:
        """Copy a saved adapter's tensors into the model. The caller checks the digest."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if self.frozen:
            raise RuntimeError("a frozen handle never loads another adapter")
        result = set_peft_model_state_dict(self.model, load_file(str(Path(folder) / "adapter_model.safetensors")))
        if getattr(result, "unexpected_keys", None):
            raise ValueError(f"the saved adapter has tensors this model does not: {result.unexpected_keys[:3]}")
        self.model.eval()

    def change_from_start(self) -> "float | None":
        """Relative change of the LoRA products ``B A`` from the adapter the handle was made with (the SFT adapter)."""
        from .trainer import effective_weight_change, trainable_state

        return effective_weight_change(self._start, trainable_state(self.model))

    def memory(self) -> "float | None":
        """Peak GPU memory in MiB since the last call (``None`` on a CPU). Reading it resets the peak."""
        import torch

        device = next(self.model.parameters()).device
        if device.type != "cuda":
            return None
        peak = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
        torch.cuda.reset_peak_memory_stats(device)
        return peak
