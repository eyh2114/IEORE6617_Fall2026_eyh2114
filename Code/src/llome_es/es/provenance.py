"""Sequence provenance for the iterative ES pilot with matched controls (M4D-V2).

``ProvenanceArchive`` is ``archive.SequenceArchive`` with the bookkeeping the
pilot's questions need: which collection of sequences a scored sequence
belongs to in every round, and where it was first discovered.

Identity. A sequence is identified by ``sequence_id``: the first 16 hex digits
of the SHA-256 of its states as a compact JSON list. Manifests list ids; the
archive file maps an id to its states.

Per sequence, set once at first discovery and never overwritten: states,
fitness and feasibility, the round, phase and source, the parent and the root
seed it was generated from, the perturbation direction and sign, and the
ordinal of the oracle evaluation that scored it (``None`` for a label of the
initial GA archive). Evolving: the latest round and phase it was observed in,
the sources it appeared under in every round, how often it occurred under each
source, and how often it was chosen as a training prompt and as an elite seed.

Per round ``t``, from the scored outputs only (an unscored refinement
candidate never enters anything here):

``mean_before``, ``population``, ``mean_after``, ``mean_transfer``
    The distinct scored outputs of phases A, B (perturbed models, or the
    frozen arm's equal-volume sampling), D and T.
``refinement`` (R_t)
    The distinct refinement candidates that were selected and scored.
``other`` (E_t)
    The union of the four collections above.
``latest`` (S_t = R_t u E_t)
    Every distinct scored output of the round: new, rediscovered and cache hits alike.
``historical_only`` (H_t = A_t minus S_t)
    Derived: the cumulative archive after the round without ``latest``.
``first_discovered``
    The sequences whose first scored occurrence was in this round.

The cohorts of the next round's training panel are read off these:
``R`` the feasible sequences of R_t, ``E`` those of E_t minus R_t, ``H`` the
feasible sequences of the archive outside S_t. A sequence in both R_t and E_t
is sampled as ``R`` and keeps both memberships in its record.

A refinement candidate is staged once per distinct selected sequence, with the
parent and root seed of its first occurrence in the refinement and ``count``
the number of times the refinement generated it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .archive import INITIAL_SOURCE, SequenceArchive, _key

#: Sources of a scored output, in the order the phases of a round run.
V2_SOURCES = ("mean_before", "es_plus", "es_minus", "frozen_sample", "mean_after", "mean_transfer", "refinement")
#: The phase that scores each source. Refinement candidates are generated in G and scored in H.
PHASE_OF = {"mean_before": "A", "es_plus": "B", "es_minus": "B", "frozen_sample": "B", "mean_after": "D", "mean_transfer": "T", "refinement": "H"}
#: The round's collection each source belongs to.
COLLECTION_OF = {"mean_before": "mean_before", "es_plus": "population", "es_minus": "population", "frozen_sample": "population", "mean_after": "mean_after",
                 "mean_transfer": "mean_transfer", "refinement": "refinement"}
COLLECTIONS = ("mean_before", "population", "mean_after", "mean_transfer", "refinement")
OTHER = ("mean_before", "population", "mean_after", "mean_transfer")  # E_t is their union
COHORTS = ("R", "E", "H")

# M4D-V3 evaluates the mean at the search temperature before the update as well (phase S): one more source and collection, part of E_t.
V3_SOURCES = ("mean_before", "mean_before_transfer", "es_plus", "es_minus", "frozen_sample", "mean_after", "mean_transfer", "refinement")
V3_PHASE_OF = {**PHASE_OF, "mean_before_transfer": "S"}
V3_COLLECTION_OF = {**COLLECTION_OF, "mean_before_transfer": "mean_before_transfer"}
V3_COLLECTIONS = ("mean_before", "mean_before_transfer", "population", "mean_after", "mean_transfer", "refinement")
V3_OTHER = ("mean_before", "mean_before_transfer", "population", "mean_after", "mean_transfer")


def sequence_id(sequence: Iterable[int]) -> str:
    """The canonical identity of a sequence: 16 hex digits of the SHA-256 of its states as a compact JSON list."""
    return hashlib.sha256(json.dumps([int(v) for v in sequence], separators=(",", ":")).encode()).hexdigest()[:16]


class ProvenanceArchive(SequenceArchive):
    """The cumulative archive with first-discovery provenance and per-round collections. See the module docstring."""

    sources = V2_SOURCES
    #: The phase that scores each source, the collection each source belongs to, the round's collections and those whose union is E_t. A later loop overrides them together.
    phase_of = PHASE_OF
    collection_of = COLLECTION_OF
    collection_names = COLLECTIONS
    other_names = OTHER

    def __init__(self, initial_rows: Iterable[Mapping[str, Any]]) -> None:
        super().__init__(initial_rows)
        self.pool = set()  # S_0 is empty: no round has produced an output yet (the base class starts with the initial archive as its pool)
        self.meta: dict[tuple[int, ...], dict[str, Any]] = {
            key: {"id": sequence_id(key), "origin": INITIAL_SOURCE, "first_phase": None, "first_root_seed": None, "oracle_evaluation_index": None, "first_label": None,
                  "last_round": 0, "last_phase": None, "memberships": {}, "occurrences_by_source": {}, "times_training_prompt": 0, "times_elite_seed": 0}
            for key in self.entries}
        if len({m["id"] for m in self.meta.values()}) != len(self.meta):
            raise ValueError("two sequences of the initial archive have the same id")
        self.evaluations = 0  # new oracle evaluations staged so far: the ordinal of the next one is this plus one
        self.collections: dict[int, dict[str, set[tuple[int, ...]]]] = {}
        self.first_discovered: dict[int, list[tuple[int, ...]]] = {}
        self._pending = {"times_training_prompt": Counter(), "times_elite_seed": Counter()}

    # ---------------------------------------------------------------- writing

    def stage(self, *, root_seed=None, count: int = 1, detail: "Mapping[str, Any] | None" = None, **fields: Any) -> dict[str, Any]:
        """As ``SequenceArchive.stage``, with the root seed, the number of occurrences the record stands for, and free detail fields.

        ``root_seed`` is the scored sequence the generation started from: the
        prompt for phases A, B, D and T, the elite seed of the trajectory for a
        refinement candidate (whose ``parent`` may be an unscored intermediate).
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be a positive integer, got {count!r}")
        record = super().stage(**fields)
        index = None
        if record["label"] == "new":
            self.evaluations += 1
            index = self.evaluations
        record.update(sequence_id=sequence_id(record["sequence"]), phase=self.phase_of[record["source"]], root_seed=list(_key(root_seed)) if root_seed is not None else None,
                      oracle_evaluation_index=index, count=count, **dict(detail or {}))
        return record

    def note_training_prompts(self, sequences: Iterable[Sequence[int]]) -> None:
        """The sequences of the round's training panel; counted when the round is committed."""
        self._pending["times_training_prompt"].update(_key(s) for s in sequences)

    def note_elite_seeds(self, sequences: Iterable[Sequence[int]]) -> None:
        """The round's elite seeds (they may be staged outputs of this round); counted when the round is committed."""
        self._pending["times_elite_seed"].update(_key(s) for s in sequences)

    def labels(self) -> dict[tuple[int, ...], "float | None"]:
        """Every label the run holds: the committed archive and what is staged. ``None`` is a sequence known to be infeasible."""
        return {**{k: e.fitness for k, e in self.entries.items()}, **self._staged_labels}

    def staged_sources(self) -> dict[tuple[int, ...], list[str]]:
        """The sources each staged sequence has appeared under in the round in progress, in order of first appearance."""
        out: dict[tuple[int, ...], list[str]] = {}
        for r in self._staged:
            sources = out.setdefault(tuple(r["sequence"]), [])
            if r["source"] not in sources:
                sources.append(r["source"])
        return out

    def commit_round(self, round: int) -> list[dict[str, Any]]:
        """Merge the staged records, fix the round's collections and update every sequence's provenance. Returns the staged records."""
        if round != self.pool_round + 1:
            raise ValueError(f"round {round} cannot be committed: the last committed round is {self.pool_round}")
        unscored = [k for counter in self._pending.values() for k in counter if k not in self.entries and k not in self._staged_labels]
        if unscored:  # before anything is changed
            raise KeyError(f"{len(unscored)} training prompts or elite seeds of round {round} were never scored")
        collections: dict[str, set[tuple[int, ...]]] = {name: set() for name in self.collection_names}
        first: list[tuple[int, ...]] = []
        for r in self._staged:
            key, source = tuple(r["sequence"]), r["source"]
            meta = self.meta.get(key)
            if meta is None:  # first discovery: these fields are never written again
                meta = self.meta[key] = {"id": r["sequence_id"], "origin": "run", "first_phase": r["phase"], "first_root_seed": r["root_seed"],
                                         "oracle_evaluation_index": r["oracle_evaluation_index"], "first_label": r["label"],
                                         "last_round": round, "last_phase": r["phase"], "memberships": {}, "occurrences_by_source": {}, "times_training_prompt": 0,
                                         "times_elite_seed": 0}
                first.append(key)
            meta["last_round"], meta["last_phase"] = round, r["phase"]
            sources = meta["memberships"].setdefault(round, [])
            if source not in sources:
                sources.append(source)
            meta["occurrences_by_source"][source] = meta["occurrences_by_source"].get(source, 0) + r["count"]
            collections[self.collection_of[source]].add(key)
        occurrences = super().commit_round(round)
        for key in self.pool:  # the base class counts one per staged record; a refinement record stands for all its occurrences
            self.entries[key].occurrences = sum(self.meta[key]["occurrences_by_source"].values())
        for name, counter in self._pending.items():
            for key, n in counter.items():
                self.meta[key][name] += n
            counter.clear()
        self.collections[round], self.first_discovered[round] = collections, first
        if set().union(*collections.values()) != self.pool:
            raise RuntimeError("the round's collections do not add up to its latest scored pool")
        return occurrences

    # ---------------------------------------------------------------- reading

    def refinement_pool(self, round: "int | None" = None) -> set[tuple[int, ...]]:
        """R_t: the distinct scored refinement outputs of a committed round (default: the latest)."""
        return set(self.collections[self.pool_round if round is None else round]["refinement"]) if self.pool_round else set()

    def other_pool(self, round: "int | None" = None) -> set[tuple[int, ...]]:
        """E_t: the distinct scored outputs of the population and the mean evaluations of a committed round."""
        if not self.pool_round:
            return set()
        c = self.collections[self.pool_round if round is None else round]
        return set().union(*(c[name] for name in self.other_names))

    def cohorts(self) -> dict[str, dict[tuple[int, ...], float]]:
        """The eligible training cohorts after the latest committed round: feasible sequences and their fitness, mutually exclusive."""
        r, e = self.refinement_pool(), self.other_pool()
        feasible = self.feasible()
        return {"R": {k: feasible[k] for k in r if k in feasible},
                "E": {k: feasible[k] for k in e - r if k in feasible},
                "H": {k: f for k, f in feasible.items() if k not in self.pool}}

    def cohort_of(self, sequence: Sequence[int]) -> str:
        """Which cohort a committed sequence falls in after the latest committed round."""
        key = _key(sequence)
        if key not in self.entries:
            raise KeyError("the sequence is not in the committed archive")
        if not self.pool_round or key not in self.pool:
            return "H"
        return "R" if key in self.collections[self.pool_round]["refinement"] else "E"

    def rows(self) -> list[dict[str, Any]]:
        """One row per distinct scored sequence, in order of discovery: the base entry and its provenance."""
        out = []
        for key, entry in self.entries.items():
            meta = self.meta[key]
            out.append({**entry.to_dict(), **{k: v for k, v in meta.items() if k != "memberships"},
                        "memberships": {str(t): list(sources) for t, sources in meta["memberships"].items()}})
        return out

    def manifest(self, round: int) -> dict[str, Any]:
        """The collections of a committed round as lists of sequence ids, with their sizes. ``historical_only`` is derived and given as a size."""
        c = self.collections[round]
        ids = lambda keys: sorted(self.meta[k]["id"] for k in keys)  # noqa: E731
        names, others = self.collection_names, self.other_names
        other = set().union(*(c[name] for name in others))
        latest = other | c["refinement"]
        archive = [k for k, e in self.entries.items() if e.first_round <= round]
        feasible = lambda keys: sum(self.entries[k].feasible for k in keys)  # noqa: E731
        return {
            "round": round,
            "sizes": {**{name: len(c[name]) for name in names}, "other": len(other), "latest": len(latest), "refinement_and_other": len(c["refinement"] & other),
                      "cumulative_archive": len(archive), "historical_only": len(archive) - len(latest), "first_discovered": len(self.first_discovered[round])},
            "feasible": {**{name: feasible(c[name]) for name in names}, "other": feasible(other), "latest": feasible(latest), "cumulative_archive": feasible(archive),
                         "historical_only": feasible(archive) - feasible(latest), "first_discovered": feasible(self.first_discovered[round])},
            "collections": {**{name: ids(c[name]) for name in names}, "first_discovered": [self.meta[k]["id"] for k in self.first_discovered[round]]},
            "derived": {"other": "union of " + ", ".join(others[:-1]) + " and " + others[-1], "latest": "union of refinement and other",
                        "historical_only": "the archive rows with first_round <= round whose id is not in latest"},
        }


class ProvenanceArchiveV3(ProvenanceArchive):
    """The archive of an M4D-V3 run: as ``ProvenanceArchive``, with the mean's evaluation at the search temperature before the update as a source and collection of its own."""

    sources = V3_SOURCES
    phase_of = V3_PHASE_OF
    collection_of = V3_COLLECTION_OF
    collection_names = V3_COLLECTIONS
    other_names = V3_OTHER


def reconstruct(run_dir: "str | Path", round: int, archive_class: type = ProvenanceArchive) -> dict[str, Any]:
    """Every collection of one committed round, rebuilt from the run's files. Sequences are tuples of states.

    ``archive_class`` names the collections of the loop that wrote the run
    (``ProvenanceArchive`` for M4D-V2, ``ProvenanceArchiveV3`` for M4D-V3).

    Two independent paths are read and must agree: the round's manifest
    (``rounds/round_NN/collections.json``) and the memberships stored with each
    sequence in ``archive.jsonl``. Also returns the round's training panel and
    elite seeds, the distinct refinement candidate pool before acquisition and
    its selected part.
    """
    run_dir = Path(run_dir)
    folder = run_dir / "rounds" / f"round_{round:02d}"
    rows = [json.loads(line) for line in (run_dir / "archive.jsonl").read_text(encoding="utf-8").splitlines()]
    if any(str(round) not in r["memberships"] and r["first_round"] == round for r in rows):
        raise ValueError("a sequence first discovered in the round has no membership in it")
    by_id = {r["id"]: tuple(r["sequence"]) for r in rows}
    manifest = json.loads((folder / "collections.json").read_text(encoding="utf-8"))
    names, others, collection_of = archive_class.collection_names, archive_class.other_names, archive_class.collection_of
    out: dict[str, Any] = {name: {by_id[i] for i in manifest["collections"][name]} for name in names}
    from_rows: dict[str, set] = {name: set() for name in names}
    for r in rows:
        for source in r["memberships"].get(str(round), []):
            from_rows[collection_of[source]].add(tuple(r["sequence"]))
    if any(out[name] != from_rows[name] for name in names):
        raise ValueError(f"round {round}: the manifest and the archive's memberships disagree")
    out["other"] = set().union(*(out[name] for name in others))
    out["latest"] = out["other"] | out["refinement"]
    out["cumulative"] = {tuple(r["sequence"]) for r in rows if r["first_round"] <= round}
    out["historical_only"] = out["cumulative"] - out["latest"]
    out["first_discovered"] = [by_id[i] for i in manifest["collections"]["first_discovered"]]
    if set(out["first_discovered"]) != {tuple(r["sequence"]) for r in rows if r["first_round"] == round}:
        raise ValueError(f"round {round}: the first-discovered subset does not match the archive")
    sizes = manifest["sizes"]
    for name in (*names, "other", "latest", "historical_only"):
        if len(out[name]) != sizes[name]:
            raise ValueError(f"round {round}: the size of {name} is not the one in the manifest")
    if len(out["cumulative"]) != sizes["cumulative_archive"]:
        raise ValueError(f"round {round}: the size of the cumulative archive is not the one in the manifest")
    out["fitness"] = {tuple(r["sequence"]): r["fitness"] for r in rows if r["first_round"] <= round}
    out["training_panel"] = [tuple(s) for s in json.loads((folder / "panel.json").read_text(encoding="utf-8"))["sequences"]]
    out["elite_panel"] = [tuple(s) for s in json.loads((folder / "elite_seeds.json").read_text(encoding="utf-8"))["sequences"]]
    pool = [json.loads(line) for line in (folder / "refinement_pool.jsonl").read_text(encoding="utf-8").splitlines()]
    out["refinement_candidates"] = {tuple(p["sequence"]) for p in pool}
    out["refinement_selected"] = {tuple(p["sequence"]) for p in pool if p["selected"]}
    if out["refinement_selected"] != out["refinement"]:
        raise ValueError(f"round {round}: the scored refinement pool is not the selected part of the candidate pool")
    return out


# M4D-V5 has no evaluation of the mean at the search temperature: the mean before and after the update, the population and the refinement.
V5_SOURCES = ("mean_before", "es_plus", "es_minus", "mean_after", "refinement")
V5_PHASE_OF = {s: PHASE_OF[s] for s in V5_SOURCES}
V5_COLLECTION_OF = {s: COLLECTION_OF[s] for s in V5_SOURCES}
V5_COLLECTIONS = ("mean_before", "population", "mean_after", "refinement")
V5_OTHER = ("mean_before", "population", "mean_after")


class ProvenanceArchiveV5(ProvenanceArchive):
    """The archive of an M4D-V5 run: as ``ProvenanceArchive`` without the evaluation at the search temperature (its collections: mean before, population, mean after, refinement)."""

    sources = V5_SOURCES
    phase_of = V5_PHASE_OF
    collection_of = V5_COLLECTION_OF
    collection_names = V5_COLLECTIONS
    other_names = V5_OTHER
