"""Score the selected candidates. The only place of the search where the oracle is used.

``acquire`` submits the selected sequences, and nothing else, to the run's
oracle in one call: a ``TrackedOracle``, or an ``es.archive.SeededOracle`` that
answers already-known labels without a new evaluation. Every selected sequence
comes back labelled, cache hits included; together they are the latest scored
dataset.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def acquire(oracle, selected: Sequence[Sequence[int]], context: "Mapping[str, Any] | None" = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Labels for ``selected`` (distinct sequences) and the accounting of the call.

    Each row: ``sequence``, ``raw_score`` (``None`` if infeasible), ``feasible``,
    ``label``: ``"new"`` for a new oracle evaluation, ``"initial_archive"`` for
    a label the run started with, ``"run_cache"`` for one acquired earlier in
    the run. The rows are in the order of ``selected``.

    All or nothing, like the oracle: if it raises (query cap), nothing was
    scored or counted.
    """
    keys = [tuple(int(v) for v in s) for s in selected]
    if len(set(keys)) != len(keys):
        raise ValueError("the selected sequences must be distinct")
    before = oracle.counters()
    if not keys:
        return [], {"selected": 0, "new_oracle_evaluations": 0, "cache_hits": 0, "cache_hits_from_initial_archive": 0, "cache_hits_from_this_run": 0,
                    "feasible": 0, "infeasible": 0}
    scored = oracle.score(np.array(keys, dtype=np.int64), context=dict(context) if context is not None else None)
    after = oracle.counters()
    initial = getattr(scored, "initial", np.zeros(len(keys), dtype=bool))
    rows = []
    for key, raw, feasible, hit, known in zip(keys, np.asarray(scored.raw).tolist(), np.asarray(scored.feasible).tolist(), np.asarray(scored.cache_hit).tolist(),
                                              np.asarray(initial).tolist()):
        if feasible and not math.isfinite(raw):
            raise RuntimeError("the oracle marked a sequence feasible but returned a nonfinite fitness")
        rows.append({"sequence": list(key), "raw_score": float(raw) if feasible else None, "feasible": bool(feasible),
                     "label": "initial_archive" if known else ("run_cache" if hit else "new")})
    counts = {label: sum(r["label"] == label for r in rows) for label in ("new", "initial_archive", "run_cache")}
    accounting = {
        "selected": len(rows), "new_oracle_evaluations": counts["new"], "cache_hits": counts["initial_archive"] + counts["run_cache"],
        "cache_hits_from_initial_archive": counts["initial_archive"], "cache_hits_from_this_run": counts["run_cache"],
        "feasible": sum(r["feasible"] for r in rows), "infeasible": sum(not r["feasible"] for r in rows),
    }
    if after["oracle_calls_unique"] - before["oracle_calls_unique"] != counts["new"]:
        raise RuntimeError("the oracle's count of new evaluations does not match the labels returned")
    return rows, accounting
