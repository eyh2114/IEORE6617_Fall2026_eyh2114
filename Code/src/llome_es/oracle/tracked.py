"""Query tracking, caching, budget guard and reward handling around an Ehrlich oracle.

Every oracle score in an experiment should come through :class:`TrackedOracle`,
so that query counts are complete and comparable between methods.

Counters
--------
A *submission* is one sequence in one successful :meth:`TrackedOracle.score`
call. Two submissions are the *same sequence* when they have the same states in
the same order.

``oracle_calls_total``
    Number of submissions. A sequence submitted five times counts five.
``oracle_calls_unique``
    Number of distinct sequences among all submissions. This equals the number
    of sequences the underlying oracle evaluated and is what the budget limits.
``cache_hits``
    Submissions answered without a new evaluation: the sequence was submitted
    earlier, either in an earlier call (including before a restart) or earlier
    in the same batch.

Always ``oracle_calls_total == oracle_calls_unique + cache_hits``.

A call that raises counts nothing: a batch that is malformed, would exceed the
budget, or cannot be written to the ledger leaves all three counters and the
cache exactly as they were, and a failed ledger write is rolled back. Counters
belong to one ``TrackedOracle``, that is, to one experiment. See docs/ORACLE.md.

Identity
--------
``experiment_id`` names the optimization run and never changes across restarts.
``config`` (optional) is fingerprinted and must also match on resume.
``session_id`` is generated each time a ``TrackedOracle`` is constructed, so the
ledger shows which process execution wrote each record.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_RECORD_FIELDS = frozenset(
    {
        "call_index", "batch_index", "batch_size", "experiment_id", "config_fingerprint",
        "session_id", "instance_id", "sequence", "raw_score", "feasible", "reward", "cache_hit",
    }
)


class OracleBudgetExceeded(RuntimeError):
    """Raised before any evaluation when a batch would exceed the query budget."""


class LedgerPathError(OSError):
    """The ledger path exists but is not a regular file, and is not a directory either.

    A directory raises the built-in ``IsADirectoryError`` instead. Both are
    ``OSError`` subclasses and are raised before any sequence is evaluated.
    """


def fingerprint_config(config: Mapping[str, Any]) -> str:
    """Short stable hash of a JSON-serializable experiment configuration."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _reject_constant(name: str):
    raise ValueError(f"non-standard JSON value {name}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class ScoreResult:
    """Scores for one batch, all arrays of shape (n,), in submission order."""

    raw: np.ndarray        # float64 oracle value: feasible in [0, 1], infeasible -inf
    feasible: np.ndarray   # bool
    reward: np.ndarray     # float64, always finite: raw if feasible, else infeasible_reward
    cache_hit: np.ndarray  # bool: answered without a new oracle evaluation


class TrackedOracle:
    """Wrap an oracle (``EhrlichOracle`` or ``HoloEhrlich``) with a cache, counters and a ledger.

    Args:
        oracle: object with ``instance_id``, ``as_batch(X)`` and ``score(X)``.
        infeasible_reward: finite reward reported for infeasible (``-inf``)
            sequences. Raw scores are kept separately and never altered.
        budget: maximum ``oracle_calls_unique``; ``None`` means unlimited.
        ledger_path: JSONL file that gets one record per submission.
        resume: continue from an existing ledger, restoring cache and counters.
            Without it, an existing ledger is an error rather than being
            appended to or overwritten. With it and no file, start fresh.
        experiment_id: stable name of the optimization run, e.g.
            ``"isotropic_es-seed42"``. Required with a ledger. A ledger can only
            be resumed under the experiment_id that wrote it.
        config: JSON-serializable description of the run (method, seeds,
            hyperparameters). Its fingerprint is stored in every record and must
            match on resume.

    Each ``score`` call is all or nothing. If the ledger write fails, the file
    is cut back to its previous length before the error is raised. On resume,
    the ledger is validated in full, and records of a call that was interrupted
    while being written are dropped from its end (with a warning), so the
    restored state is that of the last completed call.
    """

    def __init__(
        self,
        oracle: Any,
        *,
        infeasible_reward: float = -1.0,
        budget: int | None = None,
        ledger_path: str | Path | None = None,
        resume: bool = False,
        experiment_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if not np.isfinite(infeasible_reward):
            raise ValueError("infeasible_reward must be finite")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 0):
            raise ValueError(f"budget must be a non-negative integer or None, got {budget!r}")
        if experiment_id is not None and (not isinstance(experiment_id, str) or not experiment_id):
            raise ValueError("experiment_id must be a non-empty string")
        if ledger_path is not None and experiment_id is None:
            raise ValueError("a ledger needs an experiment_id that identifies the optimization run")

        self.oracle = oracle
        self.infeasible_reward = float(infeasible_reward)
        self.budget = None if budget is None else int(budget)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._experiment_id = experiment_id
        self._config_fingerprint = None if config is None else fingerprint_config(config)
        self._session_id = uuid.uuid4().hex[:12]

        self._cache: dict[tuple[int, ...], float] = {}
        self.oracle_calls_total = 0
        self.cache_hits = 0
        self._next_batch_index = 0
        self._committed_bytes = 0       # ledger length after the last completed call
        self._rollback_pending = False  # a failed write could not be undone yet

        if self.ledger_path is not None and self.ledger_path.exists():
            self._require_regular_ledger()
            if not resume:
                raise FileExistsError(f"{self.ledger_path} exists; pass resume=True to continue it")
            self._load_ledger()

    # ---------------------------------------------------------------- identity

    @property
    def experiment_id(self) -> str | None:
        """The optimization run this tracker belongs to. Fixed for the life of the ledger."""
        return self._experiment_id

    @property
    def config_fingerprint(self) -> str | None:
        return self._config_fingerprint

    @property
    def session_id(self) -> str:
        """Identifies this process execution. A restart gets a new one."""
        return self._session_id

    # ---------------------------------------------------------------- counters

    @property
    def oracle_calls_unique(self) -> int:
        return len(self._cache)

    @property
    def budget_remaining(self) -> int | None:
        """New evaluations still allowed; ``None`` if unlimited. Never negative."""
        return None if self.budget is None else max(0, self.budget - self.oracle_calls_unique)

    def counters(self) -> dict[str, int]:
        return {
            "oracle_calls_total": self.oracle_calls_total,
            "oracle_calls_unique": self.oracle_calls_unique,
            "cache_hits": self.cache_hits,
        }

    # ----------------------------------------------------------------- scoring

    def score(self, X: Any, context: dict[str, Any] | None = None) -> ScoreResult:
        """Score a batch of sequences.

        Raises ``ValueError`` for malformed sequences and
        :class:`OracleBudgetExceeded` if the batch needs more new evaluations
        than the budget allows. If the ledger path exists but is not a regular
        file, raises ``IsADirectoryError`` or :class:`LedgerPathError` (both
        ``OSError``) before anything is evaluated. Any exception leaves counters
        and cache unchanged and the ledger at its previous length. ``context`` (e.g. step
        and perturbation index) is copied into the ledger and must be strict
        JSON (no NaN or infinity). An empty batch is a no-op.
        """
        keys = [tuple(row) for row in self.oracle.as_batch(X).tolist()]
        if keys and self.ledger_path is not None:
            self._check_ledger_length()
        new = list(dict.fromkeys(k for k in keys if k not in self._cache))
        # Only new evaluations can be refused; cache hits are free even when over budget.
        if new and self.budget is not None and self.oracle_calls_unique + len(new) > self.budget:
            raise OracleBudgetExceeded(
                f"batch needs {len(new)} new evaluations but only {self.budget_remaining} "
                f"of {self.budget} remain"
            )

        new_values: dict[tuple[int, ...], float] = {}
        if new:
            values = np.asarray(self.oracle.score(np.asarray(new, dtype=np.int64)), dtype=np.float64)
            if values.shape != (len(new),) or np.isnan(values).any() or np.isposinf(values).any():
                raise RuntimeError("oracle returned scores of the wrong shape, NaN or +inf")
            new_values = dict(zip(new, values.tolist()))

        seen: set[tuple[int, ...]] = set()
        cache_hit = np.empty(len(keys), dtype=bool)
        raw = np.empty(len(keys), dtype=np.float64)
        for i, key in enumerate(keys):
            cache_hit[i] = key in self._cache or key in seen  # a repeat inside the batch is a hit
            seen.add(key)
            raw[i] = new_values[key] if key in new_values else self._cache[key]
        feasible = np.isfinite(raw)
        reward = np.where(feasible, raw, self.infeasible_reward)

        # Write first, then commit: if the write fails nothing has changed.
        if keys and self.ledger_path is not None:
            self._append_ledger(self._encode_records(keys, raw, feasible, reward, cache_hit, context))
        if keys:
            self._cache.update(new_values)
            self.oracle_calls_total += len(keys)
            self.cache_hits += int(cache_hit.sum())
            self._next_batch_index += 1
        return ScoreResult(raw=raw, feasible=feasible, reward=reward, cache_hit=cache_hit)

    # ------------------------------------------------------------ ledger: write

    def _encode_records(self, keys, raw, feasible, reward, cache_hit, context) -> bytes:
        lines = []
        for i, key in enumerate(keys):
            record = {
                "call_index": self.oracle_calls_total + i,
                "batch_index": self._next_batch_index,
                "batch_size": len(keys),
                "experiment_id": self._experiment_id,
                "config_fingerprint": self._config_fingerprint,
                "session_id": self._session_id,
                "instance_id": self.oracle.instance_id,
                "sequence": list(key),
                "raw_score": float(raw[i]) if feasible[i] else None,  # None means -inf
                "feasible": bool(feasible[i]),
                "reward": float(reward[i]),
                "cache_hit": bool(cache_hit[i]),
            }
            if context:
                record["context"] = context
            lines.append(json.dumps(record, allow_nan=False))
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _require_regular_ledger(self) -> None:
        """Refuse a ledger path that exists but is not a regular file (a directory, FIFO, device...)."""
        path = self.ledger_path
        if path.is_dir():
            raise IsADirectoryError(errno.EISDIR, "ledger path is a directory, not a file", str(path))
        if path.exists() and not path.is_file():
            raise LedgerPathError(errno.EINVAL, "ledger path exists but is not a regular file", str(path))

    def _check_ledger_length(self) -> None:
        """Make sure the ledger is a regular file that ends where the last completed call ended."""
        path = self.ledger_path
        self._require_regular_ledger()
        size = path.stat().st_size if path.exists() else 0
        if size == self._committed_bytes:
            self._rollback_pending = False
        elif self._rollback_pending and size > self._committed_bytes:
            os.truncate(path, self._committed_bytes)  # finish the rollback that failed earlier
            self._rollback_pending = False
        else:
            raise RuntimeError(
                f"{path} is {size} bytes but this tracker last left it at {self._committed_bytes}; "
                "it was changed from outside (is another process writing to it?)"
            )

    def _append_ledger(self, payload: bytes) -> None:
        path = self.ledger_path
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("ab") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        except BaseException as err:
            # Undo whatever part of the call reached the file.
            try:
                if existed:
                    os.truncate(path, self._committed_bytes)
                elif path.exists():
                    path.unlink()
            except OSError as rollback_err:
                self._rollback_pending = True
                raise OSError(
                    f"writing to {path} failed ({err!r}) and the partial write could not be rolled back "
                    f"({rollback_err!r}); the next score() call, or a restart with resume=True, will repair it"
                ) from err
            raise
        self._committed_bytes += len(payload)

    # ------------------------------------------------------------- ledger: read

    def _load_ledger(self) -> None:
        """Validate the ledger and restore state, dropping an interrupted final call if there is one."""
        path = self.ledger_path
        data = path.read_bytes()
        *complete, tail = data.split(b"\n")  # tail is b"" unless the last line was cut short

        def fail(line_no: int, message: str):
            raise ValueError(f"{path}:{line_no}: {message}")

        # 1. Every complete line is strict JSON with the expected fields and belongs
        #    to this experiment. Checked before anything is dropped, so that one
        #    experiment can never truncate another's ledger.
        records: list[dict[str, Any]] = []
        ends: list[int] = []  # byte offset just past each complete line
        offset = 0
        for line_no, line in enumerate(complete, 1):
            offset += len(line) + 1
            try:
                record = json.loads(line, parse_constant=_reject_constant)
            except ValueError as err:
                raise ValueError(f"{path}:{line_no} is not valid JSON; the ledger is corrupt") from err
            if not isinstance(record, dict) or not _RECORD_FIELDS <= record.keys():
                fail(line_no, "is not a ledger record (fields missing)")
            if record["instance_id"] != self.oracle.instance_id:
                fail(line_no, f"is for oracle instance {record['instance_id']}, not {self.oracle.instance_id}")
            if record["experiment_id"] != self._experiment_id:
                fail(line_no, f"belongs to experiment {record['experiment_id']!r}, not {self._experiment_id!r}")
            if record["config_fingerprint"] != self._config_fingerprint:
                fail(
                    line_no,
                    f"was written with config fingerprint {record['config_fingerprint']}, "
                    f"not {self._config_fingerprint}; the experiment configuration changed",
                )
            records.append(record)
            ends.append(offset)

        # 2. Batches are numbered 0, 1, 2, ... and each has exactly batch_size
        #    consecutive records. Only the last may be short: an interrupted call.
        keep = len(records)
        start = ordinal = 0
        while start < len(records):
            size = records[start]["batch_size"]
            if not _is_int(size) or size < 1:
                fail(start + 1, f"has batch_size {size!r}")
            members = records[start : start + size]
            for j, record in enumerate(members):
                if record["batch_index"] != ordinal or record["batch_size"] != size:
                    fail(start + j + 1, f"does not fit batch {ordinal} of size {size}")
            if len(members) < size:
                keep = start
                break
            start += size
            ordinal += 1

        # 3. Each kept record is internally consistent and consistent with the
        #    cache rebuilt from the records before it.
        cache: dict[tuple[int, ...], float] = {}
        hits = 0
        for i, record in enumerate(records[:keep]):
            line_no = i + 1
            if record["call_index"] != i:
                fail(line_no, f"has call_index {record['call_index']}, expected {i}")
            sequence, raw, feasible = record["sequence"], record["raw_score"], record["feasible"]
            if not isinstance(sequence, list) or not all(_is_int(s) for s in sequence):
                fail(line_no, "has a sequence that is not a list of integers")
            if not isinstance(feasible, bool) or not isinstance(record["cache_hit"], bool):
                fail(line_no, "has a non-boolean feasible or cache_hit")
            if raw is not None and (isinstance(raw, bool) or not isinstance(raw, (int, float))):
                fail(line_no, f"has raw_score {raw!r}")
            if feasible != (raw is not None):
                fail(line_no, f"has feasible={feasible} but raw_score={raw!r}")
            if feasible and record["reward"] != raw:
                fail(line_no, f"has reward {record['reward']!r} but raw_score {raw!r}")
            if not feasible and record["reward"] != self.infeasible_reward:
                fail(line_no, f"was written with infeasible_reward={record['reward']!r}, not {self.infeasible_reward}")

            key = tuple(sequence)
            value = float(raw) if feasible else -np.inf
            if key in cache:
                if cache[key] != value:
                    fail(line_no, "repeats an earlier sequence with a different raw score")
                if not record["cache_hit"]:
                    fail(line_no, "repeats an earlier sequence but is not marked as a cache hit")
                hits += 1
            else:
                if record["cache_hit"]:
                    fail(line_no, "is marked as a cache hit but its sequence was not seen before")
                cache[key] = value
        if cache:
            try:
                self.oracle.as_batch(np.asarray(list(cache), dtype=np.int64))
            except ValueError as err:
                raise ValueError(f"{path} contains sequences that are not valid for this oracle: {err}") from err

        # 4. Drop the interrupted call, if any, and adopt the state.
        keep_bytes = ends[keep - 1] if keep else 0
        if keep_bytes < len(data):
            dropped = len(records) - keep + (1 if tail else 0)
            warnings.warn(
                f"{path}: dropped {dropped} trailing record(s) from an interrupted score() call",
                RuntimeWarning,
                stacklevel=3,
            )
            os.truncate(path, keep_bytes)
        self._cache = cache
        self.oracle_calls_total = keep
        self.cache_hits = hits
        self._next_batch_index = ordinal if keep == len(records) else records[keep]["batch_index"]
        self._committed_bytes = keep_bytes
