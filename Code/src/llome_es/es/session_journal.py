"""The journal of a run's units of work, the soft time limit of a session, and the reconciliation of attempts and oracle submissions.

A run is made in sessions (processes). A session can end in three ways: its
work is done or it reached a stop point; it ended itself before its time limit
(``SoftStop``); or it was killed (a pod stopped by its guard, a crash). In the
last case a unit of work may have been generated and scored without being
recorded as done: the oracle's ledger then holds submissions that the run's
own log does not, and the resumed run makes the unit again (its sequences are
answered from the oracle's cache, as new ledger rows). Nothing is deleted. This
module keeps what is needed to account for it:

``units.jsonl``  One line when a unit starts (its stable id, its kind, the
    generation attempts or oracle submissions it will make, the session and
    the oracle's session id) and one when it is on disk. A unit that was
    started and has no line saying it is done was interrupted. Appended and
    synced line by line; a final line cut short is dropped when read.

``checkpoint/session.json``  The state of the session in progress, rewritten
    when a unit starts and when it is on disk: what was last started and last
    completed. A
    session that was killed leaves it behind with ``state: "running"``; the
    next session records it as aborted, with this last known state.

**The soft time limit.** With a ``deadline`` (seconds since the epoch) a
session ends itself *between* units: before a unit starts, if the time left is
less than the time reserved for a unit of its kind, ``SoftStop`` is raised.
Every unit before it is on disk, the model holds the committed mean, and the
caller closes the session as it closes any other (restores the adapter, runs
its integrity checks, writes its record). A unit is never cut.

``reconcile`` reads the three records side by side: the units the run's log
holds (logical), the units that were started (physical, replays included) and
the ledger's rows by unit and session.

Every event carries the time it was written (``epoch``), so that the wall time
of a unit and the time a session spent between units can be read afterwards
(``unit_timings``). ``ResourceSampler`` records what a session used: the GPU's
utilization and memory, the process's CPU time and its peak tensor memory.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .iterative import _write_atomic
from .iterative_v2 import Stopped

JOURNAL = "units.jsonl"
HEARTBEAT = "session.json"
#: Seconds a unit of each kind may need: a session does not start one with less time left. The refinement of a round is one unit.
RESERVE = {"evaluation": 60.0, "refinement": 900.0, "acquisition": 60.0}
#: What a session checks when it closes. An aborted session ran none of them.
CLOSING_CHECKS = ("model_at_the_committed_mean_when_the_session_ended", "lora_a_unchanged", "sft_adapter_restored_bit_for_bit_at_the_end", "base_weights_unchanged",
                  "adapter_file_unchanged", "validation_loss_of_restored_adapter_unchanged", "no_file_outside_the_runs_inputs")


class SoftStop(Stopped):
    """The session ended itself before its time limit, between two units of work."""


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_units(path: Path) -> list[dict[str, Any]]:
    """The events of ``units.jsonl``. A final line cut short by an interrupted write is dropped (the file is left as it is)."""
    if not Path(path).exists():
        return []
    events = []
    for line in Path(path).read_bytes().split(b"\n"):
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break  # only the last line can be incomplete: every earlier one was synced before the next was written
    return events


class SessionJournal:
    """One session's side of the journal. ``session`` is its position among the run's sessions (from 0), ``oracle_session`` the session id in the oracle's ledger rows."""

    def __init__(self, out_dir: Path, *, session: int, oracle_session: "str | None" = None, deadline: "float | None" = None, reserve: "Mapping[str, float] | None" = None,
                 clock: Callable[[], float] = time.time, process_id: "int | None" = None) -> None:
        self.out_dir, self.session, self.oracle_session, self.deadline, self.clock = Path(out_dir), session, oracle_session, deadline, clock
        self.reserve = {**RESERVE, **dict(reserve or {})}
        if any(not isinstance(v, (int, float)) or v < 0 for v in self.reserve.values()):
            raise ValueError("the time reserved for a unit is a non-negative number of seconds")
        self.path = self.out_dir / JOURNAL
        self.heartbeat_path = self.out_dir / "checkpoint" / HEARTBEAT
        self.state: dict[str, Any] = {"session": session, "oracle_session": oracle_session, "state": "running", "process_id": os.getpid() if process_id is None else process_id,
                                      "started_utc": utc_now(), "updated_utc": None, "soft_deadline_epoch": deadline, "reserve_seconds": self.reserve,
                                      "last_started_unit": None, "last_completed_unit": None, "last_committed_round": None, "units_started": 0, "units_completed": 0,
                                      "attempts_of_completed_units": 0, "submissions_of_completed_units": 0, "closing_checks": "not run"}
        self._open: dict[str, dict[str, Any]] = {}
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        self._heartbeat()

    # ---------------------------------------------------------------- writing

    def _append(self, event: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _heartbeat(self) -> None:
        self.state["updated_utc"] = utc_now()
        _write_atomic(self.heartbeat_path, json.dumps(self.state, indent=1, allow_nan=False) + "\n")

    def seconds_left(self) -> "float | None":
        return None if self.deadline is None else self.deadline - self.clock()

    def starts(self, unit: str, kind: str, *, attempts: int = 0, submissions: int = 0) -> None:
        """Before a unit is generated or scored. Raises ``SoftStop`` instead if the session's time limit leaves less than the unit's reserve."""
        now = self.clock()  # one look at the clock: the time limit and the event's time
        left = None if self.deadline is None else self.deadline - now
        if left is not None and left < self.reserve.get(kind, 0.0):
            self.state.update(state="soft_stopped", stopped_before_unit=unit)
            self._heartbeat()
            raise SoftStop(f"soft time limit: {left:.0f} s left, fewer than the {self.reserve.get(kind, 0.0):.0f} s reserved for a unit of kind {kind}; stopped before unit {unit}")
        event = {"event": "started", "unit": unit, "kind": kind, "attempts": int(attempts), "submissions": int(submissions), "session": self.session,
                 "oracle_session": self.oracle_session, "utc": utc_now(), "epoch": round(now, 3)}
        self._append(event)
        self._open[unit] = event
        self.state.update(last_started_unit=unit, units_started=self.state["units_started"] + 1)
        self._heartbeat()  # a killed session then names the unit it was in

    def done(self, unit: str, kind: str) -> None:
        """When a unit is on disk. A round's commit is reported the same way (kind ``round``; it was never started as a unit)."""
        started = self._open.pop(unit, None)
        self._append({"event": "committed" if kind == "round" else "done", "unit": unit, "kind": kind, "session": self.session, "oracle_session": self.oracle_session,
                      "utc": utc_now(), "epoch": round(self.clock(), 3)})
        if kind == "round":
            self.state["last_committed_round"] = int(unit[1:3])
        else:
            self.state.update(last_completed_unit=unit, units_completed=self.state["units_completed"] + 1)
            if started is not None:
                self.state["attempts_of_completed_units"] += started["attempts"]
                self.state["submissions_of_completed_units"] += started["submissions"]
        self._heartbeat()

    def close(self, state: str, checks: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
        """The session ended in an orderly way: ``closed`` (done or a stop point) or ``soft_stopped``. Returns the final state."""
        self.state.update(state=state, ended_utc=utc_now(), closing_checks=dict(checks) if checks is not None else "not run")
        self._heartbeat()
        return dict(self.state)


def left_behind(out_dir: Path) -> "dict[str, Any] | None":
    """The state of a session that did not close: the heartbeat of a killed session. ``None`` if the last session closed, or none was started."""
    path = Path(out_dir) / "checkpoint" / HEARTBEAT
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    return state if state.get("state") == "running" else None


def aborted_record(state: Mapping[str, Any]) -> dict[str, Any]:
    """What is recorded for a session that was killed: its last known state, and that none of the closing checks ran."""
    return {"aborted": True, "last_known_state": {k: state.get(k) for k in ("updated_utc", "last_started_unit", "last_completed_unit", "last_committed_round", "units_started",
                                                                            "units_completed", "attempts_of_completed_units", "submissions_of_completed_units",
                                                                            "soft_deadline_epoch")},
            "integrity_checks_not_run": list(CLOSING_CHECKS),
            "note": "the process ended without closing its session (stopped pod, crash or kill); the units it completed are on disk and are replayed by the next session, "
                    "the unit it had started, if any, is made again"}


# ---------------------------------------------------------------- timings and resources


def unit_timings(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The wall time of every unit that was completed, from the journal: one record per unit (its last completed attempt), in the order the units were done.

    ``seconds`` is the time between the line written when the unit started
    and the line written when it was on disk: for an evaluation it holds the
    perturbation, the generation, the scoring, the restoration and the write.
    ``gap_before`` is the time since the session's previous event (the work
    between units: selecting a panel, the update, a round's commit), ``None``
    for a session's first unit. Events without ``epoch`` are skipped.
    """
    out: dict[tuple, dict[str, Any]] = {}
    open_: dict[tuple, Mapping[str, Any]] = {}
    last: dict[int, float] = {}
    for e in events:
        if "epoch" not in e:
            continue
        key = (e["unit"], e["session"])
        if e["event"] == "started":
            open_[key] = {**e, "gap_before": e["epoch"] - last[e["session"]] if e["session"] in last else None}
        elif e["event"] == "done" and key in open_:
            s = open_.pop(key)
            out[e["unit"]] = {"unit": e["unit"], "kind": e["kind"], "session": e["session"], "attempts": s["attempts"], "submissions": s["submissions"],
                              "started_epoch": s["epoch"], "seconds": round(e["epoch"] - s["epoch"], 3),
                              "gap_before": None if s["gap_before"] is None else round(s["gap_before"], 3)}
        last[e["session"]] = e["epoch"]
    return sorted(out.values(), key=lambda u: u["started_epoch"])


class ResourceSampler:
    """What a session used. Samples the GPU through ``nvidia-smi`` in a thread and never raises into the run: without a GPU, or without the program, it records none.

    ``stop`` returns the wall and CPU time of the process since ``start``, the
    mean and the largest sampled GPU utilization, the largest sampled GPU
    memory in use (of the whole device), and the peak tensor memory PyTorch
    allocated (``torch.cuda.max_memory_allocated``), when a GPU is in use.
    """

    COMMAND = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits")

    def __init__(self, interval: float = 5.0, command: "tuple[str, ...] | None" = None) -> None:
        if not interval > 0:
            raise ValueError("the sampling interval is a positive number of seconds")
        self.interval, self.command = float(interval), tuple(command if command is not None else self.COMMAND)
        self.samples: list[tuple[float, float]] = []
        self.failures = 0
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._wall = self._cpu = None

    def sample(self) -> bool:
        try:
            line = subprocess.run(self.command, capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()[0]
            utilization, memory = (float(v) for v in line.split(","))
            self.samples.append((utilization, memory))
            return True
        except Exception:  # no GPU, no program, an unreadable line: the run goes on
            self.failures += 1
            return False

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            if not self.sample() and not self.samples and self.failures >= 3:
                return  # nothing to sample on this machine

    def start(self) -> "ResourceSampler":
        self._wall, self._cpu = time.perf_counter(), time.process_time()
        self._thread = threading.Thread(target=self._loop, name="resource-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        wall = time.perf_counter() - self._wall if self._wall is not None else None
        cpu = time.process_time() - self._cpu if self._cpu is not None else None
        out: dict[str, Any] = {"wall_seconds": None if wall is None else round(wall, 1), "process_cpu_seconds": None if cpu is None else round(cpu, 1),
                               "process_cpu_seconds_per_wall_second": round(cpu / wall, 3) if wall else None, "sample_interval_seconds": self.interval,
                               "gpu_samples": len(self.samples), "gpu_utilization_percent_mean": None, "gpu_utilization_percent_max": None,
                               "gpu_memory_used_mib_max": None, "torch_peak_memory_allocated_mib": None, "torch_peak_memory_reserved_mib": None}
        if self.samples:
            utilization, memory = zip(*self.samples)
            out.update(gpu_utilization_percent_mean=round(sum(utilization) / len(utilization), 1), gpu_utilization_percent_max=max(utilization), gpu_memory_used_mib_max=max(memory))
        try:
            import torch

            if torch.cuda.is_available():
                out.update(torch_peak_memory_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                           torch_peak_memory_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
        except Exception:
            pass
        return out


# ---------------------------------------------------------------- reconciliation


def reconcile(events: Iterable[Mapping[str, Any]], ledger: Iterable[Mapping[str, Any]], logical: Mapping[str, Mapping[str, int]], *,
              scheduled_attempts: "int | None" = None) -> dict[str, Any]:
    """Generation attempts and oracle submissions of a run, logical against physical.

    ``events`` are the journal's lines; ``ledger`` the oracle's rows (each
    with ``session_id``, ``cache_hit`` and a ``context`` that names its
    ``unit``); ``logical`` maps every unit the run's own log holds to its
    ``attempts`` and ``submissions`` (parsed candidates, or the acquisition's
    selected ones).

    An *attempt at a unit* is one ``started`` event. It completed the unit if
    the journal says so, or, when no attempt of that unit is marked done, if
    it is the last one and the run's log holds the unit (the process ended
    between writing the unit and writing the journal). Every other attempt
    was interrupted; its generation was made, or begun, and is not part of the
    run's results. The ledger's rows of an interrupted attempt stay where they
    are and are counted here.
    """
    started: dict[str, list[dict[str, Any]]] = defaultdict(list)
    done: set[tuple[str, int]] = set()
    for e in events:
        if e["event"] == "started":
            started[e["unit"]].append(dict(e))
        elif e["event"] == "done":
            done.add((e["unit"], e["session"]))
    completing: dict[str, dict[str, Any]] = {}
    interrupted: list[dict[str, Any]] = []
    for unit, attempts in started.items():
        marked = [a for a in attempts if (unit, a["session"]) in done]
        winner = marked[-1] if marked else (attempts[-1] if unit in logical else None)
        if winner is not None:
            completing[unit] = winner
        interrupted += [a for a in attempts if a is not winner]
    rows: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    unnamed = 0
    for r in ledger:
        unit = (r.get("context") or {}).get("unit")
        if unit is None:
            unnamed += 1
        rows[(unit, r.get("session_id"))].append(r)
    completed_keys = {(unit, a["oracle_session"]) for unit, a in completing.items()}
    interrupted_keys = {(a["unit"], a["oracle_session"]) for a in interrupted} - completed_keys
    count = lambda keys: sum(len(rows[k]) for k in keys if k in rows)  # noqa: E731
    new = lambda keys: sum(not r["cache_hit"] for k in keys if k in rows for r in rows[k])  # noqa: E731
    total = sum(len(v) for v in rows.values())
    unique = sum(not r["cache_hit"] for v in rows.values() for r in v)
    other = total - count(completed_keys) - count(interrupted_keys)
    out = {
        "generation_attempts": {
            "scheduled_logical": scheduled_attempts,
            "completed_logical": sum(u["attempts"] for u in logical.values()),
            "physical_started_including_replays": sum(a["attempts"] for attempts in started.values() for a in attempts),
            "physical_of_completed_units": sum(a["attempts"] for a in completing.values()),
            "of_interrupted_units": sum(a["attempts"] for a in interrupted),
            "note": "an interrupted unit's attempts are the attempts it was started for: an upper bound on what it generated before it was cut",
        },
        "units": {"logical_completed": len(logical), "started": sum(len(v) for v in started.values()), "completed": len(completing), "interrupted": len(interrupted),
                  "started_more_than_once": sum(len(v) > 1 for v in started.values()), "logical_without_a_journal_entry": sorted(set(logical) - set(started))},
        "oracle_submissions": {
            "physical_ledger_rows": total, "of_completed_units": count(completed_keys), "of_interrupted_units": count(interrupted_keys),
            "of_no_journalled_unit": other, "without_a_unit_in_their_context": unnamed,
            "logical_parsed_or_selected": sum(u["submissions"] for u in logical.values()),
            "note": "the ledger holds the submissions that were not answered from the labels the run started with; the logical count includes those",
        },
        "oracle_evaluations": {"unique": unique, "cache_hits": total - unique, "new_in_completed_units": new(completed_keys), "new_first_made_in_an_interrupted_unit": new(interrupted_keys)},
        "interrupted": [{"unit": a["unit"], "kind": a["kind"], "session": a["session"], "attempts": a["attempts"], "ledger_rows": len(rows.get((a["unit"], a["oracle_session"]), [])),
                         "new_evaluations": sum(not r["cache_hit"] for r in rows.get((a["unit"], a["oracle_session"]), []))}
                        for a in interrupted if (a["unit"], a["oracle_session"]) not in completed_keys],
    }
    out["checks"] = {
        "every_ledger_row_belongs_to_a_journalled_unit": other == 0,
        "every_logical_unit_was_journalled": not out["units"]["logical_without_a_journal_entry"],
        "completed_logical_attempts_equal_the_attempts_of_completed_units": out["generation_attempts"]["completed_logical"] == out["generation_attempts"]["physical_of_completed_units"],
        "unique_evaluations_are_those_of_completed_and_interrupted_units": unique == new(completed_keys) + new(interrupted_keys),
    }
    return out
