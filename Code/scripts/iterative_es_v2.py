#!/usr/bin/env python
"""M4D-V2: iterative isotropic ES with sequence provenance and two matched controls.

    python scripts/iterative_es_v2.py --config configs/es/m4d_v2_integration_a.json --check
    python scripts/iterative_es_v2.py --config CONFIG --out-dir results/es/<new folder> [--stop-after ROUND[:PHASE]]
    python scripts/iterative_es_v2.py --config CONFIG --out-dir results/es/<folder> --resume [--stop-after ROUND[:PHASE]]
    python scripts/iterative_es_v2.py --out-dir results/es/<folder> --report-only
    python scripts/iterative_es_v2.py --compare results/es/<run> results/es/<the same run, interrupted and resumed>

One arm per configuration and output folder (``arm``: ``es``, ``fixed_center`` or
``frozen``); the round loop is ``llome_es.es.iterative_v2`` (read its docstring),
the archive with provenance ``llome_es.es.provenance``, the training panel
``llome_es.es.panels``, the cohort decomposition of the gradient
``llome_es.es.cohorts``. The instruction is docs/LLOME_ES_V2_INSTRUCTIONS.md, the
decisions taken after it and the state are in docs/ES_V2.md.

**What it starts from.** The selected SFT adapter (read, never written; the
search vector ``z`` scales ``lora_B`` relative to it) and the GA archive
(read-only): the cumulative archive at the start, the prompt pool of round 1
and the labels the oracle already knows. Nothing else: no development,
confirmatory or fixed ES training prompt, no sequence or label of an earlier ES
experiment, of a MargE run or of an offline study. The validation pairs of the
SFT dataset are read for one number per round (the validation loss of the
mean model, a drift diagnostic); they choose nothing.

**Approval.** A configuration runs only if its ``approval.approved`` is true.
``--check``, ``--report-only`` and ``--compare`` work without it.

**Oracle.** One ``TrackedOracle`` per arm, on its own ledger (``ledger.jsonl``
in the output folder), experiment id ``m4d-v2-<output folder name>``. The cap
is the number of new evaluations the schedule can produce at most (every
attempt of the reward evaluations and the acquisition allowance of every
round), so no evaluation is refused or truncated. A sequence of the GA archive
is answered from its label without a new evaluation; the GA's own cost is
reported next to the run's.

**Manifest and inputs.** A configuration may carry a ``manifest`` (GPU, package
versions, numerical settings); the run refuses to start on a machine that
differs from it. Every file the process opens under ``data/``, ``results/`` and
``checkpoints/`` is recorded, and the run stops before its next oracle call if
one of them is not among its inputs (the GA archive, the selected SFT
checkpoint and the record that names it, the SFT validation pairs, its own
folder).

**Reproducibility.** With ``numerics.deterministic_algorithms: true`` the run
sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` and
``torch.use_deterministic_algorithms(True)``.

**Interruptions.** ``--resume`` continues a run with the configuration it was
started with: reward evaluations are replayed from ``evals.jsonl``, a finished
refinement and a finished acquisition are read back, every completed round is
recomputed and compared with its saved mean and file hashes.
``--stop-after ROUND[:PHASE]`` stops a run on purpose (after phase A, B, D, T,
G or H of a round, or after the round's commit, I); it exists to test
resumption. ``--compare`` checks that two runs of one configuration, one of
them interrupted and resumed, are the same run, and writes
``resume_check.json`` into the second folder.

Outputs in the output folder: ``run.json`` (configuration, provenance, one
entry per session), ``iterative_es_v2.json`` (rounds, accounting, checks) and
``report.md`` (these three are committed); not committed: ``evals.jsonl``,
``ledger.jsonl``, ``archive.jsonl``, ``checkpoint/`` and ``rounds/round_NN/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from iterative_es import GA_ROOT, SELECTED, SFT_DATASET, verify_archive, verify_checkpoint  # noqa: E402
from run_marge import InputAudit, deterministic, manifest_mismatches, same_configuration, session_git  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

from llome_es.es.archive import SeededOracle  # noqa: E402
from llome_es.es.iterative import REWARD, SEED_DERIVATION, read_log  # noqa: E402
from llome_es.es.iterative_v2 import (CONTINUATION, ROUND_FILES, SEED_POLICY, SELECTION_METHOD, STOP_POINTS, V2_SEED_STREAMS, IterativeESV2, Stopped,  # noqa: E402
                                      V2Settings, comparable, totals)
from llome_es.es.panels import COHORTS, PANEL_VERSION  # noqa: E402
from llome_es.es.provenance import ProvenanceArchive  # noqa: E402
from llome_es.oracle import load_f2  # noqa: E402
from llome_es.search.seeds import DIVERSE_SELECTOR_VERSION  # noqa: E402

KINDS = ("integration_test", "pilot")
LEDGER = "ledger.jsonl"
RESULT = "iterative_es_v2.json"
ARM_TITLES = {"es": "A: iterative isotropic ES", "fixed_center": "B: fixed-center Gaussian population (never updated)", "frozen": "C: frozen SFT, equal-volume sampling"}
PHASE_TITLES = {"A": "Mean before", "B": "Population", "D": "Mean after", "T": "Mean at T of the search", "G": "Refinement (no oracle)", "H": "Acquisition", "round": "Round total"}
SCORED_PHASES = ("A", "B", "D", "T", "H")
DECLARED = {"mean_before": "A", "population": "B", "mean_after": "D", "mean_transfer": "T", "refinement": "G"}
PHASE_SHORT = {"A": "A", "B": "B", "D": "D", "T": "T", "H": "Acquisition"}
COLLECTION_COLUMNS = (("mean_before", "Mean before"), ("population", "Population"), ("mean_after", "Mean after"), ("mean_transfer", "Transfer"), ("refinement", "Refinement (R)"),
                      ("other", "Other (E)"), ("refinement_and_other", "R and E"), ("latest", "Latest (S)"), ("first_discovered", "First discovered"),
                      ("historical_only", "Historical only"), ("cumulative_archive", "Archive"))


class AuditedOracle(SeededOracle):
    """The run's oracle: before every call, the files the process has opened are checked against the run's inputs."""

    def __init__(self, tracked, initial, guard) -> None:
        super().__init__(tracked, initial)
        self._guard = guard

    def score(self, X, context=None):
        self._guard()
        return super().score(X, context)


def parse_args(doc: "str | None" = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=doc or __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--check", action="store_true", help="verify the configuration and its inputs, then stop")
    p.add_argument("--resume", action="store_true", help="continue the run in --out-dir")
    p.add_argument("--stop-after", metavar="ROUND[:PHASE]", help="stop on purpose after a phase of a round, or after the round (to test resumption)")
    p.add_argument("--report-only", action="store_true", help="rewrite the result file and report.md from what is in --out-dir")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN", "RESUMED_RUN"), help="check that two runs of one configuration are the same run")
    return p.parse_args()


# ---------------------------------------------------------------- verification before running


def verify_inputs(config: dict, settings_class: type = V2Settings, declared_phases: "dict[str, str] | None" = None) -> tuple[dict, list[dict], V2Settings]:
    """Check the configuration against the artifacts it names. Returns the checks, the GA rows and the settings; raises ``SystemExit`` on a mismatch. No model, no oracle call.

    ``settings_class`` and ``declared_phases`` (the phase behind every entry of the configuration's stated attempts) are those of the loop: M4D-V2's unless given.
    """
    declared_phases = DECLARED if declared_phases is None else declared_phases
    try:
        settings = settings_class.from_config(config)
    except (KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"the configuration's settings are not valid: {error!r}")
    if config.get("kind") not in KINDS:
        raise SystemExit(f"kind must be one of {KINDS}")
    par = config["parameterization"]
    if par["name"] != "rank_scaling" or par.get("initial_coordinates") != "zero":
        raise SystemExit("this script runs the rank-scaling parameterization from zero coordinates (the SFT adapter)")
    if config["oracle"]["budget"] != settings.oracle_upper_bound():
        raise SystemExit(f"the oracle cap must be the most new evaluations the schedule can make, {settings.oracle_upper_bound():,}: every attempt of the reward evaluations "
                         "and the acquisition allowance, in every round")
    scheduled, declared = settings.attempts_per_round(), config["scheduled_generation_attempts"]
    if (set(declared["per_round"]) != set(declared_phases) or any(declared["per_round"][name] != scheduled[phase] for name, phase in declared_phases.items())
            or declared["per_round_total"] != sum(scheduled.values()) or declared["run"] != settings.total_attempts()):
        raise SystemExit("the generation attempts stated in the configuration are not the ones its settings give")
    instance = load_f2()
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    rows, ledger_checked = verify_archive(config["initial_archive"], instance, max(settings.train_prompts, settings.elite_seeds))
    verify_checkpoint(config["checkpoint"])
    approval = config.get("approval", {})
    if not isinstance(approval.get("approved"), bool):
        raise SystemExit("the configuration must say whether it is approved (approval.approved: true or false)")
    numerics = config.get("numerics", {})
    if not isinstance(numerics.get("deterministic_algorithms", False), bool) or not isinstance(numerics.get("disable_tf32", False), bool):
        raise SystemExit("numerics.deterministic_algorithms and numerics.disable_tf32 must be true or false")
    manifest = config.get("manifest")
    if manifest is not None and (not isinstance(manifest, dict) or set(manifest) - {"device", "packages", "numerics", "note"} or not isinstance(manifest.get("device"), str)
                                 or not isinstance(manifest.get("packages"), dict) or not isinstance(manifest.get("numerics"), dict)):
        raise SystemExit("a manifest names the device, the package versions and the numerical settings the run must find")
    run_with = config.get("run_with", [])
    if not isinstance(run_with, list) or not all(isinstance(f, str) and f.startswith("results/") for f in run_with):
        raise SystemExit("run_with lists result folders, as paths from the repository's root")
    checks = {
        "config": config["name"], "kind": config["kind"], "arm": settings.arm, "approved": approval["approved"], "instance_id": instance.instance_id,
        "initial_archive_hash_matches": True, "initial_archive_scored_on_this_instance": True, "initial_archive_counters_match_summary": True,
        "initial_archive_ledger_checked": ledger_checked, "checkpoint_matches_selected_checkpoints_json": True,
        "rounds": settings.rounds, "generation_attempts_per_round": scheduled, "generation_attempts": settings.total_attempts(),
        "oracle_cap": config["oracle"]["budget"], "oracle_cap_covers_every_possible_new_evaluation": True,
        "train_temperature": settings.train_temperature, "transfer_temperature": settings.transfer_temperature, "master_seed": settings.master_seed,
        "has_manifest": manifest is not None, "deterministic_algorithms": deterministic(config),
        "development_prompts_read": False, "confirmatory_prompts_read": False, "fixed_es_training_prompts_read": False, "labels_of_other_experiments_read": False,
    }
    return checks, rows, settings


def oracle_config(config: dict, settings: V2Settings, lora: dict, adapter_hash: str) -> dict:
    """What the ledger's fingerprint covers: instance, checkpoint and adapter, arm, algorithm and hyperparameters, seeds, reward, initial dataset, numerics."""
    ck, numerics = config["checkpoint"], config.get("numerics", {})
    return {
        "purpose": "es_iterative_v2", "kind": config["kind"], "name": config["name"], "arm": settings.arm, "instance_id": config["instance_id"],
        "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash, "lora": lora},
        "parameterization": {k: config["parameterization"][k] for k in ("name", "dim", "initial_coordinates")},
        "algorithm": {"settings": settings.to_dict(), "seed_policy": SEED_POLICY, "seed_selector_version": DIVERSE_SELECTOR_VERSION, "panel_version": PANEL_VERSION,
                      "continuation": CONTINUATION, "selection_method": SELECTION_METHOD},
        "seeds": {"master": settings.master_seed, "derivation": SEED_DERIVATION, "streams": list(V2_SEED_STREAMS)},
        "reward": {"training": REWARD, "infeasible_reward": config["oracle"]["infeasible_reward"]},
        "initial_dataset": {"ga_run": config["initial_archive"]["ga_run"], "ga_sequences_sha256": config["initial_archive"]["sequences_sha256"]},
        "numerics": {"deterministic_algorithms": deterministic(config), "disable_tf32": bool(numerics.get("disable_tf32", False))},
    }


def parse_stop(text: "str | None", rounds: int, stop_points: tuple = STOP_POINTS) -> "tuple[int, str] | None":
    if text is None:
        return None
    head, colon, phase = text.partition(":")
    if not head.isdigit() or not 1 <= int(head) <= rounds or (colon and phase not in stop_points):
        raise SystemExit(f"--stop-after takes ROUND or ROUND:PHASE with a round of 1 to {rounds} and a phase of {stop_points}")
    return (int(head), phase or "I")


# ---------------------------------------------------------------- result


def write_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def ledger_counters(path: Path) -> "dict | None":
    """The tracked oracle's counters, from its ledger: one record per submission that was not answered from an initial label."""
    if not path.exists():
        return None
    records = read_jsonl(path)
    hits = sum(bool(r["cache_hit"]) for r in records)
    return {"oracle_calls_total": len(records), "oracle_calls_unique": len(records) - hits, "cache_hits": hits}


def accounting_summary(state: dict, rounds: list[dict], tracked: "dict | None") -> dict:
    """This run's oracle use by phase, next to the historical cost of the initial archive, and against the ledger."""
    t = totals(rounds)
    historical = state["initial_archive"]["historical_oracle"]
    new = t["round"]["new_oracle_evaluations"]
    out = {
        "by_phase": t,
        "historical_initial_archive": {**historical, "note": "evaluations made by the GA run that produced the initial archive; none repeated here"},
        "this_run": {"oracle_calls_unique": new, "oracle_submissions": t["round"]["oracle_submissions"], "cache_hits": t["round"]["cache_hits"],
                     "generation_attempts": t["round"]["generation_attempts"],
                     "gpu_seconds": round(t["round"]["generation_seconds"] + t["round"]["rescoring_seconds"], 1)},
        "end_to_end": {"unique_oracle_evaluations": historical["oracle_calls_unique"] + new,
                       "note": "Initial archive plus this run. Not included: the oracle queries of the earlier exploratory experiments, which informed the choice of checkpoint and "
                               "hyperparameters but supplied no sequence or label to this run."},
    }
    if tracked is not None:
        expected_total = t["round"]["oracle_submissions"] - t["round"]["cache_hits_from_initial_archive"]
        out["consistency"] = {
            "tracked_oracle": tracked,
            "new_evaluations_equal_tracked_unique": new == tracked["oracle_calls_unique"],
            "submissions_without_initial_labels_equal_tracked_total": expected_total == tracked["oracle_calls_total"],
            "unattributed_new_evaluations": tracked["oracle_calls_unique"] - new,
            "note": "the ledger also holds the evaluations of a round that is not complete yet; apart from that a difference can only arise if a run was interrupted between "
                    "scoring an evaluation and logging it (the redone evaluation then finds its sequences in the cache)",
        }
    return out


def trajectory(rounds: list[dict]) -> list[dict]:
    """The incumbent after every round against the cumulative costs: new evaluations, generation attempts, GPU seconds."""
    out, new, attempts, seconds = [], 0, 0, 0.0
    for r in rounds:
        a = r["accounting"]["round"]
        new, attempts, seconds = new + a["new_oracle_evaluations"], attempts + a["generation_attempts"], seconds + a["generation_seconds"] + a["rescoring_seconds"]
        out.append({"round": r["round"], "best_fitness": r["archive"]["best_fitness"], "oracle_calls_unique": new, "generation_attempts": attempts,
                    "gpu_seconds": round(seconds, 1), "archive_size": r["archive"]["size"], "archive_feasible": r["archive"]["feasible"]})
    return out


def derived_checks(arm: str, settings: V2Settings, rounds: list[dict], accounting: "dict | None") -> dict:
    """Checks that follow from the files alone (no model)."""
    scheduled = settings.attempts_per_round()
    out = {"generation_attempts_equal_the_schedule_in_every_round": all(r["accounting"][p]["generation_attempts"] == scheduled[p] for r in rounds for p in scheduled),
           "acquisition_never_above_its_allowance": all(r["refinement"]["selected"] <= settings.acquisition_candidates for r in rounds)}
    if accounting and "consistency" in accounting:
        out["phase_accounting_equals_the_ledger"] = bool(accounting["consistency"]["new_evaluations_equal_tracked_unique"]
                                                         and accounting["consistency"]["submissions_without_initial_labels_equal_tracked_total"])
    if arm == "frozen":
        out["frozen_arm_has_no_gradient_and_no_update"] = all(isinstance(r["gradient"], str) and isinstance(r["update"], str) for r in rounds)
    else:
        deviations = [max(r["gradient"]["cohort_decomposition"]["identity"][k] for k in ("max_abs_deviation", "max_abs_deviation_from_the_update_gradient")) for r in rounds]
        out["cohort_gradients_recombine_to_the_gradient"] = all(d <= 1e-12 for d in deviations)
        out["largest_deviation_of_the_recombined_gradient"] = max(deviations, default=None)
    if arm != "es":
        out["mean_is_the_sft_adapter_in_every_round"] = all(not any(r["z"]) for r in rounds)
        out["mean_after_identical_to_mean_before_in_every_round"] = all(r["after_identical_to_before"] for r in rounds)
    return out


def build_result(state: dict, rounds: list[dict], tracked: "dict | None", settings_class: type = V2Settings, checks: "Callable | None" = None) -> dict:
    config = state["config"]
    settings = settings_class.from_config(config)
    checks = derived_checks if checks is None else checks
    accounting = accounting_summary(state, rounds, tracked) if rounds else None
    sessions = state["sessions"]
    closed = [s for s in sessions if "ended_utc" in s]
    last = closed[-1] if closed else {}
    finished = len(rounds) == settings.rounds
    return {
        "run": state["run"], "arm": settings.arm, "config_name": config["name"], "kind": config["kind"], "config_file": state["config_file"], "config_sha256": state["config_sha256"],
        "config": config, "settings": settings.to_dict(),
        "schedule": {"generation_attempts_per_round": settings.attempts_per_round(), "generation_attempts": settings.total_attempts(), "oracle_cap": settings.oracle_upper_bound()},
        "checkpoint": state["checkpoint"], "initial_archive": state["initial_archive"], "oracle": {**state["oracle"], **(tracked or {})},
        "completed_rounds": len(rounds), "finished": finished, "rounds": rounds, "trajectory": trajectory(rounds), "accounting": accounting,
        "final": ({"z": rounds[-1]["z"], "z_sha256": rounds[-1]["z_sha256"], "best_fitness": rounds[-1]["archive"]["best_fitness"], "best_sequence": rounds[-1]["archive"]["best_sequence"],
                   "best_first_round": rounds[-1]["archive"]["best_first_round"], "best_first_source": rounds[-1]["archive"]["best_first_source"],
                   "archive_size": rounds[-1]["archive"]["size"], "archive_feasible": rounds[-1]["archive"]["feasible"]} if rounds else None),
        "unperturbed_validation_loss": state.get("unperturbed_validation_loss"),
        "checks": {**state.get("input_checks", {}), **last.get("checks", {}), **checks(settings.arm, settings, rounds, accounting),
                   "every_session_closed": len(closed) == len(sessions),
                   "no_file_outside_the_runs_inputs_in_any_session": all(not s.get("inputs_audit", {}).get("files_outside_the_runs_inputs") for s in closed)},
        "cost": {"sessions": len(sessions), "wall_seconds_all_sessions": round(sum(s.get("wall_seconds", 0.0) for s in sessions), 1),
                 "gpu_seconds": accounting["this_run"]["gpu_seconds"] if accounting else 0.0,
                 "gpu_seconds_note": "generation and likelihood rescoring; not included: loading the model, the validation-loss diagnostic, replaying completed rounds",
                 "device": state["device"]["name"]},
        "sessions": sessions, "numerics": state["numerics"], "device": state["device"], "packages": state["packages"], "git": state["git"],
        "environment": state["environment"], "created_utc": state["created_utc"],
    }


def write_outputs(out_dir: Path, variant: "Variant | None" = None) -> dict:
    """The result file (``iterative_es_v2.json``) and ``report.md`` from ``run.json``, the round summaries and the ledger. No model, no oracle call."""
    variant = V2 if variant is None else variant
    state = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    rounds_path = out_dir / "checkpoint" / "rounds.json"
    rounds = json.loads(rounds_path.read_text(encoding="utf-8")) if rounds_path.exists() else []
    result = variant.build_result(state, rounds, ledger_counters(out_dir / LEDGER))
    write_json(out_dir / variant.result, result)
    with (out_dir / "report.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(variant.render_report(result))
    return result


# ---------------------------------------------------------------- report


def x1000(v: "float | None", digits: int = 3) -> str:
    return "n/a" if v is None else f"{1000 * v:.{digits}f}"


def pct(v: "float | None", digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}"


def num(v: "float | None", digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}g}"


def frontier_sections(result: dict, scored: tuple = SCORED_PHASES, titles: "dict | None" = None, short: "dict | None" = None) -> list[str]:
    """The frontier against the oracle use, and its attribution to the phases that score sequences (``scored``, in the order their labels are acquired)."""
    titles, short = PHASE_TITLES if titles is None else titles, PHASE_SHORT if short is None else short
    rounds, ia, acc = result["rounds"], result["initial_archive"], result["accounting"]
    hist = acc["historical_initial_archive"]
    lines = ["## Frontier and oracle use", "",
              f"Initial archive: {ia['sequences']:,} sequences ({ia['feasible']:,} feasible), best fitness {ia['best_fitness']:g}; it cost the GA run {hist['oracle_calls_unique']:,} oracle "
              f"evaluations ({hist['oracle_calls_total']:,} submissions), none of them repeated here.", "",
              "| Round | Best feasible fitness | First found in | Archive (feasible) | New sequences | New oracle evaluations: " + " | ".join(short[p] for p in scored)
              + " | Round | Cumulative | Generation attempts, cumulative | GPU seconds, cumulative |",
              "|" + "---|" * (9 + len(scored))]
    for r, tr in zip(rounds, result["trajectory"]):
        a, ac = r["archive"], r["accounting"]
        where = "initial GA archive" if a["best_first_round"] == 0 else f"round {a['best_first_round']}, phase {a['best_first_phase']} ({a['best_first_source']})"
        lines.append(f"| {r['round']} | {a['best_fitness']:g} | {where} | {a['size']:,} ({a['feasible']:,}) | {a['new_sequences']:,} | "
                     + " | ".join(f"{ac[p]['new_oracle_evaluations']:,}" for p in scored)
                     + f" | {ac['round']['new_oracle_evaluations']:,} | {tr['oracle_calls_unique']:,} | {tr['generation_attempts']:,} | {tr['gpu_seconds']:.0f} |")

    lines += ["", "## Frontier attribution by phase", "",
              "Per phase: the best fitness it scored, and in brackets the distinct sequences above the incumbent the round started with. An incumbent discovery is a sequence fitter than"
              " everything scored before it, in the order the labels were acquired; it is attributed to the one phase that scored it first.", "",
              "| Round | Incumbent at the start | " + " | ".join(titles[p] for p in scored) + " | Incumbent discoveries (phase: fitness) |", "|" + "---|" * (3 + len(scored))]
    for r in rounds:
        f = r["frontier"]
        cells = " | ".join(f"{num(f['by_phase'][p]['best_fitness'], 6)} ({f['by_phase'][p]['distinct_above_round_start_incumbent']})" for p in scored)
        events = ", ".join(f"{e['phase']}: {e['fitness']:g}" for e in f["incumbents"]) or "none"
        lines.append(f"| {r['round']} | {f['round_start_incumbent']:g} | {cells} | {events} |")
    events = [(r["round"], e) for r in rounds for e in r["frontier"]["incumbents"]]
    if events:
        lines += ["", "Incumbent discoveries, in order:", ""]
        for t, e in events:
            origin = (f"refinement ({e['mode']}, step {e['depth']}) from elite seed {e['seed_index']} ({e['seed_category']}, fitness {num(e['root_fitness'], 6)})" if e["phase"] == "H" else
                      f"{e['source']} on training prompt {e['prompt_index']} (cohort {e['prompt_cohort']}, fitness {num(e['root_fitness'], 6)})"
                      + (f", direction {e['direction']} sign {e['sign']:+d}" if e["direction"] is not None else ""))
            lines.append(f"- Round {t}, phase {e['phase']}: fitness {e['fitness']:g} (before: {e['previous_incumbent']:g}), {origin}; Hamming distance to that sequence {e['hamming_to_root']};"
                         f" this run's evaluation number {e['oracle_evaluation_index']}.")
    return lines


def search_sections(result: dict, columns: tuple = COLLECTION_COLUMNS) -> list[str]:
    """Elite seeds, refinement and acquisition, and the round's collections (``columns``: key and heading of every collection shown)."""
    rounds = result["rounds"]
    lines = ["", "## Elite seeds, refinement and acquisition", "",
              "A seed scored for the first time in this round's phases A to T is counted as such, never as an older sequence.", "",
              "| Round | Seeds from the GA archive | from earlier rounds | from this round's phases A to T | Seed fitness: best | cutoff | Refinement attempts | Parsed % | Trajectories that left their seed | Distinct candidates | Scored | New oracle evaluations | Feasible | Best fitness scored |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        e, f = r["elite"], r["refinement"]
        lines.append(f"| {r['round']} | {e['by_category']['initial_ga']} | {e['by_category']['earlier_round']} | {e['by_category']['current_round_es_stage']} | {e['group']['fitness_max']:g} | "
                     f"{e['group']['fitness_min']:g} | {f['attempts']:,} | {pct(f['parsed'] / f['attempts'])} | {f['trajectories_that_left_their_seed']} of {f['trajectories']} | "
                     f"{f['selection']['distinct_pool']:,} | {f['selected']:,} | {f['selected_new_evaluations']:,} | {f['selected_feasible']:,} | {num(f['best_fitness'], 6)} |")

    lines += ["", "## Collections", "",
              "Distinct scored sequences of the round by where they were scored (a sequence can be in several); `S` is their union, `first` those scored for the first time.", "",
              "| Round | " + " | ".join(label for _, label in columns) + " |", "|" + "---|" * (1 + len(columns))]
    for r in rounds:
        k = r["archive"]["collections"]
        lines.append(f"| {r['round']} | " + " | ".join(f"{k[x]:,}" for x, _ in columns) + " |")
    return lines


def accounting_sections(result: dict, titles: "dict | None" = None) -> list[str]:
    """Oracle accounting by phase (``titles``: the phases in order, then ``round``), cost and checks."""
    titles = PHASE_TITLES if titles is None else titles
    rounds, acc = result["rounds"], result["accounting"]
    hist = acc["historical_initial_archive"]
    lines = ["", "## Oracle accounting by phase", "",
              "Every parsed candidate of a reward evaluation is submitted (nothing is deduplicated before submission); the acquisition submits the selected distinct candidates. A cache hit is"
              " a submission answered without a new evaluation: from the initial GA labels, or because the sequence was scored earlier in this run. A sequence is a new evaluation once, in the"
              " phase that first scored it. The refinement generates and never scores.", "",
              "| Round | Phase | Generation attempts | Parse failures | Oracle submissions | Cache hits: initial GA labels | Cache hits: this run | New oracle evaluations | Distinct scored outputs | Distinct feasible outputs | GPU seconds |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(label: str, phase: str, a: dict, distinct: bool = True) -> str:
        return (f"| {label} | {titles[phase]} | {a['generation_attempts']:,} | {a['parse_failures']:,} | {a['oracle_submissions']:,} | {a['cache_hits_from_initial_archive']:,} | "
                f"{a['cache_hits_from_this_run']:,} | {a['new_oracle_evaluations']:,} | " + (f"{a['distinct_scored_outputs']:,} | {a['distinct_feasible_outputs']:,}" if distinct else " | ")
                + f" | {a['generation_seconds'] + a['rescoring_seconds']:.1f} |")

    for r in rounds:
        lines += [row(str(r["round"]), phase, r["accounting"][phase]) for phase in titles]
    lines += [row("all", phase, acc["by_phase"][phase], distinct=False) for phase in titles]
    e2e, own = acc["end_to_end"], acc["this_run"]
    lines += ["", f"- This run: **{own['oracle_calls_unique']:,} new oracle evaluations** (`oracle_calls_unique`) from {own['generation_attempts']:,} generation attempts"
                  f" ({own['oracle_submissions']:,} submissions, {own['cache_hits']:,} cache hits); `gpu_seconds` {own['gpu_seconds']:.0f}.",
              f"- Initial archive (historical, the GA run): {hist['oracle_calls_unique']:,} evaluations.",
              f"- End to end: **{e2e['unique_oracle_evaluations']:,}** unique oracle evaluations. {e2e['note']}"]
    if "consistency" in acc:
        k = acc["consistency"]
        lines.append(f"- Against the ledger: new evaluations equal its `oracle_calls_unique` ({k['tracked_oracle']['oracle_calls_unique']:,}): {k['new_evaluations_equal_tracked_unique']};"
                     f" submissions without the initial labels equal its `oracle_calls_total` ({k['tracked_oracle']['oracle_calls_total']:,}): "
                     f"{k['submissions_without_initial_labels_equal_tracked_total']}; unattributed new evaluations: {k['unattributed_new_evaluations']}.")

    o, cost = result["oracle"], result["cost"]
    lines += ["", "## Cost and checks", "",
              f"- {cost['sessions']} session(s), {cost['wall_seconds_all_sessions']:.0f} wall seconds in all, on {cost['device']}; `gpu_seconds` {cost['gpu_seconds']:.0f} ({cost['gpu_seconds_note']}).",
              f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): cap {o['budget']:,} new evaluations, the most the schedule can make; it cannot be reached.",
              f"- Commit `{(result['git'].get('commit') or 'unknown')[:10]}`, tree dirty: {result['git'].get('dirty')}."]
    lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in result["checks"].items() if not isinstance(value, (dict, list))]
    return lines


def cohort_gradient_section(rounds: list[dict]) -> list[str]:
    """The cohort decomposition of every round's gradient (the Gaussian arms)."""
    lines = ["", "The gradient by cohort: `g = sum_c (n_c / n) g_c`. A cohort's share is the projection of its weighted contribution on `g`, as a fraction of `|g|`; a cosine is n/a when"
             " one of the two vectors is zero.", "",
             "| Round | Norm of g_R | g_E | g_H | Cosine with g: R | E | H | Share of g: R | E | H | Cosine R-E | R-H | E-H | Top-5 prompts' share of the absolute differences | Effective prompts | Norm without the most influential prompt / norm |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        d = r["gradient"]["cohort_decomposition"]
        co, between = d["cohorts"], d["cosines_between_cohorts"]
        lines.append(f"| {r['round']} | " + " | ".join(num(co[k].get("gradient_norm")) for k in COHORTS) + " | " + " | ".join(num(co[k].get("cosine_with_full"), 3) for k in COHORTS)
                     + " | " + " | ".join(num(co[k].get("share_of_full_gradient"), 3) for k in COHORTS) + " | " + " | ".join(num(between.get(k), 3) for k in ("R-E", "R-H", "E-H"))
                     + f" | {num(d['absolute_differences']['top5_share'], 3)} | {num(d['absolute_differences']['effective_prompts'], 3)} | {num(d['leave_one_out']['norm_ratio'], 3)} |")
    return lines


def render_report(result: dict) -> str:
    c, rounds, s, arm = result["config"], result["rounds"], result["settings"], result["arm"]
    ia, ck = result["initial_archive"], result["checkpoint"]
    gaussian = arm != "frozen"
    lines = [
        f"# M4D-V2, arm {ARM_TITLES[arm]}: `{result['run']}` ({'integration test' if result['kind'] == 'integration_test' else 'exploratory pilot'})", "",
        f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:16]}`). Adapter `{ck['run']}/{ck['weights']}` (SHA-256 `{ck['sha256'][:16]}`), float32, never modified."
        " Written by `scripts/iterative_es_v2.py`.", "",
        f"- Search space: rank scaling, {c['parameterization']['dim']} coordinates, `lora_B = lora_B_SFT * (1 + z)`; start `z = 0`.",
    ]
    if arm == "frozen":
        lines.append(f"- Population phase: {s['population_evaluations']} evaluations of the SFT model itself, each with its own decoding seed; no perturbation, no gradient, no update.")
    else:
        lines.append(f"- Population phase: {s['population_evaluations'] // 2} antithetic Gaussian directions (sigma {s['sigma']:g}, never rescaled), one decoding seed for all of them; "
                     + (f"update `{s['update_rms']:g} * g / rms(g)`." if arm == "es" else "the gradient is computed and recorded and **never applied**: the mean stays at `z = 0`."))
    lines += [
        f"- Training panel: {s['train_prompts']} prompts, fixed for the round; {s['train_candidates']} candidates per prompt and population evaluation, {s['mean_candidates']} for the mean; "
        f"T = {s['train_temperature']:g}. Round 1: uniform from the feasible GA archive `{ia['ga_run']}`; later rounds: {s['quotas'][0]} from the previous round's refinement pool (R), "
        f"{s['quotas'][1]} from its other scored outputs (E), {s['quotas'][2]} from the rest of the archive (H).",
        "- The mean is evaluated on the panel before and after the update under one decoding seed. **This comparison is in-batch** (the same prompts gave the gradient): a learning"
        " diagnostic, not a measure of generalization, and never used to accept or reject an update.",
        f"- Transfer evaluation: the mean after the update on the same panel at T = {s['transfer_temperature']:g} ({s['transfer_candidates']} candidates), the temperature the refinement samples at.",
        f"- Refinement: {s['elite_seeds']} elite seeds (fitness first, Hamming diversity among equals, over the archive and this round's scored outputs), {s['refinement_depth']} steps, "
        f"{'greedy and ' if s['refinement_greedy'] else ''}{s['refinement_samples']} samples at each of T = {', '.join(f'{t:g}' for t in s['refinement_temperatures'])}; no oracle call. "
        f"Up to {s['acquisition_candidates']:,} distinct candidates per round are then scored, chosen by seeded priority; the others get no label.",
        "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, averaged over all scheduled attempts.", "",
    ]
    done = len(rounds)
    lines.append(f"**Complete:** all {s['rounds']} rounds." if result["finished"] else f"**INCOMPLETE:** {done} of {s['rounds']} rounds are done.")
    lines += ["", f"One trajectory, master seed {s['master_seed']}; nothing here is replicated. Every source of randomness is a substream of the master seed, fresh every round.", ""]
    if not rounds:
        return "\n".join(lines) + "\n"

    lines += frontier_sections(result)
    lines += ["", "## The mean on the round's training panel (in-batch)", "",
              f"Improvement columns are x1000. Before and after: T = {s['train_temperature']:g}, one decoding seed; transfer: the mean after the update at T = {s['transfer_temperature']:g}.", "",
              "| Round | Mean positive improvement: before | after | change | transfer | Best-of-K: before | after | transfer | Feasible %: before | after | transfer | Parse %: before | after | transfer | Copies %: before | after | transfer | Prompts better / worse |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        b, a, tfr, d = r["mean_before"], r["mean_after"], r["mean_transfer"], r["change_after_minus_before"]
        lines.append(f"| {r['round']} | {x1000(b['mean_positive_improvement'])} | {x1000(a['mean_positive_improvement'])} | {1000 * d['mean_positive_improvement']:+.3f} | "
                     f"{x1000(tfr['mean_positive_improvement'])} | {x1000(b['best_of_k_improvement'])} | {x1000(a['best_of_k_improvement'])} | {x1000(tfr['best_of_k_improvement'])} | "
                     + " | ".join(f"{pct(x[k])}" for k in ("feasible_rate", "parse_rate", "copy_rate") for x in (b, a, tfr))
                     + f" | {d['prompts_improved_mean_positive_improvement']} / {d['prompts_worsened_mean_positive_improvement']} |")
    if not gaussian or arm == "fixed_center":
        same = all(r["after_identical_to_before"] for r in rounds)
        lines += ["", f"The mean never moves in this arm; the outputs after are identical to those before in every round: {same}."]

    lines += ["", "## Population phase", ""]
    if gaussian:
        lines += ["`J` is a perturbed model's mean positive improvement (x1000); `D = J+ - J-` per direction. Sizes of `z` are RMS over its coordinates. The strength cosine is the cosine with"
                  " the all-ones vector (a uniform rescaling of the adapter).", "",
                  "| Round | Mean J | RMS of D | Directions with D != 0 | Feasible % | Parse % | Gradient norm | Update | Distance of z from SFT (RMS) | Strength cosine of g | of z | Validation loss |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            p, g, u = r["population"], r["gradient"], r["update"]
            val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
            what = "applied" if u["applied"] else ("recorded, not applied" if arm == "fixed_center" else f"none: {u['skip_reason']}")
            lines.append(f"| {r['round']} | {x1000(p['mean_reward'])} | {x1000(g['rms_difference'])} | {g['nonzero_differences']} of {len(g['differences'])} | {pct(p['feasible_rate'])} | "
                         f"{pct(p['parse_rate'])} | {u['gradient_norm']:.4g} | {what} | {u['distance_rms']:.4f} | {num(u['gradient_strength_cosine'], 3)} | {num(u['z_strength_cosine'], 3)} | "
                         f"{num(val, 5)} |")
    else:
        lines += ["`J` is one evaluation's mean positive improvement (x1000); the evaluations differ in the decoding seed only.", "",
                  "| Round | Evaluations | Mean J | Std of J | Min | Max | Feasible % | Parse % | Validation loss |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            p = r["population"]
            val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
            lines.append(f"| {r['round']} | {p['evaluations']} | {x1000(p['mean_reward'])} | {x1000(p['std_reward'])} | {x1000(p['min_reward'])} | {x1000(p['max_reward'])} | "
                         f"{pct(p['feasible_rate'])} | {pct(p['parse_rate'])} | {num(val, 5)} |")
    if result.get("unperturbed_validation_loss") is not None:
        lines += ["", f"Validation loss of the SFT adapter (z = 0): {result['unperturbed_validation_loss']:.5f}."]

    lines += ["", "## Training panel by cohort", "",
              "R: scored refinement candidates of the previous round; E: its other scored outputs, without those in R; H: the rest of the feasible archive. Round 1 has H only.", "",
              "| Round | Eligible R / E / H | Drawn R / E / H | Fallback draws (latest round, history) | Panel fitness: mean R | E | H |", "|---|---|---|---|---|---|---|"]
    for r in rounds:
        p = r["panel"]
        lines.append(f"| {r['round']} | " + " / ".join(f"{p['eligible'][k]:,}" for k in COHORTS) + " | " + " / ".join(str(p["realized"][k]) for k in COHORTS)
                     + f" | {p['drawn']['fallback_latest']}, {p['drawn']['fallback_history']} | " + " | ".join(num(p["sampled_cohorts"][k].get("fitness_mean")) for k in COHORTS) + " |")
    lines += ["", "Mean positive improvement x1000 by cohort (over the cohort's scheduled attempts):", "",
              "| Round | Cohort | Prompts | Mean before | Population | Mean after | Transfer | Prompts with a positive reward %: population |", "|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        cr = r["cohort_rewards"]
        for k in COHORTS:
            if cr["mean_before"][k]["prompts"]:
                lines.append(f"| {r['round']} | {k} | {cr['mean_before'][k]['prompts']} | " + " | ".join(x1000(cr[e][k]["mean_positive_improvement"]) for e in ("mean_before", "population", "mean_after", "mean_transfer"))
                             + f" | {pct(cr['population'][k]['prompts_with_a_positive_reward'])} |")
    if gaussian:
        lines += cohort_gradient_section(rounds)

    lines += search_sections(result) + accounting_sections(result)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- comparison of two runs of one configuration


def compare(a_dir: Path, b_dir: Path) -> dict:
    """Are two runs of one configuration the same run? Round summaries and evaluation rows without their timings, the files of every round, the archive, the state, the ledger."""
    a, b = (json.loads((d / "run.json").read_text(encoding="utf-8")) for d in (a_dir, b_dir))
    ra, rb = (json.loads((d / "checkpoint" / "rounds.json").read_text(encoding="utf-8")) for d in (a_dir, b_dir))
    rounds_wanted = a["config"]["rounds"]
    out = {"run": a["run"], "other": b["run"], "same_configuration": same_configuration(a["config"], b["config"]),
           "sessions": {"run": len(a["sessions"]), "other": len(b["sessions"])},
           "interruptions": {"run": [s["stopped"] for s in a["sessions"] if s.get("stopped")], "other": [s["stopped"] for s in b["sessions"] if s.get("stopped")]},
           "both_finished": len(ra) == len(rb) == rounds_wanted, "rounds": []}
    for x, y in zip(ra, rb):
        t = x["round"]
        cx, cy = comparable(x), comparable(y)
        differing = sorted(k for k in set(cx) | set(cy) if cx.get(k) != cy.get(k))
        files = {name: sha256(a_dir / "rounds" / f"round_{t:02d}" / name) == sha256(b_dir / "rounds" / f"round_{t:02d}" / name) for name in ROUND_FILES}
        out["rounds"].append({"round": t, "summary_fields": len(cx), "differing_fields": differing, "files_identical": files, "z_identical": x["z"] == y["z"],
                              "best_fitness": [x["archive"]["best_fitness"], y["archive"]["best_fitness"]],
                              "new_oracle_evaluations": [x["accounting"]["round"]["new_oracle_evaluations"], y["accounting"]["round"]["new_oracle_evaluations"]]})
    ea, eb = (comparable(read_log(d / "evals.jsonl")) for d in (a_dir, b_dir))
    first = next((i for i, (p, q) in enumerate(zip(ea, eb)) if p != q), None)
    out["evaluation_rows"] = {"run": len(ea), "other": len(eb), "identical": ea == eb,
                              "first_difference": None if first is None else {k: ea[first][k] for k in ("round", "phase", "index", "source")}}
    out["archive_identical"] = sha256(a_dir / "archive.jsonl") == sha256(b_dir / "archive.jsonl")
    out["state_identical"] = sha256(a_dir / "checkpoint" / "state.json") == sha256(b_dir / "checkpoint" / "state.json")
    kept = ("call_index", "batch_index", "batch_size", "instance_id", "sequence", "raw_score", "feasible", "reward", "cache_hit", "context")
    la, lb = ([{k: r.get(k) for k in kept} for r in read_jsonl(d / LEDGER)] for d in (a_dir, b_dir))
    out["ledgers"] = {"records": [len(la), len(lb)], "identical_without_session_and_experiment_ids": la == lb,
                      "hold_the_same_new_evaluations": sorted(json.dumps(r["sequence"]) for r in la if not r["cache_hit"]) == sorted(json.dumps(r["sequence"]) for r in lb if not r["cache_hit"])}
    out["identical"] = bool(out["same_configuration"] and out["both_finished"] and out["evaluation_rows"]["identical"] and out["archive_identical"] and out["state_identical"]
                            and out["ledgers"]["identical_without_session_and_experiment_ids"]
                            and all(not x["differing_fields"] and x["z_identical"] and all(x["files_identical"].values()) for x in out["rounds"]))
    return out


# ---------------------------------------------------------------- run


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


@dataclasses.dataclass(frozen=True)
class Variant:
    """What distinguishes a loop's run script: M4D-V2 here, M4D-V3 in ``iterative_es_v3.py``. Everything else of ``main`` is shared."""

    name: str  # prefix of the ledger's experiment id
    result: str  # the result file in the output folder
    loop: type
    archive: type
    verify_inputs: Callable
    oracle_config: Callable
    build_result: Callable
    render_report: Callable
    session_checks: "Callable[[list, Any], dict] | None" = None  # further checks of a session, from the logged evaluations and the settings


V2 = Variant(name="m4d-v2", result=RESULT, loop=IterativeESV2, archive=ProvenanceArchive, verify_inputs=verify_inputs, oracle_config=oracle_config, build_result=build_result,
             render_report=render_report)


def main(variant: Variant = V2, doc: "str | None" = None) -> int:
    args = parse_args(doc)
    if args.compare:
        result = compare(*args.compare)
        result.update(git=git_state(), command=recorded_command(sys.argv))
        write_json(args.compare[1] / "resume_check.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "rounds"}, indent=2))
        for x in result["rounds"]:
            print(f"round {x['round']}: differing summary fields {x['differing_fields']}; z identical {x['z_identical']}; files identical {all(x['files_identical'].values())}"
                  + ("" if all(x["files_identical"].values()) else f" (not: {[k for k, v in x['files_identical'].items() if not v]})"))
        return 0 if result["identical"] else 1
    if args.report_only:
        if args.out_dir is None:
            raise SystemExit("--out-dir is required")
        write_outputs(args.out_dir.resolve(), variant)
        print(f"wrote {recorded_path(args.out_dir.resolve() / 'report.md')}")
        return 0
    if args.config is None:
        raise SystemExit("--config is required")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checks, ga_rows, settings = variant.verify_inputs(config)
    if args.check:
        print(json.dumps(checks, indent=2))
        print("inputs verified; nothing was run" + ("" if checks["approved"] else "; this configuration is NOT approved and cannot be run"))
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    if not checks["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved ({config['approval'].get('note', 'no note')}); nothing was run")
    out_dir = args.out_dir.resolve()
    stop_after = parse_stop(args.stop_after, settings.rounds, variant.loop.STOP_POINTS)
    run_path = out_dir / "run.json"
    if args.resume:
        if not run_path.exists():
            raise SystemExit(f"{recorded_path(out_dir)} holds no run to resume")
        state = json.loads(run_path.read_text(encoding="utf-8"))
        if not same_configuration(state["config"], config):
            raise SystemExit(f"{recorded_path(out_dir)} was started with another configuration than {recorded_path(args.config)}; a run is resumed with its own configuration")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded_path(out_dir)} already holds files; use a new folder, or --resume")
    if deterministic(config):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # read by cuBLAS when its handle is made: before the first GPU operation
    audit = InputAudit().install()  # from here on, every file opened under data/, results/ and checkpoints/ is recorded

    import torch

    from llome_es import env_info
    from llome_es.es.parameterization import RankScaling
    from llome_es.es.sampling import base_weights_digest, generate_parsed
    from llome_es.marge import numerics_settings
    from llome_es.oracle import TrackedOracle, fingerprint_config
    from llome_es.search.backend import ModelBackend
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file

    if deterministic(config):
        torch.use_deterministic_algorithms(True)
    if config.get("numerics", {}).get("disable_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    ck, ia = config["checkpoint"], config["initial_archive"]
    adapter_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    audit.allow(GA_ROOT / ia["ga_run"], adapter_dir.parent, SELECTED, SFT_DATASET / "val.jsonl", out_dir)
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    cfg = json.loads((adapter_dir.parent / "run.json").read_text(encoding="utf-8"))["config"]
    if (cfg["model_name"], cfg["revision"]) != (ck["base_model"], ck["revision"]):
        raise SystemExit("the checkpoint was trained on another base model or revision than the configuration names")
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()

    # The machine against the configuration's manifest, before anything is written: a mismatch leaves no folder and no ledger behind.
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    manifest_check = None
    if config.get("manifest") is not None:
        mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": packages, "numerics": numerics})
        if mismatches:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
        manifest_check = {"matches": True, "compared": {"device": 1, "packages": len(config["manifest"]["packages"]), "numerics": len(config["manifest"]["numerics"])}}

    base_digest = base_weights_digest(model)
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")
    archive = variant.archive(ga_rows)
    # The ledger's experiment id follows the folder name (a new experiment is a new folder); the prefix is not repeated when the folder carries it.
    ledger_config = variant.oracle_config(config, settings, cfg["lora"], adapter_hash)
    experiment = out_dir.name if out_dir.name.startswith(f"{variant.name}-") else f"{variant.name}-{out_dir.name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"]}
    git_now = session_git(out_dir, None, config.get("run_with"))
    now = utc_now()
    session = {"started_utc": now, "resumed": bool(args.resume), "stop_after": args.stop_after, "command": recorded_command(sys.argv), "git": git_now, "device": gpu,
               "process_id": os.getpid(), "manifest": manifest_check, "packages": packages, "numerics": numerics}
    if args.resume:
        if state["oracle"] != oracle_block or state["checkpoint"]["sha256"] != adapter_hash:
            raise SystemExit("the run's record names another ledger identity or adapter than this session would use; nothing was run")
        state["sessions"].append(session)
    else:
        best = max(r["raw_score"] for r in ga_rows if r["feasible"])
        state = {
            "run": out_dir.name, "arm": settings.arm, "config_name": config["name"], "kind": config["kind"], "config": config, "config_file": recorded_path(args.config),
            "config_sha256": sha256(args.config), "settings": settings.to_dict(),
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash, "lora": cfg["lora"], "read_only": True},
            "initial_archive": {"ga_run": ia["ga_run"], "sequences_sha256": ia["sequences_sha256"], "sequences": len(ga_rows), "feasible": sum(r["feasible"] for r in ga_rows),
                                "best_fitness": best, "historical_oracle": ia["historical_oracle"],
                                "note": "read-only; the GA's evaluations are historical and none is repeated: its labels answer a submission without a new evaluation"},
            "oracle": oracle_block, "input_checks": {k: v for k, v in checks.items() if isinstance(v, bool)},
            "inputs_not_read": {"development_prompts": True, "confirmatory_prompts": True, "fixed_es_training_prompts": True, "labels_and_sequences_of_other_experiments": True,
                                "verified_by": "an audit of every file the process opens under data/, results/ and checkpoints/ (sessions[].inputs_audit)"},
            "unperturbed_validation_loss": val_loss_before, "numerics": numerics, "device": {"type": device.type, "name": gpu}, "packages": packages, "git": git_now,
            "environment": env_info.collect(), "created_utc": now, "sessions": [session],
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            resume=args.resume, experiment_id=experiment, config=ledger_config)
    if (tracked.experiment_id, tracked.config_fingerprint, tracked.budget) != tuple(oracle_block[k] for k in ("experiment_id", "config_fingerprint", "budget")):
        raise SystemExit("the tracker is not the one the run's record describes")
    if not args.resume and tracked.oracle_calls_unique != 0:
        raise SystemExit("a new run must start with an empty ledger and the GA archive's labels only")
    oracle = AuditedOracle(tracked, archive.initial_labels(), audit.guard)
    backend = ModelBackend(model, tokenizer, max_new_tokens=settings.max_new_tokens, batch_prompts=settings.batch_prompts, score_batch=settings.score_batch)
    write_json(run_path, state)
    audit.guard()  # nothing but the run's inputs was opened while the model, the archive and the oracle were built

    run = variant.loop(model, tokenizer, space, oracle, archive, settings, out_dir, backend=backend,
                        diagnostic=lambda m: {"val_loss": evaluate_loss(m, val_examples, tokenizer.pad_token_id)},
                        log=lambda message: print(message, flush=True), stop_after=stop_after)
    warm = [f"<inc> {json.dumps(r['sequence'])}\n" for r in ga_rows[:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every evaluation

    stopped = None
    try:
        run.run()
    except Stopped as reason:
        stopped = str(reason)

    at_mean = space.is_at_committed() and torch.equal(space.get_coordinates(), run.mean())
    a_unchanged = all(torch.equal(p.detach(), space.reference[n]) for n, p in space.params.items() if "lora_A" in n)
    control_at_anchor = space.is_restored() if settings.arm != "es" else None
    space.restore_anchor()  # the mean is saved (checkpoint/, iterative_es_v2.json); the model goes back to the SFT adapter
    logged = read_log(out_dir / "evals.jsonl")
    own = (os.path.realpath(out_dir)[len(str(ROOT)) + 1:].replace(os.sep, "/"),) if out_dir.is_relative_to(ROOT) else ()
    session.update(
        ended_utc=utc_now(), stopped=stopped, completed_rounds=len(run.summaries), work=dict(run.live), wall_seconds=round(time.perf_counter() - started, 1),
        tracked_oracle=tracked.counters(), evaluation_rows=len(logged), inputs_audit=audit.summary(own),
        checks={"model_at_the_committed_mean_when_the_session_ended": bool(at_mean), "lora_a_unchanged": bool(a_unchanged),
                **({"control_arm_model_is_the_sft_adapter_when_the_session_ended": bool(control_at_anchor)} if control_at_anchor is not None else {}),
                **({"no_perturbed_model_was_evaluated": all(r["direction"] is None and r["sign"] is None for r in logged)} if settings.arm == "frozen" else {}),
                **(variant.session_checks(logged, settings) if variant.session_checks is not None else {}),
                "sft_adapter_restored_bit_for_bit_at_the_end": bool(space.is_restored()), "base_weights_unchanged": base_weights_digest(model) == base_digest,
                "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
                "validation_loss_of_restored_adapter_unchanged": evaluate_loss(model, val_examples, tokenizer.pad_token_id) == val_loss_before,
                "validation_loss_of_the_sft_adapter_as_first_recorded": val_loss_before == state["unperturbed_validation_loss"]})
    write_json(run_path, state)
    result = write_outputs(out_dir, variant)
    audit.guard()  # a file outside the run's inputs is an error even if no oracle call followed it
    if stopped:
        print(f"{stopped}; continue with --resume")
    else:
        print(f"finished: {result['completed_rounds']} rounds, {tracked.counters()['oracle_calls_unique']:,} new oracle evaluations, best fitness {result['final']['best_fitness']:.6g}; "
              f"wrote {recorded_path(out_dir / variant.result)} and report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
