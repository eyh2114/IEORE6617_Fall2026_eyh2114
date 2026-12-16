#!/usr/bin/env python
"""M4D-V5: one arm of the iterative ES learning and optimization pilot (five arms that spend one population budget differently).

    python scripts/iterative_es_v5.py --config configs/es/m4d_v5_arm_a.json --check
    python scripts/iterative_es_v5.py --config CONFIG --out-dir results/es/<new folder> [--stop-after ROUND[:PHASE]] [--soft-deadline EPOCH | --time-limit-minutes M]
    python scripts/iterative_es_v5.py --config CONFIG --out-dir results/es/<folder> --resume [--stop-after ROUND[:PHASE]] [--soft-deadline EPOCH]
    python scripts/iterative_es_v5.py --out-dir results/es/<folder> --report-only
    python scripts/iterative_es_v5.py --compare results/es/<run> results/es/<the same run, interrupted and resumed>

One arm per configuration and output folder (``arm``: A to E). The round loop
is ``llome_es.es.iterative_v5`` (read its docstring): the archive loop of
M4D-V2 and V3 with one population budget spent in five ways and a step of one
size, along the ES gradient (A to D) or along a random direction (E). The
instruction is docs/LLOME_ES_V5_INSTRUCTIONS.md, the state and the readings of
it are in docs/ES_V5.md.

A configuration whose ``update.rule`` is ``effective_weight_normalized_gradient_ascent`` runs the same loop with a step of a fixed
effective-weight displacement, in rank scaling or in multiplicative ProductSVD on a stored basis (``llome_es.es.iterative_effective``;
docs/ES_PRODUCT_SVD_ITERATIVE.md; the four arms of docs/ES_PRODUCT_SVD_MAGNITUDE.md are configurations of it that differ in sigma and in the step's
displacement). Every other configuration runs as it always did.

**What a run starts from.** The selected SFT adapter, the GA archive, and the
list of held-back sequences (``validation_exclusions``: the sequences of the
fixed validation panels, without labels; they are never a training prompt or
an elite seed). Nothing else: no validation output, label or result, no file
of another arm, of an earlier experiment or of a diagnostic. Every file the
process opens under ``data/``, ``results/`` and ``checkpoints/`` is recorded
and the run stops before its next oracle call if one is not among these
inputs. The validation of the saved means is another script with a ledger of
its own, run after the arms.

**A registered benchmark** (docs/EHRLICH_OOS_ES.md). A configuration with a
``benchmark`` block (the block of ``scripts/run_marge.py``: a registry, the id
of one of its benchmarks, that benchmark's instance) runs on that out-of-sample
instance: the instance is loaded by its pinned name, and the GA archive, the
SFT adapter (by its file hash and the dataset it was trained on), the master
seed, the numerical settings and the manifest must be the registry entry's. The
drift diagnostic then reads the validation pairs of that benchmark's own SFT
dataset, and nothing of the development benchmark is opened. An optional
``stopping`` block (``fitness``) ends the run after the round in which the best
known fitness reaches that value. A configuration without these blocks runs on
the development benchmark exactly as before, with the same records and ledger
fingerprint.

**Sessions.** A run is made in one or more sessions (processes). Each writes
its entry in ``run.json`` when it starts and keeps ``checkpoint/session.json``
and ``units.jsonl`` up to date while it works (``llome_es.es.session_journal``).

* ``--stop-after ROUND[:PHASE]`` stops on purpose after phase A, half of the
  population (``Bhalf``), B, D, G or H of a round, or after its commit (``I``).
* A *soft time limit* (``--soft-deadline``, seconds since the epoch; the
  environment variable ``LLOME_SOFT_DEADLINE_EPOCH`` that a GPU session sets;
  or ``--time-limit-minutes`` from now) ends the session between two units of
  work when the time left is less than the time reserved for the next unit
  (``--reserve KIND=SECONDS``). The session then closes like any other: the
  model is put back, the integrity checks run, the record is written. Exit
  code 75: continue with ``--resume`` in a new session. With
  ``--expect-soft-stop`` (an integration test of the graceful stop inside a
  GPU session, whose runner would otherwise end the session at code 75) the
  soft stop is the expected outcome: exit code 0, and 1 if the session ended
  in any other way.
* A session that was killed (a pod stopped by its guard, a crash) closes
  nothing. The next session records it as aborted, with its last known state
  and the checks that did not run.

``--resume`` continues a run with the configuration it was started with:
reward evaluations are replayed from ``evals.jsonl``, a finished refinement
and a finished acquisition are read back, every completed round is recomputed
and compared with its saved mean and file hashes. ``--compare`` checks that
two runs of one configuration are the same run.

Outputs in the output folder: ``run.json``, ``iterative_es_v5.json`` (rounds,
accounting, the reconciliation of attempts and oracle submissions, checks) and
``report.md`` (these three are committed); not committed: ``evals.jsonl``,
``ledger.jsonl``, ``units.jsonl``, ``archive.jsonl``, ``checkpoint/`` and
``rounds/round_NN/``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import iterative_es_v2 as v2  # noqa: E402
import iterative_es_v3 as v3  # noqa: E402
from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from iterative_es import GA_ROOT, SELECTED, SFT_DATASET, verify_archive, verify_checkpoint  # noqa: E402
from iterative_es_v2 import LEDGER, num, pct, write_json, x1000  # noqa: E402
from run_marge import InputAudit, benchmark_identity, deterministic, load_benchmark, manifest_mismatches, same_configuration, session_git, verify_benchmark  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

from llome_es.es.eligibility import ELIGIBILITY_VERSION  # noqa: E402
from llome_es.es.estimator_diagnostics import DIAGNOSTICS_VERSION, PAIR_CLASSES  # noqa: E402
from llome_es.es.diagonal import DIAGONAL_VERSION  # noqa: E402
from llome_es.es.iterative import read_log  # noqa: E402
from llome_es.es.iterative_effective import MEASURE as EFFECTIVE_MEASURE  # noqa: E402
from llome_es.es.iterative_effective import RULE as EFFECTIVE_RULE  # noqa: E402
from llome_es.es.iterative_effective import EFFECTIVE_VERSION, EffectiveSettings, IterativeESEffective, loop_for, settings_from_config  # noqa: E402, F401
from llome_es.es.iterative_adaptive import DISTRIBUTION as DIAGONAL, DISTRIBUTION_KEYS, AdaptiveSettings, IterativeESAdaptive  # noqa: E402
from llome_es.es.iterative_m6 import BLOCK as M6_BLOCK, CENTER_PHASE, LOOP_VERSION as M6_VERSION, M6_SEED_STREAMS, NEGATIVE_SEED_DERIVATION, IterativeESM6, M6Settings  # noqa: E402
from llome_es.es.iterative_v2 import Stopped  # noqa: E402
from llome_es.es.iterative_v5 import (GREEDY_SEED, LOOP_VERSION, MEAN_SEED_DERIVATION, POPULATION_SEED_DERIVATION, V5_SEED_STREAMS, IterativeESV5, V5Settings,  # noqa: E402
                                      logical_units)
from llome_es.es.panels import COHORTS, NESTED_PANEL_VERSION, POTENTIAL_PANEL_VERSION  # noqa: E402
from llome_es.es.provenance import ProvenanceArchiveV5  # noqa: E402
from llome_es.es.session_journal import JOURNAL, RESERVE, ResourceSampler, SessionJournal, SoftStop, aborted_record, left_behind, read_units, reconcile  # noqa: E402
from llome_es.oracle import load_f2  # noqa: E402

RESULT = "iterative_es_v5.json"
NAME = "m4d-v5"
ARMS = ("A", "B", "C", "D", "E", "L", "H", "S")  # L and H: the two arms of the learning-rate comparison of M4D-V7 (the allocation of A, two update sizes); S: ES in the SVD space beside the
# isotropic ES arms of an out-of-sample benchmark (docs/EHRLICH_OOS_SVD.md), a label that none of them carries. A label enters no seed.
ARM_TITLES = {"A": "A: stochastic reference (two decoding replicates)", "B": "B: greedy decoding, twice the prompts", "C": "C: sampled decoding, twice the prompts",
              "D": "D: sampled decoding, twice the directions", "E": "E: random-direction control (the population of A)",
              "L": "L: the reference allocation with the reference update size", "H": "H: the reference allocation with the larger update size",
              "S": "S: the reference allocation in the SVD space of the SFT adapter"}
#: The arms of a comparison of search spaces (configurations of the effective-weight step), by their space.
SPACE_TITLES = {"rank_scaling": "rank scaling", "product_svd_multiplicative": "multiplicative ProductSVD"}
PHASE_TITLES = {"A": "Mean before", "B": "Population", "D": "Mean after", "G": "Refinement (no oracle)", "H": "Acquisition", "round": "Round total"}
SCORED_PHASES = ("A", "B", "D", "H")
DECLARED = {"mean_before": "A", "population": "B", "mean_after": "D", "refinement": "G"}
PHASE_SHORT = {"A": "A", "B": "B", "D": "D", "H": "Acquisition"}
COLLECTION_COLUMNS = (("mean_before", "Mean before"), ("population", "Population"), ("mean_after", "Mean after"), ("refinement", "Refinement (R)"), ("other", "Other (E)"),
                      ("refinement_and_other", "R and E"), ("latest", "Latest (S)"), ("first_discovered", "First discovered"), ("historical_only", "Historical only"),
                      ("cumulative_archive", "Archive"))
ENV_DEADLINE = "LLOME_SOFT_DEADLINE_EPOCH"


def loop_of(config: dict) -> tuple[type, type]:
    """The settings class and the loop a configuration runs with: the adaptive diagonal Gaussian loop (docs/ES_ADAPTIVE.md) when its perturbation distribution is that one,
    the V5 loop otherwise. A configuration of M4D-V5, V6 or V7 names the isotropic distribution and runs exactly as before."""
    adaptive = config.get("perturbation", {}).get("distribution") == DIAGONAL
    effective = config.get("update", {}).get("rule") == EFFECTIVE_RULE  # the effective-weight step (rank scaling or multiplicative ProductSVD; llome_es.es.iterative_effective)
    if adaptive and effective:
        raise SystemExit("a configuration runs the adaptive diagonal Gaussian loop or the effective-weight step, not both")
    if adaptive and M6_BLOCK in config:  # M6 (docs/ES_M6.md): the adaptive loop with independently decoded signs or a matched-center covariance baseline
        return M6Settings, IterativeESM6
    if adaptive:
        return AdaptiveSettings, IterativeESAdaptive
    if effective:
        return EffectiveSettings, IterativeESEffective
    return V5Settings, IterativeESV5


def adaptive_title(settings: dict) -> str:
    """What an arm of the adaptive loop is, from its settings (its label enters nothing)."""
    if not settings["learn_covariance"]:
        return "isotropic ES through the diagonal Gaussian interface (covariance not learned)"
    m6 = {"independent_signs": ", the two signs of a pair decoded independently", "matched_center": ", matched-center covariance baseline"}
    return ("adaptive diagonal Gaussian ES" + (", trace renormalized after every update" if settings["normalize_covariance_trace"] else ", unconstrained")
            + m6.get(settings.get("pairing"), "") + m6.get(settings.get("baseline"), ""))


def declared_phases(settings) -> dict:
    """The phases whose scheduled attempts a configuration states, by the name it gives them: those of the V5 loop, and the centre's for the matched-center arm of M6."""
    return {**DECLARED, "center": CENTER_PHASE} if getattr(settings, "center", False) else DECLARED


def phase_titles(settings: dict) -> dict:
    """The titles of a run's accounting blocks in the order of their work (``settings``: the recorded settings of a run)."""
    if settings.get("baseline") != "matched_center":
        return PHASE_TITLES
    return {"A": PHASE_TITLES["A"], "B": PHASE_TITLES["B"], CENTER_PHASE: "Matched center (scored, never archived)", **{p: PHASE_TITLES[p] for p in ("D", "G", "H", "round")}}
#: Exit code of a session that ended itself at its soft time limit (EX_TEMPFAIL): the run is intact and continues with --resume.
SOFT_STOP_EXIT = 75


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--check", action="store_true", help="verify the configuration and its inputs, then stop")
    p.add_argument("--resume", action="store_true", help="continue the run in --out-dir")
    p.add_argument("--stop-after", metavar="ROUND[:PHASE]", help="stop on purpose after a phase of a round, or after the round (to test resumption)")
    p.add_argument("--soft-deadline", type=float, metavar="EPOCH", help=f"end the session between two units of work before this time (seconds since the epoch; default: ${ENV_DEADLINE})")
    p.add_argument("--time-limit-minutes", type=float, metavar="M", help="the same, as minutes from the start of the process")
    p.add_argument("--reserve", action="append", default=[], metavar="KIND=SECONDS", help=f"seconds a unit of a kind may need (defaults {RESERVE})")
    p.add_argument("--expect-soft-stop", action="store_true", help="a test of the graceful stop: exit code 0 if the session ended at its soft time limit, 1 if it ended otherwise")
    p.add_argument("--report-only", action="store_true", help="rewrite the result file and report.md from what is in --out-dir")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN", "RESUMED_RUN"), help="check that two runs of one configuration are the same run")
    p.add_argument("--checkpoint-root", type=Path, metavar="DIR", help="the repository checkout that holds checkpoints/sft (default: this one); the adapter is verified by its hash")
    return p.parse_args(argv)


def soft_deadline(args: argparse.Namespace, now: float, environ=os.environ) -> "tuple[float | None, str | None]":
    """The session's soft time limit and where it came from: the command line first, then the environment a GPU session sets."""
    if args.soft_deadline is not None and args.time_limit_minutes is not None:
        raise SystemExit("give --soft-deadline or --time-limit-minutes, not both")
    if args.soft_deadline is not None:
        return float(args.soft_deadline), "--soft-deadline"
    if args.time_limit_minutes is not None:
        if args.time_limit_minutes <= 0:
            raise SystemExit("--time-limit-minutes must be positive")
        return now + 60.0 * args.time_limit_minutes, "--time-limit-minutes"
    if environ.get(ENV_DEADLINE):
        try:
            return float(environ[ENV_DEADLINE]), ENV_DEADLINE
        except ValueError:
            raise SystemExit(f"{ENV_DEADLINE} is not a number of seconds since the epoch")
    return None, None


def exit_code(stopped: bool, soft: bool, expect_soft_stop: bool = False) -> int:
    """What the process returns: 0 for a finished run or a stop asked for with ``--stop-after``, 75 for a soft stop; with ``--expect-soft-stop`` 0 for a soft stop and 1 otherwise."""
    if expect_soft_stop:
        return 0 if stopped and soft else 1
    return SOFT_STOP_EXIT if stopped and soft else 0


def parse_reserve(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        kind, equals, value = item.partition("=")
        try:
            out[kind] = float(value)
        except ValueError:
            raise SystemExit(f"--reserve takes KIND=SECONDS, got {item!r}")
        if not equals or kind not in RESERVE or out[kind] < 0:
            raise SystemExit(f"--reserve takes KIND=SECONDS with a kind of {tuple(RESERVE)} and a non-negative number, got {item!r}")
    return out


# ---------------------------------------------------------------- verification before running


def load_exclusions(config: dict, root: Path = ROOT) -> list[tuple[int, ...]]:
    """The held-back sequences a configuration pins: the sequences of the fixed validation panels, and nothing about them (no label, no panel name)."""
    spec = config["validation_exclusions"]
    path = root / spec["file"]
    if not path.exists():
        raise SystemExit(f"{spec['file']} does not exist (scripts/es_v5_validation.py freeze writes it)")
    if sha256(path) != spec["sha256"]:
        raise SystemExit("the list of held-back sequences is not the file the configuration pins")
    document = json.loads(path.read_text(encoding="utf-8"))
    if set(document) != {"what", "sequences"}:
        raise SystemExit("the list of held-back sequences holds sequences and a description, nothing else")
    sequences = [tuple(int(v) for v in s) for s in document["sequences"]]
    if len(sequences) != spec["sequences"] or len(set(sequences)) != len(sequences):
        raise SystemExit("the list of held-back sequences does not hold the stated number of distinct sequences")
    return sequences


def allowed_inputs(config: dict, adapter_dir: Path, out_dir: Path) -> list[Path]:
    """Everything a run may open under ``data/``, ``results/`` and ``checkpoints/``: the GA archive, the SFT checkpoint and the record that names it, the SFT validation
    pairs (a drift diagnostic), the bare list of held-back sequences, and its own folder. No folder of the validation, of another arm or of any other experiment."""
    basis = [ROOT / config["parameterization"]["basis"]["file"]] if "basis" in config["parameterization"] else []  # the stored spectral basis of a ProductSVD space
    if "benchmark" in config:  # a registered benchmark: its own validation pairs; no record and no file of the development benchmark
        return [GA_ROOT / config["initial_archive"]["ga_run"], adapter_dir.parent, validation_pairs(config), ROOT / config["validation_exclusions"]["file"], out_dir] + basis
    return [GA_ROOT / config["initial_archive"]["ga_run"], adapter_dir.parent, SELECTED, SFT_DATASET / "val.jsonl", ROOT / config["validation_exclusions"]["file"], out_dir] + basis


def validation_pairs(config: dict) -> Path:
    """The SFT validation pairs of the drift diagnostic: those of the development benchmark, or of the registered benchmark a configuration names (verified by the hash its
    registry records). The benchmark's evaluation prompts lie in the same folder and are not this file."""
    if "benchmark" not in config:
        return SFT_DATASET / "val.jsonl"
    _, _, entry = load_benchmark(config)
    path = ROOT / entry["sft_dataset"]["path"] / "val.jsonl"
    if sha256(path) != entry["sft_dataset"]["files"]["val.jsonl"]:
        raise SystemExit(f"{recorded_path(path)} is not the validation file of benchmark {config['benchmark']['id']}")
    return path


def stop_fitness(config: dict) -> "float | None":
    """The fitness at which a run ends early (the optional ``stopping`` block, as in ``scripts/run_marge.py``); ``None`` without the block."""
    block = config.get("stopping")
    if block is None:
        return None
    value = block.get("fitness") if isinstance(block, dict) else None
    if set(block) - {"fitness", "note"} or isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value <= 1.0:
        raise SystemExit("stopping names a fitness in (0, 1]")
    return float(value)


def verify_inputs(config: dict) -> tuple[dict, list[dict], V5Settings, list[tuple[int, ...]]]:
    """Check the configuration against the artifacts it names. Returns the checks, the GA rows, the settings and the held-back sequences. No model, no oracle call."""
    try:
        settings = loop_of(config)[0].from_config(config)
    except (KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"the configuration's settings are not valid: {error!r}")
    if config.get("kind") not in v2.KINDS:
        raise SystemExit(f"kind must be one of {v2.KINDS}")
    if not isinstance(settings, AdaptiveSettings) and set(DISTRIBUTION_KEYS) & set(config["perturbation"]):
        raise SystemExit(f"{sorted(set(DISTRIBUTION_KEYS) & set(config['perturbation']))} are settings of the {DIAGONAL} distribution; the isotropic loop would ignore them")
    if settings.label not in ARMS:
        raise SystemExit(f"arm must be one of {ARMS}")
    par = config["parameterization"]
    effective = isinstance(settings, EffectiveSettings)
    if not effective and (par["name"] != "rank_scaling" or par.get("initial_coordinates") != "zero"):
        raise SystemExit("this script runs the rank-scaling parameterization from zero coordinates (the SFT adapter)")
    if effective:
        verify_space(config, settings)
    if config["oracle"]["budget"] != settings.oracle_upper_bound():
        raise SystemExit(f"the oracle cap must be the most new evaluations the schedule can make, {settings.oracle_upper_bound():,}: every attempt of the reward evaluations "
                         "and the acquisition allowance, in every round")
    scheduled, declared = settings.attempts_per_round(), config["scheduled_generation_attempts"]
    stated = declared_phases(settings)
    if (set(declared["per_round"]) != set(stated) or any(declared["per_round"][name] != scheduled[phase] for name, phase in stated.items())
            or declared["per_round_total"] != sum(scheduled.values()) or declared["run"] != settings.total_attempts()):
        raise SystemExit("the generation attempts stated in the configuration are not the ones its settings give")
    instance, registry, entry = load_benchmark(config)  # the development benchmark without a ``benchmark`` block; a registered one with it
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    rows, ledger_checked = verify_archive(config["initial_archive"], instance, max(settings.panel_prompts, settings.elite_seeds))
    if entry is None:
        verify_checkpoint(config["checkpoint"])
        benchmark = None
    else:  # its own GA archive, SFT adapter, master seed, numerical settings and manifest, as the registry names them
        benchmark = verify_benchmark(config, registry, entry)
        validation_pairs(config)
    stop_at = stop_fitness(config)
    excluded = load_exclusions(config)
    feasible = {tuple(r["sequence"]) for r in rows if r["feasible"]}
    held_back_in_ga = len(feasible & set(excluded))
    if len(feasible) - held_back_in_ga < max(settings.panel_prompts, settings.elite_seeds):
        raise SystemExit("without the held-back sequences the GA archive has fewer feasible sequences than a panel needs")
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
        "config": config["name"], "kind": config["kind"], "arm": settings.label, "update": settings.update, "approved": approval["approved"], "instance_id": instance.instance_id,
        "initial_archive_hash_matches": True, "initial_archive_scored_on_this_instance": True, "initial_archive_counters_match_summary": True,
        "initial_archive_ledger_checked": ledger_checked, "checkpoint_matches_selected_checkpoints_json": True,
        "held_back_sequences": len(excluded), "held_back_sequences_in_the_initial_archive": held_back_in_ga, "held_back_list_matches_its_hash": True,
        "rounds": settings.rounds, "directions": settings.directions, "decoding_replicates": settings.replicates, "training_prompts": settings.train_prompts,
        "panel_prompts": settings.panel_prompts, "population_decoding": "greedy" if settings.greedy else f"sampled at {settings.train_temperature:g}",
        "population_units": settings.population_evaluations, "mean_units_per_evaluation": settings.mean_evaluations,
        "generation_attempts_per_round": scheduled, "generation_attempts": settings.total_attempts(),
        "oracle_cap": config["oracle"]["budget"], "oracle_cap_covers_every_possible_new_evaluation": True,
        "panel_quotas_per_block": {name: {"eligible": e, "unrestricted": u} for name, (e, u) in settings.potential_quotas().items()}, "eligibility_radii": list(settings.radii),
        "master_seed": settings.master_seed, "has_manifest": manifest is not None, "deterministic_algorithms": deterministic(config),
        **({"distribution": DIAGONAL, "learn_covariance": settings.learn_covariance, "covariance_learning_rate": settings.covariance_learning_rate,
            "normalize_covariance_trace": settings.normalize_covariance_trace} if isinstance(settings, AdaptiveSettings) else {}),
        **({"decoding_pairing": settings.pairing, "covariance_baseline": settings.baseline, "center_units_per_round": settings.center_evaluations}
           if isinstance(settings, M6Settings) else {}),
        "development_prompts_read": False, "confirmatory_prompts_read": False, "fixed_es_training_prompts_read": False, "labels_of_other_experiments_read": False,
        "validation_outputs_or_labels_read": False,
    }
    if benchmark is not None:  # a registered benchmark: the checkpoint is its SFT adapter, not the development one
        del checks["checkpoint_matches_selected_checkpoints_json"]
        checks.update(benchmark=benchmark, checkpoint_is_the_sft_adapter_of_its_benchmark=True, validation_pairs_are_the_benchmarks=True)
    if stop_at is not None:
        checks["stops_after_the_round_that_reaches_fitness"] = stop_at
    if effective:  # a configuration of the effective-weight step: its space and its step (other configurations keep the checks they had)
        checks.update(search_space=settings.space, update_rule=EFFECTIVE_RULE, update_displacement=settings.update_displacement, sigma=settings.sigma,
                      spectral_basis_matches_its_hash=True if settings.space != "rank_scaling" else None)
    return checks, rows, settings, excluded


def verify_space(config: dict, settings: EffectiveSettings) -> None:
    """A configuration of the effective-weight step: the space starts at zero coordinates, and a ProductSVD space names its stored basis by hash (rank scaling has none)."""
    par = config["parameterization"]
    if par["name"] != settings.space or par.get("initial_coordinates") != "zero":
        raise SystemExit("the search space starts from zero coordinates (the SFT adapter)")
    if settings.space == "rank_scaling":
        if "basis" in par:
            raise SystemExit("rank scaling has no spectral basis")
        return
    basis = par.get("basis")
    if not isinstance(basis, dict) or set(basis) - {"file", "sha256", "note"} or not (ROOT / basis["file"]).exists():
        raise SystemExit("a ProductSVD space names the file of its stored basis and its SHA-256")
    if sha256(ROOT / basis["file"]) != basis["sha256"]:
        raise SystemExit("the stored spectral basis is not the file the configuration pins")


def oracle_config(config: dict, settings: V5Settings, lora: dict, adapter_hash: str) -> dict:
    """What the ledger's fingerprint covers: instance, checkpoint and adapter, arm, algorithm and hyperparameters, seeds, reward, initial dataset, held-back list, numerics."""
    out = v2.oracle_config(config, settings, lora, adapter_hash)
    out["purpose"] = "es_iterative_v5"
    out["arm"] = settings.label
    out["algorithm"].update(loop_version=LOOP_VERSION, potential_panel_version=POTENTIAL_PANEL_VERSION, nested_panel_version=NESTED_PANEL_VERSION,
                            eligibility_version=ELIGIBILITY_VERSION, diagnostics_version=DIAGNOSTICS_VERSION)
    out["seeds"] = {"master": settings.master_seed, "derivation": out["seeds"]["derivation"], "streams": list(V5_SEED_STREAMS),
                    "population_derivation": POPULATION_SEED_DERIVATION, "mean_derivation": MEAN_SEED_DERIVATION}
    out["held_back_sequences"] = {"sha256": config["validation_exclusions"]["sha256"], "sequences": config["validation_exclusions"]["sequences"]}
    if "benchmark" in config:  # the registered benchmark is part of what the ledger belongs to (a configuration without the block keeps its fingerprint)
        out["benchmark"] = benchmark_identity(config, load_benchmark(config)[1])
    if "stopping" in config:
        out["stopping"] = {"fitness": stop_fitness(config)}
    if isinstance(settings, EffectiveSettings):  # the space, its stored basis and the step's measure are part of what the ledger belongs to
        out["purpose"] = "es_iterative_effective"
        out["algorithm"].update(effective_version=EFFECTIVE_VERSION, step_rule=EFFECTIVE_RULE, step_measure=EFFECTIVE_MEASURE)
        if "basis" in config["parameterization"]:
            out["parameterization"]["basis_sha256"] = config["parameterization"]["basis"]["sha256"]
    if isinstance(settings, AdaptiveSettings):  # the settings above carry the three distribution settings; a V5, V6 or V7 configuration has none of this
        out["purpose"] = "es_iterative_adaptive"
        out["algorithm"].update(distribution=settings.distribution(config["parameterization"]["dim"]).describe(), diagonal_version=DIAGONAL_VERSION)
    if isinstance(settings, M6Settings):  # how a pair is decoded and what the covariance estimate is made from are part of what the ledger belongs to
        out["purpose"] = "es_iterative_m6"
        out["algorithm"].update(reward_evaluation={"decoding_pairing": settings.pairing, "covariance_baseline": settings.baseline, "version": M6_VERSION})
        out["seeds"].update(streams=list(M6_SEED_STREAMS), negative_population_derivation=NEGATIVE_SEED_DERIVATION)
    return out


# ---------------------------------------------------------------- checks


def session_checks(logged: list[dict], settings: V5Settings) -> dict:
    """From the evaluations a run logged: is every unit decoded as the loop says?"""
    population = [r for r in logged if r["phase"] == "B"]
    means = [r for r in logged if r["phase"] in ("A", "D")]
    out = {"every_unit_has_one_candidate_per_prompt": all(r["candidates_per_prompt"] == 1 for r in logged),
           "every_unit_is_one_block_of_prompts": all(len(r["parsed"]) == settings.chunk for r in logged),
           "mean_units_have_the_scheduled_seeds_and_temperature": all(r["decoding_seed"] == settings.mean_seed(r["round"], r["replicate"], r["chunk"])
                                                                       and r["temperature"] == settings.mean_temperature for r in means),
           "a_perturbed_model_only_in_the_population": all((r["direction"] is None) == (r["phase"] != "B") for r in logged)}
    before = {(r["round"], r["replicate"], r["chunk"]): r["decoding_seed"] for r in means if r["phase"] == "A"}
    after = {(r["round"], r["replicate"], r["chunk"]): r["decoding_seed"] for r in means if r["phase"] == "D"}
    out["mean_after_uses_the_seeds_of_mean_before"] = all(before.get(k) == v for k, v in after.items())
    if settings.greedy:
        out["population_decodes_greedily_without_a_temperature"] = all(r["temperature"] is None and r["decoding_seed"] == GREEDY_SEED for r in population)
        return out
    out.update(m6_session_checks(logged, settings))
    if getattr(settings, "independent_signs", False):  # the two signs have seeds of their own: the checks of the pairwise schedule do not apply
        return out
    pairs: dict[tuple, list[dict]] = {}
    for r in population:
        pairs.setdefault((r["round"], r["direction"], r["replicate"], r["chunk"]), []).append(r)
    complete = [v for v in pairs.values() if len(v) == 2]  # a run stopped inside the population can hold one sign of its last pair
    out["both_signs_of_a_pair_share_one_decoding_seed"] = all(v[0]["decoding_seed"] == v[1]["decoding_seed"] and {v[0]["sign"], v[1]["sign"]} == {1, -1} for v in complete)
    out["no_two_pairs_share_a_decoding_seed"] = len({v[0]["decoding_seed"] for v in pairs.values()}) == len(pairs) and all(len(v) <= 2 for v in pairs.values())
    out["population_seeds_are_the_scheduled_ones"] = all(r["decoding_seed"] == settings.population_seed(r["round"], r["direction"], r["replicate"], r["chunk"])
                                                         and r["temperature"] == settings.train_temperature for r in population)
    out["population_and_mean_decoding_seeds_are_disjoint"] = not {r["decoding_seed"] for r in population} & {r["decoding_seed"] for r in means}
    return out


def m6_session_checks(logged: list[dict], settings: V5Settings) -> dict:
    """From the evaluations a run of M6 logged: are the minus side's seeds those of its own stream, and is every centre unit the committed mean under its pair's
    seed, temperature and prompts? Empty for any other run."""
    if not isinstance(settings, M6Settings):
        return {}
    population = [r for r in logged if r["phase"] == "B"]
    means = [r for r in logged if r["phase"] in ("A", "D")]
    out: dict = {}
    if settings.independent_signs:
        out["every_population_unit_has_the_scheduled_seed_of_its_sign"] = all(
            r["decoding_seed"] == settings.unit_seed(r["round"], r["direction"], r["replicate"], r["chunk"], r["sign"]) and r["temperature"] == settings.train_temperature
            for r in population)
        out["plus_units_have_the_seeds_of_the_pairwise_schedule"] = all(
            r["decoding_seed"] == settings.population_seed(r["round"], r["direction"], r["replicate"], r["chunk"]) for r in population if r["sign"] == 1)
        out["no_two_population_units_share_a_decoding_seed"] = len({r["decoding_seed"] for r in population}) == len(population)
        out["population_and_mean_decoding_seeds_are_disjoint"] = not {r["decoding_seed"] for r in population} & {r["decoding_seed"] for r in means}
    if settings.center:
        center = [r for r in logged if r["phase"] == CENTER_PHASE]
        plus = {(r["round"], r["direction"], r["replicate"], r["chunk"]): r for r in population if r["sign"] == 1}
        matched = [(r, plus.get((r["round"], r["center_of_direction"], r["replicate"], r["chunk"]))) for r in center]
        out["every_center_unit_has_a_pair"] = all(p is not None for _, p in matched)
        out["center_units_have_the_seed_temperature_and_prompts_of_their_pair"] = all(
            p is not None and (r["decoding_seed"], r["temperature"], r["prompts_sha256"], r["candidates_per_prompt"], len(r["parsed"]))
            == (p["decoding_seed"], p["temperature"], p["prompts_sha256"], p["candidates_per_prompt"], len(p["parsed"])) for r, p in matched)
        out["center_units_are_the_committed_mean_before_the_update"] = all(
            p is not None and r["direction"] is None and r["sign"] is None and r["mean_z_sha256"] == p["mean_z_sha256"] for r, p in matched)
        rounds_done = {r["round"] for r in logged if r["phase"] == "D"}
        out["every_pair_of_a_completed_round_has_its_center_unit"] = all(
            sum(1 for r in center if r["round"] == t) == settings.center_evaluations for t in rounds_done)
    return out


def held_back_checks(out_dir: Path, excluded: list[tuple[int, ...]]) -> dict:
    """From the round files: no held-back sequence was a prompt of a panel or an elite seed."""
    held = set(excluded)
    prompts = seeds = 0
    for folder in sorted((out_dir / "rounds").glob("round_*")):
        if (folder / "panel.json").exists():
            prompts += sum(tuple(s) in held for s in json.loads((folder / "panel.json").read_text(encoding="utf-8"))["sequences"])
        if (folder / "elite_seeds.json").exists():
            seeds += sum(tuple(s) in held for s in json.loads((folder / "elite_seeds.json").read_text(encoding="utf-8"))["sequences"])
    return {"no_held_back_sequence_was_a_panel_prompt": prompts == 0, "no_held_back_sequence_was_an_elite_seed": seeds == 0}


def derived_checks(arm: str, settings: V5Settings, rounds: list[dict], accounting: "dict | None") -> dict:
    """Checks that follow from the files alone (no model): those of the shared loop and this loop's."""
    out = v2.derived_checks(arm, settings, rounds, accounting)
    out["round_one_panel_is_a_uniform_draw_and_later_ones_are_nested_potential_panels"] = all(
        r["panel"]["policy"] == ("uniform_initial_archive" if r["round"] == 1 else "improvement_potential_nested") for r in rounds)
    deviations = [float(max(abs(a - sum(col) / len(col)) for a, col in zip(r["gradient"]["differences"], r["gradient"]["replicate_differences"]))) for r in rounds]
    out["differences_are_the_mean_of_the_replicate_differences"] = all(d <= 1e-12 for d in deviations)
    out["every_update_passed_its_commit_checks"] = all(all(v is not False for v in r["update"]["checks"].values() if isinstance(v, bool) or v is None) for r in rounds)
    out["the_mean_moved_exactly_when_the_gradient_was_not_zero"] = all(r["update"]["applied"] == (r["update"]["gradient_norm"] > 0) for r in rounds)
    if isinstance(settings, EffectiveSettings):
        out["update_displacement_is_the_fixed_size_or_zero_in_every_round"] = all(
            abs(r["update"]["effective_displacement_of_the_step"] - (settings.update_displacement if r["update"]["applied"] else 0.0)) <= 1e-12 for r in rounds)
        out["realized_displacement_of_every_step_within_tolerance"] = all(r["update"]["checks"]["realized_step_displacement_is_the_fixed_size_or_zero"] for r in rounds)
        out["largest_deviation_of_a_realized_step_from_the_fixed_displacement"] = max(
            (abs(r["update"]["realized_effective_displacement_of_the_step"] - settings.update_displacement) for r in rounds if r["update"]["applied"]), default=None)
    else:
        out["update_rms_is_the_fixed_size_or_zero_in_every_round"] = all(abs(r["update"]["update_rms"] - (settings.update_rms if r["update"]["applied"] else 0.0)) <= 1e-12
                                                                         for r in rounds)
    out["population_attempts_are_the_common_budget"] = all(r["accounting"]["B"]["generation_attempts"] == 2 * settings.directions * settings.replicates * settings.train_prompts
                                                           for r in rounds)
    out["rounds_with_an_update"] = sum(bool(r["update"]["applied"]) for r in rounds)
    out["rounds_with_a_zero_gradient"] = sum(bool(r["update"]["zero_gradient"]) for r in rounds)
    if settings.update == "random_direction":
        out["control_applied_a_direction_that_is_not_the_gradient"] = all(r["gradient"]["applied_vector"] != r["gradient"]["vector"] for r in rounds if r["update"]["applied"])
    if isinstance(settings, AdaptiveSettings):
        out.update(adaptive_checks(settings, rounds))
    if isinstance(settings, M6Settings) and settings.center:
        out["center_attempts_are_one_per_pair_and_training_prompt"] = all(
            r["accounting"][CENTER_PHASE]["generation_attempts"] == settings.directions * settings.replicates * settings.train_prompts for r in rounds)
        out["no_center_output_was_archived_by_the_center"] = all(CENTER_PHASE not in r["frontier"]["by_phase"] and "center" not in r["archive"]["first_discovered_by_source"]
                                                              for r in rounds)
        out["the_applied_covariance_gradient_is_the_center_adjusted_one"] = all(
            r["gradient"]["covariance_estimator"].startswith("g_l = sum_i (K_i") and r["gradient"][M6_BLOCK]["covariance_baseline"] == "matched_center" for r in rounds)
    return out


def adaptive_checks(settings: AdaptiveSettings, rounds: list[dict]) -> dict:
    """Checks of the adaptive loop that follow from the round summaries alone."""
    dist = [r["distribution"] for r in rounds]
    out = {"log_scales_start_at_zero": not rounds or not any(dist[0]["log_scale_before"]),
           "every_round_starts_from_the_log_scales_the_round_before_committed": all(a["log_scale_after"] == b["log_scale_before"] for a, b in zip(dist, dist[1:])),
           "covariance_changed_exactly_when_its_update_was_applied": all(d["update"]["applied"] == (d["log_scale_before"] != d["log_scale_after"]) for d in dist),
           "rounds_with_a_covariance_update": sum(bool(d["update"]["applied"]) for d in dist),
           "rounds_with_a_zero_covariance_gradient": sum(bool(d["update"]["zero_gradient"]) for d in dist)}
    if not settings.learn_covariance:
        out["covariance_never_moved_without_covariance_learning"] = all(not any(d["log_scale_after"]) for d in dist)
    if settings.normalize_covariance_trace:
        out["trace_is_the_isotropic_one_after_every_applied_update"] = all(abs(d["after_update"]["state"]["trace_over_isotropic"] - 1.0) <= 1e-12 for d in dist if d["update"]["applied"])
    return out


# ---------------------------------------------------------------- result


class SettingsOfAConfiguration:
    """What ``v2.build_result`` asks for the settings: ``V5Settings``, or the settings of the effective-weight step for a configuration of it."""

    from_config = staticmethod(settings_from_config)


def aborted_sessions(state: dict) -> list[dict]:
    return [{"session": i, **{k: s["aborted"][k] for k in ("last_known_state", "integrity_checks_not_run")}} for i, s in enumerate(state["sessions"]) if s.get("aborted")]


def build_result(state: dict, rounds: list[dict], tracked: "dict | None", out_dir: "Path | None" = None) -> dict:
    settings_class = loop_of(state["config"])[0]
    result = v2.build_result(state, rounds, tracked, settings_class, derived_checks)
    settings = settings_class.from_config(state["config"])
    result["label"] = settings.label
    result["held_back_sequences"] = state["held_back_sequences"]
    if "benchmark" in state:
        result["benchmark"] = state["benchmark"]
    stop_at = stop_fitness(state["config"])
    if stop_at is not None:
        reached = bool(rounds) and rounds[-1]["archive"]["best_fitness"] >= stop_at
        early = reached and len(rounds) < settings.rounds
        result["stopping"] = {"fitness": stop_at, "reached": reached, "stopped_early": early, "round": len(rounds) if reached else None,
                              "note": "the run ends after the round in which the best known fitness reaches this value: that round is completed whole and no later round is run"}
        if early:  # the run is complete: what it scheduled is the rounds it ran
            result["finished"] = True
            result["schedule"]["generation_attempts_of_the_rounds_run"] = len(rounds) * sum(settings.attempts_per_round().values())
    sessions = state["sessions"]
    result["session_summary"] = {
        "sessions": len(sessions), "closed": sum("ended_utc" in s for s in sessions), "soft_stopped": sum(bool(s.get("soft_stop")) for s in sessions),
        "aborted": aborted_sessions(state), "open": [i for i, s in enumerate(sessions) if "ended_utc" not in s and not s.get("aborted")],
        "note": "a closed session ran its integrity checks; an aborted one (killed before it could close) ran none of them, and what it left is verified by the session that "
                "resumed the run (every completed round is recomputed and compared with its saved mean and file hashes)"}
    result["checks"]["sessions_that_ended_without_their_integrity_checks"] = len(result["session_summary"]["aborted"]) + len(result["session_summary"]["open"])
    if out_dir is not None and (out_dir / JOURNAL).exists():
        ledger = read_jsonl(out_dir / LEDGER) if (out_dir / LEDGER).exists() else []
        scheduled = result["schedule"].get("generation_attempts_of_the_rounds_run", settings.total_attempts())
        result["reconciliation"] = reconcile(read_units(out_dir / JOURNAL), ledger, logical_units(out_dir), scheduled_attempts=scheduled)
        result["checks"].update({f"reconciliation_{k}": v for k, v in result["reconciliation"]["checks"].items()})
    return result


def write_outputs(out_dir: Path) -> dict:
    """The result file and ``report.md`` from ``run.json``, the round summaries, the journal and the ledger. No model, no oracle call."""
    state = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    rounds_path = out_dir / "checkpoint" / "rounds.json"
    rounds = json.loads(rounds_path.read_text(encoding="utf-8")) if rounds_path.exists() else []
    result = build_result(state, rounds, v2.ledger_counters(out_dir / LEDGER), out_dir)
    write_json(out_dir / RESULT, result)
    with (out_dir / "report.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(render_report(result))
    return result


# ---------------------------------------------------------------- report


def learning_section(result: dict) -> list[str]:
    """The mean on the round's panel before and after the update: the prompts that gave the gradient, the panel's other prompts, all of them."""
    rounds, s = result["rounds"], result["settings"]
    lines = ["", "## The mean on the round's panel, before and after the update (in-batch)", "",
             f"Improvement columns are x1000. T = {s['mean_temperature']:g}, {s['mean_replicates']} one-candidate replicates per prompt, the same decoding seeds and batch layout before"
             f" and after. The gradient prompts are the first {s['train_prompts']} of the {s['panel_prompts']} panel prompts"
             + ("" if s["train_prompts"] < s["panel_prompts"] else " (the whole panel: there are no other prompts)") + ". **None of these is a held-out measure**: the panel is the"
             " round's own, and the fixed validation panels are evaluated by another script.", "",
             "| Round | Prompts | Mean positive improvement: before | after | change | Prompts with an improvement %: before | after | Feasible %: before | after | Parse %: before | after | Copies %: before | after | Prompts better / worse |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        for name, title in (("gradient_prompts", "gradient"), ("other_prompts", "other"), ("all_prompts", "all")):
            part = r["learning_in_batch"][name]
            if not part["prompts"]:
                continue
            b, a, d = part["before"], part["after"], part["change"]
            lines.append(f"| {r['round']} | {title} ({part['prompts']}) | {x1000(b['mean_positive_improvement'])} | {x1000(a['mean_positive_improvement'])} | "
                         f"{1000 * d['mean_positive_improvement']:+.3f} | "
                         + " | ".join(pct(x[k]) for k in ("prompts_with_an_improvement", "feasible_rate", "parse_rate", "copy_rate") for x in (b, a))
                         + f" | {d['prompts_improved_mean_positive_improvement']} / {d['prompts_worsened_mean_positive_improvement']} |")
    return lines


def gradient_section(result: dict) -> list[str]:
    rounds, s = result["rounds"], result["settings"]
    control = s["update"] == "random_direction"
    lines = ["", "## Population phase, gradient estimate and step", "",
             f"{s['directions']} antithetic directions, {s['replicates']} decoding replicate(s), {s['train_prompts']} training prompts, one candidate per prompt and unit: "
             f"{2 * s['directions'] * s['replicates'] * s['train_prompts']:,} attempts. `J` is a perturbed model's mean positive improvement over its training prompts (x1000), "
             "averaged over the decoding replicates before the difference `D_i = J(z + sigma eps_i) - J(z - sigma eps_i)`; `g = sum_i D_i eps_i / (2 sigma m)`."
             + (" **This arm does not follow `g`**: it is computed and recorded as a diagnostic, and the step is a random direction of the same size; the cosine column compares the"
                " two and nothing here says that the estimate caused the step." if control else ""), "",
             "| Round | Mean J | RMS of D | Directions with D != 0 | Feasible % | Parse % | Norm of g | RMS of g | Step | Update RMS | Cosine of g and the applied direction | Cosine with the previous round's g | Split-half cosine: first / second | even / odd | Rank of the directions | Strength cosine of g | Validation loss |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        p, g, u = r["population"], r["gradient"], r["update"]
        val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
        what = ("random direction" if control else "along g") if u["applied"] else "none: the gradient is exactly zero"
        lines.append(f"| {r['round']} | {x1000(p['mean_reward'])} | {x1000(g['rms_difference'])} | {g['nonzero_differences']} of {s['directions']} | {pct(p['feasible_rate'])} | "
                     f"{pct(p['parse_rate'])} | {u['gradient_norm']:.4g} | {u['gradient_rms']:.4g} | {what} | {u['update_rms']:.4g} | "
                     f"{num(u['cosine_of_the_gradient_and_the_applied_direction'], 3)} | {num(g['cosine_with_the_previous_round_gradient'], 3)} | "
                     f"{num(g['split_half']['first_second']['cosine'], 3)} | {num(g['split_half']['even_odd']['cosine'], 3)} | {g['direction_span_rank']} | "
                     f"{num(u['gradient_strength_cosine'], 3)} | {num(val, 5)} |")
    lines += ["", "### Which prompts carry the estimate", "",
              "A prompt is informative when its reward differs between the two signs of at least one direction (rewards averaged over the decoding replicates first). The effective"
              " number of prompts is `(sum_j a_j)^2 / sum_j a_j^2` with `a_j` the sum over the directions of the absolute difference of prompt `j`: the definition of M4D-V4A and V4B. Both"
              " describe how concentrated the estimate is, not how good it is.", "",
              "| Round | Informative prompts | Effective prompts | Top-1 share | Top-5 share | Prompts with any improving output | Norm without the most influential prompt / norm | Cosine R-E | R-H | E-H |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        g = r["gradient"]
        c, d = g["prompt_concentration"], g["cohort_decomposition"]
        lines.append(f"| {r['round']} | {c['informative_prompts']} of {c['prompts']} | {num(c['effective_prompts'], 3)} | {num(c['top1_share'], 3)} | {num(c['top5_share'], 3)} | "
                     f"{g['prompts_with_a_positive_reward']} | {num(d['leave_one_out']['norm_ratio'], 3)} | "
                     + " | ".join(num(d["cosines_between_cohorts"].get(k), 3) for k in ("R-E", "R-H", "E-H")) + " |")
    lines += ["", "### What the two signs of a pair produced", "",
              "A pair is the two signs' outputs for one prompt, direction and decoding replicate. The first five classes partition the pairs.", "",
              "| Round | Pairs | " + " | ".join(name.replace("_", " ") for name in PAIR_CLASSES) + " |", "|---|---|" + "---|" * len(PAIR_CLASSES)]
    for r in rounds:
        k = r["gradient"]["pair_classes"]
        lines.append(f"| {r['round']} | {k['pairs']:,} | " + " | ".join(f"{k[name]:,} ({pct(k[name] / k['pairs'])} %)" for name in PAIR_CLASSES) + " |")
    lines += ["", "### By the starting fitness of the prompt", "", "| Round | Fitness | Prompts | with a nonzero difference % | with any improving output | Share of g | Cosine with g |",
              "|---|---|---|---|---|---|---|"]
    for r in rounds:
        for tier, t in r["gradient"]["by_starting_fitness"].items():
            lines.append(f"| {r['round']} | {tier} | {t['prompts']} | {pct(t['prompts_with_nonzero_difference'])} | {t['prompts_with_a_positive_reward']} | "
                         f"{num(t['share_of_full_gradient'], 3)} | {num(t['cosine_with_full'], 3)} |")
    if result.get("unperturbed_validation_loss") is not None:
        lines += ["", f"Validation loss of the SFT adapter (z = 0) on the SFT validation pairs (a drift diagnostic, not a validation of this experiment): "
                      f"{result['unperturbed_validation_loss']:.5f}."]
    return lines


def panel_section(result: dict) -> list[str]:
    rounds, s = result["rounds"], result["settings"]
    radii = s["radii"]
    first, last = f"r{radii[0]}", f"r{radii[-1]}"
    lines = ["", "## The round's panel: cohorts and known improvement potential", "",
             "R: scored refinement candidates of the previous round; E: its other scored outputs, without those in R; H: the rest of the feasible archive. A prompt is"
             f" improvement-eligible at a radius when the arm's own archive, as it was when the round began, holds a strictly fitter feasible sequence within that Hamming distance"
             f" (first {radii[0]}, then {', '.join(str(r) for r in radii[1:])}). Round 1 is a uniform draw from the feasible GA archive, the same ordered panel in every arm. Held-back"
             f" sequences ({result['held_back_sequences']['sequences']}, the fixed validation panels) are never drawn and never count as a fitter neighbour.", "",
             f"| Round | Cohort members R / E / H | of them eligible at {radii[0]}: R / E / H | Drawn R / E / H | Slots: eligible / unrestricted / cross-cohort fallback | "
             f"filled at a larger radius | without potential | Panel prompts with a fitter neighbour at {radii[0]} | at {radii[-1]} | Mean fitness: block 1 | block 2 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        p = r["panel"]
        blocks = p["by_block"]
        lines.append(f"| {r['round']} | " + " / ".join(f"{p['eligible'][k]:,}" for k in COHORTS) + " | " + " / ".join(f"{p['improvement_eligible'][k][first]:,}" for k in COHORTS) + " | "
                     + " / ".join(str(p["realized"][k]) for k in COHORTS)
                     + f" | {p['intended'].get('eligible', 0)} / {p['intended'].get('unrestricted', 0)} / {p['intended'].get('fallback', 0)} | {p['fallbacks']['to_a_larger_radius']} | "
                       f"{p['fallbacks']['eligible_slots_without_potential']} | {p['panel_eligible'][first]} | {p['panel_eligible'][last]} | "
                     + " | ".join(num(blocks[b]["fitness_mean"]) if b < len(blocks) else "n/a" for b in range(2)) + " |")
    lines += ["", "Mean positive improvement x1000 by cohort (over the cohort's scheduled attempts; the population's over its training prompts):", "",
              "| Round | Cohort | Panel prompts | Mean before | Population | Mean after | Prompts with a positive reward %: population |", "|---|---|---|---|---|---|---|"]
    for r in rounds:
        cr = r["cohort_rewards"]
        for k in COHORTS:
            if cr["mean_before"][k]["prompts"]:
                lines.append(f"| {r['round']} | {k} | {cr['mean_before'][k]['prompts']} | " + " | ".join(x1000(cr[e][k]["mean_positive_improvement"]) for e in ("mean_before", "population", "mean_after"))
                             + f" | {pct(cr['population'][k]['prompts_with_a_positive_reward'])} |")
    lines += v2.cohort_gradient_section(rounds)
    return lines


def session_section(result: dict) -> list[str]:
    ss = result["session_summary"]
    lines = ["", "## Sessions and the reconciliation of attempts and oracle submissions", "",
             f"- {ss['sessions']} session(s): {ss['closed']} closed with their integrity checks, {ss['soft_stopped']} of them at the soft time limit; {len(ss['aborted'])} aborted"
             f" (killed before closing; none of their checks ran); {len(ss['open'])} without a record of how they ended."]
    for a in ss["aborted"]:
        k = a["last_known_state"]
        lines.append(f"- Session {a['session']} was aborted. Last known state ({k.get('updated_utc')}): last unit started `{k.get('last_started_unit')}`, last unit completed "
                     f"`{k.get('last_completed_unit')}`, last committed round {k.get('last_committed_round')}; {k.get('units_completed')} units completed. Not run: "
                     + ", ".join(x.replace("_", " ") for x in a["integrity_checks_not_run"]) + ".")
    rec = result.get("reconciliation")
    if rec is None:
        return lines + ["- No journal of units in the folder: nothing to reconcile."]
    g, u, o, e = rec["generation_attempts"], rec["units"], rec["oracle_submissions"], rec["oracle_evaluations"]
    lines += ["", "| Quantity | Count |", "|---|---|",
              f"| Generation attempts scheduled for the run (logical) | {g['scheduled_logical']:,} |",
              f"| Generation attempts of the units the run's files hold (logical, completed) | {g['completed_logical']:,} |",
              f"| Generation attempts started, replays of interrupted units included (physical) | {g['physical_started_including_replays']:,} |",
              f"| of them in units that were interrupted (an upper bound: a unit may have been cut before it generated everything) | {g['of_interrupted_units']:,} |",
              f"| Units started / completed / interrupted | {u['started']:,} / {u['completed']:,} / {u['interrupted']:,} |",
              f"| Oracle submissions in the ledger (physical; not counted: those answered from the GA labels) | {o['physical_ledger_rows']:,} |",
              f"| of them by completed units | {o['of_completed_units']:,} |",
              f"| of them by interrupted units (kept in the ledger, not part of the run's results) | {o['of_interrupted_units']:,} |",
              f"| Unique oracle evaluations | {e['unique']:,} |",
              f"| of them first made in an interrupted unit (the replay found them in the cache) | {e['new_first_made_in_an_interrupted_unit']:,} |",
              f"| Cache hits in the ledger | {e['cache_hits']:,} |"]
    for x in rec["interrupted"]:
        lines.append(f"- Interrupted: unit `{x['unit']}` ({x['kind']}) in session {x['session']}: started for {x['attempts']:,} attempts, {x['ledger_rows']:,} ledger rows, "
                     f"{x['new_evaluations']:,} of them new evaluations; made again by a later session.")
    lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in rec["checks"].items()]
    return lines


def package_title(config_name: str) -> str:
    """The work package a configuration belongs to, for a report's heading: ``m4d-v6-arm-a-v1`` is ``M4D-V6``. A name without one is of M4D-V5, which this script was written for."""
    if config_name.startswith("product-svd-iterative"):
        return "Iterative ProductSVD"
    if config_name.startswith("product-svd-magnitude"):
        return "ProductSVD exploration and update magnitude"
    if re.match(r"oos\d+-es-svd-|oos-es-svd-", config_name):
        return "Out-of-sample multiplicative ProductSVD ES"
    if re.match(r"oos\d+-es-adaptive-|oos-es-adaptive-", config_name):
        return "Out-of-sample adaptive ES"
    if re.match(r"oos\d+-es-", config_name):
        return "Out-of-sample isotropic ES"
    found = re.match(r"m4d-v\d+|m[56](?=-)", config_name)
    return found.group(0).upper() if found else "M4D-V5"


def effective_section(result: dict) -> list[str]:
    """A run of the effective-weight step: the size of every step and the mean's displacement on the effective weights; in a ProductSVD space, the spectral record."""
    rounds, s = result["rounds"], result["settings"]
    lines = ["", "## The step and the mean's displacement on the effective weights", "",
             f"Every step is `{s['update_displacement']:g} * g / q(g)`: `q(d)` is the norm of the change of the effective update `B A` that a coordinate displacement `d` makes, over the"
             " norm of the SFT adapter's `B A` (all layers pooled; the SFT adapter is immutable, so the unit never changes). Analytic: in float64 from the coordinates. Realized: measured"
             " on the float32 tensors in the model. The cumulative displacement is `q(z)` of the mean; the path length is the number of steps made times the displacement of a step. The"
             " coordinate RMS of a step is reported for the record only: coordinates of two search spaces are not comparable.", "",
             "| Round | Step: analytic | realized | q of the gradient estimate | Displacement per unit coordinate RMS | Coordinate RMS of the step | Cumulative: analytic | realized | Path length | Cumulative / path |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        u, e = r["update"], r["effective"]
        ratio = e["cumulative_displacement"] / e["path_length"] if e["path_length"] else None
        lines.append(f"| {r['round']} | {u['effective_displacement_of_the_step']:.6f} | {u['realized_effective_displacement_of_the_step']:.6f} | {u['effective_displacement_of_the_gradient']:.4g} | "
                     f"{num(u['effective_displacement_per_unit_coordinate_rms'], 4)} | {u['update_rms']:.5f} | {e['cumulative_displacement']:.5f} | {e['cumulative_displacement_realized']:.5f} | "
                     f"{e['path_length']:.3f} | {num(ratio, 3)} |")
    if not rounds or "spectral" not in rounds[0]["effective"]:
        return lines
    bands = list(rounds[0]["effective"]["spectral"]["sft_energy_share_by_band"])
    share = rounds[0]["effective"]["spectral"]["sft_energy_share_by_band"]
    lines += ["", "### Where on the spectrum the update lies", "",
              "Singular components are counted from 1 in every layer, by descending singular value of the SFT adapter's `B A`; a band pools them over the layers. Energy is the squared"
              " change of the effective update. Of the SFT adapter's own squared norm the bands hold " + ", ".join(f"{pct(share[b])} % ({b})" for b in bands) + ".", "",
              "| Round | " + " | ".join(f"Step energy % in {b}" for b in bands) + " | " + " | ".join(f"Cumulative energy % in {b}" for b in bands) + " | "
              + " | ".join(f"Cumulative displacement in {b}" for b in bands) + " |", "|---|" + "---|" * (3 * len(bands))]
    for r in rounds:
        sp = r["effective"]["spectral"]
        lines.append(f"| {r['round']} | " + " | ".join(pct(sp["step"]["energy_share_by_band"][b]) if sp["step"]["energy_share_by_band"][b] is not None else "n/a" for b in bands) + " | "
                     + " | ".join(pct(sp["cumulative"]["energy_share_by_band"][b]) if sp["cumulative"]["energy_share_by_band"][b] is not None else "n/a" for b in bands) + " | "
                     + " | ".join(f"{sp['cumulative']['displacement_by_band'][b]:.5f}" for b in bands) + " |")
    lines += ["", "### The spectral coefficients", "",
              "A coordinate is the relative change of its coefficient: the singular value `s_i` has become `s_i (1 + z_i)`. A coefficient is reversed when `1 + z_i < 0`.", "",
              "| Round | RMS of the relative change | " + " | ".join(f"RMS in {b}" for b in bands) + " | " + " | ".join(f"Mean in {b}" for b in bands)
              + " | Largest (layer, component) | Smallest coefficient / its SFT value | Reversed | Crossed zero in this step |", "|---|---|" + "---|" * (2 * len(bands)) + "---|---|---|---|"]
    for r in rounds:
        c, rev = r["effective"]["spectral"]["coefficient_change"], r["effective"]["spectral"]["sign_reversals"]
        big = c["largest"]
        lines.append(f"| {r['round']} | {c['rms']:.4f} | " + " | ".join(f"{c['by_band'][b]['rms']:.4f}" for b in bands) + " | " + " | ".join(f"{c['by_band'][b]['mean']:+.4f}" for b in bands)
                     + f" | {big['relative_change']:+.3f} (`{big['layer']}`, {big['component']}) | {c['smallest_coefficient_over_its_sft_value']:.3f} | {rev['reversed']} | "
                       f"{rev['crossed_zero_in_this_step']} |")
    return lines


def distribution_section(result: dict) -> list[str]:
    """The search distribution by round (the adaptive loop only): the scales the population was drawn with, both updates, and what the update left."""
    rounds, s = result["rounds"], result["settings"]
    lines = ["", "## The search distribution: scales, covariance gradient and update", "",
             f"`Z ~ N(mu, sigma^2 diag(s^2))`, `s = exp(l)`, sigma {s['sigma']:g}, `l = 0` at the start. The population of a round is drawn with the scales the round began with;"
             " both estimates come from that one population. "
             + ("`g_l = sum_i (K_i - mean(K)) (eps_i^2 - 1) / (m - 1)` with `K_i = M_i - J_i0`: `M_i` the mean of the two signs' rewards of direction `i` and `J_i0` the reward of "
                "the committed mean under that pair's decoding seeds (the estimate from `M_i` alone is recorded and never applied). " if s.get("baseline") == "matched_center" else
                "`g_l = sum_i (M_i - mean(M)) (eps_i^2 - 1) / (m - 1)` with `M_i` the mean of the two signs' rewards of direction `i`. ")
             + (f"Update: `l + {s['covariance_learning_rate']:g} g_l`" + (", then one constant subtracted so that `mean(s^2) = 1` (a renormalization after the update, not the gradient"
                                                                       " of a constrained objective)." if s["normalize_covariance_trace"] else ", unconstrained.")
                if s["learn_covariance"] else "**The covariance is not learned in this arm**: `g_l` is computed and recorded and the scales stay at 1.")
             + " No clipping, bound, regularization or acceptance test exists; every number here is observational.", "",
             "| Round | Population drawn with: sigma_eff | min s | median s | max s | max / min | RMS of g_l | RMS of eta g_l | Shift of the normalization | RMS of the change of l | Coordinates up / down % | After: sigma_eff | trace / isotropic | Entropy change | Condition number | Replicate cosine of g_l | Expected weight perturbation / isotropic (population) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        d = r["distribution"]
        p, a, u = d["population"]["state"], d["after_update"]["state"], d["update"]
        w = d["population"]["weight_perturbation"]
        lines.append(f"| {r['round']} | {p['sigma_eff']:.4f} | {p['scale']['min']:.3f} | {p['scale']['median']:.3f} | {p['scale']['max']:.3f} | {p['scale_ratio']:.3f} | "
                     f"{u['gradient_rms']:.4g} | {u['raw_update_rms']:.4g} | {num(u['normalization_shift'], 5)} | {u['change_rms']:.4g} | "
                     f"{pct(u['fraction_increased'])} / {pct(u['fraction_decreased'])} | {a['sigma_eff']:.4f} | {a['trace_over_isotropic']:.4f} | {a['entropy_change']:+.3f} | "
                     f"{a['condition_number']:.3f} | {num(u['replicates']['cosine'], 3)} | {num(w['ratio_to_isotropic'], 4) if w else 'n/a'} |")
    lines += ["", "Per layer after the last completed round (RMS of the scales of the layer's rank components):", "", "| Layer | Coordinates | RMS scale | min | max | Mean log-scale |",
              "|---|---|---|---|---|---|"]
    for x in rounds[-1]["distribution"]["after_update"]["state"]["by_layer"]:
        lines.append(f"| {x['layer']} | {x['coordinates']} | {x['rms_scale']:.4f} | {x['min_scale']:.4f} | {x['max_scale']:.4f} | {x['mean_log_scale']:+.4f} |")
    return lines


def reward_evaluation_section(result: dict) -> list[str]:
    """The record of an arm of M6 by round: the decoding noise of the reward statistics and, in the matched-center arm, both covariance estimates of the same population."""
    rounds, s = result["rounds"], result["settings"]
    records = [(r["round"], r["gradient"][M6_BLOCK]) for r in rounds if M6_BLOCK in r["gradient"]]
    if not records:
        return []
    center = s.get("baseline") == "matched_center"
    lines = ["", "## Reward evaluation of the covariance gradient", "",
             "`V_noise(X) = sum_i (X_i[1] - X_i[2])^2 / (2 m)`: the decoding variance of a statistic of one replicate, from the two decoding replicates of every direction "
             "(`D_i` the difference of the two signs, `M_i` their mean" + (", `J_i0` the centre, `K_i = M_i - J_i0`" if center else "") + "). Rewards x1000 squared. Observational: "
             "nothing in this table is an input of an update.", ""]
    v = lambda x: "n/a" if x is None else f"{1e6 * x:.4f}"  # noqa: E731
    if center:
        lines += ["| Round | V_noise(D) | V_noise(M) | V_noise(J0) | V_noise(K) | V_noise(K) / V_noise(M) | Corr(M, J0) | Corr of replicate differences | RMS g_l from K (applied) | "
                  "Replicate cosine, K | RMS g_l from M (recorded) | Replicate cosine, M | Cosine of the two estimates |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t, x in records:
            n, c, k, m = x["decoding_noise_variance"], x["center"], x["matched_center"], x["other_directions"]
            lines.append(f"| {t} | {v(n['D'])} | {v(n['M'])} | {v(n['J0'])} | {v(n['K'])} | {num(x['noise_ratio_K_over_M'], 3)} | {num(c['correlation_with_the_pair_average'], 3)} | "
                         f"{num(c['correlation_of_the_replicate_differences'], 3)} | {k['gradient_rms']:.4g} | {num(k['replicates']['cosine'], 3)} | {m['gradient_rms']:.4g} | "
                         f"{num(m['replicates']['cosine'], 3)} | {num(x['cosine_of_the_two_estimates'], 3)} |")
        lines += ["", "| Round | Centre: attempts | New oracle evaluations | Distinct scored sequences | In the archive at the end of the round | Centre-only | Centre-only, feasible | "
                  "Centre-only above the archive's incumbent |", "|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            c = r["center"]
            lines.append(f"| {r['round']} | {c['generation_attempts']:,} | {c['new_oracle_evaluations']:,} | {c['distinct_scored_sequences']:,} | "
                         f"{c['in_the_archive_at_the_end_of_the_round']:,} | {c['center_only']:,} | {c['center_only_feasible']:,} | {c['center_only_above_the_archive_incumbent']:,} |")
        lines += ["", "A centre output is a control variate: it is scored through the arm's oracle and counted in phase K, and it is never staged. A centre-only sequence is in no "
                  "archive, collection, seed set or panel, whatever its fitness; the last column is a count for the record and is never acted on."]
    else:
        lines += ["| Round | V_noise(D) | V_noise(M) | RMS g_l | Replicate cosine of g_l | Correlation of the replicates' pair means |", "|---|---|---|---|---|---|"]
        for t, x in records:
            n, m = x["decoding_noise_variance"], x["other_directions"]
            lines.append(f"| {t} | {v(n['D'])} | {v(n['M'])} | {m['gradient_rms']:.4g} | {num(m['replicates']['cosine'], 3)} | {num(m['replicates']['reward_correlation'], 3)} |")
    return lines


def render_report(result: dict) -> str:
    c, rounds, s = result["config"], result["rounds"], result["settings"]
    ia, ck, label = result["initial_archive"], result["checkpoint"], result["label"]
    quotas = dict(zip(COHORTS, s["quotas"]))
    control = s["update"] == "random_direction"
    effective = s.get("step") == EFFECTIVE_RULE  # a run of the effective-weight step (rank scaling or multiplicative ProductSVD)
    arm_title = f"{label}: {SPACE_TITLES[s['space']]}" if effective else ARM_TITLES[label]
    space_line = (f"- Search space: multiplicative ProductSVD, {c['parameterization']['dim']} coordinates: per layer `B A = U diag(s (1 + z)) V'` on the stored basis of the SFT "
                  f"adapter's `B A` (`{c['parameterization']['basis']['file']}`, SHA-256 `{c['parameterization']['basis']['sha256'][:16]}`), through `lora_B` alone; nothing truncated, the "
                  "basis and the singular values fixed; start `z = 0`." if effective and s["space"] == "product_svd_multiplicative" else
                  f"- Search space: rank scaling, {c['parameterization']['dim']} coordinates, `lora_B = lora_B_SFT * (1 + z)`; start `z = 0`.")
    step_line = ("- Step: " + (f"`{s['update_displacement']:g} * g / q(g)`, `q` the relative change of the pooled effective update `B A` the direction makes against the SFT adapter's "
                               "(a fixed displacement of the effective weights, not of the coordinates); a gradient that is exactly zero is a recorded no-op (not resampled, no change of "
                               "scale)." if effective else
                               f"a standard normal direction of the arm's own stream, `{s['update_rms']:g} * u / rms(u)`, applied when and only when the ES estimate is not exactly zero; the "
                               "estimate is computed as in arm A and recorded." if control else f"`{s['update_rms']:g} * g / rms(g)`, the whole vector normalized once; a gradient that is exactly "
                               "zero is a recorded no-op (not resampled, no change of scale)."))
    adaptive = "learn_covariance" in s
    if adaptive:
        arm_title = f"{label}: {adaptive_title(s)}"
    title = arm_title
    crn_text = ("**no common random numbers between the two signs**: the plus side of a direction has the decoding seed the pairwise loop gives the pair, the minus side a "
                "seed of its own stream" if s.get("pairing") == "independent_signs" else
                "**pairwise common random numbers**: the two signs of a direction share the decoding seed of their replicate and block, and no other pair has it")
    center_lines = ([f"- Matched center (phase K): the committed mean before the update on the {s['train_prompts']} training prompts, once per direction and decoding replicate "
                     f"under the seed, temperature and batch layout of that pair ({s['directions'] * s['replicates'] * s['train_prompts']:,} attempts); the covariance estimate "
                     "is made from `K_i = (J_i+ + J_i-) / 2 - J_i0` (coefficient 1), the mean estimate does not see it. Its outputs are scored and counted and never archived."]
                    if s.get("baseline") == "matched_center" else [])
    lines = [
        f"# {package_title(result['config_name'])}, arm {arm_title}: `{result['run']}` ({'integration test' if result['kind'] == 'integration_test' else 'exploratory pilot'})", "",
        f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:16]}`). Adapter `{ck['run']}/{ck['weights']}` (SHA-256 `{ck['sha256'][:16]}`), float32, never modified."
        " Written by `scripts/iterative_es_v5.py`.", "",
        space_line,
        f"- Population phase: {s['directions']} antithetic Gaussian directions (sigma {s['sigma']:g}, never rescaled or orthogonalized) on {s['train_prompts']} training prompts, "
        + (f"greedy decoding (no temperature, no random numbers), one candidate per prompt and sign" if s["greedy"] else
           f"{s['replicates']} decoding replicate(s) of one candidate per prompt and sign at T = {s['train_temperature']:g}; " + crn_text)
        + f". {2 * s['directions'] * s['replicates'] * s['train_prompts']:,} attempts, as in every arm.",
        step_line, *center_lines,
        f"- Panel: {s['panel_prompts']} ordered prompts in blocks of {s['chunk']}, fixed for the round; the population trains on the first {s['train_prompts']}. Round 1: a uniform draw "
        f"from the feasible GA archive `{ia['ga_run']}`. Later rounds, per block, slots for improvement-eligible prompts plus unrestricted slots: "
        + ", ".join(f"{name} {e} + {u}" for name, (e, u) in quotas.items()) + f"; eligible means a strictly fitter feasible sequence of the arm's own archive within Hamming distance "
        f"{s['radii'][0]} (fallback {', '.join(str(r) for r in s['radii'][1:])}); uniform draws.",
        f"- The mean is evaluated on the whole panel before and after the update: {s['mean_replicates']} one-candidate replicates at T = {s['mean_temperature']:g} under the same seeds.",
        f"- Refinement: {s['elite_seeds']} elite seeds (fitness first, Hamming diversity among equals, over the archive and this round's scored outputs), {s['refinement_depth']} steps, "
        f"{'greedy and ' if s['refinement_greedy'] else ''}{s['refinement_samples']} samples at each of T = {', '.join(f'{t:g}' for t in s['refinement_temperatures'])}; no oracle call. "
        f"Up to {s['acquisition_candidates']:,} distinct candidates per round are then scored, chosen by seeded priority; the others get no label.",
        "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, averaged over all scheduled attempts.",
        f"- Held back: {result['held_back_sequences']['sequences']} sequences of the fixed validation panels ({result['checks'].get('held_back_sequences_in_the_initial_archive', 'n/a')}"
        " of them in the GA archive, where their labels stay): never a training prompt, an elite seed or the fitter neighbour that makes a prompt eligible. This run read the sequences"
        " only; the validation of its saved means is made by `scripts/es_v5_validation.py` on a ledger of its own.", "",
    ]
    done = len(rounds)
    early = result.get("stopping", {}).get("stopped_early")
    lines.append((f"**Complete:** {done} of {s['rounds']} rounds; the best known fitness reached the stopping value {result['stopping']['fitness']:g} in round {done}, which was "
                  "completed whole, and no later round was run." if early else f"**Complete:** all {s['rounds']} rounds.") if result["finished"]
                 else f"**INCOMPLETE:** {done} of {s['rounds']} rounds are done.")
    if "benchmark" in result:
        b = result["benchmark"]
        lines += ["", f"Registered benchmark {b['id']} (instance `{b['instance']}`, registry `{b['registry']}`): the instance, the GA archive and the SFT adapter are that benchmark's; "
                      "nothing of the development benchmark was read."]
    lines += ["", f"One trajectory, master seed {s['master_seed']}; nothing here is replicated. Every source of randomness is a substream of the master seed, fresh every round; the "
                  "arm's name enters no seed.", ""]
    if not rounds:
        return "\n".join(lines + session_section(result)[1:]) + "\n"
    lines += v2.frontier_sections(result, SCORED_PHASES, PHASE_TITLES, PHASE_SHORT)
    displacement = v3.displacement_section(result)
    if effective:
        displacement = [line.replace("the RMS of `z` is the size of the search coordinates", "the RMS of `z` is the size of the search coordinates (of this arm's space)")
                        .replace("because rank scaling moves `lora_B` only", "because the map moves `lora_B` only") for line in displacement] + effective_section(result)
    lines += learning_section(result) + gradient_section(result) + (distribution_section(result) + reward_evaluation_section(result) if adaptive else []) + displacement + panel_section(result)
    lines += [line.replace("phases A to T", "phases A to D") for line in v2.search_sections(result, COLLECTION_COLUMNS)]
    lines += v2.accounting_sections(result, phase_titles(s)) + session_section(result)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def record_aborted(state: dict, out_dir: Path) -> None:
    """Mark the sessions that never closed: the one whose heartbeat is still there with its last known state, any other without one."""
    heartbeat = left_behind(out_dir)
    for i, s in enumerate(state["sessions"]):
        if "ended_utc" in s or s.get("aborted"):
            continue
        s["aborted"] = aborted_record(heartbeat if heartbeat is not None and heartbeat.get("session") == i else {})
        s["aborted"]["recorded_utc"] = v2.utc_now()


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.compare:
        result = v2.compare(*args.compare)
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
        write_outputs(args.out_dir.resolve())
        print(f"wrote {recorded_path(args.out_dir.resolve() / 'report.md')}")
        return 0
    if args.config is None:
        raise SystemExit("--config is required")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checks, ga_rows, settings, excluded = verify_inputs(config)
    if args.check:
        print(json.dumps(checks, indent=2))
        print("inputs verified; nothing was run" + ("" if checks["approved"] else "; this configuration is NOT approved and cannot be run"))
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    if not checks["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved ({config['approval'].get('note', 'no note')}); nothing was run")
    process_started = time.time()
    deadline, deadline_source = soft_deadline(args, process_started)
    reserve = parse_reserve(args.reserve)
    out_dir = args.out_dir.resolve()
    loop_class = loop_of(config)[1]
    stop_after = v2.parse_stop(args.stop_after, settings.rounds, loop_class.STOP_POINTS)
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
    from llome_es.es.product_svd import ProductSVD, SpectralBasis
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
    # A branch that works in a clone of its own reads the SFT adapter from the checkout that holds it; whatever folder it is in, it must be the selected checkpoint by hash.
    adapter_dir = ((getattr(args, "checkpoint_root", None) or ROOT) / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    if not weights_file(adapter_dir).exists():
        raise SystemExit(f"{adapter_dir} holds no adapter; name the checkout that has checkpoints/sft with --checkpoint-root")
    audit.allow(*allowed_inputs(config, adapter_dir, out_dir))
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
    val_examples = encode_records(tokenizer, read_jsonl(validation_pairs(config)), None)  # the development benchmark's, or the registered benchmark's own
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    if config["parameterization"]["name"] == "product_svd_multiplicative":  # the stored basis, verified against the adapter in the model before it is used
        space = ProductSVD(model, "multiplicative", SpectralBasis.load(ROOT / config["parameterization"]["basis"]["file"]))
    else:
        space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")
    archive = ProvenanceArchiveV5(ga_rows)
    # The ledger's experiment id follows the folder name (a new experiment is a new folder); the prefix is not repeated when the folder carries it.
    ledger_config = oracle_config(config, settings, cfg["lora"], adapter_hash)
    experiment = out_dir.name if out_dir.name.startswith(f"{NAME}-") else f"{NAME}-{out_dir.name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"]}
    git_now = session_git(out_dir, None, config.get("run_with"))
    now = v2.utc_now()
    session = {"started_utc": now, "resumed": bool(args.resume), "stop_after": args.stop_after, "command": recorded_command(sys.argv), "git": git_now, "device": gpu,
               "process_id": os.getpid(), "manifest": manifest_check, "packages": packages, "numerics": numerics,
               "soft_deadline_epoch": deadline, "soft_deadline_from": deadline_source, "reserve_seconds": {**RESERVE, **reserve}}
    if args.resume:
        if state["oracle"] != oracle_block or state["checkpoint"]["sha256"] != adapter_hash:
            raise SystemExit("the run's record names another ledger identity or adapter than this session would use; nothing was run")
        record_aborted(state, out_dir)  # a session that was killed: its last known state, and that its checks did not run
        state["sessions"].append(session)
    else:
        best = max(r["raw_score"] for r in ga_rows if r["feasible"])
        state = {
            "run": out_dir.name, "arm": settings.arm, "label": settings.label, "config_name": config["name"], "kind": config["kind"], "config": config,
            "config_file": recorded_path(args.config), "config_sha256": sha256(args.config), "settings": settings.to_dict(),
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash, "lora": cfg["lora"], "read_only": True},
            "initial_archive": {"ga_run": ia["ga_run"], "sequences_sha256": ia["sequences_sha256"], "sequences": len(ga_rows), "feasible": sum(r["feasible"] for r in ga_rows),
                                "best_fitness": best, "historical_oracle": ia["historical_oracle"],
                                "note": "read-only; the GA's evaluations are historical and none is repeated: its labels answer a submission without a new evaluation"},
            "held_back_sequences": {**{k: config["validation_exclusions"][k] for k in ("file", "sha256", "sequences")},
                                    "in_the_initial_archive": checks["held_back_sequences_in_the_initial_archive"],
                                    "note": "the sequences of the fixed validation panels, read without labels; never a training prompt, an elite seed or an eligibility neighbour"},
            **({"benchmark": benchmark_identity(config, load_benchmark(config)[1])} if "benchmark" in config else {}),
            "oracle": oracle_block, "input_checks": {k: v for k, v in checks.items() if isinstance(v, bool) or k == "held_back_sequences_in_the_initial_archive"},
            "inputs_not_read": {"development_prompts": True, "confirmatory_prompts": True, "fixed_es_training_prompts": True, "labels_and_sequences_of_other_experiments": True,
                                "validation_outputs_labels_and_results": True,
                                "verified_by": "an audit of every file the process opens under data/, results/ and checkpoints/ (sessions[].inputs_audit)"},
            "unperturbed_validation_loss": val_loss_before, "numerics": numerics, "device": {"type": device.type, "name": gpu}, "packages": packages, "git": git_now,
            "environment": env_info.collect(), "created_utc": now, "sessions": [session],
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = TrackedOracle(load_benchmark(config)[0], infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            resume=args.resume, experiment_id=experiment, config=ledger_config)
    if (tracked.experiment_id, tracked.config_fingerprint, tracked.budget) != tuple(oracle_block[k] for k in ("experiment_id", "config_fingerprint", "budget")):
        raise SystemExit("the tracker is not the one the run's record describes")
    if not args.resume and tracked.oracle_calls_unique != 0:
        raise SystemExit("a new run must start with an empty ledger and the GA archive's labels only")
    oracle = v2.AuditedOracle(tracked, archive.initial_labels(), audit.guard)
    backend = ModelBackend(model, tokenizer, max_new_tokens=settings.max_new_tokens, batch_prompts=settings.batch_prompts, score_batch=settings.score_batch)
    session["oracle_session"] = tracked.session_id
    write_json(run_path, state)  # the session's record exists from its start
    journal = SessionJournal(out_dir, session=len(state["sessions"]) - 1, oracle_session=tracked.session_id, deadline=deadline, reserve=reserve)
    sampler = ResourceSampler().start()  # GPU utilization and memory, CPU time: what the session used (no effect on the run)
    audit.guard()  # nothing but the run's inputs was opened while the model, the archive and the oracle were built

    extra = {"lora_scaling": cfg["lora"]["alpha"] / cfg["lora"]["rank"]} if issubclass(loop_class, IterativeESAdaptive) else {}  # scales the reported weight perturbations, nothing else
    if stop_fitness(config) is not None:
        extra["stop_at_fitness"] = stop_fitness(config)
    run = loop_class(model, tokenizer, space, oracle, archive, settings, out_dir, backend=backend, excluded=excluded, session=journal,
                     base_digest=lambda: base_weights_digest(model),
                     diagnostic=lambda m: {"val_loss": evaluate_loss(m, val_examples, tokenizer.pad_token_id)},
                     log=lambda message: print(message, flush=True), stop_after=stop_after, **extra)
    warm = [f"<inc> {json.dumps(r['sequence'])}\n" for r in ga_rows[:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every evaluation

    stopped, soft = None, False
    try:
        run.run()
    except SoftStop as reason:
        stopped, soft = str(reason), True
    except Stopped as reason:
        stopped = str(reason)

    # ---- closing: the model goes back to the SFT adapter, the integrity checks run, the records are written
    at_mean = space.is_at_committed() and torch.equal(space.get_coordinates(), run.mean())
    a_unchanged = all(torch.equal(p.detach(), space.reference[n]) for n, p in space.params.items() if "lora_A" in n)
    space.restore_anchor()  # the mean is saved (checkpoint/, the result file); the model goes back to the SFT adapter
    logged = read_log(out_dir / "evals.jsonl")
    own = (os.path.realpath(out_dir)[len(str(ROOT)) + 1:].replace(os.sep, "/"),) if out_dir.is_relative_to(ROOT) else ()
    closing = {"model_at_the_committed_mean_when_the_session_ended": bool(at_mean), "lora_a_unchanged": bool(a_unchanged),
               **session_checks(logged, settings), **held_back_checks(out_dir, excluded),
               "sft_adapter_restored_bit_for_bit_at_the_end": bool(space.is_restored()), "base_weights_unchanged": base_weights_digest(model) == base_digest,
               "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
               "validation_loss_of_restored_adapter_unchanged": evaluate_loss(model, val_examples, tokenizer.pad_token_id) == val_loss_before,
               "validation_loss_of_the_sft_adapter_as_first_recorded": val_loss_before == state["unperturbed_validation_loss"],
               "no_file_outside_the_runs_inputs": not audit.violations()}
    final = journal.close("soft_stopped" if soft else "closed", closing)
    session.update(
        ended_utc=v2.utc_now(), stopped=stopped, soft_stop=soft, completed_rounds=len(run.summaries), work=dict(run.live), wall_seconds=round(time.perf_counter() - started, 1),
        tracked_oracle=tracked.counters(), evaluation_rows=len(logged), inputs_audit=audit.summary(own), checks=closing, resources=sampler.stop(),
        units={k: final[k] for k in ("last_started_unit", "last_completed_unit", "last_committed_round", "units_started", "units_completed", "attempts_of_completed_units",
                                     "submissions_of_completed_units")})
    if run.restored:  # replayed rounds that differ from their saved record by rounding only (a resume on another machine): the saved state was kept
        session["rounds_continued_from_their_saved_state"] = {str(t): run.restored[t] for t in sorted(run.restored)}
    write_json(run_path, state)
    result = write_outputs(out_dir)
    audit.guard()  # a file outside the run's inputs is an error even if no oracle call followed it
    if stopped:
        print(f"{stopped}; continue with --resume")
        if args.expect_soft_stop and not soft:
            print("--expect-soft-stop: the session was stopped, but not by its soft time limit")
        return exit_code(True, soft, args.expect_soft_stop)
    print(f"finished: {result['completed_rounds']} rounds, {tracked.counters()['oracle_calls_unique']:,} new oracle evaluations, best fitness {result['final']['best_fitness']:.6g}; "
          f"wrote {recorded_path(out_dir / RESULT)} and report.md")
    if args.expect_soft_stop:
        print("--expect-soft-stop: the run finished before its soft time limit ended the session")
    return exit_code(False, False, args.expect_soft_stop)


if __name__ == "__main__":
    raise SystemExit(main())
