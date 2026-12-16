#!/usr/bin/env python
"""M4D: iterative ES with a dynamic sequence archive.

    python scripts/iterative_es.py --check                                   # verify configuration and inputs; runs nothing
    python scripts/iterative_es.py --out-dir results/es/iterative-rank192-pilot-v1
    python scripts/iterative_es.py --out-dir ... --resume                    # continue an interrupted run
    python scripts/iterative_es.py --out-dir ... --report-only               # rebuild the report from what is on disk

Everything is read from the configuration (default
``configs/es/iterative_rank192_pilot.json``). The round loop is
``llome_es.es.iterative``; the archive and the oracle labels known at the start
are ``llome_es.es.archive``.

The run starts from the selected SFT adapter (never modified; the search vector
``z`` scales ``lora_B`` relative to it) and from the GA archive, which is the
cumulative archive, the prompt pool of round 1 and the set of labels the oracle
already knows. The development prompts, the confirmatory prompts, the fixed ES
training prompts and every sequence scored by the earlier ES experiments are
not read.

Oracle accounting. One ``TrackedOracle`` for the run (own experiment id,
ledger, configuration fingerprint). Its cap is the number of scheduled
generation attempts, which the run cannot exceed, so no evaluation is ever
refused or truncated. The labels of the GA archive are answered without a new
evaluation; the GA's own oracle cost is reported next to this run's.

Before anything is generated the script verifies the benchmark instance, the
GA archive (hash, instance, counters) and the checkpoint (against
``results/sft/selected_checkpoints.json`` and the file itself).

Writes ``iterative_es.json`` and ``report.md`` (committed) and, not committed,
``evals.jsonl`` (every evaluation; replayed on resume), ``ledger.jsonl``,
``archive.jsonl``, ``occurrences/`` and ``checkpoint/`` (round summaries and
the optimizer state).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from llome_es import env_info  # noqa: E402
from llome_es.es.archive import SeededOracle, SequenceArchive  # noqa: E402
from llome_es.es.iterative import PHASES, SEED_STREAMS, IterativeES, IterativeSettings, settings_dict, totals  # noqa: E402
from llome_es.oracle import TrackedOracle, load_f2  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "es" / "iterative_rank192_pilot.json"
SFT_DATASET = ROOT / "data" / "sft" / "f2_seed50494-n1000-g10-ga50494-init50494-v1"
SELECTED = ROOT / "results" / "sft" / "selected_checkpoints.json"
GA_ROOT = ROOT / "data" / "ga_init"
PHASE_TITLES = {"A": "Mean before", "B": "ES population", "D": "Mean after", "E": "Elite", "round": "Round total"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true", help="verify the configuration and its inputs, then stop")
    p.add_argument("--report-only", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- verification before running


def verify_archive(ia: dict, instance, minimum_feasible: int) -> tuple[list[dict], bool]:
    """Check the initial archive a configuration names (hash, instance, counters, sizes). Returns its rows and whether the GA ledger was present and checked."""
    ga_dir = GA_ROOT / ia["ga_run"]
    if sha256(ga_dir / "sequences.jsonl") != ia["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one named in the configuration")
    rows = read_jsonl(ga_dir / "sequences.jsonl")
    summary = json.loads((ga_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["instance_id"] != instance.instance_id:
        raise SystemExit("the GA archive was scored on another Ehrlich instance")
    if summary["counters"] != ia["historical_oracle"] or summary["counters"]["oracle_calls_unique"] != len(rows):
        raise SystemExit("the GA archive's oracle counters do not match the configuration or its own rows")
    feasible = sum(r["feasible"] for r in rows)
    if (len(rows), feasible) != (ia["distinct_sequences"], ia["feasible_sequences"]) or len({tuple(r["sequence"]) for r in rows}) != len(rows):
        raise SystemExit("the GA archive does not have the stated number of distinct and feasible sequences")
    if feasible < minimum_feasible:
        raise SystemExit("the GA archive has fewer feasible sequences than a prompt batch needs")
    ledger_path, ledger = ga_dir / "ledger.jsonl", None
    if ledger_path.exists():  # about 5 MB, not in git: checked where it is present
        records = read_jsonl(ledger_path)
        ledger = {"oracle_calls_total": len(records), "oracle_calls_unique": len({tuple(r["sequence"]) for r in records}), "cache_hits": sum(r["cache_hit"] for r in records)}
        if ledger != summary["counters"] or {r["instance_id"] for r in records} != {instance.instance_id} or {tuple(r["sequence"]) for r in records} != {tuple(r["sequence"]) for r in rows}:
            raise SystemExit("the GA ledger does not agree with the GA archive")
    return rows, ledger is not None


def verify_checkpoint(ck: dict) -> None:
    """Check that the configured checkpoint is the ES initialization recorded in ``results/sft/selected_checkpoints.json``."""
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))["checkpoints"]["primary_es_initialization"]
    documented = (selected["run"], selected["weights_folder"], selected["base_model"], selected["base_model_revision"], selected["files_sha256"][f"{selected['weights_folder']}/adapter_model.safetensors"])
    if documented != (ck["run"], ck["weights"], ck["base_model"], ck["revision"], ck["sha256"]):
        raise SystemExit("the configured checkpoint is not the ES initialization recorded in results/sft/selected_checkpoints.json")
    if selected["path_on_pod"] != f"checkpoints/sft/{ck['run']}/{ck['weights']}":
        raise SystemExit("the configured checkpoint path is not the documented one")


def verify_inputs(config: dict) -> tuple[dict, list[dict], IterativeSettings]:
    """Check the configuration against the artifacts it names. Returns the checks, the GA rows and the settings; raises ``SystemExit`` on a mismatch."""
    settings = IterativeSettings.from_config(config)
    par = config["parameterization"]
    if par["name"] != "rank_scaling":
        raise SystemExit("this script runs the rank-scaling parameterization")
    if config["oracle"]["safety_budget_unique"] < settings.total_attempts():
        raise SystemExit(f"the oracle cap ({config['oracle']['safety_budget_unique']:,}) is below the scheduled generation attempts ({settings.total_attempts():,}); "
                         "an evaluation could be refused")
    scheduled = settings.attempts_per_round()
    declared = config["scheduled_generation_attempts"]
    if [declared["per_round"][k] for k in ("mean_before", "population", "mean_after", "elite")] != [scheduled[p] for p in "ABDE"] or declared["run"] != settings.total_attempts():
        raise SystemExit("the generation attempts stated in the configuration are not the ones its settings give")

    instance = load_f2()
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    rows, ledger_checked = verify_archive(config["initial_archive"], instance, max(settings.train_prompts, settings.elite_prompts))
    verify_checkpoint(config["checkpoint"])
    checks = {
        "instance_id": instance.instance_id,
        "initial_archive_hash_matches": True, "initial_archive_scored_on_this_instance": True,
        "initial_archive_counters_match_summary": True, "initial_archive_ledger_checked": ledger_checked,
        "checkpoint_matches_selected_checkpoints_json": True,
        "oracle_cap_covers_every_scheduled_attempt": True,
    }
    return checks, rows, settings


def oracle_config(config: dict, lora: dict, sft_dataset: str) -> dict:
    """What the ledger's fingerprint covers: everything that defines the run, without the free-text status."""
    return {
        "purpose": "es_iterative_dynamic_archive", "name": config["name"], "instance_id": config["instance_id"],
        "checkpoint": {**{k: config["checkpoint"][k] for k in ("base_model", "revision", "run", "weights", "sha256")}, "lora": lora},
        "algorithm": {k: config[k] for k in ("parameterization", "perturbation", "update", "training", "mean_evaluation", "elite", "generation", "rounds", "multi_step_refinement")},
        "seeds": {"master": config["seed"]["master"], "derivation": config["seed"]["derivation"], "streams": list(SEED_STREAMS)},
        "reward": {"training": config["training"]["reward"], "infeasible_reward": config["oracle"]["infeasible_reward"]},
        "initial_dataset": {"ga_run": config["initial_archive"]["ga_run"], "ga_sequences_sha256": config["initial_archive"]["sequences_sha256"], "sft": sft_dataset},
    }


# ---------------------------------------------------------------- report


def accounting_summary(config: dict, rounds: list[dict], tracked_counters: "dict | None") -> dict:
    """This run's oracle use next to the historical cost of the initial archive."""
    t = totals(rounds)
    historical = config["initial_archive"]["historical_oracle"]
    new = t["round"]["new_oracle_evaluations"]
    out = {
        "by_phase": t,
        "historical_initial_archive": {**historical, "note": "evaluations made by the GA run that produced the initial archive; none repeated here"},
        "this_run": {"new_oracle_evaluations": new, "oracle_submissions": t["round"]["oracle_submissions"], "cache_hits": t["round"]["cache_hits"],
                     "generation_attempts": t["round"]["generation_attempts"]},
        "end_to_end": {"unique_oracle_evaluations": historical["oracle_calls_unique"] + new,
                       "note": "Initial archive plus this run. Not included: the oracle queries of the earlier exploratory experiments (SFT evaluation, sensitivity, "
                               "calibration, Phase 4, gradient transfer), which informed the choice of checkpoint and hyperparameters but supplied no sequence or label to this run."},
    }
    if tracked_counters is not None:
        expected_total = t["round"]["oracle_submissions"] - t["round"]["cache_hits_from_initial_archive"]
        out["consistency"] = {
            "tracked_oracle": tracked_counters,
            "new_evaluations_equal_tracked_unique": new == tracked_counters["oracle_calls_unique"],
            "submissions_without_initial_labels_equal_tracked_total": expected_total == tracked_counters["oracle_calls_total"],
            "unattributed_new_evaluations": tracked_counters["oracle_calls_unique"] - new,
            "note": "a difference can only arise if a run was interrupted between scoring an evaluation and logging it; the redone evaluation then finds its sequences in the cache",
        }
    return out


def x1000(v: float, digits: int = 3) -> str:
    return f"{1000 * v:.{digits}f}"


def pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}"


def render_report(result: dict) -> str:
    c, rounds, s = result["config"], result["rounds"], result["settings"]
    lines = [
        f"# Iterative ES with a dynamic sequence archive: `{c['name']}` (exploratory)", "",
        f"Configuration `{result['config_path']}` (SHA-256 `{result['config_sha256'][:16]}`). Adapter `{c['checkpoint']['run']}/{c['checkpoint']['weights']}`"
        f" (SHA-256 `{c['checkpoint']['sha256'][:16]}`), float32, never modified. Written by `scripts/iterative_es.py`.", "",
        f"- Search space: rank scaling, {c['parameterization']['dim']} coordinates, `lora_B = lora_B_SFT * (1 + z)`; start `z = 0`.",
        f"- Per round: {s['directions']} antithetic Gaussian directions (sigma {s['sigma']:g}, never rescaled), {s['train_prompts']} training prompts, {s['train_candidates']} candidates per prompt"
        f" per perturbed model; update `{s['update_rms']:g} * g / rms(g)`; T = {s['temperature']:g}.",
        f"- Training prompts: uniform, without replacement, from the feasible sequences of the previous round's pool (round 1: the GA archive `{c['initial_archive']['ga_run']}`).",
        f"- Mean model evaluated on the training prompts before and after the update ({s['mean_candidates']} candidates, same decoding seed). **This comparison is in-batch**:"
        " the same prompts gave the gradient, so it is a learning diagnostic, not a measure of generalization, and it is never used to accept or reject an update.",
        f"- Elite step: one generation ({s['elite_candidates']} candidates) from the {s['elite_prompts']} fittest known feasible sequences, with the updated mean.",
        "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, averaged over all scheduled attempts.", "",
    ]
    done = len(rounds)
    lines.append(f"**Complete:** all {s['rounds']} rounds." if done == s["rounds"] else f"**INCOMPLETE:** {done} of {s['rounds']} rounds are done.")
    lines += ["", f"Nothing here is replicated: one run, master seed {s['master_seed']}. Every source of randomness (prompt selection, elite tie-breaking, directions, and the decoding of the mean"
              " model, the population and the elite step) is a separate substream of it, fresh every round; the seeds used are recorded with each round.", ""]
    if not rounds:
        return "\n".join(lines) + "\n"

    acc = result["accounting"]
    hist = acc["historical_initial_archive"]
    lines += ["## Progress and oracle use", "",
              f"Initial archive: {c['initial_archive']['distinct_sequences']:,} sequences ({c['initial_archive']['feasible_sequences']:,} feasible), best fitness {result['initial_best_fitness']:g}; "
              f"it cost the GA run {hist['oracle_calls_unique']:,} oracle evaluations ({hist['oracle_calls_total']:,} submissions), none of them repeated here.", "",
              "| Round | Best feasible fitness | Found in | Archive (feasible) | New sequences | Latest pool (feasible) | New oracle evaluations | Cumulative, this run | End to end with the GA |",
              "|---|---|---|---|---|---|---|---|---|"]
    cumulative = 0
    for r in rounds:
        a = r["archive"]
        cumulative += r["accounting"]["round"]["new_oracle_evaluations"]
        where = "initial GA archive" if a["best_first_round"] == 0 else f"round {a['best_first_round']}, {a['best_first_source']}"
        lines.append(f"| {r['round']} | {a['best_fitness']:g} | {where} | {a['size']:,} ({a['feasible']:,}) | {a['new_sequences']:,} | {a['latest_pool_size']:,} ({a['latest_pool_feasible']:,}) | "
                     f"{r['accounting']['round']['new_oracle_evaluations']:,} | {cumulative:,} | {hist['oracle_calls_unique'] + cumulative:,} |")

    lines += ["", "## Mean model on the round's training prompts, before and after the update (in-batch)", "",
              "Improvement columns are x1000. \"Prompts better / worse\" compares each prompt's mean positive improvement after the update with before.", "",
              "| Round | Mean positive improvement: before | after | change | Best-of-4: before | after | change | Feasible %: before | after | Parse %: before | after | Copies %: before | after | Prompts with an improvement %: before | after | Prompts better / worse |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        b, a, d = r["mean_before"], r["mean_after"], r["change_after_minus_before"]
        lines.append(f"| {r['round']} | {x1000(b['mean_positive_improvement'])} | {x1000(a['mean_positive_improvement'])} | {1000 * d['mean_positive_improvement']:+.3f} | "
                     f"{x1000(b['best_of_k_improvement'])} | {x1000(a['best_of_k_improvement'])} | {1000 * d['best_of_k_improvement']:+.3f} | {pct(b['feasible_rate'])} | {pct(a['feasible_rate'])} | "
                     f"{pct(b['parse_rate'])} | {pct(a['parse_rate'])} | {pct(b['copy_rate'])} | {pct(a['copy_rate'])} | {pct(b['prompts_with_an_improvement'])} | {pct(a['prompts_with_an_improvement'])} | "
                     f"{d['prompts_improved_mean_positive_improvement']} / {d['prompts_worsened_mean_positive_improvement']} |")

    lines += ["", "## ES population and update", "",
              "`J` is a perturbed model's mean positive improvement (x1000); `D = J+ - J-` per direction. Sizes of `z` are RMS over its coordinates.", "",
              "| Round | Mean J | RMS of D | Directions with D != 0 | Feasible % | Parse % | Gradient norm | Update | Update RMS | Distance of z from SFT (RMS) | Relative change of B A | Validation loss after |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        p, u = r["population"], r["update"]
        val = r["diagnostic_after_update"]["val_loss"] if r.get("diagnostic_after_update") else None
        lines.append(f"| {r['round']} | {x1000(p['mean_reward'])} | {x1000(p['rms_difference'])} | {p['nonzero_differences']} of {p['directions']} | {pct(p['feasible_rate'])} | {pct(p['parse_rate'])} | "
                     f"{u['gradient_norm']:.4g} | {'none: ' + u['skip_reason'] if u['skipped'] else 'applied'} | {u['update_rms']:.4f} | {u['distance_rms']:.4f} | {u['relative_update_change']:.4f} | "
                     f"{f'{val:.4f}' if val is not None else 'n/a'} |")
    if result.get("unperturbed_validation_loss") is not None:
        lines += ["", f"Validation loss of the SFT adapter (z = 0): {result['unperturbed_validation_loss']:.4f}."]

    lines += ["", "## Training prompts and elite prompts", "",
              "| Round | Training prompts from the latest pool | from the rest of the archive | Feasible sequences in that pool | Prompt fitness: mean | max | Elite prompts: best fitness | cutoff fitness | tied at the cutoff (selected of candidates) | from this round's outputs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        ps, es = r["prompt_selection"], r["elite"]["selection"]
        lines.append(f"| {r['round']} | {ps['from_latest_pool']} | {ps['from_cumulative_archive']} | {ps['latest_pool_feasible']:,} | {statistics.fmean(ps['fitness']):.5f} | {max(ps['fitness']):g} | "
                     f"{es['best_fitness']:g} | {es['cutoff_fitness']:g} | {es['selected_at_cutoff']} of {es['candidates_at_cutoff']:,} | {es['from_this_round']} |")

    lines += ["", "## Elite exploitation (updated mean, one generation step)", "",
              "| Round | Mean positive improvement x1000 | Best-of-4 x1000 | Feasible % | Parse % | Copies % | Prompts with an improvement % | Distinct sequences | Best fitness generated | New oracle evaluations |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        e = r["elite"]
        best = f"{e['best_raw_fitness']:g}" if e["best_raw_fitness"] is not None else "n/a"
        lines.append(f"| {r['round']} | {x1000(e['mean_positive_improvement'])} | {x1000(e['best_of_k_improvement'])} | {pct(e['feasible_rate'])} | {pct(e['parse_rate'])} | {pct(e['copy_rate'])} | "
                     f"{pct(e['prompts_with_an_improvement'])} | {e['distinct_sequences']} | {best} | {e['new_oracle_evaluations']} |")

    lines += ["", "## Oracle accounting by phase", "",
              "Every parsed candidate is submitted (nothing is deduplicated before submission), so submissions equal parsed occurrences. A cache hit is a submission answered without",
              "a new evaluation: from the initial GA labels, or because the sequence was scored earlier in this run. A sequence is counted as a new evaluation once, in the phase that first scored it.",
              "Distinct outputs are counted within the phase (for the round total: over the round, which is the latest-round pool).", "",
              "| Round | Phase | Generation attempts | Parse failures | Parsed occurrences | Oracle submissions | Cache hits: initial GA labels | Cache hits: this run | New oracle evaluations | Distinct scored outputs | Distinct feasible outputs |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        for phase, title in PHASE_TITLES.items():
            a = r["accounting"][phase]
            lines.append(f"| {r['round']} | {title} | {a['generation_attempts']:,} | {a['parse_failures']:,} | {a['parsed_candidate_occurrences']:,} | {a['oracle_submissions']:,} | "
                         f"{a['cache_hits_from_initial_archive']:,} | {a['cache_hits_from_this_run']:,} | {a['new_oracle_evaluations']:,} | {a['distinct_scored_outputs']:,} | {a['distinct_feasible_outputs']:,} |")
    t = acc["by_phase"]
    for phase, title in PHASE_TITLES.items():
        a = t[phase]
        lines.append(f"| all | {title} | {a['generation_attempts']:,} | {a['parse_failures']:,} | {a['parsed_candidate_occurrences']:,} | {a['oracle_submissions']:,} | "
                     f"{a['cache_hits_from_initial_archive']:,} | {a['cache_hits_from_this_run']:,} | {a['new_oracle_evaluations']:,} | | |")
    e2e = acc["end_to_end"]
    lines += ["", f"- This run: **{acc['this_run']['new_oracle_evaluations']:,} new oracle evaluations** from {acc['this_run']['generation_attempts']:,} generation attempts"
                  f" ({acc['this_run']['oracle_submissions']:,} submissions, {acc['this_run']['cache_hits']:,} cache hits).",
              f"- Initial archive (historical, the GA run): {hist['oracle_calls_unique']:,} evaluations.",
              f"- End to end: **{e2e['unique_oracle_evaluations']:,}** unique oracle evaluations. {e2e['note']}"]
    if "consistency" in acc:
        k = acc["consistency"]
        lines.append(f"- Check against the tracked oracle: new evaluations equal its `oracle_calls_unique` ({k['tracked_oracle']['oracle_calls_unique']:,}): {k['new_evaluations_equal_tracked_unique']};"
                     f" submissions without the initial labels equal its `oracle_calls_total` ({k['tracked_oracle']['oracle_calls_total']:,}): {k['submissions_without_initial_labels_equal_tracked_total']}.")

    lines += ["", "## Where the population's reward comes from", "",
              "Reward (summed positive improvement over the ES population's candidates) from sequences that were already in the archive when the round began, and from sequences first scored during the round.", "",
              "| Round | Reward from known sequences | improving occurrences (distinct) | Reward from sequences first found this round | improving occurrences (distinct) | Share from new sequences % |", "|---|---|---|---|---|---|"]
    for r in rounds:
        k, n = r["reward_provenance"]["B"]["known_before_round"], r["reward_provenance"]["B"]["first_discovered_this_round"]
        whole = k["reward_sum"] + n["reward_sum"]
        lines.append(f"| {r['round']} | {k['reward_sum']:.5f} | {k['improving_occurrences']} ({k['distinct_improving_sequences']}) | {n['reward_sum']:.5f} | {n['improving_occurrences']} ({n['distinct_improving_sequences']}) | "
                     f"{pct(n['reward_sum'] / whole) if whole > 0 else 'n/a'} |")

    lines += ["", "## Cost and checks", ""]
    if result.get("cost"):
        cost = result["cost"]
        lines.append(f"- {cost['evaluations']:,} evaluations, {acc['this_run']['generation_attempts']:,} generated candidates; `gpu_seconds` (generation) {cost['gpu_seconds']:.0f} on {cost['gpu']}.")
    if result.get("oracle"):
        o = result["oracle"]
        lines.append(f"- Oracle (`{o['experiment_id']}`, fingerprint `{o['config_fingerprint']}`): cap {o['budget']:,} new evaluations, the number of scheduled generation attempts; it cannot be reached.")
    if result.get("checks"):
        lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in result["checks"].items()]
    return "\n".join(lines) + "\n"


def build_result(config: dict, config_path: Path, settings: IterativeSettings, rounds: list[dict], ga_rows: list[dict], extra: dict) -> dict:
    best = max(r["raw_score"] for r in ga_rows if r["feasible"])
    tracked = extra.get("oracle")
    return {
        "config_path": config_path.resolve().relative_to(ROOT).as_posix() if config_path.resolve().is_relative_to(ROOT) else str(config_path.resolve()),
        "config_sha256": sha256(config_path), "config": config, "settings": settings_dict(settings),
        "initial_best_fitness": best, "rounds": rounds,
        "accounting": accounting_summary(config, rounds, {k: tracked[k] for k in ("oracle_calls_total", "oracle_calls_unique", "cache_hits")} if tracked else None) if rounds else None,
        "final": ({"rounds_completed": len(rounds), "z": rounds[-1]["z"], "best_fitness": rounds[-1]["archive"]["best_fitness"], "best_sequence": rounds[-1]["archive"]["best_sequence"],
                   "archive_size": rounds[-1]["archive"]["size"]} if rounds else None),
        **extra,
    }


# ---------------------------------------------------------------- run


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checks, ga_rows, settings = verify_inputs(config)
    if args.check:
        print(json.dumps({"config": config["name"], **checks, "scheduled_generation_attempts": settings.total_attempts()}, indent=2))
        print("inputs verified; nothing was run")
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    out_dir = args.out_dir
    if args.report_only:
        saved = out_dir / "iterative_es.json"
        extra = {k: v for k, v in json.loads(saved.read_text()).items() if k in ("adapter", "unperturbed_validation_loss", "oracle", "checks", "cost", "git", "packages", "environment", "command")} if saved.exists() else {}
        result = build_result(config, args.config, settings, json.loads((out_dir / "checkpoint" / "rounds.json").read_text()) if (out_dir / "checkpoint" / "rounds.json").exists() else [], ga_rows, extra)
        (out_dir / "iterative_es.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (out_dir / "report.md").write_text(render_report(result))
        print(f"wrote {out_dir / 'report.md'}")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "evals.jsonl").exists() and not args.resume:
        raise SystemExit(f"{out_dir} already holds a run; use --resume or a new folder")

    import torch

    from llome_es.es.parameterization import RankScaling
    from llome_es.es.sampling import base_weights_digest, generate_parsed
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import encode_records, evaluate_loss, file_sha256, weights_file

    started = time.perf_counter()
    ck = config["checkpoint"]
    adapter_dir = ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    cfg = json.loads((adapter_dir.parent / "run.json").read_text())["config"]
    if (cfg["model_name"], cfg["revision"]) != (ck["base_model"], ck["revision"]):
        raise SystemExit("the checkpoint was trained on another base model or revision than the configuration names")
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    base_digest = base_weights_digest(model)
    val_examples = encode_records(tokenizer, read_jsonl(SFT_DATASET / "val.jsonl"), None)
    val_loss_before = evaluate_loss(model, val_examples, tokenizer.pad_token_id)
    space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")

    archive = SequenceArchive(ga_rows)
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["safety_budget_unique"],
                            ledger_path=out_dir / "ledger.jsonl", resume=args.resume, experiment_id=f"m4d-iterative-es-{config['name']}",
                            config=oracle_config(config, cfg["lora"], cfg.get("dataset", SFT_DATASET.name)))
    oracle = SeededOracle(tracked, archive.initial_labels())
    run = IterativeES(model, tokenizer, space, oracle, archive, settings, out_dir,
                      diagnostic=lambda m: {"val_loss": evaluate_loss(m, val_examples, tokenizer.pad_token_id)})
    warm = [f"<inc> {json.dumps(r['sequence'])}\n" for r in ga_rows[:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every evaluation

    rounds = run.run()

    at_mean = space.is_at_committed() and torch.equal(space.get_coordinates(), run.optimizer.mean)
    a_unchanged = all(torch.equal(p.detach(), space.reference[n]) for n, p in space.params.items() if "lora_A" in n)
    space.restore_anchor()  # the mean is saved (checkpoint/, iterative_es.json); the model goes back to the SFT adapter
    logged = read_jsonl(out_dir / "evals.jsonl")
    extra = {
        "adapter": {"run": ck["run"], "weights": ck["weights"], "sha256": adapter_hash, "base_model": cfg["model_name"], "revision": cfg["revision"], "lora": cfg["lora"]},
        "unperturbed_validation_loss": val_loss_before,
        "oracle": {**tracked.counters(), "budget": tracked.budget, "experiment_id": tracked.experiment_id, "config_fingerprint": tracked.config_fingerprint,
                   "infeasible_reward": tracked.infeasible_reward},
        "checks": {**checks, "model_at_the_committed_mean_after_the_last_round": at_mean, "lora_a_unchanged": a_unchanged,
                   "sft_adapter_restored_bit_for_bit_at_the_end": space.is_restored(), "base_weights_unchanged": base_weights_digest(model) == base_digest,
                   "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
                   "validation_loss_of_restored_adapter_unchanged": evaluate_loss(model, val_examples, tokenizer.pad_token_id) == val_loss_before},
        "cost": {"evaluations": len(logged), "evaluations_generated_by_this_process": run.live_evaluations, "gpu_seconds": round(sum(r["seconds"] for r in logged), 1),
                 "wall_seconds_this_process": round(time.perf_counter() - started, 1), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
        "git": git_state(), "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")},
        "environment": env_info.collect(), "command": " ".join(sys.argv),
    }
    result = build_result(config, args.config, settings, rounds, ga_rows, extra)
    (out_dir / "iterative_es.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    print(f"wrote {out_dir / 'report.md'}; oracle {tracked.counters()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
