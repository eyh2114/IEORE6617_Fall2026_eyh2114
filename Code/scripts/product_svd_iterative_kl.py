"""Iterative ProductSVD: the policy KL from the SFT model and the effective-weight displacement of every saved mean.

The instruction (docs/LLOME_PRODUCT_SVD_ITERATIVE_INSTRUCTIONS.md, section 3)
asks for the "cumulative effective-weight displacement and policy KL from SFT"
of the two arms, beside the historical V6 results. This stage measures both for
the mean an arm committed after each of its rounds:

* the teacher-forced ``KL(SFT || mean)`` on the 128 fixed prefixes Phase 6 froze
  (``configs/diagnostics/product_svd_single_update_v1_inputs.json``,
  ``kl_prefixes``: prompts of the calibration panel, each followed by the SFT
  model's own answer), with the diagnostic of Phase 4 to 6
  (``product_svd_calibration.LogitDiagnostic``), so the numbers are in the units
  of those phases;
* the relative change of the pooled effective update against the immutable SFT
  adapter, analytically from the coordinates and realized from the adapter
  tensors in place.

A configuration with a ``consecutive`` block (docs/ES_PRODUCT_SVD_MAGNITUDE.md: "KL between
consecutive committed policies") also measures, for every round, the KL of the
mean committed after it from the mean committed after the round before
(``KL(previous || this)``; the SFT model before round 1) on the same prefixes,
and the effective-weight displacement of that step. A configuration without the
block gives the record it gave before.

A mean is read from the arm's result file (``iterative_es_v5.json``,
``rounds[i].z``, verified against its recorded hash and the arm's pinned
configuration), put in place with the search space's ``candidate(z)`` and
restored afterwards. Nothing is generated, nothing is scored, no oracle is
called, no reward is read and nothing here reaches an arm: it runs after the
arms are finished and writes its own folder once.

    python scripts/product_svd_iterative_kl.py --config configs/diagnostics/product_svd_iterative_kl_v1.json check
    python scripts/product_svd_iterative_kl.py --config configs/diagnostics/product_svd_iterative_kl_v1.json measure [--out-dir DIR] [--checkpoint-root DIR] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from es_v2_followup_common import code_state, read_json, set_numerics_environment, sha256, utc_now, vector_sha256, write_json  # noqa: E402
from product_svd_common import CHECKPOINT_KEYS, analytic_change, build_arms, checkpoint_roots, load_model  # noqa: E402

KIND = "product_svd_iterative_kl"
VERSION = 1
SPACES = ("rank_scaling", "product_svd_multiplicative")
RESULT = "iterative_es_v5.json"
OUT = "kl.json"
BY_PROMPT = "kl_by_prompt.jsonl"
REALIZED_TOLERANCE = 1e-3


def arm_means(config: Mapping[str, Any], label: str, root: Path = ROOT) -> "list[dict] | None":
    """The means an arm committed after each round, from its result file; ``None`` if the arm is not on this machine."""
    arm = config["arms"][label]
    path = root / arm["folder"] / RESULT
    if not path.exists():
        return None
    result = read_json(path)
    if result["config_sha256"] != arm["config_sha256"] or not result.get("finished"):
        raise SystemExit(f"{arm['folder']} is not the finished run of the configuration this stage pins")
    if arm.get("result_sha256") and sha256(path) != arm["result_sha256"]:
        raise SystemExit(f"{arm['folder']}/{RESULT} is not the file this stage pins")
    rounds = result["rounds"]
    if [r["round"] for r in rounds] != list(range(1, arm["rounds"] + 1)):
        raise SystemExit(f"{arm['folder']} does not hold the {arm['rounds']} rounds of the arm")
    means = []
    for r in rounds:
        z = np.asarray(r["z"], dtype=np.float64)
        if z.shape != (config["dimension"],) or vector_sha256(z) != r["z_sha256"]:
            raise SystemExit(f"{arm['folder']}: the mean after round {r['round']} does not have its recorded hash")
        means.append({"round": r["round"], "z": z, "z_sha256": r["z_sha256"], "update_skipped": bool(r["update"].get("skipped"))})
    return means


def verify(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """The configuration against its pinned inputs. Reads files; loads no model."""
    if config.get("kind") != KIND or config.get("version") != VERSION:
        raise SystemExit(f"the configuration is not a {KIND} of version {VERSION}")
    if set(config["checkpoint"]) - {"basis", "selected_in"} != CHECKPOINT_KEYS:
        raise SystemExit("the checkpoint entry does not have the keys of the ProductSVD scripts")
    prefixes, basis = config["prefixes"], config["checkpoint"]["basis"]
    for entry in (prefixes, basis):
        if sha256(root / entry["file"]) != entry["sha256"]:
            raise SystemExit(f"{entry['file']} is not the file this stage pins")
    held = read_json(root / prefixes["file"])[prefixes["key"]]
    if held["sha256"] != prefixes["prefixes_sha256"] or len(held["prompts"]) != prefixes["count"] or len(held["answers"]) != prefixes["count"]:
        raise SystemExit("the prefixes are not the frozen ones of Phase 6")
    if "consecutive" in config and (not isinstance(config["consecutive"], dict) or set(config["consecutive"]) - {"measure", "note"} or config["consecutive"].get("measure") is not True):
        raise SystemExit("consecutive, if given, is {measure: true}: the KL between consecutive committed means is measured as well")
    if not config["arms"] or any(a["space"] not in SPACES for a in config["arms"].values()):
        raise SystemExit(f"every arm names one of the search spaces {SPACES}")
    for label, arm in config["arms"].items():
        if arm.get("config") and sha256(root / arm["config"]) != arm["config_sha256"]:
            raise SystemExit(f"{arm['config']} is not the configuration arm {label} pins")
    present = {label: arm_means(config, label, root) is not None for label in config["arms"]}
    return {"prefixes": prefixes["count"], "arms": {label: {"space": a["space"], "rounds": a["rounds"], "group": a["group"], "on_this_machine": present[label]} for label, a in config["arms"].items()},
            "policies": 1 + sum(a["rounds"] for a in config["arms"].values()), "all_arms_on_this_machine": all(present.values()),
            **({"consecutive_kl": True} if "consecutive" in config else {}),
            "generation_attempts": 0, "oracle_calls": 0}


def measure(config: Mapping[str, Any], out_root: Path, handle, arms, *, root: Path = ROOT, log=print) -> dict[str, Any]:
    """Every saved mean of every arm: KL from the SFT model on the frozen prefixes and the displacement of the effective weights."""
    import torch

    import product_svd_calibration as cal

    from llome_es.es.product_svd import realized_change

    prefixes = read_json(root / config["prefixes"]["file"])[config["prefixes"]["key"]]
    started = time.perf_counter()
    diagnostic = cal.LogitDiagnostic(handle, prefixes["prompts"], prefixes["answers"], config["prefixes"]["chunk_prompts"])
    diagnostic.reference()
    floor = diagnostic.measure()
    if max(floor["kl_mean_by_prompt"]) != 0.0 or min(floor["top1_agreement_by_prompt"]) != 1.0:
        raise RuntimeError("the logit diagnostic of the unperturbed model against itself is not zero")
    base, adapter = handle.base_weights_digest(), handle.adapter_file_sha256()

    def behaviour(space_name: str, z: np.ndarray) -> tuple[dict, dict]:
        space = arms.spaces[space_name]
        with space.candidate(torch.tensor(z, dtype=torch.float64)):
            logit = diagnostic.measure()
            realized = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)["global"]
        if not space.is_restored():
            raise RuntimeError("the SFT adapter was not restored after a mean")
        analytic = analytic_change(arms, space_name, z)["global"]
        return ({"kl_mean": float(np.mean(logit["kl_mean_by_prompt"])), "kl_median_over_prompts": float(np.median(logit["kl_mean_by_prompt"])), "kl_max": float(max(logit["kl_max_by_prompt"])),
                 "top1_agreement": float(np.mean(logit["top1_agreement_by_prompt"])), "nll_change": float(np.mean(logit["nll_change_by_prompt"])),
                 "effective_displacement": float(analytic), "effective_displacement_realized": float(realized), "coordinate_rms": float(np.sqrt(np.mean(z**2)))},
                {k: [float(v) for v in logit[k]] for k in ("kl_mean_by_prompt", "kl_max_by_prompt", "top1_agreement_by_prompt", "nll_change_by_prompt")})

    zero = np.zeros(config["dimension"], dtype=np.float64)
    sft = {name: behaviour(name, zero)[0] for name in SPACES}
    consecutive = bool(config.get("consecutive", {}).get("measure"))
    # The step's own diagnostic: its reference is the mean of the round before (the SFT model before round 1), stored while that mean is in place.
    stepwise = cal.LogitDiagnostic(handle, prefixes["prompts"], prefixes["answers"], config["prefixes"]["chunk_prompts"]) if consecutive else None

    def step_behaviour(space_name: str, z: np.ndarray, previous: np.ndarray) -> tuple[dict, dict]:
        """``KL(previous mean || this mean)`` on the prefixes and the displacement of the step; leaves this mean as the reference of the next step."""
        space = arms.spaces[space_name]
        with space.candidate(torch.tensor(z, dtype=torch.float64)):
            logit = stepwise.measure()
            stepwise.reference()
        if not space.is_restored():
            raise RuntimeError("the SFT adapter was not restored after a mean")
        return ({"kl_mean": float(np.mean(logit["kl_mean_by_prompt"])), "kl_median_over_prompts": float(np.median(logit["kl_mean_by_prompt"])), "kl_max": float(max(logit["kl_max_by_prompt"])),
                 "top1_agreement": float(np.mean(logit["top1_agreement_by_prompt"])), "nll_change": float(np.mean(logit["nll_change_by_prompt"])),
                 "effective_displacement": float(analytic_change(arms, space_name, z - previous)["global"])},
                {f"step_{k}": [float(v) for v in logit[k]] for k in ("kl_mean_by_prompt", "kl_max_by_prompt", "top1_agreement_by_prompt", "nll_change_by_prompt")})
    out_root.mkdir(parents=True, exist_ok=True)
    table: dict[str, Any] = {}
    with open(out_root / BY_PROMPT, "w", encoding="utf-8", newline="\n") as rows:
        for label, arm in config["arms"].items():
            means = arm_means(config, label, root)
            if means is None:
                raise SystemExit(f"{arm['folder']}/{RESULT} does not exist: the KL of an arm is measured after it is finished")
            series = []
            previous = zero
            if consecutive:
                stepwise.reference()  # the SFT model is in place: the policy before round 1
            for m in means:
                summary, by_prompt = behaviour(arm["space"], m["z"])
                if consecutive:
                    step, step_by_prompt = step_behaviour(arm["space"], m["z"], previous)
                    summary, by_prompt, previous = {**summary, "step": step}, {**by_prompt, **step_by_prompt}, m["z"]
                series.append({"round": m["round"], "z_sha256": m["z_sha256"], "update_skipped": m["update_skipped"], **summary})
                rows.write(json.dumps({"arm": label, "round": m["round"], "z_sha256": m["z_sha256"], **by_prompt}) + "\n")
            table[label] = {"space": arm["space"], "group": arm["group"], "folder": arm["folder"], "config_sha256": arm["config_sha256"], "rounds": series}
            log(f"kl {label} ({arm['space']}): after round {series[-1]['round']} KL {series[-1]['kl_mean']:.3e}, displacement {series[-1]['effective_displacement']:.4f}")
    worst = max((abs(r["effective_displacement_realized"] - r["effective_displacement"]) / r["effective_displacement"] for a in table.values() for r in a["rounds"] if r["effective_displacement"] > 0), default=0.0)
    checks = {
        "sft_model_against_itself_is_exactly_zero": all(v["kl_mean"] == 0.0 and v["top1_agreement"] == 1.0 and v["effective_displacement"] == 0.0 for v in sft.values()),
        "every_search_space_is_back_at_the_sft_anchor": all(space.is_restored() for space in arms.spaces.values()),
        "base_weights_unchanged": handle.base_weights_digest() == base,
        "adapter_file_unchanged": handle.adapter_file_sha256() == adapter == config["checkpoint"]["sha256"],
        "realized_displacement_is_the_analytic_one": worst <= REALIZED_TOLERANCE,
        "no_generation_and_no_oracle_call": True,
    }
    if consecutive:  # the first step starts at the SFT model, so its KL is the KL from SFT; a round without an update has a step of exactly zero
        first = [a["rounds"][0] for a in table.values()]
        checks["first_step_kl_is_the_kl_from_sft"] = all(r["step"]["kl_mean"] == r["kl_mean"] and r["step"]["effective_displacement"] == r["effective_displacement"] for r in first)
        checks["a_round_without_an_update_has_a_step_of_exactly_zero"] = all(
            r["step"]["kl_mean"] == 0.0 and r["step"]["effective_displacement"] == 0.0 for a in table.values() for r, before in zip(a["rounds"][1:], a["rounds"]) if r["z_sha256"] == before["z_sha256"])
    record = {
        "name": config["name"], "kind": KIND, "version": VERSION, "config_sha256": config["_sha256"],
        "what": "teacher-forced KL(SFT || mean) of the mean an arm committed after each round, on the frozen prefixes of Phase 6 (mean over the prefixes of the per-prefix mean over the answer's positions, "
                "temperature 1, float64), and the relative change of the pooled effective update against the immutable SFT adapter (analytic from the coordinates; realized from the tensors in place)",
        "prefixes": {"count": len(prefixes["prompts"]), "positions": diagnostic.positions, "sha256": prefixes["sha256"], "file": config["prefixes"]["file"]},
        "sft": sft, "arms": table, "largest_relative_gap_between_realized_and_analytic_displacement": worst, "checks": checks,
        **({"consecutive": {"what": "`step` of a round: teacher-forced KL(mean after the round before || mean after this round) on the same prefixes (the SFT model before round 1), in the units "
                                    "of the KL from SFT, and the relative change of the pooled effective update between the two means (analytic)",
                            "direction": "KL(previous || this)"}} if consecutive else {}),
        "oracle_calls": 0, "generation_attempts": 0,
        "caveat": "one trajectory per arm; KL on fixed prefixes written by the SFT model measures how far the policy moved, not whether it improved. The historical arms are other trajectories under another master seed.",
        "machine": handle.machine,
        "record": {"seconds": round(time.perf_counter() - started, 2), "finished": utc_now(), "code": code_state(), "command": " ".join(sys.argv)},
    }
    if not all(checks.values()):
        write_json(out_root / "failed_checks.json", record)
        raise SystemExit("a check failed: " + ", ".join(k for k, v in checks.items() if not v))
    write_json(out_root / OUT, record)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("stage", choices=("check", "measure"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another repository root that holds checkpoints/ (a secondary checkout has none)")
    parser.add_argument("--smoke", action="store_true", help="a functional check on another machine than the manifest's: the numbers are not interpreted")
    args = parser.parse_args(argv)
    path = args.config if args.config.is_absolute() else ROOT / args.config
    config = {**read_json(path), "_sha256": sha256(path)}
    verified = verify(config)
    if args.stage == "check":
        from product_svd_common import dump

        print(dump(verified))
        print("inputs verified; nothing was run")
        return 0
    out_root = args.out_dir if args.out_dir else ROOT / config["out_dir"]
    out_root = out_root if out_root.is_absolute() else ROOT / out_root
    if (out_root / OUT).exists():
        raise SystemExit(f"{out_root} holds a result: a finished measurement is not repeated into")
    set_numerics_environment(config)
    import product_svd_calibration as cal

    handle = load_model(config["checkpoint"], checkpoint_roots(args.checkpoint_root), numerics=config["numerics"], manifest=config.get("manifest"), smoke=args.smoke)
    arms = build_arms(handle.model, cal.stored_basis(config))
    record = measure(config, out_root, handle, arms)
    print(f"wrote {out_root / OUT}: {sum(len(a['rounds']) for a in record['arms'].values())} means, {record['record']['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
