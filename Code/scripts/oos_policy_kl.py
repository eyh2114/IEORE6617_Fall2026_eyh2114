#!/usr/bin/env python
"""How far the final models of the out-of-sample runs are from their SFT adapter: policy KL and weight displacement.

    python scripts/oos_policy_kl.py --config configs/diagnostics/oos_policy_kl_v1.json --check
    python scripts/oos_policy_kl.py --config configs/diagnostics/oos_policy_kl_v1.json --out-dir results/oos/policy-kl-v1 [--benchmarks OOS-01] [--limit-prefixes N]

Per registered out-of-sample benchmark: the teacher-forced ``KL(SFT || model)``
of the final model of each finished Pythia-160M run (the MargE adapter after
the last round; the mean an ES run committed after its last round, put in place
by the run's own search space) on fixed prefixes, and the relative change of
the pooled effective LoRA update ``B A`` against the SFT adapter.

The prefixes of a benchmark are the answers its SFT adapter gave to the 64
prompts of the benchmark's archive panel in the stored panel evaluation
(decoding seed 0, temperature 0.8, the first samples of each prompt): read from
the stored records, nothing is generated. The KL is the measure of the
development experiments (``product_svd_calibration.LogitDiagnostic``: the mean
over prefixes of the mean over the answer's positions, temperature 1, float64).

CPU, the model's forward pass only: no generation, no oracle call, no label.
Every run folder, adapter and stored record is read and never written. The
numbers are diagnostic: they reach no optimizer and no archive. One trajectory
per method and benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KIND, VERSION = "oos-policy-kl", 1
SPACES = ("rank_scaling", "product_svd_multiplicative")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def code_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def coordinates_sha256(z) -> str:
    return hashlib.sha256(np.asarray(z, dtype=np.float64).tobytes()).hexdigest()[:16]


def load_config(path: Path) -> dict:
    config = read_json(path)
    if config.get("kind") != KIND or config.get("version") != VERSION:
        raise SystemExit(f"{path} is not a configuration of {KIND} version {VERSION}")
    config["_sha256"] = sha256(path)
    return config


def resolve(config: dict, checkpoint_root: Path, eval_root: Path) -> dict[str, dict]:
    """Per benchmark: the SFT adapter, the prefix source and the final model of every method, each checked against what the runs recorded."""
    registry = read_json(ROOT / config["registry"]["file"])
    if sha256(ROOT / config["registry"]["file"]) != config["registry"]["sha256"]:
        raise SystemExit("the benchmark registry is not the file the configuration pins")
    out = {}
    for name in config["benchmarks"]:
        b = registry["benchmarks"][name]
        s, short = b["sft_checkpoint"], name.lower().replace("-", "")
        entry = {"instance": b["instance"]["name"], "instance_id": b["instance"]["instance_id"],
                 "sft_adapter": checkpoint_root / s["path"], "sft_run_config": checkpoint_root / "checkpoints" / "sft" / s["run"] / "run.json", "sft_weights_sha256": s["weights_sha256"],
                 "panel": ROOT / b["archive_panel"]["path"], "panel_sha256": b["archive_panel"]["sha256"],
                 "answers": eval_root / b["instance"]["name"] / "archive-panel" / f"{short}-sft-initial" / f"seed{config['prefixes']['decoding_seed']}" / "occurrences.jsonl",
                 "methods": {}}
        for method, m in config["methods"].items():
            run = ROOT / m["run"].format(benchmark=short)
            if m["kind"] == "marge":
                state = read_json(run / "run.json")
                if not state["finished"] or state.get("benchmark", {}).get("id") != name or state["checkpoint"]["sha256"] != s["weights_sha256"]:
                    raise SystemExit(f"{run} is not a finished run on {name} from its registered SFT adapter")
                last = state["rounds"][-1]
                saved = [r["adapter"]["saved_to"] for r in state["rounds"] if r["adapter"]["saved_to"] is not None]
                if last["adapter"]["saved_to"] != saved[-1]:
                    raise SystemExit(f"{run}: the last round saved no adapter")
                entry["methods"][method] = {"kind": "marge", "run": m["run"].format(benchmark=short), "rounds": len(state["rounds"]),
                                            "adapter": checkpoint_root / state["checkpoint"]["adapters_of_this_run"] / saved[-1]}
            else:
                result = read_json(run / "iterative_es_v5.json")
                p = result["config"]["parameterization"]
                if not result["finished"] or result.get("benchmark", {}).get("id") != name or result["checkpoint"]["sha256"] != s["weights_sha256"]:
                    raise SystemExit(f"{run} is not a finished ES run on {name} from its registered SFT adapter")
                if p["name"] not in SPACES or p.get("initial_coordinates") != "zero":
                    raise SystemExit(f"{run}: the means of a {p['name']} run are not put in place by this script")
                last = result["rounds"][-1]
                if len(last["z"]) != p["dim"] or coordinates_sha256(last["z"]) != last["z_sha256"]:
                    raise SystemExit(f"{run}: the coordinates of the last round are not the ones the run recorded")
                basis = p.get("basis")
                if p["name"] == "product_svd_multiplicative" and sha256(ROOT / basis["file"]) != basis["sha256"]:
                    raise SystemExit(f"{run}: the stored spectral basis is not the file the run's configuration pins")
                entry["methods"][method] = {"kind": "es", "run": m["run"].format(benchmark=short), "rounds": len(result["rounds"]), "space": p["name"], "z": last["z"],
                                            "z_sha256": last["z_sha256"], "basis": basis["file"] if basis else None}
        out[name] = entry
    return out


def prefixes_of(entry: dict, rule: dict, limit: "int | None") -> tuple[list[str], list[str], list[int]]:
    """Prompt texts and the SFT adapter's stored answers: the first ``samples_per_prompt`` responses of each archive-panel prompt at the rule's temperature."""
    from llome_es.data.sft_pairs import format_completion, format_prompt
    from llome_es.sft.parsing import truncate_after_right_bracket

    if sha256(entry["panel"]) != entry["panel_sha256"]:
        raise SystemExit(f"{entry['panel']} is not the registered archive panel")
    panel = read_jsonl(entry["panel"])
    rows = [r for r in read_jsonl(entry["answers"]) if r["mode"] == rule["mode"] and r["sample"] < rule["samples_per_prompt"]]
    rows.sort(key=lambda r: (r["prompt_id"], r["sample"]))
    if len(rows) != len(panel) * rule["samples_per_prompt"]:
        raise SystemExit(f"{entry['answers']} does not hold {rule['samples_per_prompt']} responses for each of the {len(panel)} prompts")
    prompts, answers, ids = [], [], []
    for r in rows:
        answer = format_completion(r["sequence"]) if r["parsed"] else truncate_after_right_bracket(r["text"])
        if not answer:
            continue
        prompts.append(format_prompt(panel[r["prompt_id"]]["sequence"]))
        answers.append(answer)
        ids.append(r["prompt_id"])
    if limit:
        prompts, answers, ids = prompts[:limit], answers[:limit], ids[:limit]
    return prompts, answers, ids


def lora_products(model) -> list:
    """The effective update ``B A`` of every LoRA layer, in float64 (the common scaling of the adapter cancels in the relative change)."""
    import torch

    out = []
    for _, module in sorted((n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "lora_B") and len(m.lora_A) > 0):
        (key,) = module.lora_A.keys()
        with torch.no_grad():
            out.append(module.lora_B[key].weight.double() @ module.lora_A[key].weight.double())
    if not out:
        raise RuntimeError("the model has no LoRA layer")
    return out


def displacement(products: list, reference: list) -> float:
    """Relative change of the pooled effective update: ``sqrt(sum |B A - B0 A0|_F^2 / sum |B0 A0|_F^2)`` over the layers."""
    num = sum(float(((p - r) ** 2).sum()) for p, r in zip(products, reference))
    den = sum(float((r**2).sum()) for r in reference)
    return float(np.sqrt(num / den))


def summarize(logit: dict, ids: list[int]) -> dict:
    kl = np.asarray(logit["kl_mean_by_prompt"])
    by_prompt = {}
    for value, i in zip(kl, ids):
        by_prompt.setdefault(i, []).append(float(value))
    return {"kl_mean": float(kl.mean()), "kl_median_over_prefixes": float(np.median(kl)), "kl_mean_over_panel_prompts": float(np.mean([np.mean(v) for v in by_prompt.values()])),
            "kl_max_position": float(max(logit["kl_max_by_prompt"])), "top1_agreement": float(np.mean(logit["top1_agreement_by_prompt"])),
            "nll_change": float(np.mean(logit["nll_change_by_prompt"]))}


def measure(config: dict, resolved: dict, out_dir: Path, limit: "int | None", log=print) -> dict:
    import torch

    import product_svd_calibration as cal

    from llome_es.es.parameterization import RankScaling
    from llome_es.es.product_svd import ProductSVD, SpectralBasis
    from llome_es.sft.modeling import load_tokenizer, load_trained
    from llome_es.sft.training import file_sha256, weights_file

    device, started, table, checks = torch.device("cpu"), time.perf_counter(), {}, {}
    for name, entry in resolved.items():
        t0 = time.perf_counter()
        if file_sha256(weights_file(entry["sft_adapter"])) != entry["sft_weights_sha256"]:
            raise SystemExit(f"{entry['sft_adapter']} is not the registered SFT adapter of {name}")
        run_config = read_json(entry["sft_run_config"])["config"]
        tokenizer = load_tokenizer(run_config["model_name"], run_config["revision"])
        model = load_trained(entry["sft_adapter"], run_config).to(device).eval()
        handle = SimpleNamespace(model=model, tokenizer=tokenizer, device=device)
        prompts, answers, ids = prefixes_of(entry, config["prefixes"], limit)
        diagnostic = cal.LogitDiagnostic(handle, prompts, answers, config["prefixes"]["chunk"])
        diagnostic.reference()
        floor = diagnostic.measure()
        reference = lora_products(model)
        zero = max(floor["kl_mean_by_prompt"]) == 0.0 and min(floor["top1_agreement_by_prompt"]) == 1.0 and displacement(lora_products(model), reference) == 0.0
        rows, restored = {}, True
        for method, m in entry["methods"].items():
            if m["kind"] == "es":
                space = ProductSVD(model, "multiplicative", SpectralBasis.load(ROOT / m["basis"])) if m["space"] == "product_svd_multiplicative" else RankScaling(model)
                with space.candidate(torch.tensor(m["z"], dtype=torch.float64)):
                    logit, moved = diagnostic.measure(), displacement(lora_products(model), reference)
                restored = restored and space.is_restored() and displacement(lora_products(model), reference) == 0.0
                extra = {"space": m["space"], "z_sha256": m["z_sha256"], "coordinate_rms": float(np.sqrt(np.mean(np.square(m["z"]))))}
            else:
                other = load_trained(m["adapter"], run_config).to(device).eval()
                diagnostic.handle = SimpleNamespace(model=other, tokenizer=tokenizer, device=device)
                logit, moved = diagnostic.measure(), displacement(lora_products(other), reference)
                diagnostic.handle = handle
                extra = {"adapter": m["adapter"].relative_to(m["adapter"].parents[3]).as_posix(), "adapter_weights_sha256": file_sha256(weights_file(m["adapter"]))}
                del other
            rows[method] = {"kind": m["kind"], "run": m["run"], "rounds": m["rounds"], **summarize(logit, ids), "effective_displacement": moved, **extra}
            log(f"{name} {method}: KL {rows[method]['kl_mean']:.4e}, displacement {moved:.4f}")
        again = diagnostic.measure()
        checks[name] = {"sft_model_against_itself_is_exactly_zero": bool(zero), "sft_adapter_restored_after_every_mean": bool(restored),
                        "sft_model_is_unchanged_at_the_end": max(again["kl_mean_by_prompt"]) == 0.0}
        table[name] = {"instance": entry["instance"], "prefixes": len(prompts), "positions": diagnostic.positions, "panel_prompts": len(set(ids)),
                       "answers_sha256": sha256(entry["answers"]), "sft_weights_sha256": entry["sft_weights_sha256"], "methods": rows, "seconds": round(time.perf_counter() - t0, 1)}
        del model, diagnostic
    methods = list(config["methods"])
    aggregate = {m: {k: float(np.mean([table[b]["methods"][m][k] for b in table])) for k in ("kl_mean", "effective_displacement", "top1_agreement")} for m in methods}
    record = {"name": config["name"], "kind": KIND, "version": VERSION, "config_sha256": config["_sha256"], "smoke": bool(limit),
              "what": "teacher-forced KL(SFT || final model) on the SFT adapter's stored answers to its benchmark's archive-panel prompts (mean over prefixes of the mean over the answer's "
                      "positions, temperature 1, float64), and the relative change of the pooled effective LoRA update against the SFT adapter",
              "benchmarks": table, "mean_over_benchmarks": aggregate, "checks": checks, "oracle_calls": 0, "generation_attempts": 0,
              "caveat": "one trajectory per method and benchmark; KL on prefixes written by the SFT model measures how far a policy moved, not whether it improved; the prefixes are in-distribution "
                        "(archive prompts) and the numbers are diagnostic: they reach no optimizer and no archive",
              "record": {"seconds": round(time.perf_counter() - started, 1), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": code_state(),
                         "command": " ".join(sys.argv), "torch": torch.__version__, "device": "cpu"}}
    if not all(v for c in checks.values() for v in c.values()):
        write_text(out_dir / "failed_checks.json", json.dumps(record, indent=1) + "\n")
        raise SystemExit("a check failed")
    write_text(out_dir / "summary.json", json.dumps(record, indent=1) + "\n")
    lines = [f"# {config['title']}", "", record["what"] + ".", "", "One trajectory per method and benchmark. " + record["caveat"] + ".", "",
             "## KL(SFT || final model)", "", "| method | " + " | ".join(table) + " | mean |", "|---|" + "---|" * (len(table) + 1)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{table[b]['methods'][m]['kl_mean']:.4f}" for b in table) + f" | {aggregate[m]['kl_mean']:.4f} |")
    lines += ["", "## Relative change of the effective weights", "", "| method | " + " | ".join(table) + " | mean |", "|---|" + "---|" * (len(table) + 1)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{table[b]['methods'][m]['effective_displacement']:.4f}" for b in table) + f" | {aggregate[m]['effective_displacement']:.4f} |")
    lines += ["", "## Share of positions with the SFT model's most likely token", "", "| method | " + " | ".join(table) + " | mean |", "|---|" + "---|" * (len(table) + 1)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{table[b]['methods'][m]['top1_agreement']:.4f}" for b in table) + f" | {aggregate[m]['top1_agreement']:.4f} |")
    lines += ["", "Prefixes per benchmark: " + ", ".join(f"{b} {table[b]['prefixes']} ({table[b]['positions']:,} positions)" for b in table) + ".", ""]
    write_text(out_dir / "report.md", "\n".join(lines))
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-root", type=Path, help="the checkout that holds checkpoints/ (default: the configuration's)")
    parser.add_argument("--eval-root", type=Path, help="the folder that holds the stored panel evaluation of the SFT adapters (default: the configuration's)")
    parser.add_argument("--benchmarks", help="comma-separated subset, for a functional test")
    parser.add_argument("--limit-prefixes", type=int, help="fewer prefixes, for a functional test (the result is marked as a smoke run)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.benchmarks:
        config["benchmarks"] = [b for b in config["benchmarks"] if b in args.benchmarks.split(",")]
    checkpoint_root = (args.checkpoint_root or ROOT / config["checkpoint_root"]).resolve()
    eval_root = (args.eval_root or ROOT / config["eval_root"]).resolve()
    resolved = resolve(config, checkpoint_root, eval_root)
    missing = [str(p) for e in resolved.values() for p in (e["sft_adapter"], e["answers"], *(m["adapter"] for m in e["methods"].values() if m["kind"] == "marge")) if not Path(p).exists()]
    if args.check:
        print(json.dumps({"benchmarks": list(resolved), "methods": list(config["methods"]), "models": sum(len(e["methods"]) for e in resolved.values()), "missing": missing,
                          "generation_attempts": 0, "oracle_calls": 0}, indent=1))
        return 1 if missing else 0
    if missing:
        raise SystemExit("not on this machine: " + ", ".join(missing))
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if (out_dir / "summary.json").exists():
        raise SystemExit(f"{out_dir} holds a result; a diagnostic is not repeated into a folder that holds one")
    measure(config, resolved, out_dir, args.limit_prefixes)
    print(f"wrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
