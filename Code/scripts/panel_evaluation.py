#!/usr/bin/env python
"""Standardized conditional evaluation of a saved checkpoint on a benchmark's fixed prompt panel.

docs/EHRLICH_OOS.md ("The panel evaluation") and docs/LLOME_EHRLICH_OOS_INSTRUCTIONS.md (A5 and the amendment). Any
saved adapter (the SFT initialization, a MargE round, a frozen control, later an ES policy) generates directly from
each of the benchmark's 256 held-out prompts: no sequential refinement, no perturbation, the registry's temperatures,
samples per prompt and decoding seeds. Every checkpoint of every benchmark uses the same decoding seeds, so two
checkpoints of a benchmark are compared prompt by prompt on common random numbers.

Stages, each its own command:

``check``     the configuration against the registry and the files it names. No model, no oracle.
``generate``  the (checkpoint, decoding seed) combinations that are not generated yet (GPU). No oracle object exists.
``score``     their distinct parseable outputs, through one ``TrackedOracle`` per instance on that instance's
              evaluation ledger (CPU). The ledger is resumed when later checkpoints are added.
``summary``   the metrics per checkpoint, temperature and input-fitness stratum, with paired differences (CPU).

    python scripts/panel_evaluation.py --config configs/eval/NAME.json check
    python scripts/panel_evaluation.py --config configs/eval/NAME.json generate [--smoke --smoke-prompts 4]
    python scripts/panel_evaluation.py --config configs/eval/NAME.json score
    python scripts/panel_evaluation.py --config configs/eval/NAME.json summary

**Panels** (the Stage B instruction, 2026-12-08). A checkpoint is evaluated on the panels its entry lists
(``"panels"``; default the independent one). ``independent`` is the benchmark's 256 held-out prompts; ``archive`` is
its archive-based panel, the 64 seeds of round 1 of its optimization runs (GA-archive sequences, not held out from
the SFT training data: an in-distribution diagnostic, reported apart). Each panel of an instance has its own
evaluation ledger and its own result folders; a checkpoint on the archive panel is the entry ``<id>@archive``.
Prompts are paired within one panel of one benchmark only.

**Checkpoints of a run.** An entry with ``"source": "marge_run"`` names an iterative run's result folder and a round
(a number, or ``"final"``): the adapter is the one the run held at the end of that round (the last adapter saved at
or before it; the SFT adapter if no round until then trained), and it must have the digest the run recorded for the
end of that round. The run's record is read; nothing of the run is written.

**Means of an ES run.** An entry with ``"source": "es_run"`` names the result folder of an iterative ES run on a
registered benchmark (``scripts/iterative_es_v5.py`` with a ``benchmark`` block) and a round (a number, or
``"final"``): the checkpoint is the mean the run committed at the end of that round, as coordinates in the run's
committed result file. It is built from the benchmark's registered SFT adapter by the run's search space
(``RankScaling.candidate(z)``; for a run in the multiplicative SVD space ``ProductSVD.candidate(z)`` on the stored
basis the run's configuration pins, docs/EHRLICH_OOS_SVD.md), never saved, and the SFT adapter is back in the model,
bit for bit, when its generation ends. The coordinates must have the hash the run recorded for them. The run's result file is read; nothing of the run
is written.

**Isolation.** The prompts, their labels, the generated outputs and their labels are evaluation data: they are on the
evaluation ledger of their instance and panel (``<out_root>/<instance>/eval_ledger.jsonl`` for the independent panel,
``<out_root>/<instance>/<panel>-panel/eval_ledger.jsonl`` for another), enter no optimization archive and
no training dataset, and choose no seed, prompt or setting of a run. Nothing under ``src/llome_es`` imports this
script. No motif information is read.

**Metrics** (``prompt_vectors``). An output *improves* when it is feasible and fitter than its prompt; its positive
improvement is that gain, and 0 for every other output (unparseable, infeasible, a copy, not fitter). ``Success@k``
and the best-of-k gain are computed over every subset of ``k`` of a prompt's ``n`` outputs at a temperature (exactly,
from the counts and the order of the gains), so ``Success@n`` is "at least one improving output" and ``Success@1`` the
share of improving outputs. The signed change counts an invalid output (unparseable or infeasible) as fitness 0, the
paper's convention for an infeasible sequence in its reward; the change over feasible outputs only is given beside it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ehrlich_oos import panel_decoding_seed, read_json, sha256, write_json  # noqa: E402

STAGES = ("check", "generate", "score", "summary")
GENERATION, OCCURRENCES, RECORDS, SCORING, LEDGER = "generation.json", "occurrences.jsonl", "records.jsonl", "scoring.json", "eval_ledger.jsonl"
#: The panels of a benchmark, by the registry block that names each. The first is the default of a checkpoint entry.
PANELS = {"independent": "evaluation_panel", "archive": "archive_panel"}
CONFIG_KEYS = {"name", "purpose", "approval", "registry", "out_root", "checkpoints", "comparisons", "oracle"}
VECTORS = ("positive_improvement", "success_at_1", "success_at_4", "success_at_16", "gain_at_4", "gain_at_16", "signed_change", "feasible_rate", "parse_rate", "copy_rate",
           "distinct_feasible_non_copies")
TITLES = {"positive_improvement": "Mean positive improvement", "success_at_1": "Success@1", "success_at_4": "Success@4", "success_at_16": "Success@16",
          "gain_at_4": "Best-of-4 gain", "gain_at_16": "Best-of-16 gain (Gain@16)", "signed_change": "Signed fitness change (invalid = 0)", "feasible_rate": "Feasible share",
          "parse_rate": "Parsed share", "copy_rate": "Copy share", "distinct_feasible_non_copies": "Distinct feasible non-copies per prompt"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def code_state() -> dict:
    from train_sft import git_state

    return git_state()


# ---------------------------------------------------------------- configuration


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    ids = [c["id"] for c in config["checkpoints"]]
    if len(set(ids)) != len(ids):
        raise SystemExit("two checkpoints have the same id")
    return config


def resolve(config: dict, es_root: "Path | None" = None) -> tuple[dict, list[dict]]:
    """The registry and, per checkpoint, where everything is: instance, panel, adapter, the training record that names its base model.

    A checkpoint with ``"source": "registry"`` is the benchmark's SFT initialization as the registry names it. Any
    other checkpoint names its adapter folder, the pinned hash of its weights and its provenance itself; a
    checkpoint outside the registry (the development benchmark) also names its instance and panel. ``es_root``: the
    checkout whose result folders hold the ES runs an entry names (default: this one), for an analysis that reads
    the runs of another checkout; the generating stages never pass it.
    """
    registry = read_json(ROOT / config["registry"])
    protocol = registry["evaluation"]
    out = []
    for c in config["checkpoints"]:
        if set(c["decoding_seeds"]) - set(protocol["decoding_seeds"]):
            raise SystemExit(f"{c['id']}: a decoding seed is not one of the registry's")
        panels = c.get("panels", ["independent"])
        # A panel outside the registry's two is named by the entry itself (other_panels: path, hash, description). The registry's names keep their meaning.
        named = {k for k in c.get("other_panels", {}) if k not in PANELS}
        if "independent" in c.get("other_panels", {}):
            raise SystemExit(f"{c['id']}: the independent panel is the registry's and is not named in other_panels")
        if not panels or set(panels) - set(PANELS) - named or len(set(panels)) != len(panels) or "@" in c["id"]:
            raise SystemExit(f"{c['id']}: panels are of {tuple(PANELS)} or named in other_panels, each once, and an id has no '@'")
        for panel_name in panels:
            # One entry per (checkpoint, panel). The independent panel keeps the checkpoint's id and folders, as before the second panel existed.
            entry = {**{k: v for k, v in c.items() if k not in ("panels", "other_panels")}, "checkpoint": c["id"], "panel_name": panel_name,
                     "id": c["id"] if panel_name == "independent" else f"{c['id']}@{panel_name}"}
            if c["benchmark"] in registry["benchmarks"]:
                b = registry["benchmarks"][c["benchmark"]]
                if panel_name in PANELS:
                    block = b.get(PANELS[panel_name], {})
                    if block.get("status") != "built":
                        raise SystemExit(f"{c['benchmark']} has no {panel_name} panel yet")
                    entry.update(instance=b["instance"]["name"], instance_id=b["instance"]["instance_id"], panel=block["path"], panel_sha256=block["sha256"])
                else:  # a further panel of a registered benchmark, pinned by the configuration (the registry is never rewritten)
                    other = c["other_panels"][panel_name]
                    entry.update(instance=b["instance"]["name"], instance_id=b["instance"]["instance_id"], panel=other["panel"], panel_sha256=other["panel_sha256"],
                                 panel_description=other.get("description"))
                if c.get("source") == "registry":
                    s = b["sft_checkpoint"]
                    entry.update(adapter=f"checkpoints/sft/{s['run']}/adapter_final", run_config=f"checkpoints/sft/{s['run']}/run.json", weights_sha256=s.get("weights_sha256"),
                                 training_round=0, optimization_oracle_evaluations=0, generating_configuration=registry["sft"]["configuration"],
                                 trained_on={"train.jsonl": b["sft_dataset"]["files"]["train.jsonl"]})
                elif c.get("source") == "marge_run":
                    entry.update(run_checkpoint(c, b))
                elif c.get("source") == "es_run":
                    entry.update(es_checkpoint(c, b, es_root or ROOT))
            elif panel_name != "independent":  # a benchmark outside the registry names its other panels itself
                other = c.get("other_panels", {}).get(panel_name)
                if not other:
                    raise SystemExit(f"{c['id']}: the {panel_name} panel of a benchmark outside the registry is named in other_panels")
                entry.update(panel=other["panel"], panel_sha256=other["panel_sha256"])
                if panel_name not in PANELS:
                    entry["panel_description"] = other.get("description")
            for key in ("instance", "instance_id", "panel", "panel_sha256", "adapter", "run_config", "training_round", "optimization_oracle_evaluations", "generating_configuration"):
                if key not in entry:
                    raise SystemExit(f"{c['id']}: the field {key} is missing")
            if c.get("source") not in ("registry", "marge_run", "es_run") and not entry.get("weights_sha256"):
                raise SystemExit(f"{c['id']}: a checkpoint outside the registry pins the hash of its weights")
            out.append(entry)
    for key in {(e["instance"], e["panel_name"]) for e in out}:
        if len({(e["panel"], e["panel_sha256"], e["instance_id"]) for e in out if (e["instance"], e["panel_name"]) == key}) != 1:
            raise SystemExit(f"the checkpoints of {key[0]} do not share one {key[1]} panel")
    return registry, out


def run_checkpoint(c: dict, b: dict) -> dict:
    """The adapter an iterative run on a registered benchmark held at the end of a round, from the run's own record (read, never written).

    ``pending`` is set, and no adapter named, while the run or the round does
    not exist on this machine. The pin is the digest the run recorded for the
    end of the round (``expected_digest``); the file hash is recorded when the
    adapter generates.
    """
    s = b["sft_checkpoint"]
    base = {"run_config": f"checkpoints/sft/{s['run']}/run.json", "generating_configuration": None, "adapter": None, "training_round": c["round"],
            "optimization_oracle_evaluations": None, "weights_sha256": None}
    record = ROOT / c["run"] / "run.json"
    if not record.exists():
        return {**base, "pending": f"{c['run']} holds no run on this machine"}
    state = read_json(record)
    if state.get("benchmark", {}).get("id") != c["benchmark"] or state.get("instance_id") != b["instance"]["instance_id"] or state["checkpoint"]["sha256"] != s["weights_sha256"]:
        raise SystemExit(f"{c['id']}: {c['run']} is not a run on {c['benchmark']} from its registered SFT adapter")
    rounds = state["rounds"]
    if c["round"] == "final":
        if not state["finished"]:
            return {**base, "generating_configuration": state["config_file"], "pending": f"{c['run']} has not finished"}
        r = len(rounds)
    else:
        r = c["round"]
        if isinstance(r, bool) or not isinstance(r, int) or r < 1:
            raise SystemExit(f"{c['id']}: round is a positive number or 'final'")
        if r > len(rounds):
            return {**base, "generating_configuration": state["config_file"], "pending": f"round {r} of {c['run']} is not complete ({len(rounds)} rounds are)"}
    saved = [x["adapter"]["saved_to"] for x in rounds[:r] if x["adapter"]["saved_to"] is not None]
    adapter = f"{state['checkpoint']['adapters_of_this_run']}/{saved[-1]}" if saved else f"checkpoints/sft/{s['run']}/adapter_final"
    return {**base, "adapter": adapter, "expected_digest": rounds[r - 1]["adapter"]["after"], "training_round": r, "rounds_that_trained": len(saved),
            "optimization_oracle_evaluations": rounds[r - 1]["acquisition"]["cumulative_new_oracle_evaluations"], "generating_configuration": state["config_file"],
            "run": c["run"], "run_mode": state.get("mode", "marge"), "run_finished": state["finished"], "run_rounds_complete": len(rounds)}


ES_RESULT = "iterative_es_v5.json"
#: The search spaces whose means this script can put in place, by the name a run's configuration gives its parameterization.
ES_SPACES = ("rank_scaling", "product_svd_multiplicative")
#: The spaces that are built on a stored spectral basis of the SFT adapter, which the run's configuration names by file and hash.
ES_SPECTRAL = ("product_svd_multiplicative",)


def coordinates_sha256(z: list) -> str:
    """16 hex digits identifying a coordinate vector: ``llome_es.es.iterative_v2.vector_sha256`` (the SHA-256 of its float64 bytes), without loading torch."""
    import hashlib

    return hashlib.sha256(np.asarray(z, dtype=np.float64).tobytes()).hexdigest()[:16]


def es_checkpoint(c: dict, b: dict, root: Path = ROOT) -> dict:
    """The mean an iterative ES run on a registered benchmark committed at the end of a round, from the run's committed result file (read, never written).

    The adapter named is the benchmark's SFT adapter, the anchor the mean is
    built from (``weights_sha256`` is that file's); the mean itself is the
    coordinates, pinned by the hash the run recorded. ``pending`` is set while
    the run or the round does not exist on this machine.
    """
    s = b["sft_checkpoint"]
    base = {"adapter": f"checkpoints/sft/{s['run']}/adapter_final", "run_config": f"checkpoints/sft/{s['run']}/run.json", "weights_sha256": s["weights_sha256"],
            "generating_configuration": None, "training_round": c["round"], "optimization_oracle_evaluations": None, "run": c["run"], "run_mode": "es"}
    record = root / c["run"] / ES_RESULT
    if not record.exists():
        return {**base, "pending": f"{c['run']} holds no result of an ES run on this machine"}
    result = read_json(record)
    config = result["config"]
    if result.get("benchmark", {}).get("id") != c["benchmark"] or config["instance_id"] != b["instance"]["instance_id"] or result["checkpoint"]["sha256"] != s["weights_sha256"]:
        raise SystemExit(f"{c['id']}: {c['run']} is not an ES run on {c['benchmark']} from its registered SFT adapter")
    if config["parameterization"]["name"] not in ES_SPACES or config["parameterization"].get("initial_coordinates") != "zero":
        raise SystemExit(f"{c['id']}: the means of a {config['parameterization']['name']} run are not evaluated by this script")
    rounds = result["rounds"]
    base.update(generating_configuration=result["config_file"], run_finished=result["finished"], run_rounds_complete=len(rounds), space=config["parameterization"]["name"],
                dimension=config["parameterization"]["dim"])
    if config["parameterization"]["name"] in ES_SPECTRAL:  # the stored basis the run searched on: the file its configuration pins (an entry in rank scaling has no such field)
        basis = config["parameterization"].get("basis") or {}
        if not basis.get("file") or not (ROOT / basis["file"]).is_file() or sha256(ROOT / basis["file"]) != basis.get("sha256"):
            raise SystemExit(f"{c['id']}: the stored spectral basis of {c['run']} is not the file its configuration pins")
        base["basis"] = {"file": basis["file"], "sha256": basis["sha256"]}
    if c["round"] == "final":
        if not result["finished"]:
            return {**base, "pending": f"{c['run']} has not finished"}
        r = len(rounds)
    else:
        r = c["round"]
        if isinstance(r, bool) or not isinstance(r, int) or r < 1:
            raise SystemExit(f"{c['id']}: round is a positive number or 'final'")
        if r > len(rounds):
            return {**base, "pending": f"round {r} of {c['run']} is not complete ({len(rounds)} rounds are)"}
    z = rounds[r - 1]["z"]
    if rounds[r - 1]["round"] != r or len(z) != config["parameterization"]["dim"] or coordinates_sha256(z) != rounds[r - 1]["z_sha256"]:
        raise SystemExit(f"{c['id']}: the coordinates of round {r} of {c['run']} are not the ones the run recorded")
    return {**base, "coordinates": z, "z_sha256": rounds[r - 1]["z_sha256"], "training_round": r, "optimization_oracle_evaluations": result["trajectory"][r - 1]["oracle_calls_unique"]}


def load_panel(entry: dict) -> list[dict]:
    path = ROOT / entry["panel"]
    if sha256(path) != entry["panel_sha256"]:
        raise SystemExit(f"{entry['panel']} is not the panel that is pinned")
    rows = read_jsonl(path)
    if [r["prompt_id"] for r in rows] != list(range(len(rows))) or not all(r["feasible"] for r in rows):
        raise SystemExit(f"{entry['panel']}: the prompts are not an ordered list of feasible sequences")
    return rows


def calls_of(protocol: dict, decoding_seed: int) -> list[dict]:
    return [{"mode": f"T{t:g}", "temperature": float(t), "samples": protocol["samples"], "decoding_seed": decoding_seed, "torch_seed": panel_decoding_seed(decoding_seed, i)}
            for i, t in enumerate(protocol["temperatures"])]


def panel_root(out_root: Path, entry: dict) -> Path:
    """Where the results and the ledger of an instance's panel are: the instance's folder for the independent panel, a folder of its own inside it for another."""
    base = out_root / entry["instance"]
    return base if entry["panel_name"] == "independent" else base / f"{entry['panel_name']}-panel"


def experiment_of(entry: dict) -> str:
    return f"panel-eval-{entry['instance']}" + ("" if entry["panel_name"] == "independent" else f"-{entry['panel_name']}-panel")


def seed_folder(out_root: Path, entry: dict, decoding_seed: int) -> Path:
    return panel_root(out_root, entry) / entry["checkpoint"] / f"seed{decoding_seed}"


def check(config: dict) -> int:
    registry, entries = resolve(config)
    out_root = ROOT / config["out_root"]
    attempts, p = {"all": 0, "to generate": 0}, registry["evaluation"]
    for e in entries:
        panel = load_panel(e)
        done = [k for k in e["decoding_seeds"] if (seed_folder(out_root, e, k) / GENERATION).exists()]
        scored = [k for k in done if (seed_folder(out_root, e, k) / SCORING).exists()]
        per_seed = len(panel) * p["samples"] * len(p["temperatures"])
        attempts["all"] += per_seed * len(e["decoding_seeds"])
        attempts["to generate"] += per_seed * (len(e["decoding_seeds"]) - len(done))
        where = f"PENDING: {e['pending']}" if e.get("pending") else f"adapter {'on this machine' if (ROOT / e['adapter']).exists() else 'NOT on this machine'}"
        print(f"{e['id']} ({e['benchmark']}, {e['instance']}, {e['panel_name']} panel of {len(panel)} prompts, verified): {where}; "
              f"decoding seeds {e['decoding_seeds']}: generated {done}, scored {scored}")
    print(f"protocol: temperatures {p['temperatures']}, {p['samples']} samples per prompt and temperature; {attempts['all']:,} attempts in all, {attempts['to generate']:,} not generated yet")
    return 0


# ---------------------------------------------------------------- generation


def generate_rows(backend, panel: list[dict], calls: list[dict], length: int = 32, num_states: int = 32) -> tuple[list[dict], float]:
    """One (checkpoint, decoding seed): every call's outputs for every prompt, parsed. ``backend.generate`` is the search's generation call."""
    from llome_es.sft.parsing import parse_generation

    prompts = [tuple(r["sequence"]) for r in panel]
    rows, seconds = [], 0.0
    for call in calls:
        texts, elapsed = backend.generate(prompts, temperature=call["temperature"], samples=call["samples"], seed=call["torch_seed"])
        seconds += elapsed
        if len(texts) != len(prompts) or any(len(group) != call["samples"] for group in texts):
            raise SystemExit(f"mode {call['mode']}: the backend did not return {call['samples']} texts for each prompt")
        for j, group in enumerate(texts):
            for c, text in enumerate(group):
                sequence = parse_generation(text, length, num_states)
                rows.append({"prompt_id": j, "mode": call["mode"], "temperature": call["temperature"], "decoding_seed": call["decoding_seed"], "torch_seed": call["torch_seed"],
                             "sample": c, "parsed": sequence is not None, "sequence": sequence, "text": None if sequence is not None else text,
                             "hamming_to_prompt": None if sequence is None else sum(a != b for a, b in zip(sequence, prompts[j]))})
    return rows, seconds


def generate(config: dict, *, smoke: bool = False, smoke_prompts: "int | None" = None, checkpoint_root: "Path | None" = None) -> int:
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    registry, entries = resolve(config)
    protocol, numerics = registry["evaluation"], registry["environment"]["numerics"]
    if numerics["deterministic_algorithms"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # read by cuBLAS when its handle is made: before the first GPU operation
    import torch
    from crossed_generation import machine

    from llome_es.marge.runner import LoraModel
    from llome_es.sft.modeling import default_device
    from llome_es.sft.training import file_sha256, weights_file

    if numerics["deterministic_algorithms"]:
        torch.use_deterministic_algorithms(True)
    if numerics["disable_tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if smoke_prompts and not smoke:
        raise SystemExit("fewer prompts than the panel has are for a smoke run only")
    device, out_root, made = default_device(), ROOT / config["out_root"], 0
    for e in entries:
        wanted = [k for k in e["decoding_seeds"] if not (seed_folder(out_root, e, k) / GENERATION).exists()]
        if not wanted:
            continue
        if e.get("pending"):
            raise SystemExit(f"{e['id']}: {e['pending']}")
        panel = load_panel(e)[:smoke_prompts] if smoke_prompts else load_panel(e)
        held = checkpoint_root if checkpoint_root is not None else ROOT  # the checkout that holds checkpoints/ (not in git); the adapter is verified by its hash
        adapter = held / e["adapter"]
        found = file_sha256(weights_file(adapter))
        if checkpoint_root is not None and not e.get("weights_sha256"):
            raise SystemExit(f"{e['id']}: an adapter of another checkout is used only when its file hash is pinned")
        if e.get("weights_sha256") and found != e["weights_sha256"]:
            raise SystemExit(f"{e['id']}: the adapter file is not the one that is pinned")
        run = read_json(held / e["run_config"])
        if "trained_on" in e and run["dataset"]["sha256"]["train.jsonl"] != e["trained_on"]["train.jsonl"]:
            raise SystemExit(f"{e['id']}: the adapter was not trained on the benchmark's registered dataset")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        handle = LoraModel.from_adapter(adapter, run["config"], device, max_new_tokens=protocol["max_new_tokens"], batch_prompts=protocol["batch_prompts"], score_batch=64,
                                        identity={"base_model": run["config"]["model_name"], "revision": run["config"]["revision"], "weights_sha256": found, "study": config["name"]})
        handle.freeze()
        space, anchor = None, None
        if e.get("source") == "es_run":  # the mean of an ES run: built from the SFT adapter in the model by the run's search space, for this entry's generation only
            from llome_es.es.parameterization import RankScaling

            if not e.get("weights_sha256") or found != e["weights_sha256"]:
                raise SystemExit(f"{e['id']}: the adapter file is not the benchmark's registered SFT adapter")
            if e.get("space") in ES_SPECTRAL:  # the run's own space: multiplicative ProductSVD on the stored basis, verified against the adapter in the model
                from llome_es.es.product_svd import ProductSVD, SpectralBasis

                if sha256(ROOT / e["basis"]["file"]) != e["basis"]["sha256"]:
                    raise SystemExit(f"{e['id']}: the stored spectral basis is not the file the run's configuration pins")
                space = ProductSVD(handle.model, "multiplicative", SpectralBasis.load(ROOT / e["basis"]["file"]))
            else:
                space = RankScaling(handle.model)
            if space.dimension != e["dimension"] or len(e["coordinates"]) != space.dimension:
                raise SystemExit(f"{e['id']}: the adapter has {space.dimension} rank components, the run's mean {len(e['coordinates'])} coordinates")
            anchor = {"digest": handle.digest(), "full_digest": handle.full_digest()}
            placed = space.candidate(torch.tensor(e["coordinates"], dtype=torch.float64))
            placed.__enter__()
        digest, full = handle.digest(), handle.full_digest()
        if e.get("expected_digest") and digest != e["expected_digest"]:
            raise SystemExit(f"{e['id']}: the adapter in {e['adapter']} is not the one the run recorded for the end of round {e['training_round']}")
        if space is not None and (digest == anchor["digest"]) != (not any(e["coordinates"])):
            raise SystemExit(f"{e['id']}: the mean was not put in place (the adapter in the model is {'still' if digest == anchor['digest'] else 'not'} the SFT adapter)")
        where = machine({"manifest": registry["environment"]["manifest"]}, handle, device)
        if not where["manifest_matches"] and not smoke:
            raise SystemExit("this machine is not the one the registry's manifest describes; nothing was generated:\n  " + "\n  ".join(where["manifest_mismatches"]))
        for k in wanted:
            calls, started = calls_of(protocol, k), time.perf_counter()
            rows, seconds = generate_rows(handle.backend, panel, calls)
            if handle.digest() != digest:
                raise SystemExit(f"{e['id']}: generation changed the adapter")
            folder = seed_folder(out_root, e, k)
            if any(key in r for r in rows for key in ("fitness", "feasible", "raw_score")):
                raise SystemExit("an attempt record carries an oracle field")
            write_jsonl(folder / OCCURRENCES, rows)
            parsed = [r for r in rows if r["parsed"]]
            write_json(folder / GENERATION, {
                "study": config["name"], "checkpoint": e["id"], "benchmark": e["benchmark"], "instance": e["instance"], "instance_id": e["instance_id"], "method": e["method"],
                **({} if e["panel_name"] == "independent" else {"panel_name": e["panel_name"]}),
                **({"run": {k: e[k] for k in ("run", "run_mode", "run_finished", "run_rounds_complete", "rounds_that_trained")}} if e.get("source") == "marge_run" else {}),
                **({"run": {k: e[k] for k in ("run", "run_mode", "run_finished", "run_rounds_complete")},
                    "es_mean": {"round": e["training_round"], "z_sha256": e["z_sha256"], "space": e["space"], "dimension": e["dimension"],
                                **({"basis": e["basis"]} if e.get("basis") else {}),
                                "built_from": "the benchmark's SFT adapter (adapter.weights_sha256) by the search space's candidate(z); never saved",
                                "sft_adapter_digest": anchor["digest"]}} if e.get("source") == "es_run" else {}),
                "smoke": bool(smoke), "decoding_seed": k, "calls": calls, "panel": e["panel"], "panel_sha256": e["panel_sha256"], "prompts": len(panel),
                "adapter": {"path": e["adapter"], "weights_sha256": found, "digest": digest, "base_model": run["config"]["model_name"], "revision": run["config"]["revision"],
                            "training_round": e["training_round"], "optimization_oracle_evaluations": e["optimization_oracle_evaluations"],
                            "generating_configuration": e["generating_configuration"], "unchanged_after_generation": True},
                "protocol": {key: protocol[key] for key in ("temperatures", "samples", "max_new_tokens", "batch_prompts", "greedy", "refinement")},
                "generation_attempts": len(rows), "parsed": len(parsed), "distinct": len({tuple(r["sequence"]) for r in parsed}),
                "copies_of_the_prompt": sum(r["hamming_to_prompt"] == 0 for r in parsed), "generation_seconds": seconds, "wall_seconds": time.perf_counter() - started,
                "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
                "oracle": "none: no oracle object exists in this stage", "git": code_state(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "occurrences_file": OCCURRENCES, "occurrences_sha256": sha256(folder / OCCURRENCES), **where})
            made += len(rows)
            print(f"{e['id']} seed {k}: {len(rows):,} attempts, parsed {len(parsed):,}, generation {seconds:.1f} s", flush=True)
        if handle.full_digest() != full:
            raise SystemExit(f"{e['id']}: a parameter of the model changed while it generated; its outputs of this session are not to be used")
        if space is not None:  # the SFT adapter goes back, bit for bit
            placed.__exit__(None, None, None)
            if not space.is_restored() or handle.full_digest() != anchor["full_digest"]:
                raise SystemExit(f"{e['id']}: the SFT adapter was not restored after the mean generated; its outputs of this session are not to be used")
        del handle
    print(f"{made:,} attempts generated" if made else "nothing was generated")
    return 0


# ---------------------------------------------------------------- scoring


def load_generated(out_root: Path, entry: dict, decoding_seed: int, protocol: dict, panel: list[dict]) -> tuple[dict, list[dict]]:
    folder = seed_folder(out_root, entry, decoding_seed)
    record = read_json(folder / GENERATION)
    if sha256(folder / OCCURRENCES) != record["occurrences_sha256"]:
        raise SystemExit(f"the attempts of {entry['id']} seed {decoding_seed} are not the ones its record describes")
    if record["smoke"] or not record["manifest_matches"]:
        raise SystemExit(f"{entry['id']} seed {decoding_seed} was generated on another machine than the manifest's (a smoke run): it is not part of the evaluation")
    if record["panel_sha256"] != entry["panel_sha256"] or record["calls"] != calls_of(protocol, decoding_seed) or record["prompts"] != len(panel) or \
            record["generation_attempts"] != len(panel) * protocol["samples"] * len(protocol["temperatures"]) or record["instance_id"] != entry["instance_id"]:
        raise SystemExit(f"{entry['id']} seed {decoding_seed} was not generated with the registry's protocol on its benchmark's panel")
    if entry.get("source") == "marge_run":  # pinned by the digest the run recorded for the end of the round; the file hash is the one that generated
        if entry.get("pending") or record["adapter"]["digest"] != entry["expected_digest"]:
            raise SystemExit(f"{entry['id']} seed {decoding_seed} was not generated by the adapter the run recorded for the end of round {entry['training_round']}")
        if entry.get("weights_sha256") not in (None, record["adapter"]["weights_sha256"]):
            raise SystemExit(f"{entry['id']}: its decoding seeds were generated by different adapter files")
        entry["weights_sha256"] = record["adapter"]["weights_sha256"]
    if entry.get("source") == "es_run" and (entry.get("pending") or record.get("es_mean", {}).get("z_sha256") != entry["z_sha256"]):
        raise SystemExit(f"{entry['id']} seed {decoding_seed} was not generated by the mean the run recorded for the end of round {entry['training_round']}")
    if entry.get("weights_sha256") is None:
        raise SystemExit(f"{entry['id']}: the registry does not record this adapter yet (python scripts/ehrlich_oos.py registry --write)")
    if record["adapter"]["weights_sha256"] != entry["weights_sha256"]:
        raise SystemExit(f"{entry['id']} seed {decoding_seed} was generated by another adapter than the one that is recorded")
    return record, read_jsonl(folder / OCCURRENCES)


def ledger_identity(registry: dict, entry: dict) -> dict:
    p = registry["evaluation"]
    return {"kind": "panel_evaluation", "registry": registry["name"], "instance": entry["instance"], "instance_id": entry["instance_id"], "panel_sha256": entry["panel_sha256"],
            "infeasible_reward": p["infeasible_reward"], "temperatures": p["temperatures"], "samples": p["samples"], "max_new_tokens": p["max_new_tokens"],
            "initial_dataset": None, "labels_enter_an_optimization_archive": False}


def score(config: dict) -> int:
    from llome_es.benchmarks import load_instance
    from llome_es.oracle import TrackedOracle

    registry, entries = resolve(config)
    protocol, out_root = registry["evaluation"], ROOT / config["out_root"]
    for instance_name, panel_name in dict.fromkeys((e["instance"], e["panel_name"]) for e in entries):  # one ledger per instance and panel
        mine = [e for e in entries if (e["instance"], e["panel_name"]) == (instance_name, panel_name)]
        todo = [(e, k) for e in mine for k in e["decoding_seeds"] if (seed_folder(out_root, e, k) / GENERATION).exists() and not (seed_folder(out_root, e, k) / SCORING).exists()]
        if not todo:
            continue
        panel = load_panel(mine[0])
        instance = load_instance(instance_name)
        if instance.instance_id != mine[0]["instance_id"]:
            raise SystemExit(f"{instance_name} is not the instance the checkpoints name")
        ledger = panel_root(out_root, mine[0]) / LEDGER
        oracle = TrackedOracle(instance, infeasible_reward=protocol["infeasible_reward"], budget=config["oracle"]["budget_per_instance"], ledger_path=ledger,
                               experiment_id=experiment_of(mine[0]), config=ledger_identity(registry, mine[0]), resume=ledger.exists())
        for e, k in todo:
            record, rows = load_generated(out_root, e, k, protocol, panel)
            sequences = sorted({tuple(r["sequence"]) for r in rows if r["parsed"]})
            before, labels = oracle.counters(), {}
            if sequences:
                result = oracle.score(np.array(sequences, dtype=np.int64), context={"phase": "panel_evaluation", "checkpoint": e["id"], "decoding_seed": k})
                for s, ok, raw, reward in zip(sequences, np.asarray(result.feasible, dtype=bool).tolist(), np.asarray(result.raw, dtype=np.float64).tolist(),
                                              np.asarray(result.reward, dtype=np.float64).tolist()):
                    labels[s] = (raw if ok else None, reward)
            folder = seed_folder(out_root, e, k)
            write_jsonl(folder / RECORDS, [{
                "checkpoint": e["id"], "weights_sha256": e["weights_sha256"], "benchmark": e["benchmark"], "instance": instance_name,
                **({} if panel_name == "independent" else {"panel": panel_name}), "prompt_id": r["prompt_id"],
                "input": panel[r["prompt_id"]]["sequence"], "input_fitness": panel[r["prompt_id"]]["fitness"], "temperature": r["temperature"], "decoding_seed": k,
                "torch_seed": r["torch_seed"], "sample": r["sample"], "parsed": r["parsed"], "output": r["sequence"], "text": r["text"],
                "feasible": bool(r["parsed"] and labels[tuple(r["sequence"])][0] is not None), "fitness": labels[tuple(r["sequence"])][0] if r["parsed"] else None,
                "reward": labels[tuple(r["sequence"])][1] if r["parsed"] else protocol["infeasible_reward"], "hamming_to_prompt": r["hamming_to_prompt"]} for r in rows])
            after = oracle.counters()
            write_json(folder / SCORING, {
                "study": config["name"], "checkpoint": e["id"], "decoding_seed": k, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": code_state(),
                "device": "cpu", "model_loaded": False, "records_file": RECORDS, "records_sha256": sha256(folder / RECORDS), "records": len(rows),
                "distinct_parsed_outputs": len(sequences), "new_oracle_evaluations": after["oracle_calls_unique"] - before["oracle_calls_unique"],
                "cache_hits": after["cache_hits"] - before["cache_hits"], "unparsed_outputs_never_scored": sum(not r["parsed"] for r in rows),
                "unparsed_reward": "the infeasible reward, by convention: an unparseable output has no sequence and is not on the ledger",
                "oracle": {"instance_id": instance.instance_id, "experiment_id": oracle.experiment_id, "config_fingerprint": oracle.config_fingerprint,
                           "ledger": ledger.relative_to(ROOT).as_posix(), "ledger_counters_after": after, "labels_enter_an_optimization_archive": False}})
            print(f"{e['id']} seed {k}: {len(sequences):,} distinct outputs, {after['oracle_calls_unique'] - before['oracle_calls_unique']:,} new evaluations "
                  f"({panel_name} ledger of {instance_name}: {after['oracle_calls_unique']:,} unique)", flush=True)
    return 0


# ---------------------------------------------------------------- metrics


def prompt_vectors(records: list[dict], prompts: int) -> dict[str, np.ndarray]:
    """Per prompt, over its outputs in ``records`` (one temperature, one decoding seed): the quantities of ``VECTORS`` and the sums behind the conditional ones."""
    by_prompt: list[list[dict]] = [[] for _ in range(prompts)]
    for r in records:
        by_prompt[r["prompt_id"]].append(r)
    out = {name: np.zeros(prompts) for name in VECTORS + ("gain_sum", "improving", "feasible_change_sum", "feasible", "hamming_sum", "parsed", "improving_hamming_sum")}
    for j, rows in enumerate(by_prompt):
        n = len(rows)
        if not n:
            raise SystemExit("a prompt has no output")
        f_in = rows[0]["input_fitness"]
        gains = sorted((max(0.0, r["fitness"] - f_in) if r["feasible"] else 0.0 for r in rows), reverse=True)
        m = sum(g > 0 for g in gains)
        feasible = [r for r in rows if r["feasible"]]
        parsed = [r for r in rows if r["parsed"]]
        out["positive_improvement"][j] = sum(gains) / n
        out["success_at_1"][j] = m / n
        out["success_at_16"][j] = float(m > 0)  # over all n outputs: n is the protocol's samples per prompt, 16
        out["gain_at_16"][j] = gains[0]
        out["success_at_4"][j] = 1.0 - comb(n - m, 4) / comb(n, 4)
        out["gain_at_4"][j] = sum(g * comb(n - i, 3) for i, g in enumerate(gains, 1)) / comb(n, 4)  # the i-th largest is the best of a 4-subset in C(n - i, 3) of C(n, 4) subsets
        out["signed_change"][j] = sum((r["fitness"] if r["feasible"] else 0.0) - f_in for r in rows) / n
        out["feasible_rate"][j] = len(feasible) / n
        out["parse_rate"][j] = len(parsed) / n
        out["copy_rate"][j] = sum(r["hamming_to_prompt"] == 0 for r in parsed) / n
        out["distinct_feasible_non_copies"][j] = len({tuple(r["output"]) for r in feasible if r["hamming_to_prompt"] > 0})
        out["gain_sum"][j], out["improving"][j] = sum(gains), m
        out["feasible_change_sum"][j], out["feasible"][j] = sum(r["fitness"] - f_in for r in feasible), len(feasible)
        out["hamming_sum"][j], out["parsed"][j] = sum(r["hamming_to_prompt"] for r in parsed), len(parsed)
        out["improving_hamming_sum"][j] = sum(r["hamming_to_prompt"] for r in feasible if r["fitness"] > f_in)
    return out


def cell(vectors: list[dict], keep: np.ndarray, bootstrap: dict) -> dict:
    """The metrics of a set of prompts (``keep``) from the per-prompt vectors of one or more decoding seeds: means over prompts of the seed average, with intervals."""
    from llome_es.sft.evaluation import bootstrap_mean_ci

    ratio = lambda a, b: float(a / b) if b else None  # noqa: E731
    total = lambda name: float(sum(v[name][keep].sum() for v in vectors))  # noqa: E731
    out = {"prompts": int(keep.sum()), "decoding_seeds": len(vectors)}
    for name in VECTORS:
        mean = np.mean([v[name][keep] for v in vectors], axis=0)
        out[name] = {**bootstrap_mean_ci(mean.tolist(), resamples=bootstrap["resamples"], seed=bootstrap["seed"]),
                     "by_decoding_seed": [float(v[name][keep].mean()) for v in vectors]} if keep.any() else None
    out["mean_improvement_given_success"] = ratio(total("gain_sum"), total("improving"))
    out["signed_change_of_feasible_outputs"] = ratio(total("feasible_change_sum"), total("feasible"))
    out["mean_hamming_of_parsed"] = ratio(total("hamming_sum"), total("parsed"))
    out["mean_hamming_of_improving"] = ratio(total("improving_hamming_sum"), total("improving"))
    out["improving_outputs"], out["feasible_outputs"], out["parsed_outputs"] = int(total("improving")), int(total("feasible")), int(total("parsed"))
    return out


def strata(panel: list[dict], minimum: int) -> dict[str, np.ndarray]:
    """Prompts by input fitness: a value held by at least ``minimum`` prompts is a stratum of its own, the others are pooled."""
    fitness = np.array([r["fitness"] for r in panel])
    out, rest = {"all": np.ones(len(panel), dtype=bool)}, np.zeros(len(panel), dtype=bool)
    for value in sorted(set(fitness.tolist())):
        mask = fitness == value
        if mask.sum() >= minimum:
            out[f"input fitness {value:g}"] = mask
        else:
            rest |= mask
    if rest.any():
        out[f"input fitness: the other values ({', '.join(f'{v:g}' for v in sorted(set(fitness[rest].tolist())))})"] = rest
    return out


def summarize(config: dict) -> dict:
    from llome_es.sft.screening import paired_difference

    registry, entries = resolve(config)
    protocol, out_root = registry["evaluation"], ROOT / config["out_root"]
    modes = [f"T{t:g}" for t in protocol["temperatures"]]
    checkpoints, vectors = {}, {}
    for e in entries:
        panel = load_panel(e)
        groups = strata(panel, protocol["min_prompts_per_stratum"])
        per_seed, costs, digests = {}, [], set()
        for k in e["decoding_seeds"]:
            folder = seed_folder(out_root, e, k)
            if not (folder / SCORING).exists():
                raise SystemExit(f"{e['id']} seed {k} is not scored yet")
            scoring = read_json(folder / SCORING)
            if sha256(folder / RECORDS) != scoring["records_sha256"]:
                raise SystemExit(f"the records of {e['id']} seed {k} are not the ones their scoring describes")
            rows, generation = read_jsonl(folder / RECORDS), read_json(folder / GENERATION)
            if e.get("source") == "marge_run":
                if e.get("pending") or generation["adapter"]["digest"] != e["expected_digest"]:
                    raise SystemExit(f"{e['id']} seed {k} was not generated by the adapter the run recorded for the end of round {e['training_round']}")
                e["weights_sha256"] = generation["adapter"]["weights_sha256"]
            if e.get("source") == "es_run" and (e.get("pending") or generation.get("es_mean", {}).get("z_sha256") != e["z_sha256"]):
                raise SystemExit(f"{e['id']} seed {k} was not generated by the mean the run recorded for the end of round {e['training_round']}")
            if generation["adapter"]["weights_sha256"] != e["weights_sha256"] or generation["panel_sha256"] != e["panel_sha256"]:
                raise SystemExit(f"{e['id']} seed {k} is not of the adapter and the panel its entry names")
            digests.add(generation["adapter"].get("digest"))
            per_seed[k] = {m: prompt_vectors([r for r in rows if f"T{r['temperature']:g}" == m], len(panel)) for m in modes}
            costs.append({"decoding_seed": k, "generation_attempts": generation["generation_attempts"], "generation_seconds": generation["generation_seconds"],
                          "new_oracle_evaluations": scoring["new_oracle_evaluations"], "cache_hits": scoring["cache_hits"], "distinct_parsed_outputs": scoring["distinct_parsed_outputs"]})
        vectors[e["id"]] = per_seed
        cells = {}
        for m in modes + ["both temperatures"]:
            sets = [per_seed[k][m] for k in e["decoding_seeds"]] if m in modes else \
                [{name: np.mean([per_seed[k][t][name] for t in modes], axis=0) if name in VECTORS else np.sum([per_seed[k][t][name] for t in modes], axis=0)
                  for name in per_seed[k][modes[0]]} for k in e["decoding_seeds"]]
            cells[m] = {g: cell(sets, mask, protocol["bootstrap"]) for g, mask in groups.items()}
        checkpoints[e["id"]] = {"benchmark": e["benchmark"], "instance": e["instance"], "method": e["method"], "weights_sha256": e["weights_sha256"],
                                "panel": e["panel_name"], "panel_sha256": e["panel_sha256"], "adapter_digest": sorted(digests)[0] if len(digests) == 1 else sorted(digests),
                                **({"run": e["run"], "rounds_that_trained": e["rounds_that_trained"]} if e.get("source") == "marge_run" else {}),
                                **({"run": e["run"], "es_mean_z_sha256": e["z_sha256"], "built_from_sft_adapter": e["weights_sha256"]} if e.get("source") == "es_run" else {}),
                                "training_round": e["training_round"], "optimization_oracle_evaluations": e["optimization_oracle_evaluations"],
                                "decoding_seeds": e["decoding_seeds"], "prompts": len(panel), "panel_fitness": {"mean": float(np.mean([r["fitness"] for r in panel])),
                                                                                                             "max": float(max(r["fitness"] for r in panel))},
                                "cost": {"by_decoding_seed": costs, "generation_attempts": sum(c["generation_attempts"] for c in costs),
                                         "generation_seconds": sum(c["generation_seconds"] for c in costs), "new_oracle_evaluations": sum(c["new_oracle_evaluations"] for c in costs)},
                                "metrics": cells}
    comparisons = []
    by_id = {e["id"]: e for e in entries}
    for a, b in config["comparisons"]:
        if (by_id[a]["instance"], by_id[a]["panel_name"]) != (by_id[b]["instance"], by_id[b]["panel_name"]):
            raise SystemExit(f"{a} and {b} are not on one panel of one benchmark: prompts are paired within a panel only")
        common = [k for k in by_id[a]["decoding_seeds"] if k in by_id[b]["decoding_seeds"]]
        rows = {}
        for m in modes:
            rows[m] = {name: paired_difference(np.mean([vectors[a][k][m][name] for k in common], axis=0).tolist(), np.mean([vectors[b][k][m][name] for k in common], axis=0).tolist(),
                                               resamples=protocol["bootstrap"]["resamples"], seed=protocol["bootstrap"]["seed"]) for name in VECTORS}
        comparisons.append({"a": a, "b": b, "panel": by_id[a]["panel_name"], "benchmark": by_id[a]["benchmark"], "decoding_seeds": common, "difference": "a minus b, per prompt, on the same decoding seeds", "by_temperature": rows})
    return {"study": config["name"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": code_state(), "registry": config["registry"],
            "protocol": {k: protocol[k] for k in ("temperatures", "samples", "decoding_seeds", "prompts", "min_prompts_per_stratum", "bootstrap", "infeasible_reward")},
            "panels": {"independent": "the benchmark's held-out prompts", "archive": "the seeds of round 1 of the benchmark's optimization runs: GA-archive sequences, not held out from "
                                                                                    "the SFT training data; an in-distribution diagnostic, reported apart from the independent panel",
                       **{e["panel_name"]: e.get("panel_description") for e in entries if e["panel_name"] not in PANELS}},
            "definitions": __doc__.split("**Metrics**")[1].strip(), "checkpoints": checkpoints, "comparisons": comparisons}


def render(s: dict) -> str:
    num = lambda c, d=5: "-" if c is None else f"{c['mean']:.{d}f} [{c['low']:.{d}f}, {c['high']:.{d}f}]"  # noqa: E731
    val = lambda v, d=5: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"# Panel evaluation: {s['study']}", "", f"Protocol: temperatures {s['protocol']['temperatures']}, {s['protocol']['samples']} samples per prompt and temperature, "
             "decoding seeds and prompts as listed per checkpoint. Means over prompts of the average over decoding seeds; brackets are 95% bootstrap "
             "intervals over prompts. Direct generation, no refinement. Definitions are in `summary.json`.", ""]
    if any(c.get("panel", "independent") == "archive" for c in s["checkpoints"].values()):
        lines += ["Two panels per benchmark, reported apart: the **independent** panel (held-out prompts) and the **archive** panel (`@archive`: the seeds of round 1 of the "
                  "benchmark's optimization runs; GA-archive sequences that are not held out from the SFT training data, an in-distribution diagnostic).", ""]
    for name in sorted({c.get("panel", "independent") for c in s["checkpoints"].values()} - set(PANELS)):  # a panel the configuration named itself
        lines += [f"The **{name}** panel (`@{name}`): {s['panels'].get(name) or 'named by the configuration'}", ""]
    for name, c in s["checkpoints"].items():
        lines += [f"## {name} ({c['benchmark']}, {c['instance']}, {c['method']}, round {c['training_round']}, {c.get('panel', 'independent')} panel of {c['prompts']} prompts)", "",
                  f"Adapter `{c['weights_sha256']}`; decoding seeds {c['decoding_seeds']}; panel fitness mean {c['panel_fitness']['mean']:.5f}, max {c['panel_fitness']['max']:.5f}. "
                  f"Cost: {c['cost']['generation_attempts']:,} attempts, {c['cost']['generation_seconds']:.1f} s of generation, {c['cost']['new_oracle_evaluations']:,} new evaluations "
                  "on the evaluation ledger.", "", "| Quantity | " + " | ".join(c["metrics"]) + " |", "|---|" + "---|" * len(c["metrics"])]
        for q in VECTORS:
            lines.append(f"| {TITLES[q]} | " + " | ".join(num(c["metrics"][m]["all"][q], 3 if q.endswith("non_copies") else 5) for m in c["metrics"]) + " |")
        for q, title in (("mean_improvement_given_success", "Mean improvement given success"), ("signed_change_of_feasible_outputs", "Signed change of feasible outputs"),
                         ("mean_hamming_of_parsed", "Hamming distance of parsed outputs"), ("mean_hamming_of_improving", "Hamming distance of improving outputs")):
            lines.append(f"| {title} | " + " | ".join(val(c["metrics"][m]["all"][q], 3 if "hamming" in q else 5) for m in c["metrics"]) + " |")
        lines += ["", "By input fitness (both temperatures):", "", "| Stratum | Prompts | Mean positive improvement | Success@16 | Gain@16 | Feasible | Copies |", "|---|---|---|---|---|---|---|"]
        for g, m in c["metrics"]["both temperatures"].items():
            lines.append(f"| {g} | {m['prompts']} | {num(m['positive_improvement'])} | {num(m['success_at_16'], 3)} | {num(m['gain_at_16'])} | {num(m['feasible_rate'], 3)} | {num(m['copy_rate'], 3)} |")
        lines.append("")
    for c in s["comparisons"]:
        lines += [f"## {c['a']} minus {c['b']} (paired by prompt on the {c.get('panel', 'independent')} panel, decoding seeds {c['decoding_seeds']})", "", "| Quantity | " + " | ".join(c["by_temperature"]) + " |",
                  "|---|" + "---|" * len(c["by_temperature"])]
        for q in VECTORS:
            lines.append(f"| {TITLES[q]} | " + " | ".join(f"{d[q]['mean']:+.5f} [{d[q]['low']:+.5f}, {d[q]['high']:+.5f}]" for d in c["by_temperature"].values()) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--smoke", action="store_true", help="allow another machine than the manifest's; such outputs are marked and never scored")
    p.add_argument("--smoke-prompts", type=int)
    p.add_argument("--checkpoint-root", type=Path, metavar="DIR", help="generate: the repository checkout that holds checkpoints/ (default: this one); an adapter is verified by its pinned hash")
    args = p.parse_args(argv)
    config = load_config(args.config)
    if args.stage == "check":
        return check(config)
    if args.stage == "generate":
        return generate(config, smoke=args.smoke, smoke_prompts=args.smoke_prompts, checkpoint_root=args.checkpoint_root.resolve() if args.checkpoint_root else None)
    if args.stage == "score":
        return score(config)
    summary = summarize(config)
    folder = ROOT / config["out_root"] / "summaries" / config["name"]
    write_json(folder / "summary.json", summary)
    (folder / "report.md").write_text(render(summary) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {folder.relative_to(ROOT).as_posix()}/summary.json and report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
