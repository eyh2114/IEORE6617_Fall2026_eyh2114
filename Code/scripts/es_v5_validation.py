#!/usr/bin/env python
"""M4D-V5: the fixed validation panels and the evaluation of the saved means on them. Separate from the optimization runs.

    python scripts/es_v5_validation.py --panels configs/es/m4d_v5_validation_panels.json freeze          # CPU, once: writes the two panels and the list of held-back sequences
    python scripts/es_v5_validation.py --panels configs/es/m4d_v5_validation_panels.json check-panels    # CPU: the frozen files against their rule (and their sources, where this machine has them)
    python scripts/es_v5_validation.py --config configs/es/m4d_v5_validation.json check                  # CPU: configuration, panels, schedule, seeds; the arms' folders if they exist
    python scripts/es_v5_validation.py --config CONFIG evaluate --out-dir results/es/<folder> [--resume] [--stop-after-units N] [--soft-deadline EPOCH | --time-limit-minutes M]   # GPU
    python scripts/es_v5_validation.py --config CONFIG summary --out-dir results/es/<folder>             # CPU: validation.json and report.md from the stored observations
    python scripts/es_v5_validation.py compare results/es/<run> results/es/<the same run, interrupted and resumed>

**The panels.** Two fixed panels of 128 prompts each, the same for every arm
and every round: V-E, feasible sequences of the GA archive; V-M, feasible
sequences that arm A of M4D-V3 had found before its round 3 and that are not in
the GA archive. Each is a fitness-stratified uniform draw (in proportion to the
fitness tiers of its population) under a seed of this study. Never drawn: the
development, confirmatory and fixed ES training prompts, and the confirmation
panels of M4D-V4B, which stay unused. Within a fitness tier the draw takes
sequences that were in no panel of M4D-V4A or V4B first, then those of their
training panels, then those of their held-out evaluation panels; what overlap
remains is recorded. Nothing about a reward, a gradient or a result of an
earlier experiment enters the draw. ``freeze`` writes ``panels.json`` (for
this script) and ``exclusions.json`` (the 256 sequences without labels: the
only file of this study an optimization run reads) under ``data/es/``.

**The evaluation.** After the arms are finished, their saved means are read
from ``checkpoint/rounds.json`` (the coordinates only) and evaluated with the
initial SFT mean on both panels at every temperature of the configuration, in
decoding replicates under seeds that are the same for every arm and
checkpoint and belong to no optimization stream (*monitoring*). The initial
mean and the final means are evaluated once more under fresh seeds
(*endpoint*). Every evaluation goes through
``llome_es.es.evaluator.evaluate_model`` on a ledger of its own
(``<folder>/ledger.jsonl``); a mean is put in the model with the search space's
``candidate(z)`` and the SFT adapter is back when the block ends. Two
checkpoints with identical coordinates are generated once and counted twice
(nominal against physical attempts).

Nothing here is an input of an optimization run: the runner reads
``exclusions.json`` and nothing else of this study, and this script writes
only into its own folder. The panels are held out from the updates of this
experiment; they are not unseen by the SFT model, whose training data came
from the same GA archive.

One unit of work is one generation call: a block of 64 prompts of one panel
under one mean, temperature and decoding replicate. Sessions, the soft time
limit (exit code 75) and the reconciliation of attempts and oracle submissions
are those of the runner (``llome_es.es.session_journal``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import es_v4b_math as vb  # noqa: E402  (the proportional allocation of the fitness-stratified panels of M4D-V4B)
from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from iterative_es import GA_ROOT, SELECTED, verify_checkpoint  # noqa: E402
from run_marge import deterministic, InputAudit, manifest_mismatches, same_configuration, session_git  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

from llome_es.es.session_journal import JOURNAL, RESERVE, ResourceSampler, SessionJournal, SoftStop, aborted_record, left_behind, read_units, reconcile  # noqa: E402
from llome_es.es.iterative_effective import SPACES  # noqa: E402
from llome_es.es.iterative_v2 import Stopped  # noqa: E402

STAGES = ("freeze", "check-panels", "check", "evaluate", "summary", "compare")
PANELS = ("V-E", "V-M")
STREAMS = ("panel", "panel_order", "monitor", "endpoint", "analysis")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
CLASSES = ("protected", "reserved", "evaluation", "training")  # of the earlier prompt sets a panel is drawn around
RANK = {"none": 0, "training": 1, "evaluation": 2}  # the order in which a fitness tier is filled
PANEL_FILE, EXCLUSION_FILE = "panels.json", "exclusions.json"
RESULT, LEDGER, EVALS = "validation.json", "ledger.jsonl", "evals.jsonl"
NAME = "m4d-v5-validation"
ENV_DEADLINE = "LLOME_SOFT_DEADLINE_EPOCH"
SOFT_STOP_EXIT = 75
PANEL_VERSION = 1


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, indent=1, allow_nan=False) + "\n")


def _key(s) -> tuple:
    return tuple(int(v) for v in s)


def seed_of(seed: Mapping[str, Any], stream: str, *key: int) -> int:
    return int(np.random.SeedSequence(entropy=seed["master"], spawn_key=(seed["streams"].index(stream), *key)).generate_state(1)[0])


# ---------------------------------------------------------------- the frozen panels


def sequences_at(root: Path, entry: Mapping[str, Any]) -> set[tuple]:
    """The sequences of one earlier prompt set: a JSON file and the path to a list of sequences, or a JSONL file of records with a ``sequence``. Verified by hash."""
    path = root / entry["file"]
    if sha256(path) != entry["sha256"]:
        raise SystemExit(f"{entry['file']} is not the file the panel rule pins")
    if entry.get("jsonl"):
        return {_key(r["sequence"]) for r in read_jsonl(path)}
    node = read_json(path)
    for name in entry["path"]:
        node = node[name]
    return {_key(s) for s in node}


def tiered_draw(members: Mapping[tuple, float], rank: Mapping[tuple, int], n: int, seed: int, reference: Mapping[tuple, float]) -> tuple[list[tuple], dict[str, Any]]:
    """``n`` of ``members`` (sequence -> fitness), stratified by exact fitness in proportion to ``reference``; within a tier, the lowest ``rank`` first.

    The slots of a tier are its proportional share (``es_v4b_math.proportional_allocation``:
    capped by what the tier has, the remainder to the tier furthest below its
    share). A tier is filled uniformly without replacement from its members
    of rank 0, then of rank 1, and so on. Tiers ascending, one generator; the
    members are sorted first, so the draw depends on the sets and the seed only.
    """
    tiers = sorted(set(reference.values()) | set(members.values()))
    groups = {t: sorted(s for s, f in members.items() if f == t) for t in tiers}
    ref_counts = [sum(1 for f in reference.values() if f == t) for t in tiers]
    allocation = vb.proportional_allocation(ref_counts, [len(groups[t]) for t in tiers], n)
    rng = np.random.default_rng(seed)
    chosen: list[tuple] = []
    by_rank = {level: 0 for level in sorted(set(RANK.values()))}
    for t, slots in zip(tiers, allocation):
        left = slots
        for level in by_rank:
            pool = [s for s in groups[t] if rank[s] == level]
            take = min(left, len(pool))
            if take:
                chosen += [pool[int(i)] for i in rng.choice(len(pool), size=take, replace=False)]
                by_rank[level] += take
            left -= take
    total = sum(ref_counts)
    return chosen, {"tiers": [float(t) for t in tiers], "reference": ref_counts, "available": [len(groups[t]) for t in tiers], "share": [n * r / total for r in ref_counts],
                    "realized": allocation, "drawn_by_rank": {name: by_rank[level] for name, level in RANK.items()}, "seed": int(seed)}


def panel_sources(spec: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """The pinned files a panel rule names, verified by hash. Read-only."""
    src = spec["sources"]
    ga_path = GA_ROOT / src["ga_run"] / "sequences.jsonl"
    if sha256(ga_path) != src["ga_sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    v3 = src["v3_arm_a"]
    folder = root / v3["folder"]
    if read_json(folder / "run.json")["config_sha256"] != v3["config_sha256"]:
        raise SystemExit(f"{v3['folder']} was not made with the configuration the panel rule pins")
    for name, digest in v3["files"].items():
        if not (folder / name).exists():
            raise SystemExit(f"{v3['folder']}/{name} is missing (the run's large files are not in git)")
        if sha256(folder / name) != digest:
            raise SystemExit(f"{v3['folder']}/{name} is not the file the panel rule pins")
    return {"ga": read_jsonl(ga_path), "archive": read_jsonl(folder / "archive.jsonl"),
            "earlier": {entry["label"]: sequences_at(root, entry) for entry in src["earlier_prompt_sets"]}}


def sources_available(spec: Mapping[str, Any], root: Path = ROOT) -> bool:
    v3 = spec["sources"]["v3_arm_a"]
    return all((root / v3["folder"] / name).exists() for name in v3["files"]) and all((root / e["file"]).exists() for e in spec["sources"]["earlier_prompt_sets"])


def build_panels(spec: Mapping[str, Any], src: Mapping[str, Any]) -> tuple[dict, dict]:
    """The two panels and the list of held-back sequences: a function of the rule and of the pinned files only (no clock, no machine)."""
    from llome_es.es.iterative import prompt_records, prompts_digest
    from llome_es.es.provenance import sequence_id

    n, seed = spec["prompts_per_panel"], spec["seed"]
    entries = {e["label"]: e for e in spec["sources"]["earlier_prompt_sets"]}
    if any(e["class"] not in CLASSES for e in entries.values()):
        raise SystemExit(f"an earlier prompt set is one of {CLASSES}")
    never = set().union(*(src["earlier"][label] for label, e in entries.items() if e["class"] in ("protected", "reserved")))
    in_class = {name: set().union(set(), *(src["earlier"][label] for label, e in entries.items() if e["class"] == name)) for name in ("training", "evaluation")}

    def rank_of(x):
        return RANK["evaluation"] if x in in_class["evaluation"] else RANK["training"] if x in in_class["training"] else RANK["none"]

    ga = {_key(r["sequence"]): r for r in src["ga"]}
    ga_feasible = {x: float(r["raw_score"]) for x, r in ga.items() if r["feasible"]}
    before = spec["sources"]["v3_arm_a"]["before_round"]
    snapshot = {_key(r["sequence"]): r for r in src["archive"] if r["first_round"] < before}
    later = {x: float(r["fitness"]) for x, r in snapshot.items() if r["feasible"] and x not in ga}
    if any(x not in snapshot or (float(snapshot[x]["fitness"]) if snapshot[x]["feasible"] else None) != f for x, f in ga_feasible.items()):
        raise SystemExit("the archive snapshot does not hold the GA archive with its labels: it is not the archive the run held")
    populations = {"V-E": ga_feasible, "V-M": later}
    describe = {
        "V-E": lambda x: {"origin": "initial_ga", "first_round": 0, "first_source": "initial_ga"},
        "V-M": lambda x: {"origin": snapshot[x]["origin"], "first_round": snapshot[x]["first_round"], "first_source": snapshot[x]["first_source"], "first_phase": snapshot[x]["first_phase"]},
    }
    panels: dict[str, Any] = {}
    taken: set[tuple] = set()
    for p, name in enumerate(PANELS):
        population = populations[name]
        members = {x: f for x, f in population.items() if x not in never and x not in taken}
        rank = {x: rank_of(x) for x in members}
        drawn, info = tiered_draw(members, rank, n, seed_of(seed, "panel", p), population)
        order = np.random.default_rng(seed_of(seed, "panel_order", p)).permutation(len(drawn))  # the frozen order carries no structure: a block is not a fitness tier
        chosen = [drawn[int(i)] for i in order]
        if len(chosen) != n or len(set(chosen)) != n or set(chosen) & never or set(chosen) & taken:
            raise SystemExit(f"panel {name} is not {n} distinct prompts outside the protected and reserved ones")
        taken |= set(chosen)
        fitness = [population[x] for x in chosen]
        meta = [{"position": i, "id": sequence_id(x), "fitness": population[x], **describe[name](x),
                 "in_earlier_prompt_sets": sorted(label for label, e in entries.items() if x in src["earlier"][label])} for i, x in enumerate(chosen)]
        panels[name] = {
            "sequences": [list(x) for x in chosen], "fitness": fitness, "prompts_sha256": prompts_digest(prompt_records(chosen, dict(zip(chosen, fitness)))), "meta": meta,
            "population": {"sequences": len(population), "eligible": len(members), "removed_as_protected_or_reserved": sum(x in never for x in population),
                           "eligible_by_rank": {label: sum(rank[x] == level for x in members) for label, level in RANK.items()}},
            "draw": info, "fitness_distribution": vb.fitness_distribution(fitness), "population_fitness_distribution": vb.fitness_distribution(list(population.values())),
            "overlap_with_earlier_prompt_sets": {label: sum(x in src["earlier"][label] for x in chosen) for label in entries},
        }
    document = {
        "study": spec["name"], "version": PANEL_VERSION, "prompts_per_panel": n, "seed": {"master": seed["master"], "streams": seed["streams"], "rule": SEED_RULE},
        "sources": {"ga_run": spec["sources"]["ga_run"], "ga_sequences_sha256": spec["sources"]["ga_sequences_sha256"], "v3_arm_a": spec["sources"]["v3_arm_a"],
                    "earlier_prompt_sets": [{k: e[k] for k in ("label", "class", "file", "sha256")} | {"sequences": len(src["earlier"][e["label"]])}
                                            for e in spec["sources"]["earlier_prompt_sets"]]},
        "rule": spec["rule"], "panels": panels,
        "note": "fixed held-out monitoring panels for the updates of M4D-V5; not unseen by the SFT model. The sequences of V-M come from a finished run and are used to define "
                "this panel only: no label, sequence or provenance of that run enters an optimization archive.",
    }
    exclusions = {"what": "the sequences of the fixed validation panels of M4D-V5, in sorted order and without labels, panel names or provenance: an optimization run never takes "
                          "one as a training prompt, an elite seed or an eligibility neighbour",
                  "sequences": sorted(list(x) for x in taken)}
    return document, exclusions


def panel_folder(spec: Mapping[str, Any], root: Path = ROOT) -> Path:
    return root / spec["folder"]


def freeze(spec: Mapping[str, Any], root: Path = ROOT) -> int:
    folder = panel_folder(spec, root)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{spec['folder']} exists; the panels are written once")
    document, exclusions = build_panels(spec, panel_sources(spec, root))
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / PANEL_FILE, document)
    write_json(folder / EXCLUSION_FILE, exclusions)
    for name in (PANEL_FILE, EXCLUSION_FILE):
        print(f"wrote {spec['folder']}/{name}: sha256 {sha256(folder / name)}")
    return 0


def check_panels(spec: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """The frozen files against the rule: sizes, disjointness, what must never be in them; rebuilt from the sources where this machine has them."""
    folder = panel_folder(spec, root)
    document, exclusions = read_json(folder / PANEL_FILE), read_json(folder / EXCLUSION_FILE)
    sets = {name: [_key(x) for x in document["panels"][name]["sequences"]] for name in PANELS}
    union = set().union(*map(set, sets.values()))
    out = {"panels_sha256": sha256(folder / PANEL_FILE), "exclusions_sha256": sha256(folder / EXCLUSION_FILE),
           "every_panel_has_its_size_without_duplicates": all(len(v) == len(set(v)) == spec["prompts_per_panel"] for v in sets.values()),
           "panels_are_disjoint": len(union) == sum(len(v) for v in sets.values()),
           "exclusions_are_the_panels_sequences": sorted(union) == [_key(x) for x in exclusions["sequences"]] and set(exclusions) == {"what", "sequences"},
           "fitness_distribution": {name: document["panels"][name]["fitness_distribution"] for name in PANELS},
           "overlap_with_earlier_prompt_sets": {name: document["panels"][name]["overlap_with_earlier_prompt_sets"] for name in PANELS},
           "drawn_by_rank": {name: document["panels"][name]["draw"]["drawn_by_rank"] for name in PANELS}}
    for entry in spec["sources"]["earlier_prompt_sets"]:
        if entry["class"] in ("protected", "reserved") and (root / entry["file"]).exists():
            out[f"none_of_{entry['label']}"] = not union & sequences_at(root, entry)
    out["sources_on_this_machine"] = sources_available(spec, root)
    if out["sources_on_this_machine"]:
        rebuilt = build_panels(spec, panel_sources(spec, root))
        out["rebuilt_from_the_sources_identical"] = rebuilt[0] == document and rebuilt[1] == exclusions
    return out


def load_panels(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, list[dict]]:
    """The prompt records of the two frozen panels, in their frozen order, verified by hash."""
    from llome_es.es.iterative import prompt_records

    spec = config["panels"]
    if sha256(root / spec["file"]) != spec["sha256"] or sha256(root / spec["exclusions_file"]) != spec["exclusions_sha256"]:
        raise SystemExit("the validation panels are not the files the configuration pins")
    document = read_json(root / spec["file"])
    out = {}
    for name in PANELS:
        block = document["panels"][name]
        sequences = [_key(x) for x in block["sequences"]]
        out[name] = prompt_records(sequences, dict(zip(sequences, block["fitness"])))
    return out


# ---------------------------------------------------------------- the schedule


def decoding_seed(config: Mapping[str, Any], stage: str, panel: int, temperature: int, replicate: int, chunk: int) -> int:
    """The decoding seed of one unit. Neither the arm, the round nor the mean enters: every checkpoint is decoded under the same random numbers."""
    return seed_of(config["seed"], stage_stream(config, stage), panel, temperature, replicate, chunk)


def stage_stream(config: Mapping[str, Any], stage: str) -> str:
    """The seed stream a stage draws from: its own name, unless ``seed.endpoint_stream`` names a later stream for the endpoint (an evaluation that shares the monitoring
    seeds of an earlier one and needs fresh endpoint seeds of its own; M4D-V6)."""
    return config["seed"].get("endpoint_stream", "endpoint") if stage == "endpoint" else stage


def arm_spaces(config: Mapping[str, Any]) -> "dict[str, str] | None":
    """The search space of every arm's means, for an evaluation of arms in different spaces (``parameterization.name`` is ``by_arm``; iterative ProductSVD). ``None`` for
    an evaluation of rank-scaling arms, which is every configuration without it: its policies, ledger identity and records are those it always had."""
    par = config["parameterization"]
    return dict(par["arms"]) if par.get("name") == "by_arm" else None


def external_policies(config: Mapping[str, Any]) -> list[dict]:
    """Saved LoRA adapters evaluated beside the arms' means (read-only checkpoints of another optimizer; M4D-V6, section 11). Empty for a configuration without the block."""
    return list(config.get("external_policies", {}).get("policies", []))


def adapter_digest(model) -> str:
    """SHA-256 of the names and values of the adapter's tensors: what ``marge.reference.trainable_digest`` gives for a model whose LoRA matrices are its trainable tensors."""
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if "lora_" in name:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@contextlib.contextmanager
def external_adapter(model, space, policy: Mapping[str, Any], root: Path = ROOT):
    """A saved adapter in the model for the length of the block; the SFT adapter is written back when it ends, whatever happens. The adapter in place must have the
    digest the run that trained it recorded."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    try:
        result = set_peft_model_state_dict(model, load_file(str(root / policy["adapter"] / "adapter_model.safetensors")))
        if getattr(result, "unexpected_keys", None):
            raise RuntimeError(f"{policy['adapter']} has tensors this model does not: {result.unexpected_keys[:3]}")
        model.eval()
        if adapter_digest(model) != policy["adapter_digest"]:
            raise RuntimeError(f"{policy['adapter']} in the model is not the adapter its run recorded ({policy['adapter_digest'][:12]})")
        yield
    finally:
        with torch.no_grad():
            for name, parameter in space.params.items():
                parameter.copy_(space.reference[name])


def seed_schedule(config: Mapping[str, Any]) -> dict[tuple, int]:
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    out = {}
    for stage, replicates in (("monitor", ev["replicates"]), ("endpoint", ev["endpoint_replicates"])):
        for p in range(len(PANELS)):
            for k in range(len(ev["temperatures"])):
                for r in range(replicates):
                    for c in range(chunks):
                        out[(stage, p, k, r, c)] = decoding_seed(config, stage, p, k, r, c)
    return out


def scheduled_attempts(config: Mapping[str, Any]) -> dict[str, int]:
    ev, arms, rounds = config["evaluation"], len(config["arms"]), config["rounds"]
    per_replicate = len(PANELS) * config["panels"]["prompts_per_panel"] * len(ev["temperatures"]) * ev["candidates_per_prompt"]
    external = external_policies(config)
    checkpoints, final = 1 + arms * rounds + len(external), 1 + arms + sum(1 for e in external if e["round"] == rounds)
    monitoring, endpoint = checkpoints * per_replicate * ev["replicates"], final * per_replicate * ev["endpoint_replicates"]
    return {"per_checkpoint": per_replicate * ev["replicates"], "monitoring_checkpoints": checkpoints, "monitoring": monitoring,
            "endpoint_policies": final, "per_endpoint_policy": per_replicate * ev["endpoint_replicates"], "endpoint": endpoint, "total": monitoring + endpoint}


def load_means(config: Mapping[str, Any], root: Path = ROOT) -> tuple[list[dict], dict[str, str]]:
    """The saved means of the arms: the coordinates after every round, from ``checkpoint/rounds.json``. Returns the policies in order and the hashes of the files read."""
    import torch

    from llome_es.es.iterative_v2 import vector_sha256

    dimension, rounds = config["parameterization"]["dim"], config["rounds"]
    spaces = arm_spaces(config)
    zero = [0.0] * dimension
    policies = [{"policy": "SFT", "arm": None, "round": 0, "z": zero, "z_sha256": vector_sha256(torch.tensor(zero, dtype=torch.float64))}]
    files: dict[str, str] = {}
    for label, arm in config["arms"].items():
        folder = root / arm["folder"]
        for name in ("run.json", "checkpoint/rounds.json"):
            if not (folder / name).exists():
                raise SystemExit(f"{arm['folder']}/{name} does not exist: the arms are evaluated after they are finished")
            files[f"{arm['folder']}/{name}"] = sha256(folder / name)
        state = read_json(folder / "run.json")
        if state["config_sha256"] != arm["config_sha256"] or state["label"] != label:
            raise SystemExit(f"{arm['folder']} is not arm {label} made with the configuration this evaluation pins")
        saved = read_json(folder / "checkpoint" / "rounds.json")
        if [r["round"] for r in saved] != list(range(1, rounds + 1)):
            raise SystemExit(f"{arm['folder']} does not hold the {rounds} committed rounds: an arm is evaluated when it is finished")
        for r in saved:
            z = [float(v) for v in r["z"]]
            if len(z) != dimension or vector_sha256(torch.tensor(z, dtype=torch.float64)) != r["z_sha256"]:
                raise SystemExit(f"{arm['folder']}: the mean saved after round {r['round']} does not have its recorded hash")
            policies.append({"policy": f"{label}:{r['round']}", "arm": label, "round": r["round"], "z": z, "z_sha256": r["z_sha256"],
                             **({"space": spaces[label]} if spaces is not None else {})})
    if spaces is not None:  # a mean is generated once per coordinate vector: two arms in different spaces may share one only at zero, which is the SFT adapter in every space
        seen: dict[str, str] = {}
        for p in policies[1:]:
            if any(p["z"]) and seen.setdefault(p["z_sha256"], p["space"]) != p["space"]:
                raise SystemExit(f"{p['policy']} has the coordinates of a mean of another search space: the two are different adapters and cannot share an evaluation")
    for e in external_policies(config):  # after the arms: their units are made last
        weights = root / e["adapter"] / "adapter_model.safetensors"
        if not weights.exists() or sha256(weights) != e["file_sha256"]:
            raise SystemExit(f"{e['adapter']} does not hold the adapter file this evaluation pins")
        files[f"{e['adapter']}/adapter_model.safetensors"] = e["file_sha256"]
        policies.append({"policy": e["policy"], "arm": e["arm"], "round": e["round"], "z": None, "z_sha256": e["file_sha256"], "adapter": e["adapter"],
                         "adapter_digest": e["adapter_digest"]})
    return policies, files


def unit_plan(config: Mapping[str, Any], policies: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Every unit of work in order. A mean is generated once per stage however many checkpoints hold it; ``policies`` names all of them."""
    ev = config["evaluation"]
    chunks = config["panels"]["prompts_per_panel"] // ev["chunk"]
    final = config["rounds"]
    plan = []
    for stage, replicates, wanted in (("monitor", ev["replicates"], policies), ("endpoint", ev["endpoint_replicates"], [p for p in policies if p["round"] in (0, final)])):
        distinct: dict[str, list[str]] = {}
        for p in wanted:
            distinct.setdefault(p["z_sha256"], []).append(p["policy"])
        for digest, names in distinct.items():
            for p, panel in enumerate(PANELS):
                for k, temperature in enumerate(ev["temperatures"]):
                    for r in range(replicates):
                        for c in range(chunks):
                            plan.append({"unit": f"{stage}-{digest}-p{p}-t{k}-r{r}-c{c}", "stage": stage, "z_sha256": digest, "policies": names, "panel": panel, "panel_index": p,
                                         "temperature": temperature, "temperature_index": k, "replicate": r, "chunk": c, "decoding_seed": decoding_seed(config, stage, p, k, r, c),
                                         "attempts": ev["chunk"] * ev["candidates_per_prompt"]})
    return plan


# ---------------------------------------------------------------- verification


def arm_settings(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    from llome_es.es.iterative_effective import settings_from_config
    from llome_es.es.iterative_adaptive import DISTRIBUTION as DIAGONAL
    from llome_es.es.iterative_m6 import settings_class
    from llome_es.es.iterative_v5 import V5Settings

    out = {}
    spaces = arm_spaces(config)
    # ``arm_rounds``, if given: the horizon the arms were configured with, for an evaluation of arms that were stopped for a review before it (M6: ten-round arms after
    # round 5). The evaluation still needs exactly ``rounds`` committed rounds in every arm's folder. Without the key an arm has the evaluation's own horizon, as before.
    horizon = config.get("arm_rounds", config["rounds"])
    for label, arm in config["arms"].items():
        if sha256(root / arm["config"]) != arm["config_sha256"]:
            raise SystemExit(f"{arm['config']} is not the configuration this evaluation pins")
        arm_config = read_json(root / arm["config"])
        # An arm of the adaptive diagonal Gaussian loop (docs/ES_ADAPTIVE.md) is read with its own settings; its saved means are evaluated like any other arm's.
        adaptive = arm_config.get("perturbation", {}).get("distribution") == DIAGONAL
        settings = settings_class(arm_config).from_config(arm_config) if adaptive else settings_from_config(arm_config)
        if settings.label != label or settings.rounds != horizon or arm_config["validation_exclusions"]["sha256"] != config["panels"]["exclusions_sha256"]:
            raise SystemExit(f"{arm['config']} is not arm {label} of {config['rounds']} rounds that holds back these panels")
        par = arm_config["parameterization"]
        if par["name"] != (spaces[label] if spaces is not None else "rank_scaling") or par["dim"] != config["parameterization"]["dim"]:
            raise SystemExit(f"{arm['config']} searches the space {par['name']!r}; this evaluation puts its means in place as another")
        if spaces is not None and par.get("basis") != (config["parameterization"]["basis"] if par["name"] != "rank_scaling" else None):
            raise SystemExit(f"{arm['config']} was run on another stored spectral basis than this evaluation names")
        out[label] = (arm_config, settings)
    return out


def allowed_inputs(config: Mapping[str, Any], adapter_dir: Path, out_dir: Path, root: Path = ROOT) -> list[Path]:
    """Everything the evaluation may open under ``data/``, ``results/`` and ``checkpoints/``: the frozen panels, the SFT checkpoint, its own folder, and of each arm
    the run record and the saved means. No archive, ledger, evaluation log or round folder of an arm."""
    return ([root / config["panels"]["file"], root / config["panels"]["exclusions_file"], adapter_dir.parent, SELECTED, out_dir]
            + [root / arm["folder"] / name for arm in config["arms"].values() for name in ("run.json", "checkpoint/rounds.json")]
            + [root / e["adapter"] for e in external_policies(config)]
            + ([root / config["parameterization"]["basis"]["file"]] if arm_spaces(config) is not None else []))


def verify(config: Mapping[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Check the configuration against the frozen panels, the arms' configurations and the schedule. No model, no oracle call."""
    from llome_es.es.evaluator import DecodingConfig
    from llome_es.oracle import load_f2

    ev, g = config["evaluation"], config["generation"]
    streams, endpoint_stream = config["seed"]["streams"], stage_stream(config, "endpoint")
    if streams[:len(STREAMS)] != list(STREAMS) or len(set(streams)) != len(streams) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"the seeds are derived by {SEED_RULE!r} over the streams {STREAMS} (a later evaluation may append streams, never reorder them)")
    if endpoint_stream not in streams or endpoint_stream in ("panel", "panel_order", "monitor", "analysis"):
        raise SystemExit("seed.endpoint_stream names the stream of the endpoint's fresh seeds: `endpoint` or a stream appended to the list")
    if config["panels"]["names"] != list(PANELS) or config["panels"]["prompts_per_panel"] % ev["chunk"]:
        raise SystemExit(f"the panels are {PANELS}, in whole blocks")
    for temperature in ev["temperatures"]:
        DecodingConfig(num_candidates=ev["candidates_per_prompt"], temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"],
                       top_k=g["top_k"], precision=g["precision"])
    if load_f2().instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    verify_checkpoint(config["checkpoint"])
    panels = load_panels(config, root)
    if any(len(v) != config["panels"]["prompts_per_panel"] for v in panels.values()):
        raise SystemExit("a panel does not have the stated number of prompts")
    scheduled = scheduled_attempts(config)
    if config["scheduled_generation_attempts"] != scheduled or config["oracle"]["budget"] != scheduled["total"]:
        raise SystemExit(f"the generation attempts or the oracle cap stated in the configuration are not the ones its settings give: {scheduled}")
    if not isinstance(config.get("approval", {}).get("approved"), bool):
        raise SystemExit("the configuration must say whether it is approved (approval.approved: true or false)")
    spaces = arm_spaces(config)
    if spaces is not None:
        par = config["parameterization"]
        if set(spaces) != set(config["arms"]) or set(spaces.values()) - set(SPACES) or set(par) - {"name", "dim", "arms", "basis", "note"}:
            raise SystemExit(f"parameterization.arms names the search space of every arm, one of {SPACES}")
        if sha256(root / par["basis"]["file"]) != par["basis"]["sha256"]:
            raise SystemExit("the stored spectral basis is not the file this evaluation pins")
    elif config["parameterization"]["name"] != "rank_scaling":
        raise SystemExit("parameterization.name is rank_scaling, or by_arm with the space of every arm")
    arms = arm_settings(config, root)
    seeds = seed_schedule(config)
    optimization = set().union(*(set(settings.seed_schedule().values()) for _, settings in arms.values()))
    masters = {settings.master_seed for _, settings in arms.values()}
    monitor = {v for k, v in seeds.items() if k[0] == "monitor"}
    endpoint = {v for k, v in seeds.items() if k[0] == "endpoint"}
    if len(set(seeds.values())) != len(seeds) or monitor & endpoint or set(seeds.values()) & optimization or config["seed"]["master"] in masters:
        raise SystemExit("the evaluation seeds must be distinct, the endpoint's fresh, and none of them a seed of an optimization run")
    earlier_endpoint = set() if endpoint_stream == "endpoint" else {seed_of(config["seed"], "endpoint", *k[1:]) for k in seeds if k[0] == "endpoint"}
    if earlier_endpoint & set(seeds.values()):
        raise SystemExit("an endpoint stream of its own must give seeds the stream `endpoint` does not")
    external = external_policies(config)
    if external:
        source = config["external_policies"]["source"]
        if sha256(root / source["run"] / "run.json") != source["run_json_sha256"]:
            raise SystemExit(f"{source['run']}/run.json is not the run record this evaluation pins")
        recorded = {r["round"]: r["adapter"]["after"] for r in read_json(root / source["run"] / "run.json")["rounds"]}
        names = [e["policy"] for e in external]
        if len(set(names)) != len(names) or any(e["arm"] in config["arms"] or not 1 <= e["round"] <= config["rounds"] or recorded.get(e["round"]) != e["adapter_digest"]
                                                or e["adapter"] != f"{source['checkpoints']}/round_{e['round']:02d}" for e in external):
            raise SystemExit("an external policy is a saved adapter of the source run after one of its rounds, with the digest that run recorded, under a name of its own")
        for e in external:
            weights = root / e["adapter"] / "adapter_model.safetensors"
            if not weights.exists() or sha256(weights) != e["file_sha256"]:
                raise SystemExit(f"{e['adapter']} does not hold the adapter file this evaluation pins (checkpoints are not in git: copy them to this machine)")
    held = {_key(x) for x in read_json(root / config["panels"]["exclusions_file"])["sequences"]}
    ready = all((root / arm["folder"] / "checkpoint" / "rounds.json").exists() for arm in config["arms"].values())
    return {"config": config["name"], "kind": config["kind"], "approved": config["approval"]["approved"], "arms": list(config["arms"]), "rounds": config["rounds"],
            "panels_match_their_hashes": True, "panel_prompts": {name: len(v) for name, v in panels.items()},
            "held_back_list_is_the_panels_sequences": held == {_key(p["sequence"]) for v in panels.values() for p in v},
            "every_arm_holds_back_these_panels": True, "temperatures": ev["temperatures"], "replicates": ev["replicates"], "candidates_per_prompt": ev["candidates_per_prompt"],
            "endpoint_replicates": ev["endpoint_replicates"], "scheduled_generation_attempts": scheduled, "oracle_cap": config["oracle"]["budget"],
            "evaluation_seeds": len(seeds), "evaluation_seeds_distinct": True, "endpoint_seeds_are_not_monitoring_seeds": True, "endpoint_stream": endpoint_stream,
            "endpoint_seeds_are_not_those_of_the_stream_endpoint": endpoint_stream != "endpoint",
            "external_policies": [e["policy"] for e in external], "external_adapters_match_their_hashes_and_the_source_runs_record": bool(external),
            "no_evaluation_seed_is_a_seed_of_an_optimization_run": True, "master_seed": config["seed"]["master"], "arms_master_seeds": sorted(masters),
            "arms_finished_on_this_machine": ready, "deterministic_algorithms": deterministic(config),
            **({"search_space_of_every_arm": spaces, "spectral_basis_matches_its_hash": True} if spaces is not None else {})}


# ---------------------------------------------------------------- observations and metrics


def read_rows(out_dir: Path) -> dict[str, dict]:
    path = Path(out_dir) / EVALS
    rows = {}
    if path.exists():
        for line in path.read_bytes().split(b"\n"):
            if line:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # a final line cut short by an interrupted write
                rows[row["unit"]] = row
    return rows


def cell(rows: Mapping[str, Mapping], plan: Sequence[Mapping], panels: Mapping[str, list[dict]], stage: str, digest: str, panel: str, temperature_index: int) -> "dict[str, Any] | None":
    """The observations of one mean on one panel at one temperature: per prompt, replicate and candidate. ``None`` if a unit of it is not made yet."""
    from llome_es.es.rewards import positive_improvement
    from llome_es.search.refinement import hamming

    units = [u for u in plan if (u["stage"], u["z_sha256"], u["panel"], u["temperature_index"]) == (stage, digest, panel, temperature_index)]
    if not units or any(u["unit"] not in rows for u in units):
        return None
    prompts = panels[panel]
    replicates = 1 + max(u["replicate"] for u in units)
    k = rows[units[0]["unit"]]["candidates_per_prompt"]
    size = len(rows[units[0]["unit"]]["parsed"]) // k
    shape = (len(prompts), replicates, k)
    reward, parsed, feasible, copy, distance = np.zeros(shape), np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool), np.full(shape, np.nan)
    improving: set[tuple] = set()
    for u in units:
        row = rows[u["unit"]]
        for i, (sequence, fitness) in enumerate(zip(row["parsed"], row["fitness"])):
            j, s = u["chunk"] * size + i // k, i % k
            prompt = prompts[j]
            if sequence is None:
                continue
            at = (j, u["replicate"], s)
            parsed[at], feasible[at] = True, fitness is not None
            copy[at] = list(sequence) == list(prompt["sequence"])
            distance[at] = hamming(sequence, prompt["sequence"])
            reward[at] = positive_improvement(prompt["fitness"], fitness)
            if reward[at] > 0:
                improving.add(tuple(sequence))
    return {"reward": reward, "parsed": parsed, "feasible": feasible, "copy": copy, "hamming": distance, "improving": improving}


def metrics_of(c: Mapping[str, Any]) -> dict[str, Any]:
    """The validation metrics of one cell. Every scheduled attempt is in the denominators of the rates and of the mean reward."""
    reward = c["reward"]
    positive = reward > 0
    return {"prompts": int(reward.shape[0]), "attempts": int(reward.size), "mean_positive_improvement": float(reward.mean()),
            "prompts_with_an_improvement": float(positive.any(axis=(1, 2)).mean()), "improving_candidate_rate": float(positive.mean()),
            "mean_improvement_given_an_improvement": float(reward[positive].mean()) if positive.any() else None,
            "parse_rate": float(c["parsed"].mean()), "feasible_rate": float(c["feasible"].mean()), "copy_rate": float(c["copy"].mean()),
            "distinct_improving_sequences": len(c["improving"]),
            "mean_hamming_from_the_prompt": float(np.nanmean(c["hamming"])) if c["parsed"].any() else None,
            "by_replicate": [float(v) for v in reward.mean(axis=(0, 2))]}


def aggregate(per_panel: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The equally weighted aggregate of the panels: the mean of the panels' values (counts are added)."""
    out: dict[str, Any] = {}
    for name in ("mean_positive_improvement", "prompts_with_an_improvement", "improving_candidate_rate", "parse_rate", "feasible_rate", "copy_rate"):
        out[name] = float(np.mean([per_panel[p][name] for p in PANELS]))
    out["distinct_improving_sequences"] = sum(per_panel[p]["distinct_improving_sequences"] for p in PANELS)
    out["by_replicate"] = [float(v) for v in np.mean([per_panel[p]["by_replicate"] for p in PANELS], axis=0)]
    return out


def all_metrics(config: Mapping[str, Any], rows: Mapping[str, Mapping], plan: Sequence[Mapping], policies: Sequence[Mapping], panels: Mapping[str, list[dict]]) -> dict[str, Any]:
    """Per stage and checkpoint: the metrics by panel (and their aggregate) and temperature, with the changes against the initial mean and the preceding round."""
    ev = config["evaluation"]
    floor = ev["relative_change_minimum_baseline"]
    final = config["rounds"]
    out: dict[str, Any] = {}
    for stage in ("monitor", "endpoint"):
        wanted = policies if stage == "monitor" else [p for p in policies if p["round"] in (0, final)]
        table: dict[str, Any] = {}
        for p in wanted:
            per_temperature = {}
            for k, temperature in enumerate(ev["temperatures"]):
                cells = {panel: cell(rows, plan, panels, stage, p["z_sha256"], panel, k) for panel in PANELS}
                if any(c is None for c in cells.values()):
                    continue
                per_panel = {panel: metrics_of(c) for panel, c in cells.items()}
                per_temperature[f"{temperature:g}"] = {**per_panel, "aggregate": aggregate(per_panel)}
            if len(per_temperature) == len(ev["temperatures"]):
                table[p["policy"]] = {"arm": p["arm"], "round": p["round"], "z_sha256": p["z_sha256"], "temperatures": per_temperature}
        for name, entry in table.items():  # changes: against the initial mean, and against the round before (the initial mean for round 1)
            previous = "SFT" if entry["round"] in (0, 1) or stage == "endpoint" else f"{entry['arm']}:{entry['round'] - 1}"
            for t, scopes in entry["temperatures"].items():
                for scope, m in scopes.items():
                    base = table.get("SFT", {}).get("temperatures", {}).get(t, {}).get(scope)
                    before = table.get(previous, {}).get("temperatures", {}).get(t, {}).get(scope)
                    value = m["mean_positive_improvement"]
                    m["change_from_the_initial_mean"] = value - base["mean_positive_improvement"] if base else None
                    m["relative_change_from_the_initial_mean"] = ((value - base["mean_positive_improvement"]) / base["mean_positive_improvement"]
                                                                  if base and base["mean_positive_improvement"] >= floor else None)
                    m["change_from_the_preceding_round"] = (value - before["mean_positive_improvement"] if before and entry["round"] > 0 and stage == "monitor" else None)
        out[stage] = table
    return out


# ---------------------------------------------------------------- evaluation


def run_units(config: Mapping[str, Any], panels: Mapping[str, list[dict]], policies: Sequence[Mapping], out_dir: Path, model, tokenizer, space, oracle, *, journal=None,
              generate=None, stop_after_units: "int | None" = None, log=print, plan: "Sequence[Mapping] | None" = None,
              spaces: "Mapping[str, Any] | None" = None) -> dict[str, int]:
    """Make every unit that is not in ``evals.jsonl`` yet, in the plan's order. Returns how many were made and how many were read back. ``plan`` is the
    evaluation's own (``unit_plan``) unless another study passes its units, with the same fields (the extrapolation diagnostic of M4D-V7).

    ``space`` puts a mean in place (rank scaling). ``spaces``, for an evaluation of arms in different search spaces, maps the name of a space to the object that puts
    the means of that space in place; a policy names its space."""
    import torch

    from llome_es.es.evaluator import DecodingConfig, evaluate_model, evaluation_context
    from llome_es.es.iterative import prompts_digest

    ev, g = config["evaluation"], config["generation"]
    rows, plan = read_rows(out_dir), (unit_plan(config, policies) if plan is None else list(plan))
    z_of = {p["z_sha256"]: torch.tensor(p["z"], dtype=torch.float64) for p in policies if p.get("z") is not None}
    saved = {p["z_sha256"]: p for p in policies if p.get("z") is None}  # saved adapters of another optimizer (external_policies)
    space_of = {p["z_sha256"]: spaces[p["space"]] for p in policies if p.get("z") is not None and p.get("space") is not None} if spaces is not None else {}
    size = ev["chunk"]
    made = replayed = 0
    path = Path(out_dir) / EVALS
    kwargs = {} if generate is None else {"generate": generate}
    for u in plan:
        block = [{**p, "prompt_id": j} for j, p in enumerate(panels[u["panel"]][u["chunk"] * size:(u["chunk"] + 1) * size])]
        digest = prompts_digest(block)
        row = rows.get(u["unit"])
        if row is not None:
            if (row["prompts_sha256"], row["decoding_seed"], row["temperature"], row["candidates_per_prompt"], row["z_sha256"]) != (
                    digest, u["decoding_seed"], u["temperature"], ev["candidates_per_prompt"], u["z_sha256"]):
                raise RuntimeError(f"the logged unit {u['unit']} was made with other prompts or settings; the log does not belong to this evaluation")
            replayed += 1
            continue
        if stop_after_units is not None and made >= stop_after_units:
            raise Stopped(f"stopped on purpose after {made} units")
        if journal is not None:
            journal.starts(u["unit"], "evaluation", attempts=u["attempts"])
        decoding = DecodingConfig(num_candidates=ev["candidates_per_prompt"], temperature=u["temperature"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"],
                                  top_p=g["top_p"], top_k=g["top_k"], precision=g["precision"])
        context = evaluation_context("validation", unit=u["unit"], stage=u["stage"], z_sha256=u["z_sha256"], panel=u["panel"], temperature=u["temperature"],
                                     replicate=u["replicate"], chunk=u["chunk"], decoding_seed=u["decoding_seed"])
        mean_space = space_of.get(u["z_sha256"], space)  # the search space of the mean's arm; rank scaling where a configuration names none
        place = mean_space.candidate(z_of[u["z_sha256"]]) if u["z_sha256"] in z_of else external_adapter(model, space, saved[u["z_sha256"]])
        with place:  # the SFT adapter is back when the block ends, whatever happens
            result = evaluate_model(model, tokenizer, block, decoding, u["decoding_seed"], oracle, context, **kwargs)
        row = {**{k: u[k] for k in ("unit", "stage", "z_sha256", "policies", "panel", "temperature", "temperature_index", "replicate", "chunk", "decoding_seed")},
               "candidates_per_prompt": ev["candidates_per_prompt"], "prompts_sha256": digest, **result.to_row(),
               "scoring_seconds": round(result.accounting["scoring_seconds"], 4), "cache_hit": [c.cache_hit for c in result.candidates]}
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows[u["unit"]] = row
        made += 1
        if journal is not None:
            journal.done(u["unit"], "evaluation")
        if made % 64 == 0:
            log(f"[validation] {made + replayed} of {len(plan)} units")
    return {"made": made, "replayed": replayed, "planned": len(plan)}


def logical_units(out_dir: Path) -> dict[str, dict[str, int]]:
    return {unit: {"attempts": len(row["parsed"]), "submissions": sum(s is not None for s in row["parsed"])} for unit, row in read_rows(out_dir).items()}


def ledger_counters(path: Path) -> "dict | None":
    if not path.exists():
        return None
    records = read_jsonl(path)
    hits = sum(bool(r["cache_hit"]) for r in records)
    return {"oracle_calls_total": len(records), "oracle_calls_unique": len(records) - hits, "cache_hits": hits}


def write_outputs(out_dir: Path, root: Path = ROOT) -> dict:
    """``validation.json`` and ``report.md`` from ``run.json``, the stored observations, the journal and the ledger. No model, no oracle call."""
    out_dir = Path(out_dir)
    state = read_json(out_dir / "run.json")
    config = state["config"]
    panels = load_panels(config, root)
    policies = state["policies"]
    plan, rows = unit_plan(config, policies), read_rows(out_dir)
    scheduled = scheduled_attempts(config)
    done = [u for u in plan if u["unit"] in rows]
    by_stage = {stage: {"units": sum(u["stage"] == stage for u in plan), "units_done": sum(u["stage"] == stage for u in done),
                        "physical_attempts": sum(u["attempts"] for u in plan if u["stage"] == stage), "physical_attempts_done": sum(u["attempts"] for u in done if u["stage"] == stage),
                        "generation_seconds": round(sum(rows[u["unit"]]["seconds"] for u in done if u["stage"] == stage), 1),
                        "scoring_seconds": round(sum(rows[u["unit"]]["scoring_seconds"] for u in done if u["stage"] == stage), 1)} for stage in ("monitor", "endpoint")}
    tracked = ledger_counters(out_dir / LEDGER)
    sessions = state["sessions"]
    closed = [s for s in sessions if "ended_utc" in s]
    result = {
        "run": state["run"], "config_name": config["name"], "kind": config["kind"], "config_file": state["config_file"], "config_sha256": state["config_sha256"], "config": config,
        "panels": state["panels"], "policies": [{k: p[k] for k in ("policy", "arm", "round", "z_sha256")} for p in policies], "means_read_from": state["means_read_from"],
        "schedule": {"nominal": scheduled, "physical": {"monitoring": by_stage["monitor"]["physical_attempts"], "endpoint": by_stage["endpoint"]["physical_attempts"],
                                                        "total": sum(u["attempts"] for u in plan)},
                     "checkpoints_with_coordinates_of_an_earlier_one": len(policies) - len({p["z_sha256"] for p in policies}),
                     "note": "two checkpoints with identical coordinates are generated once under the common seeds and reported for both: nominal attempts count every "
                             "checkpoint, physical attempts every generation that was made"},
        "finished": len(done) == len(plan), "by_stage": by_stage,
        "accounting": {"generation_attempts": sum(u["attempts"] for u in done), "oracle": tracked,
                       "generation_seconds": round(sum(v["generation_seconds"] for v in by_stage.values()), 1),
                       "note": "the validation's own ledger: excluded from the optimization-only comparisons of the arms, included in the experiment's total resources"},
        "metrics": all_metrics(config, rows, plan, policies, panels),
        "oracle": state["oracle"], "sessions": sessions, "device": state["device"], "packages": state["packages"], "numerics": state["numerics"], "git": state["git"],
        "created_utc": state["created_utc"],
        "checks": {**(closed[-1].get("checks", {}) if closed else {}), "every_session_closed": len(closed) == len(sessions),
                   "sessions_that_ended_without_their_integrity_checks": len(sessions) - len(closed)},
    }
    if (out_dir / JOURNAL).exists():
        ledger = read_jsonl(out_dir / LEDGER) if (out_dir / LEDGER).exists() else []
        result["reconciliation"] = reconcile(read_units(out_dir / JOURNAL), ledger, logical_units(out_dir), scheduled_attempts=sum(u["attempts"] for u in plan))
        result["checks"].update({f"reconciliation_{k}": v for k, v in result["reconciliation"]["checks"].items()})
    write_json(out_dir / RESULT, result)
    with (out_dir / "report.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(render_report(result))
    return result


def package_title(config_name: str) -> str:
    """The work package a configuration belongs to, for a report's heading: ``m4d-v6-arm-a-v1`` is ``M4D-V6``. A name without one is of M4D-V5, which this script was written for."""
    if config_name.startswith("product-svd-magnitude"):
        return "ProductSVD exploration and update magnitude"
    found = re.match(r"m4d-v\d+|m6(?=-)", config_name)
    return found.group(0).upper() if found else "M4D-V5"


def render_report(result: dict) -> str:
    config, ev = result["config"], result["config"]["evaluation"]
    temps = [f"{t:g}" for t in ev["temperatures"]]
    s = result["schedule"]
    lines = [f"# {package_title(result['config_name'])}: the saved means on the fixed validation panels, `{result['run']}` ({'integration test' if result['kind'] == 'integration_test' else 'pilot'})", "",
             f"Configuration `{result['config_file']}` (SHA-256 `{result['config_sha256'][:16]}`). Written by `scripts/es_v5_validation.py`. Panels `{config['panels']['file']}`"
             f" (SHA-256 `{config['panels']['sha256'][:16]}`): {config['panels']['prompts_per_panel']} prompts each, V-E from the GA archive and V-M from the sequences arm A of M4D-V3"
             " had found before its round 3; fixed, the same for every arm and round, and never a training prompt or an elite seed of an arm. **Held out from the updates of this"
             " experiment, not unseen by the SFT model.**", "",
             f"- Monitoring: the initial mean and every committed mean, {ev['replicates']} decoding replicates of {ev['candidates_per_prompt']} candidates per prompt at T = "
             f"{', '.join(temps)}; the decoding seeds are the same for every arm and checkpoint and belong to no optimization stream.",
             f"- Endpoint: the initial mean and the final means once more, under {ev['endpoint_replicates']} fresh replicates.",
             "- Reward: mean positive improvement, `max(0, f(y) - f(x))`, 0 for unparseable or infeasible outputs, over all scheduled attempts. The aggregate is the equally weighted"
             " mean of the two panels.",
             f"- Scheduled attempts (nominal): {s['nominal']['monitoring']:,} monitoring + {s['nominal']['endpoint']:,} endpoint = {s['nominal']['total']:,}; generated (physical): "
             f"{s['physical']['total']:,} ({s['checkpoints_with_coordinates_of_an_earlier_one']} checkpoint(s) hold the coordinates of an earlier one and were not generated again).", "",
             "**Complete.**" if result["finished"] else "**INCOMPLETE:** not every unit is made yet; the tables hold the checkpoints that are complete.", "",
             "One trajectory per arm: the intervals of the analysis describe the evaluation of fixed checkpoints, not the variability between optimization runs.", ""]
    external = external_policies(config)
    if external:
        source = config["external_policies"]["source"]
        lines += [f"**Saved adapters of another optimizer** ({', '.join('`' + e['policy'] + '`' for e in external)}: `{source['run']}` after those rounds, read from"
                  f" `{source['checkpoints']}` and never written) are decoded under the same seeds. **They are not equally held out:** that run did not hold these panels back,"
                  " and its rows are a reference beside the arms, not a matched comparison. A change against a preceding round is not given for them.", ""]
    first = temps[0]
    for stage, title in (("monitor", "Monitoring: validation reward by arm and round"), ("endpoint", "Endpoint: fresh decoding seeds")):
        table = result["metrics"].get(stage, {})
        lines += [f"## {title}", "", "Reward columns are mean positive improvement x1000.", "",
                  f"| Checkpoint | V-E, T = {first} | V-M, T = {first} | Aggregate, T = {first} | Change from the initial mean | Relative change | "
                  + " | ".join(f"Aggregate, T = {t}" for t in temps[1:]) + f" | Prompts with an improvement %, T = {first} | Feasible % | Parse % | Copies % | Distinct improving sequences |",
                  "|" + "---|" * (10 + len(temps[1:]))]
        for name, entry in table.items():
            t0 = entry["temperatures"][first]
            a = t0["aggregate"]
            change, relative = a["change_from_the_initial_mean"], a["relative_change_from_the_initial_mean"]
            lines.append(f"| {name} | {1000 * t0['V-E']['mean_positive_improvement']:.3f} | {1000 * t0['V-M']['mean_positive_improvement']:.3f} | "
                         f"{1000 * a['mean_positive_improvement']:.3f} | {'n/a' if change is None else format(1000 * change, '+.3f')} | "
                         f"{'n/a' if relative is None else format(100 * relative, '+.1f') + ' %'} | "
                         + " | ".join(f"{1000 * entry['temperatures'][t]['aggregate']['mean_positive_improvement']:.3f}" for t in temps[1:])
                         + f" | {100 * a['prompts_with_an_improvement']:.1f} | {100 * a['feasible_rate']:.1f} | {100 * a['parse_rate']:.1f} | {100 * a['copy_rate']:.1f} | "
                           f"{a['distinct_improving_sequences']} |")
        lines.append("")
    acc = result["accounting"]
    o = acc["oracle"] or {"oracle_calls_total": 0, "oracle_calls_unique": 0, "cache_hits": 0}
    lines += ["## Accounting (the validation's own ledger)", "",
              f"- Generation attempts made: {acc['generation_attempts']:,}; generation seconds {acc['generation_seconds']:.0f}.",
              f"- Oracle: {o['oracle_calls_total']:,} submissions, {o['oracle_calls_unique']:,} unique evaluations, {o['cache_hits']:,} cache hits (`{result['oracle']['experiment_id']}`,"
              f" cap {result['oracle']['budget']:,}). {acc['note']}.",
              f"- {len(result['sessions'])} session(s); commit `{(result['git'].get('commit') or 'unknown')[:10]}`, tree dirty: {result['git'].get('dirty')}."]
    lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in result["checks"].items() if not isinstance(value, (dict, list))]
    return "\n".join(lines) + "\n"


def compare(a_dir: Path, b_dir: Path) -> dict:
    """Are two evaluations of one configuration the same: the stored observations without their timings, and the ledgers without session ids."""
    a, b = (read_json(d / "run.json") for d in (a_dir, b_dir))
    drop = ("seconds", "scoring_seconds")
    ra, rb = ({u: {k: v for k, v in row.items() if k not in drop} for u, row in read_rows(d).items()} for d in (a_dir, b_dir))
    kept = ("call_index", "batch_index", "batch_size", "instance_id", "sequence", "raw_score", "feasible", "reward", "cache_hit", "context")
    la, lb = ([{k: r.get(k) for k in kept} for r in read_jsonl(d / LEDGER)] for d in (a_dir, b_dir))
    out = {"run": a["run"], "other": b["run"], "same_configuration": same_configuration(a["config"], b["config"]), "sessions": [len(a["sessions"]), len(b["sessions"])],
           "units": [len(ra), len(rb)], "observations_identical": ra == rb, "ledger_records": [len(la), len(lb)], "ledgers_identical_without_session_ids": la == lb,
           "same_means": [p["z_sha256"] for p in a["policies"]] == [p["z_sha256"] for p in b["policies"]]}
    out["identical"] = bool(out["same_configuration"] and out["observations_identical"] and out["ledgers_identical_without_session_ids"] and out["same_means"])
    return out


def soft_deadline(args: argparse.Namespace, now: float, environ=os.environ) -> "float | None":
    if args.soft_deadline is not None:
        return float(args.soft_deadline)
    if args.time_limit_minutes is not None:
        return now + 60.0 * args.time_limit_minutes
    return float(environ[ENV_DEADLINE]) if environ.get(ENV_DEADLINE) else None


def ledger_identity(config: Mapping[str, Any], adapter_hash: str) -> dict[str, Any]:
    """What the evaluation's ledger is fingerprinted over. The block of external policies is in it only when the configuration has one, so that an evaluation
    without it keeps the identity it had before that block existed."""
    ck = config["checkpoint"]
    return {"purpose": "es_v5_validation", "name": config["name"], "kind": config["kind"], "instance_id": config["instance_id"],
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash},
            "panels": {k: config["panels"][k] for k in ("sha256", "exclusions_sha256")}, "arms": {label: arm["config_sha256"] for label, arm in config["arms"].items()},
            "evaluation": config["evaluation"], "generation": config["generation"], "seeds": config["seed"],
            "reward": {"name": "mean_positive_improvement", "infeasible_reward": config["oracle"]["infeasible_reward"]},
            **({"external_policies": config["external_policies"]} if external_policies(config) else {}),
            **({"parameterization": config["parameterization"]} if arm_spaces(config) is not None else {})}


def evaluate(config: dict, args: argparse.Namespace) -> int:
    checks = verify(config)
    if not checks["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved; nothing was run")
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    out_dir = args.out_dir.resolve()
    run_path = out_dir / "run.json"
    deadline = soft_deadline(args, time.time())
    if args.resume:
        if not run_path.exists():
            raise SystemExit(f"{recorded_path(out_dir)} holds no evaluation to resume")
        state = read_json(run_path)
        if not same_configuration(state["config"], config):
            raise SystemExit("the folder was started with another configuration; an evaluation is resumed with its own")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded_path(out_dir)} already holds files; use a new folder, or --resume")
    if deterministic(config):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    audit = InputAudit().install()

    import torch

    from llome_es.es.parameterization import RankScaling
    from llome_es.es.sampling import base_weights_digest, generate_parsed
    from llome_es.marge import numerics_settings
    from llome_es.oracle import TrackedOracle, fingerprint_config, load_f2
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import file_sha256, weights_file

    if deterministic(config):
        torch.use_deterministic_algorithms(True)
    if config.get("numerics", {}).get("disable_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    ck = config["checkpoint"]
    adapter_dir = ((getattr(args, "checkpoint_root", None) or ROOT) / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()  # verified by its hash below, wherever it is
    audit.allow(*allowed_inputs(config, adapter_dir, out_dir))
    panels = load_panels(config)
    policies, files = load_means(config)
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    cfg = read_json(adapter_dir.parent / "run.json")["config"]
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    if config.get("manifest") is not None:
        mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": packages, "numerics": numerics})
        if mismatches:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
    base_digest = base_weights_digest(model)
    space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")
    spaces = None
    if arm_spaces(config) is not None:  # arms in different search spaces: each mean is put in place by its own space, on the stored basis (verified against the adapter)
        from llome_es.es.product_svd import ProductSVD, SpectralBasis

        spaces = {"rank_scaling": space, "product_svd_multiplicative": ProductSVD(model, "multiplicative", SpectralBasis.load(ROOT / config["parameterization"]["basis"]["file"]))}
    ledger_config = ledger_identity(config, adapter_hash)
    experiment = out_dir.name if out_dir.name.startswith(NAME) else f"{NAME}-{out_dir.name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"]}
    session = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed": bool(args.resume), "command": recorded_command(sys.argv),
               # the arms' folders are untracked results, not changed code; nor are the folders of other runs of the same session a configuration lists (run_with, optional)
               "git": session_git(out_dir, run_with=[arm["folder"] for arm in config["arms"].values()] + list(config.get("run_with", []))),
               "device": gpu, "process_id": os.getpid(), "soft_deadline_epoch": deadline, "stop_after_units": args.stop_after_units}
    if args.resume:
        if state["oracle"] != oracle_block or state["means_read_from"] != files or [p["z_sha256"] for p in state["policies"]] != [p["z_sha256"] for p in policies]:
            raise SystemExit("the folder's record names another ledger identity or other saved means than this session would use; nothing was run")
        heartbeat = left_behind(out_dir)
        for i, s in enumerate(state["sessions"]):
            if "ended_utc" not in s and not s.get("aborted"):
                s["aborted"] = aborted_record(heartbeat if heartbeat is not None and heartbeat.get("session") == i else {})
        state["sessions"].append(session)
    else:
        state = {"run": out_dir.name, "config_name": config["name"], "kind": config["kind"], "config": config, "config_file": recorded_path(args.config),
                 "config_sha256": sha256(args.config), "panels": {k: config["panels"][k] for k in ("file", "sha256", "exclusions_file", "exclusions_sha256")},
                 "policies": policies, "means_read_from": files, "oracle": oracle_block, "device": {"type": device.type, "name": gpu}, "packages": packages, "numerics": numerics,
                 "git": session["git"], "created_utc": session["started_utc"], "sessions": [session]}
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked = TrackedOracle(load_f2(), infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            resume=args.resume, experiment_id=experiment, config=ledger_config)
    session["oracle_session"] = tracked.session_id
    write_json(run_path, state)
    journal = SessionJournal(out_dir, session=len(state["sessions"]) - 1, oracle_session=tracked.session_id, deadline=deadline)
    sampler = ResourceSampler().start()
    warm = [p["prompt"] for p in panels[PANELS[0]][:4]]
    generate_parsed(model, tokenizer, warm, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)  # warm-up; the decoding seed is set before every unit
    audit.guard()

    stopped, soft, work = None, False, {}
    try:
        work = run_units(config, panels, policies, out_dir, model, tokenizer, space, tracked, journal=journal, stop_after_units=args.stop_after_units,
                         log=lambda message: print(message, flush=True), spaces=spaces)
    except SoftStop as reason:
        stopped, soft = str(reason), True
    except Stopped as reason:
        stopped = str(reason)
    rows = read_rows(out_dir)
    seeds_by_key: dict[tuple, set] = {}
    for row in rows.values():
        seeds_by_key.setdefault((row["stage"], row["panel"], row["temperature_index"], row["replicate"], row["chunk"]), set()).add(row["decoding_seed"])
    closing = {"sft_adapter_in_the_model_bit_for_bit_at_the_end": bool(space.is_restored()), "base_weights_unchanged": base_weights_digest(model) == base_digest,
               "adapter_file_unchanged": file_sha256(weights_file(adapter_dir)) == adapter_hash,
               "saved_means_of_the_arms_unchanged": all(sha256(ROOT / name) == digest for name, digest in files.items()),
               "every_checkpoint_decoded_under_the_same_seeds": all(len(v) == 1 for v in seeds_by_key.values()),
               "seeds_are_the_scheduled_ones": all(row["decoding_seed"] == decoding_seed(config, row["stage"], PANELS.index(row["panel"]), row["temperature_index"], row["replicate"],
                                                                                           row["chunk"]) for row in rows.values()),
               "no_file_outside_the_evaluations_inputs": not audit.violations()}
    journal.close("soft_stopped" if soft else "closed", closing)
    session.update(ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stopped=stopped, soft_stop=soft, work=work, wall_seconds=round(time.perf_counter() - started, 1),
                   tracked_oracle=tracked.counters(), checks=closing, resources=sampler.stop())
    write_json(run_path, state)
    result = write_outputs(out_dir)
    audit.guard()
    if stopped:
        print(f"{stopped}; continue with --resume")
        return SOFT_STOP_EXIT if soft else 0
    print(f"finished: {len(rows)} units, {tracked.counters()['oracle_calls_unique']:,} unique oracle evaluations; wrote {recorded_path(out_dir / RESULT)} and report.md"
          f" (finished: {result['finished']})")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("folders", nargs="*", type=Path, help="compare: the two result folders")
    p.add_argument("--config", type=Path, help="the evaluation's configuration (check, evaluate)")
    p.add_argument("--panels", type=Path, help="the rule of the panels (freeze, check-panels)")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-units", type=int, metavar="N", help="stop on purpose after this process has made N units (to test resumption)")
    p.add_argument("--soft-deadline", type=float, metavar="EPOCH", help=f"end the session between two units before this time (default: ${ENV_DEADLINE})")
    p.add_argument("--time-limit-minutes", type=float, metavar="M")
    p.add_argument("--checkpoint-root", type=Path, metavar="DIR", help="the repository checkout that holds checkpoints/sft (default: this one); the adapter is verified by its hash")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stage in ("freeze", "check-panels"):
        if args.panels is None:
            raise SystemExit("--panels is required")
        spec = read_json(args.panels)
        if args.stage == "freeze":
            return freeze(spec)
        out = check_panels(spec)
        print(json.dumps(out, indent=2))
        return 0 if all(v for v in out.values() if isinstance(v, bool)) else 1
    if args.stage == "compare":
        if len(args.folders) != 2:
            raise SystemExit("compare takes two result folders")
        out = compare(*(f.resolve() for f in args.folders))
        out.update(git=git_state(), command=recorded_command(sys.argv))
        write_json(args.folders[1].resolve() / "resume_check.json", out)
        print(json.dumps(out, indent=2))
        return 0 if out["identical"] else 1
    if args.stage == "summary":
        if args.out_dir is None:
            raise SystemExit("--out-dir is required")
        result = write_outputs(args.out_dir.resolve())
        print(f"wrote {recorded_path(args.out_dir.resolve() / RESULT)} and report.md (finished: {result['finished']})")
        return 0
    if args.config is None:
        raise SystemExit("--config is required")
    config = read_json(args.config)
    if args.stage == "check":
        out = verify(config)
        print(json.dumps(out, indent=2))
        print("configuration verified; nothing was run" + ("" if out["approved"] else "; this configuration is NOT approved and cannot be run"))
        return 0
    return evaluate(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
