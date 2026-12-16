#!/usr/bin/env python
"""ProductSVD, Phase 4: behavioural perturbation calibration of three parameterizations, without the oracle (docs/ES_PRODUCT_SVD.md).

    python scripts/product_svd_calibration.py --config configs/diagnostics/product_svd_calibration_v1.json check [--checkpoint-root DIR]
    python scripts/product_svd_calibration.py --config CONFIG freeze            # once: writes the frozen prompt panel
    python scripts/product_svd_calibration.py --config CONFIG generate [--out-dir DIR] [--limit UNITS] [--smoke] [--checkpoint-root DIR]   # GPU; resumes by itself
    python scripts/product_svd_calibration.py --config CONFIG summary [--out-dir DIR] [--figures docs/figures/<name>]                       # CPU, no model

Three arms on one model and one anchor (the SFT adapter, ``z = 0``): the
existing rank scaling, additive ProductSVD and multiplicative ProductSVD. For
every target ``q`` (the relative root-mean-square change of the pooled
effective update ``B A``) each arm gets the ``sigma`` that gives it: ``q`` in
both ProductSVD modes, ``q sqrt(sum ||B A||^2 / sum tr G)`` for rank scaling,
computed from the checkpoint. A perturbation is ``z = +/- sigma * eps`` with
``eps`` standard normal, never rescaled.

Matched randomness. Pair ``i`` has one direction seed and one decoding seed.
The coordinate vector ``eps_i`` is the same in every arm and at every target
(the effective weight changes it stands for differ between arms), and the
decoding seed is shared by the two signs, the three arms, the three targets
and the unperturbed SFT reference of that pair, on one prompt panel in one
order (the pairwise common random numbers of M4D-V3).

What a unit (arm, target, pair) records for each sign: the parsed outputs, the
realized (float32 tensors) and the analytic relative change of the effective
update, pooled and per layer, where the change lies on the singular
directions, and a teacher-forced logit diagnostic: on fixed prefixes (each
prompt followed by the answer the unperturbed SFT model wrote for it under the
first pair's decoding seed) the Kullback-Leibler divergence of the perturbed
model's next-token distribution from the SFT model's, at temperature 1, per
prompt.

No sequence is scored: generation goes through ``llome_es.es.sampling.generate_texts``
(the generation call of ``evaluate_model``) and the parser, and no oracle
object is ever called. Nothing is trained and no mean moves.

The frozen panel is drawn from the feasible GA archive (the legitimately
scored initial data), without the sequences other packages hold back: two
blocks of 64 prompts, most slots for prompts with a strictly fitter feasible
GA sequence within Hamming distance 4 (the improvement-potential rule of
M4D-V3; no fitness enters a draw). This stage uses the first block; the second
is reserved for the reward-signal calibration that is proposed and not run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from es_v2_followup_common import (code_state, derived_seed, read_json, read_jsonl, recorded, set_numerics_environment, sha256, utc_now, vector_sha256,  # noqa: E402
                                   write_json)
from product_svd_common import (ARM_TITLES, ARMS, CHECKPOINT_KEYS, analytic_change, build_arms, checkpoint_roots, dump, load_model, locate_checkpoint, sigma_for,  # noqa: E402
                                spectral_step, verify_adapter_config)

VERSION = 1
STAGES = ("check", "freeze", "generate", "summary")
STREAMS = ("panel", "direction", "decoding")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
CONFIG_KEYS = {"name", "kind", "version", "purpose", "approval", "checkpoint", "ga", "exclusions", "panel", "inputs", "seed", "arms", "targets", "pairs", "responses", "temperature",
               "generation", "logit_diagnostic", "bands", "numerics", "manifest", "scheduled_generation_attempts", "out_dir"}
RUN, SUMMARY, REPORT = "run.json", "summary.json", "report.md"
QUANTILES = (0.5, 0.9, 0.95, 0.99)


# ---------------------------------------------------------------- configuration, seeds, schedule


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="default: the configuration's out_dir")
    p.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another folder under which checkpoints/sft/<run>/<weights> is looked up (repeatable)")
    p.add_argument("--limit", type=int, help="generate: stop after this many new units in this session (the next session resumes)")
    p.add_argument("--smoke", action="store_true", help="generate: a functional check on another machine than the manifest's; outputs are marked and not interpreted")
    p.add_argument("--figures", type=Path, help="summary: also write the figures into this folder")
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["version"] != VERSION or config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"{path}: version {VERSION} and the seed rule and streams of this script are required")
    if config["arms"] != list(ARMS):
        raise SystemExit(f"the arms are {ARMS}, in this order")
    if set(config["checkpoint"]) != CHECKPOINT_KEYS | {"basis", "selected_in"}:
        raise SystemExit(f"checkpoint: keys {sorted(CHECKPOINT_KEYS | {'basis', 'selected_in'})} are required")
    g = config["generation"]
    if (g["top_p"], g["top_k"], g["precision"]) != (1.0, 0, "float32"):
        raise SystemExit("generation samples from the full distribution in float32, as every ES evaluation")
    if scheduled_attempts(config) != config["scheduled_generation_attempts"]:
        raise SystemExit(f"the configuration schedules {scheduled_attempts(config)} generation attempts, not what it states")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def n_prompts(config: dict) -> int:
    return config["panel"]["use_prompts"]


def scheduled_attempts(config: dict) -> dict[str, int]:
    per_model = n_prompts(config) * config["responses"]
    out = {"perturbed": len(config["arms"]) * len(config["targets"]) * config["pairs"] * 2 * per_model, "reference": config["pairs"] * per_model}
    out["total"] = out["perturbed"] + out["reference"]
    return out


def seed_schedule(config: dict) -> dict[tuple, int]:
    keys = [("direction", i) for i in range(config["pairs"])] + [("decoding", i) for i in range(config["pairs"])]
    return {key: seed_of(config, *key) for key in keys}


def unit_names(config: dict) -> list[tuple[str, float, int]]:
    """Every unit in the order it is generated: target by target, pair by pair, the three arms of a pair together."""
    return [(arm, q, i) for q in config["targets"] for i in range(config["pairs"]) for arm in config["arms"]]


def unit_file(out_root: Path, arm: str, q: float, pair: int) -> Path:
    return out_root / "units" / arm / f"q{q:g}" / f"pair_{pair:02d}.json"


def reference_file(out_root: Path, pair: int) -> Path:
    return out_root / "reference" / f"pair_{pair:02d}.json"


# ---------------------------------------------------------------- the frozen panel


def ga_labels(config: dict) -> dict[tuple[int, ...], "float | None"]:
    path = ROOT / "data" / "ga_init" / config["ga"]["run"] / "sequences.jsonl"
    if sha256(path) != config["ga"]["sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    return {tuple(int(v) for v in r["sequence"]): (float(r["raw_score"]) if r["feasible"] else None) for r in read_jsonl(path)}


def excluded_sequences(config: dict) -> tuple[set, list[dict]]:
    """The sequences other packages hold back (their fixed validation and confirmation panels): no prompt of this panel is one of them."""
    out: set = set()
    record = []
    for item in config["exclusions"]:
        path = ROOT / item["file"]
        if sha256(path) != item["sha256"]:
            raise SystemExit(f"{item['file']} is not the file this configuration pins")
        node: Any = read_json(path)
        found: set = set()
        for pointer in item["sequences_at"]:
            value = node
            for key in pointer:
                value = value[key]
            found |= {tuple(int(v) for v in s) for s in value}
        out |= found
        record.append({"file": item["file"], "sequences": len(found)})
    return out, record


def build_inputs(config: dict) -> dict:
    """The frozen prompt panel: a function of the GA archive, the exclusions, the panel settings and the master seed."""
    from llome_es.es.eligibility import improvement_potential
    from llome_es.es.panels import select_nested_potential_panel

    labels, (excluded, exclusion_record) = ga_labels(config), excluded_sequences(config)
    feasible = {s: f for s, f in labels.items() if f is not None}
    pool = {s: f for s, f in feasible.items() if s not in excluded}
    panel = config["panel"]
    radii = [int(r) for r in panel["radii"]]
    potential = improvement_potential(pool, radii)  # against the sequences a prompt may be: a held-back sequence is no prompt and no fitter neighbour
    eligible = {r: [s for s, p in potential.items() if p.eligible(r)] for r in radii}
    quotas = {"R": (0, 0), "E": (0, 0), "H": (panel["quotas"]["eligible"], panel["quotas"]["unrestricted"])}
    chosen, info = select_nested_potential_panel({"R": [], "E": [], "H": list(pool)}, eligible, quotas, lambda b, i: seed_of(config, "panel", b, i), blocks=panel["blocks"])
    sequences = [list(s) for s in chosen]
    fitness = [pool[s] for s in chosen]
    by_fitness = lambda values: {f"{f:g}": values.count(f) for f in sorted(set(values))}  # noqa: E731
    text = "".join(f"<inc> {json.dumps(s)}\n" for s in sequences)
    return {
        "name": config["name"], "version": VERSION,
        "what": "the frozen prompt panel of the ProductSVD behavioural calibration: feasible sequences of the GA archive with their GA labels, in panel order, block by block",
        "ga": config["ga"], "excluded": exclusion_record,
        "pool": {"feasible_ga_sequences": len(feasible), "held_back_by_other_packages": len(feasible) - len(pool), "available": len(pool), "available_by_fitness": by_fitness(list(pool.values())),
                 "improvement_eligible": {f"r{r}": len(eligible[r]) for r in radii}},
        "panel": {"blocks": panel["blocks"], "block_prompts": info["block_prompts"], "sequences": sequences, "fitness": fitness, "block": info["block"], "intended": info["intended"],
                  "drawn_as": info["drawn_as"], "fallbacks": info["fallbacks"], "by_block": info["by_block"],
                  "improvement": [potential[s].to_dict() for s in chosen],
                  "fitness_distribution_by_block": [by_fitness([f for f, b in zip(fitness, info["block"]) if b == k]) for k in range(panel["blocks"])],
                  "prompts_sha256": hashlib.sha256(text.encode()).hexdigest()},
        "note": "the representative fitter neighbour of a prompt is diagnostic metadata: it is never shown to the model and nothing is scored in this stage",
    }


def load_inputs(config: dict) -> dict:
    path = ROOT / config["inputs"]["file"]
    if not path.exists():
        raise SystemExit(f"{config['inputs']['file']} is missing; the freeze stage writes it")
    if sha256(path) != config["inputs"]["sha256"]:
        raise SystemExit(f"{config['inputs']['file']} is not the frozen panel this configuration pins")
    return read_json(path)


def prompts(config: dict, inputs: dict) -> list[dict]:
    """The prompts this stage generates from: the first ``use_prompts`` of the frozen panel (block 0), in panel order."""
    panel = inputs["panel"]
    n = n_prompts(config)
    if n > panel["block_prompts"] or any(b != 0 for b in panel["block"][:n]):
        raise SystemExit("this stage uses prompts of the first block only")
    return [{"prompt_id": j, "sequence": [int(v) for v in s], "fitness": f, "prompt": f"<inc> {json.dumps([int(v) for v in s])}\n"}
            for j, (s, f) in enumerate(zip(panel["sequences"][:n], panel["fitness"][:n]))]


def freeze(config: dict) -> int:
    path = ROOT / config["inputs"]["file"]
    if path.exists():
        raise SystemExit(f"{config['inputs']['file']} exists; frozen inputs are never rewritten")
    write_json(path, build_inputs(config))
    print(f"wrote {config['inputs']['file']}, SHA-256 {sha256(path)}")
    return 0


# ---------------------------------------------------------------- verification


def stored_basis(config: dict):
    from llome_es.es.product_svd import SpectralBasis

    entry = config["checkpoint"]
    path = ROOT / entry["basis"]["file"]
    if not path.exists() or sha256(path) != entry["basis"]["sha256"]:
        raise SystemExit(f"{entry['basis']['file']} is missing or is not the basis this configuration pins")
    basis = SpectralBasis.load(path)
    if basis.source_sha256 != entry["sha256"] or basis.dimension != entry["modules"] * entry["rank"]:
        raise SystemExit(f"{entry['basis']['file']} was not computed from checkpoint {entry['label']}")
    return basis


def verify(config: dict, roots, *, need_inputs: bool = True) -> dict:
    """Everything that can be checked without a model. Returns the frozen inputs, the checkpoint folder and the stored basis."""
    entry = config["checkpoint"]
    folder = locate_checkpoint(entry, roots)
    verify_adapter_config(entry, folder)
    basis = stored_basis(config)
    ga_labels(config)
    excluded, _ = excluded_sequences(config)
    seeds = list(seed_schedule(config).values())
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two seeds of the schedule coincide")
    inputs = None
    if need_inputs:
        inputs = load_inputs(config)
        rebuilt = build_inputs(config)
        if rebuilt != inputs:
            raise SystemExit("the frozen panel is not what the GA archive, the exclusions and the seed give")
        panel = inputs["panel"]
        if len({tuple(s) for s in panel["sequences"]}) != len(panel["sequences"]) or any(tuple(s) in excluded for s in panel["sequences"]):
            raise SystemExit("the frozen panel repeats a prompt or holds a held-back sequence")
    return {"inputs": inputs, "folder": folder, "basis": basis}


# ---------------------------------------------------------------- one model: generation and the logit diagnostic


def generate_outputs(handle, texts: Sequence[str], config: dict, seed: int, generate: "Callable | None") -> dict[str, Any]:
    """One generation call under one decoding seed: the parsed outputs (prompt by prompt, ``responses`` each) and the raw text of those that did not parse."""
    from llome_es.es.sampling import generate_texts
    from llome_es.sft.parsing import parse_generation

    g = config["generation"]
    outputs, seconds = (generate or generate_texts)(handle.model, handle.tokenizer, list(texts), k=config["responses"], temperature=config["temperature"], seed=seed,
                                                    batch_prompts=g["batch_prompts"], max_new_tokens=g["max_new_tokens"])
    if len(outputs) != len(texts) or any(len(group) != config["responses"] for group in outputs):
        raise RuntimeError("generation did not return the scheduled number of responses for every prompt")
    flat = [text for group in outputs for text in group]
    parsed = [parse_generation(text, g["sequence_length"], g["num_states"]) for text in flat]
    return {"seconds": round(seconds, 4), "parsed": parsed, "text": [None if p is not None else text for p, text in zip(parsed, flat)], "all_text": flat}


class LogitDiagnostic:
    """Teacher-forced next-token distributions on fixed prefixes, against those of the unperturbed SFT model.

    A prefix is a prompt followed by an answer (the SFT model's own, cut after
    its closing bracket). The compared positions are those that predict the
    answer's tokens. ``reference()`` stores the SFT model's log-probabilities
    there; ``measure()`` gives, for the model currently in place, per prompt:
    the mean and the largest Kullback-Leibler divergence ``KL(SFT || model)``
    over the positions (temperature 1, float64), the share of positions with
    the same most likely token, and the change of the mean negative
    log-likelihood of the answer.
    """

    def __init__(self, handle, prompt_texts: Sequence[str], answers: Sequence[str], chunk: int) -> None:
        import torch

        from llome_es.sft.tokenization import encode_text

        self.handle, self.chunk = handle, chunk
        self.ids = []
        self.spans = []
        for prompt, answer in zip(prompt_texts, answers):
            head, tail = encode_text(handle.tokenizer, prompt), encode_text(handle.tokenizer, answer)
            if not tail:
                raise RuntimeError("an answer of the reference model has no tokens")
            self.ids.append(head + tail)
            self.spans.append((len(head), len(head) + len(tail)))
        width = max(len(x) for x in self.ids)
        pad = handle.tokenizer.pad_token_id
        self.input_ids = torch.full((len(self.ids), width), pad, dtype=torch.long)
        self.mask = torch.zeros((len(self.ids), width), dtype=torch.long)
        for row, x in enumerate(self.ids):
            self.input_ids[row, : len(x)] = torch.tensor(x, dtype=torch.long)
            self.mask[row, : len(x)] = 1
        self.reference_logp: "list | None" = None
        self.positions = sum(end - start for start, end in self.spans)

    def _logp(self, keep_float32: bool = False):
        """Per prompt, the log-probabilities at the positions that predict its answer's tokens: a float64 log-softmax rounded to float32."""
        import torch

        device = self.handle.device
        out = []
        with torch.no_grad():
            for start in range(0, len(self.ids), self.chunk):
                rows = slice(start, start + self.chunk)
                logits = self.handle.model(input_ids=self.input_ids[rows].to(device), attention_mask=self.mask[rows].to(device)).logits
                for offset, (first, last) in enumerate(self.spans[rows]):
                    out.append(torch.log_softmax(logits[offset, first - 1 : last - 1].double(), dim=-1).float())
        return [x.double() for x in out] if not keep_float32 else out

    def reference(self) -> None:
        # The log-probabilities are computed in float64 and kept in float32 on both sides (the reference's are stored), so the unperturbed model gives exactly zero.
        self.reference_logp = self._logp(keep_float32=True)

    def measure(self) -> dict[str, list[float]]:
        import torch

        if self.reference_logp is None:
            raise RuntimeError("the reference distributions were not stored")
        mean, largest, top1, nll = [], [], [], []
        for row, (logp, ref) in enumerate(zip(self._logp(), self.reference_logp)):
            ref = ref.double()
            kl = (ref.exp() * (ref - logp)).sum(dim=-1).clamp_min(0.0)
            first, last = self.spans[row]
            targets = torch.tensor(self.ids[row][first:last], device=logp.device).unsqueeze(1)
            mean.append(float(kl.mean()))
            largest.append(float(kl.max()))
            top1.append(float((logp.argmax(dim=-1) == ref.argmax(dim=-1)).double().mean()))
            nll.append(float((ref.gather(1, targets) - logp.gather(1, targets)).mean()))
        return {"kl_mean_by_prompt": mean, "kl_max_by_prompt": largest, "top1_agreement_by_prompt": top1, "nll_change_by_prompt": nll}


def answer_of(text: str) -> str:
    """The answer part of a raw generation: up to and including its first closing bracket (the whole text if it has none)."""
    from llome_es.sft.parsing import truncate_after_right_bracket

    return truncate_after_right_bracket(text)


def spectral_record(arms, arm: str, z: np.ndarray, bands) -> dict[str, Any]:
    """Where the effective weight change of ``z`` lies on the singular directions: shares of its squared size by band, outside the span, and zero crossings."""
    basis = arms.basis
    s, m = basis.singular_values(), basis.multipliers()
    rank_index = np.concatenate([np.arange(sl.stop - sl.start) for sl in basis.slices()])
    step = np.concatenate(spectral_step(arms, arm, z))
    inside = float(np.sum((m * step) ** 2))
    total = inside if arm != "rank_scaling" else float(sum(mm * mm * t for mm, t in zip(arms.multipliers, arms.geometry.span_energy(z)["total"])))
    out: dict[str, Any] = {"energy_by_band": {f"{low}-{high}": float(np.sum((m * step)[(rank_index >= low - 1) & (rank_index < high)] ** 2)) / total for low, high in bands},
                           "energy_outside_the_singular_span": max(0.0, 1.0 - inside / total)}
    if arm != "rank_scaling":
        out["fraction_of_coefficients_crossing_zero"] = float(np.mean(s + step < 0))
        out["relative_change_by_singular_rank"] = [float(np.mean((np.abs(step) / s)[rank_index == k])) for k in range(int(rank_index.max()) + 1)]
    return out


# ---------------------------------------------------------------- the generate stage


def run_generate(config: dict, inputs: dict, out_root: Path, handle, arms, *, generate: "Callable | None" = None, limit: "int | None" = None, log=print) -> dict:
    """Generate every unit that is not there yet. Returns the session's record. ``generate`` replaces the generation call in tests."""
    import torch

    from llome_es.es.optimizer import IsotropicGaussian
    from llome_es.es.product_svd import realized_change

    panel = prompts(config, inputs)
    texts, d = [p["prompt"] for p in panel], arms.dimension
    session = {"started": utc_now(), "units": 0, "reference_units": 0, "generation_attempts": 0, "generation_seconds": 0.0, "stopped_at_limit": False}
    per_model = len(texts) * config["responses"]
    for folder in [reference_file(out_root, 0).parent, *sorted({unit_file(out_root, *u).parent for u in unit_names(config)})]:
        folder.mkdir(parents=True, exist_ok=True)

    # the unperturbed SFT reference under every pair's decoding seed
    for space in arms.spaces.values():
        if not space.is_restored():
            raise RuntimeError("a search space is not at the SFT anchor")
    for i in range(config["pairs"]):
        path = reference_file(out_root, i)
        if path.exists():
            continue
        row = generate_outputs(handle, texts, config, seed_of(config, "decoding", i), generate)
        write_json(path, {"pair": i, "decoding_seed": seed_of(config, "decoding", i), "parsed": row["parsed"], "text": row["all_text"],
                          "record": {"seconds": row["seconds"], "finished": utc_now(), "smoke": handle.machine["smoke"]}})
        session["reference_units"] += 1
        session["generation_attempts"] += per_model
        session["generation_seconds"] += row["seconds"]
    first = read_json(reference_file(out_root, 0))
    diagnostic = LogitDiagnostic(handle, texts, [answer_of(first["text"][j * config["responses"]]) for j in range(len(texts))], config["logit_diagnostic"]["chunk_prompts"])
    diagnostic.reference()
    floor = diagnostic.measure()  # the SFT model against itself: exactly zero
    if max(floor["kl_mean_by_prompt"]) != 0.0 or min(floor["top1_agreement_by_prompt"]) != 1.0:
        raise RuntimeError("the logit diagnostic of the unperturbed model against itself is not zero")

    for arm, q, i in unit_names(config):
        path = unit_file(out_root, arm, q, i)
        if path.exists():
            continue
        if limit is not None and session["units"] >= limit:
            session["stopped_at_limit"] = True
            break
        started = time.perf_counter()
        space, sigma = arms.spaces[arm], sigma_for(arms, arm, q)
        distribution = IsotropicGaussian(sigma)
        eps = distribution.direction(d, seed_of(config, "direction", i))
        signs = {}
        for sign in (1, -1):
            z = sign * distribution.offset(eps)
            with space.candidate(z):
                row = generate_outputs(handle, texts, config, seed_of(config, "decoding", i), generate)
                realized = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)
                logit = diagnostic.measure()
            if not space.is_restored():
                raise RuntimeError("the SFT adapter was not restored after a candidate")
            signs["plus" if sign == 1 else "minus"] = {
                "z_sha256": vector_sha256(z.numpy()), "seconds": row["seconds"], "parsed": row["parsed"], "text": row["text"],
                "realized": realized, "analytic": analytic_change(arms, arm, z.numpy()), "spectral": spectral_record(arms, arm, z.numpy(), config["bands"]), "logit": logit}
            session["generation_attempts"] += per_model
            session["generation_seconds"] += row["seconds"]
        write_json(path, {"arm": arm, "target": q, "sigma": sigma, "pair": i, "direction_seed": seed_of(config, "direction", i), "decoding_seed": seed_of(config, "decoding", i),
                          "eps_sha256": vector_sha256(eps.numpy()), "signs": signs,
                          "record": {"seconds": round(time.perf_counter() - started, 3), "finished": utc_now(), "smoke": handle.machine["smoke"]}})
        session["units"] += 1
        log(f"{arm} q {q:g} pair {i}: realized {signs['plus']['realized']['global']:.4f}, parsed {sum(p is not None for p in signs['plus']['parsed'])}/{per_model} "
            f"and {sum(p is not None for p in signs['minus']['parsed'])}/{per_model}")
    for space in arms.spaces.values():
        space.restore_anchor()
    session.update(finished=utc_now(), generation_seconds=round(session["generation_seconds"], 2), logit_positions=diagnostic.positions,
                   peak_gpu_memory_mib=round(torch.cuda.max_memory_allocated(handle.device) / 2**20, 1) if handle.device.type == "cuda" else None)
    return session


def generate(config: dict, args, verified: dict) -> int:
    import torch

    out_root = args.out_dir or ROOT / config["out_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / RUN
    config_hash = sha256(args.config)
    state = read_json(state_path) if state_path.exists() else {"name": config["name"], "config": {"file": recorded(args.config), "sha256": config_hash}, "sessions": []}
    if state["config"]["sha256"] != config_hash:
        raise SystemExit(f"{out_root} was started with another configuration")
    if (out_root / SUMMARY).exists() and all(unit_file(out_root, *u).exists() for u in unit_names(config)):
        raise SystemExit(f"{out_root} holds a finished result; it is not repeated into")
    started = time.perf_counter()
    handle = load_model(config["checkpoint"], checkpoint_roots(args.checkpoint_root), numerics=config["numerics"], manifest=config["manifest"], smoke=args.smoke)
    if handle.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(handle.device)
    arms = build_arms(handle.model, verified["basis"])
    session = run_generate(config, verified["inputs"], out_root, handle, arms, limit=args.limit)
    integrity = {"sft_adapter_restored_bit_for_bit": all(space.is_restored() for space in arms.spaces.values()),
                 "base_weights_unchanged": handle.base_weights_digest() == handle.base_digest, "adapter_file_unchanged": handle.adapter_file_sha256() == config["checkpoint"]["sha256"]}
    session.update(wall_seconds=round(time.perf_counter() - started, 1), machine=handle.machine, code=code_state(), command=" ".join(sys.argv), integrity=integrity,
                   oracle_calls_total=0, packages={n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy")})
    state["sessions"].append(session)
    done = sum(unit_file(out_root, *u).exists() for u in unit_names(config))
    state["units_done"], state["units_scheduled"] = done, len(unit_names(config))
    write_json(state_path, state)
    print(f"{done} of {len(unit_names(config))} units done; this session: {session['units']} units, {session['generation_attempts']} generation attempts, "
          f"{session['generation_seconds']} s of generation, 0 oracle calls; integrity {integrity}")
    return 0 if all(integrity.values()) else 1


# ---------------------------------------------------------------- the summary stage (CPU, no model)


def same_output(a, b, text_a, text_b) -> bool:
    """Two responses agree when both parse to the same sequence, or neither parses and their answers are the same text."""
    if a is not None or b is not None:
        return a is not None and b is not None and list(a) == list(b)
    return answer_of(text_a) == answer_of(text_b)


def behaviour_of(row: dict, reference: dict, panel: Sequence[dict], k: int) -> dict[str, Any]:
    """The oracle-free measures of one model's outputs (``llome_es.es.sampling.behaviour``) and its agreement with the matched SFT reference."""
    from llome_es.es.sampling import behaviour

    out = behaviour(row["parsed"], [p["sequence"] for p in panel], k, reference["parsed"])
    n = len(row["parsed"])
    agree = [same_output(row["parsed"][j], reference["parsed"][j], row["text"][j] or "", reference["text"][j]) for j in range(n)]
    out["agreement_with_sft"] = sum(agree) / n
    out["prompts_with_every_response_as_sft"] = sum(all(agree[j * k : (j + 1) * k]) for j in range(len(panel))) / len(panel)
    return out


def spread(values: Sequence[float]) -> dict[str, float]:
    values = [float(v) for v in values]
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def collect(config: dict, inputs: dict, out_root: Path, *, allow_missing: bool = False) -> dict:
    """Every table of the calibration, from the stored units."""
    panel, k = prompts(config, inputs), config["responses"]
    references = [read_json(reference_file(out_root, i)) for i in range(config["pairs"])]
    sequences = [p["sequence"] for p in panel]
    from llome_es.es.sampling import behaviour

    ref_rows = [behaviour(r["parsed"], sequences, k, references[0]["parsed"]) for r in references]
    other = [sum(same_output(r["parsed"][j], references[0]["parsed"][j], r["text"][j], references[0]["text"][j]) for j in range(len(r["parsed"]))) / len(r["parsed"])
             for r in references[1:]]
    reference = {"models": len(references),
                 **{m: spread([r[m] for r in ref_rows if r[m] is not None]) for m in ("parse_rate", "copy_rate", "unique_per_prompt", "mean_hamming_to_prompt")},
                 "agreement_with_sft_under_another_decoding_seed": spread(other) if other else None}
    cells, missing = [], []
    for arm in config["arms"]:
        for q in config["targets"]:
            units = []
            for i in range(config["pairs"]):
                path = unit_file(out_root, arm, q, i)
                if path.exists():
                    units.append(read_json(path))
                else:
                    missing.append([arm, q, i])
            if not units:
                continue
            models, by_pair, kl_values = [], [], []
            for u in units:
                ref = references[u["pair"]]
                pair_rows = {}
                for name, row in u["signs"].items():
                    b = behaviour_of(row, ref, panel, k)
                    kl = np.array(row["logit"]["kl_mean_by_prompt"])
                    kl_values.append(kl)
                    pair_rows[name] = {**b, "realized_q": row["realized"]["global"], "analytic_q": row["analytic"]["global"], "layers": row["realized"]["by_layer"],
                                       "kl": {**{f"q{int(100 * p)}": float(np.quantile(kl, p)) for p in QUANTILES}, "mean": float(kl.mean()), "max": float(kl.max())},
                                       "kl_max_position": float(np.mean(row["logit"]["kl_max_by_prompt"])), "top1_agreement": float(np.mean(row["logit"]["top1_agreement_by_prompt"])),
                                       "nll_change": float(np.mean(row["logit"]["nll_change_by_prompt"])), "spectral": row["spectral"]}
                    models.append(pair_rows[name])
                plus, minus = u["signs"]["plus"], u["signs"]["minus"]
                n = len(plus["parsed"])
                agreement = sum(same_output(plus["parsed"][j], minus["parsed"][j], plus["text"][j] or "", minus["text"][j] or "") for j in range(n)) / n
                by_pair.append({"pair": u["pair"], "plus_minus_agreement": agreement,
                                **{m: (pair_rows["plus"][m] + pair_rows["minus"][m]) / 2 for m in ("parse_rate", "copy_rate", "agreement_with_sft", "realized_q")},
                                "kl_mean": (pair_rows["plus"]["kl"]["mean"] + pair_rows["minus"]["kl"]["mean"]) / 2})
            measures = ("parse_rate", "copy_rate", "copy_rate_of_parsed", "agreement_with_sft", "prompts_with_every_response_as_sft", "identical_to_reference",
                        "mean_hamming_to_reference", "mean_hamming_to_prompt", "unique_per_prompt", "top1_agreement", "nll_change", "kl_max_position")
            layers = np.array([m["layers"] for m in models])
            pooled = np.concatenate(kl_values)
            cell = {"arm": arm, "target": q, "sigma": units[0]["sigma"], "pairs": len(units), "models": len(models),
                    "behaviour": {m: spread([x[m] for x in models if x[m] is not None]) for m in measures},
                    "plus_minus_agreement": spread([p["plus_minus_agreement"] for p in by_pair]),
                    "realized_q": {**spread([m["realized_q"] for m in models]), "rms": float(np.sqrt(np.mean([m["realized_q"] ** 2 for m in models]))),
                                   "values": [m["realized_q"] for m in models]},
                    "analytic_q": spread([m["analytic_q"] for m in models]),
                    "largest_relative_deviation_of_realized_from_analytic": max(abs(m["realized_q"] - m["analytic_q"]) / m["analytic_q"] for m in models),
                    "layer_q": {"rms_by_layer": np.sqrt(np.mean(layers**2, axis=0)).tolist(), "single_layer_min": float(layers.min()), "single_layer_max": float(layers.max())},
                    "kl": {"over_models": {key: spread([m["kl"][key] for m in models]) for key in ("q50", "mean", "q90", "q95", "q99", "max")},
                           "pooled_over_prompts_and_models": {**{f"q{int(100 * p)}": float(np.quantile(pooled, p)) for p in QUANTILES}, "mean": float(pooled.mean()), "max": float(pooled.max())}},
                    "spectral": {"energy_by_band": {band: statistics.fmean(m["spectral"]["energy_by_band"][band] for m in models) for band in models[0]["spectral"]["energy_by_band"]},
                                 "energy_outside_the_singular_span": statistics.fmean(m["spectral"]["energy_outside_the_singular_span"] for m in models)},
                    "by_pair": by_pair,
                    "by_model": [{"realized_q": m["realized_q"], "kl_mean": m["kl"]["mean"], "agreement_with_sft": m["agreement_with_sft"], "parse_rate": m["parse_rate"]} for m in models]}
            if arm != "rank_scaling":
                cell["spectral"]["fraction_of_coefficients_crossing_zero"] = statistics.fmean(m["spectral"]["fraction_of_coefficients_crossing_zero"] for m in models)
                cell["spectral"]["relative_change_by_singular_rank"] = np.mean([m["spectral"]["relative_change_by_singular_rank"] for m in models], axis=0).tolist()
            cells.append(cell)
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} units are missing, the first {missing[0]}; the generate stage is not finished")
    # What was generated, counted on the stored files (a session that died after writing units is still counted).
    stored = [read_json(unit_file(out_root, *u)) for u in unit_names(config) if unit_file(out_root, *u).exists()]
    per_model = len(panel) * k
    generated = {"reference_attempts": len(references) * per_model, "perturbed_attempts": 2 * len(stored) * per_model,
                 "generation_seconds": sum(r["record"]["seconds"] for r in references) + sum(row["seconds"] for u in stored for row in u["signs"].values())}
    if any(len(r["parsed"]) != per_model for r in references) or any(len(row["parsed"]) != per_model for u in stored for row in u["signs"].values()):
        raise SystemExit("a stored unit does not hold the scheduled number of responses")
    return {"reference": reference, "cells": cells, "missing_units": missing, "generated": generated}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def report(summary: dict) -> str:
    c, ref = summary["setup"], summary["reference"]
    lines = [
        "# ProductSVD, Phase 4: behavioural perturbation calibration (no oracle call)", "",
        f"Configuration `{summary['config']['file']}` (SHA-256 `{summary['config']['sha256'][:16]}`), written by `scripts/product_svd_calibration.py summary`."
        + (" **A functional check on another machine than the manifest's: its numbers are not interpreted.**" if summary["smoke"] else ""), "",
        f"Checkpoint `{c['checkpoint']}`. {c['prompts']} prompts of the frozen GA panel (block 0), {c['responses']} responses each, temperature {c['temperature']:g}, "
        f"{c['pairs']} antithetic pairs per arm and target ({2 * c['pairs']} perturbed models per row). Pair `i` has one coordinate direction and one decoding seed, shared by its two signs,",
        "the arms, the targets and the unperturbed SFT reference. `q` is the relative change of the pooled effective update `B A`; a perturbation is `z = sigma eps`,",
        "never rescaled. Rates are over all scheduled responses unless said otherwise.", "",
        f"Generation attempts: {summary['accounting']['generation_attempts']:,} ({summary['accounting']['perturbed_attempts']:,} perturbed, {summary['accounting']['reference_attempts']:,} reference). "
        f"Oracle evaluations: 0.", "",
        "## The unperturbed SFT reference", "",
        f"Over the {ref['models']} decoding seeds: parse rate {pct(ref['parse_rate']['mean'])} ({pct(ref['parse_rate']['min'])} to {pct(ref['parse_rate']['max'])}), "
        f"copies of the prompt {pct(ref['copy_rate']['mean'])}, distinct parsed outputs per prompt {ref['unique_per_prompt']['mean']:.2f} of {c['responses']}, "
        f"Hamming distance to the prompt {ref['mean_hamming_to_prompt']['mean']:.2f}."
        + (f" Under another decoding seed the SFT model itself agrees with its own outputs in {pct(ref['agreement_with_sft_under_another_decoding_seed']['mean'])} of the responses: "
           "the level a perturbation reaches when it has changed as much as fresh sampling noise does." if ref["agreement_with_sft_under_another_decoding_seed"] else ""), "",
        "## Size of the perturbation", "",
        "Realized on the float32 tensors in the model. \"Deviation\" is the largest relative difference between the realized and the analytic value of one model.", "",
        "| Arm | Target q | sigma | Realized q: RMS | mean | sd over models | min to max | Layer RMS: min to max | Single layer: min to max | Deviation from analytic |", "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in summary["cells"]:
        r, layer = x["realized_q"], x["layer_q"]
        lines.append(f"| {ARM_TITLES[x['arm']]} | {x['target']:g} | {x['sigma']:.4f} | {r['rms']:.4f} | {r['mean']:.4f} | {r['sd']:.4f} | {r['min']:.4f} to {r['max']:.4f} | "
                     f"{min(layer['rms_by_layer']):.4f} to {max(layer['rms_by_layer']):.4f} | {layer['single_layer_min']:.4f} to {layer['single_layer_max']:.4f} | "
                     f"{x['largest_relative_deviation_of_realized_from_analytic']:.1e} |")
    lines += ["", "## Behaviour", "",
              "Means over the perturbed models of a row, with the range over models for the parse rate. \"Same as SFT\": the response is the SFT reference's under the same decoding seed",
              "(the same parsed sequence, or the same unparsed text). \"Plus = minus\": the two signs of a pair give the same response.", "",
              "| Arm | Target q | Parse rate (min to max) | Same as SFT | Plus = minus | Copies of the prompt | Hamming to the prompt | Hamming to the SFT output | Distinct outputs per prompt |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in summary["cells"]:
        b = x["behaviour"]
        lines.append(f"| {ARM_TITLES[x['arm']]} | {x['target']:g} | {pct(b['parse_rate']['mean'])} ({pct(b['parse_rate']['min'])} to {pct(b['parse_rate']['max'])}) | "
                     f"{pct(b['agreement_with_sft']['mean'])} | {pct(x['plus_minus_agreement']['mean'])} | {pct(b['copy_rate']['mean'])} | {b['mean_hamming_to_prompt']['mean']:.2f} | "
                     f"{b['mean_hamming_to_reference']['mean']:.2f} | {b['unique_per_prompt']['mean']:.2f} |")
    lines += ["", "### Variability across directions", "",
              "Standard deviation over the pairs of a row (each pair: the mean of its two signs).", "",
              "| Arm | Target q | Realized q | Parse rate | Same as SFT | Plus = minus | Mean KL |", "|---|---|---|---|---|---|---|"]
    for x in summary["cells"]:
        sd = lambda key: statistics.stdev([p[key] for p in x["by_pair"]]) if len(x["by_pair"]) > 1 else 0.0  # noqa: E731
        lines.append(f"| {ARM_TITLES[x['arm']]} | {x['target']:g} | {sd('realized_q'):.4f} | {pct(sd('parse_rate'))} | {pct(sd('agreement_with_sft'))} | {pct(sd('plus_minus_agreement'))} | {sd('kl_mean'):.4f} |")
    lines += ["", "## Teacher-forced logit diagnostic", "",
              f"`KL(SFT || perturbed)` of the next-token distributions at temperature 1, on the same prefixes for every model: each prompt followed by the answer the SFT model wrote for it "
              f"({summary['accounting']['logit_positions']} positions over {c['prompts']} prompts). A prompt's value is the mean over its positions; the table gives the distribution over prompts,",
              "pooled over the models of a row. \"Same top token\": positions where the most likely token is the SFT model's. \"NLL change\": change of the mean negative log-likelihood of the SFT model's answers (nats).", "",
              "| Arm | Target q | KL median | mean | 90% | 95% | 99% | max | Same top token | NLL change |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in summary["cells"]:
        k, b = x["kl"]["pooled_over_prompts_and_models"], x["behaviour"]
        lines.append(f"| {ARM_TITLES[x['arm']]} | {x['target']:g} | {k['q50']:.4f} | {k['mean']:.4f} | {k['q90']:.4f} | {k['q95']:.4f} | {k['q99']:.4f} | {k['max']:.4f} | "
                     f"{pct(b['top1_agreement']['mean'], 2)} | {b['nll_change']['mean']:+.4f} |")
    bands = list(summary["cells"][0]["spectral"]["energy_by_band"]) if summary["cells"] else []
    lines += ["", "## Where the perturbation lies on the singular directions", "",
              "Share of the squared effective weight change on the singular components of each band (mean over models). For rank scaling the change is projected on the ProductSVD basis;",
              "the rest lies outside its span. \"Crossing zero\": coefficients `s + w z` that become negative.", "",
              "| Arm | Target q | " + " | ".join(f"Components {b}" for b in bands) + " | Outside the span | Coefficients crossing zero | Relative change of component 1, 4, 8, 16 |",
              "|---|---|" + "---|" * (len(bands) + 3)]
    for x in summary["cells"]:
        s = x["spectral"]
        by_rank = s.get("relative_change_by_singular_rank")
        lines.append(f"| {ARM_TITLES[x['arm']]} | {x['target']:g} | " + " | ".join(pct(s["energy_by_band"][b]) for b in bands) + f" | {pct(s['energy_outside_the_singular_span'])} | "
                     + (pct(s["fraction_of_coefficients_crossing_zero"], 2) if "fraction_of_coefficients_crossing_zero" in s else "n/a") + " | "
                     + (", ".join(f"{by_rank[i - 1]:.3f}" for i in (1, 4, 8, 16) if i <= len(by_rank)) if by_rank else "n/a") + " |")
    a = summary["accounting"]
    lines += ["", "## Cost and checks", "",
              f"- {a['sessions']} session(s); generation {a['generation_seconds']:.0f} s, wall {a['wall_seconds']:.0f} s on {a['device']}; peak GPU memory "
              f"{a['peak_gpu_memory_mib'] if a['peak_gpu_memory_mib'] is not None else 'n/a'} MiB. Oracle evaluations: 0 (no oracle object is called).",
              f"- SFT adapter restored bit for bit after every candidate and at the end: {a['integrity']['sft_adapter_restored_bit_for_bit']}. Base weights unchanged: "
              f"{a['integrity']['base_weights_unchanged']}. Adapter file unchanged: {a['integrity']['adapter_file_unchanged']}.",
              f"- Units: {a['units_done']} of {a['units_scheduled']}." + (f" **{len(summary['missing_units'])} units are missing: this is a partial summary.**" if summary["missing_units"] else ""), ""]
    return "\n".join(lines)


def summarize(config: dict, args, verified: dict) -> int:
    out_root = args.out_dir or ROOT / config["out_dir"]
    state = read_json(out_root / RUN)
    if state["config"]["sha256"] != sha256(args.config):
        raise SystemExit(f"{out_root} was generated with another configuration")
    tables = collect(config, verified["inputs"], out_root)
    generated = tables.pop("generated")
    sessions = state["sessions"]
    panel = prompts(config, verified["inputs"])
    fitness = [p["fitness"] for p in panel]
    summary = {
        "name": config["name"], "version": VERSION, "config": {"file": recorded(args.config), "sha256": sha256(args.config)}, "smoke": any(s["machine"]["smoke"] for s in sessions),
        "setup": {"checkpoint": config["checkpoint"]["label"], "basis": config["checkpoint"]["basis"], "prompts": len(panel), "responses": config["responses"],
                  "temperature": config["temperature"], "pairs": config["pairs"], "targets": config["targets"], "arms": config["arms"],
                  "panel_fitness": {f"{f:g}": fitness.count(f) for f in sorted(set(fitness))}, "seeds": {" ".join(str(x) for x in k): v for k, v in seed_schedule(config).items()}},
        **tables,
        "accounting": {"sessions": len(sessions), "generation_attempts": generated["perturbed_attempts"] + generated["reference_attempts"],
                       "perturbed_attempts": generated["perturbed_attempts"], "reference_attempts": generated["reference_attempts"],
                       "generation_seconds": generated["generation_seconds"], "generation_attempts_by_session": [s["generation_attempts"] for s in sessions],
                       "wall_seconds": sum(s["wall_seconds"] for s in sessions), "device": sessions[-1]["machine"]["device"],
                       "peak_gpu_memory_mib": max((s["peak_gpu_memory_mib"] for s in sessions if s["peak_gpu_memory_mib"] is not None), default=None),
                       "logit_positions": sessions[-1]["logit_positions"], "oracle_calls_total": 0, "units_done": state["units_done"], "units_scheduled": state["units_scheduled"],
                       "integrity": {key: all(s["integrity"][key] for s in sessions) for key in sessions[-1]["integrity"]}},
        "record": {"finished": utc_now(), "code": code_state(), "command": " ".join(sys.argv)},
    }
    if summary["accounting"]["generation_attempts"] != scheduled_attempts(config)["total"]:
        raise SystemExit(f"the stored units hold {summary['accounting']['generation_attempts']} generation attempts, the schedule has {scheduled_attempts(config)['total']}")
    (out_root / SUMMARY).write_text(dump(summary), encoding="utf-8", newline="\n")
    (out_root / REPORT).write_text(report(summary), encoding="utf-8", newline="\n")
    print(f"wrote {recorded(out_root / SUMMARY)} and {recorded(out_root / REPORT)}")
    if args.figures:
        from product_svd_figures import figures

        for path in figures(summary, args.figures):
            print(f"wrote {recorded(path)}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.stage == "generate":
        set_numerics_environment(config)
    if args.stage == "freeze":
        ga_labels(config)
        return freeze(config)
    verified = verify(config, checkpoint_roots(args.checkpoint_root))
    if args.stage == "check":
        s = scheduled_attempts(config)
        print(f"check passed: {len(unit_names(config))} units, {s['perturbed']:,} perturbed and {s['reference']:,} reference generation attempts, no oracle call; nothing was generated")
        return 0
    return generate(config, args, verified) if args.stage == "generate" else summarize(config, args, verified)


if __name__ == "__main__":
    sys.exit(main())
