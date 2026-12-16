#!/usr/bin/env python
"""ProductSVD: the stored spectral bases and the correctness checks of the two parameterizations (docs/ES_PRODUCT_SVD.md). No oracle call.

    python scripts/product_svd_checks.py basis --adapter-dir DIR --out data/es/product-svd-basis-v1/LABEL.json   # once per checkpoint; never overwrites
    python scripts/product_svd_checks.py --config configs/diagnostics/product_svd_checks_v1.json check [--checkpoint-root DIR]
    python scripts/product_svd_checks.py --config CONFIG cpu [--out-dir results/es/<new folder>] [--checkpoint-root DIR] [--adapter-only]
    python scripts/product_svd_checks.py --config CONFIG model [--out-dir results/es/<new folder>] [--smoke]

``basis`` decomposes the effective update ``B A`` of every layer of a saved
adapter (float64, CPU) and writes the basis both ProductSVD modes use.

``cpu`` runs the check list on every configured checkpoint, on the base model
with its adapter (CPU; ``--adapter-only`` checks the tensors without loading a
base model): dimension and layer order, the decomposition, the exact anchor,
the effective-weight perturbation of both modes against the explicit ``B A``,
antithetic symmetry, negative coefficients, restoration after candidates and
exceptions, a nonzero committed mean, resume from the stored basis, what must
not change, and independence from the global random state. It also gives the
``sigma`` of every arm for the configured target sizes, the analytic and the
realized (float32) relative change of the effective update over Gaussian
directions, where the perturbation energy goes, and the validation of the
unchanged antithetic estimator on a synthetic quadratic.

``model`` is the real-model check on the GPU (the primary ES checkpoint): at
zero coordinates the logits and a matched-seed generation are those of the SFT
model loaded from its files, bit for bit, before and after candidates,
exceptions and a committed mean. ``--smoke`` runs it on another machine than
the manifest's (the laptop's CPU) and marks the output.

A stage writes into a folder that holds no result of it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from es_v2_followup_common import code_state, derived_seed, read_json, read_jsonl, recorded, set_numerics_environment, sha256, utc_now  # noqa: E402
from product_svd_common import (ARM_TITLES, ARMS, CHECKPOINT_KEYS, adapter_only_model, analytic_change, build_arms, checkpoint_roots, dump, load_model,  # noqa: E402
                                locate_checkpoint, natural, sigma_for, spectral_step, verify_adapter_config)

VERSION = 1
STAGES = ("basis", "check", "cpu", "model")
STREAMS = ("direction", "commit", "toy_direction", "toy_target", "model_decoding")
SEED_RULE = "numpy.random.SeedSequence(master, spawn_key=(stream, *key)).generate_state(1)[0], stream the position in seed.streams"
CONFIG_KEYS = {"name", "kind", "version", "purpose", "checkpoints", "primary", "ga", "seed", "targets", "magnitudes", "bands", "toy", "model_check", "tolerances", "numerics",
               "manifest", "out_dir", "model_out_dir"}
SUMMARY, REPORT, MODEL_CHECK = "summary.json", "report.md", "model_check.json"


# ---------------------------------------------------------------- configuration


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", type=Path)
    p.add_argument("--out-dir", type=Path, help="cpu, model: default the configuration's out_dir or model_out_dir")
    p.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another folder under which checkpoints/sft/<run>/<weights> is looked up (repeatable)")
    p.add_argument("--adapter-only", action="store_true", help="cpu: check the adapter tensors without loading a base model")
    p.add_argument("--smoke", action="store_true", help="model: a functional check on another machine than the manifest's; the output is marked")
    p.add_argument("--adapter-dir", type=Path, help="basis: the saved adapter")
    p.add_argument("--out", type=Path, help="basis: the file to write")
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    config = read_json(path)
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS
    if missing or extra:
        raise SystemExit(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    if config["version"] != VERSION or config["seed"]["streams"] != list(STREAMS) or config["seed"]["rule"] != SEED_RULE:
        raise SystemExit(f"{path}: version {VERSION} and the seed rule and streams of this script are required")
    labels = [c["label"] for c in config["checkpoints"]]
    if len(set(labels)) != len(labels) or config["primary"] not in labels:
        raise SystemExit("checkpoint labels are unique and the primary checkpoint is one of them")
    for c in config["checkpoints"]:
        if set(c) != CHECKPOINT_KEYS | {"basis"}:
            raise SystemExit(f"checkpoint {c.get('label')}: keys {sorted(CHECKPOINT_KEYS | {'basis'})} are required")
    return config


def seed_of(config: dict, stream: str, *key: int) -> int:
    return derived_seed(config["seed"]["master"], STREAMS.index(stream), *key)


def stored_basis(entry: dict):
    from llome_es.es.product_svd import SpectralBasis

    path = ROOT / entry["basis"]["file"]
    if not path.exists():
        raise SystemExit(f"{entry['basis']['file']} is missing; the basis stage writes it")
    if sha256(path) != entry["basis"]["sha256"]:
        raise SystemExit(f"{entry['basis']['file']} is not the basis this configuration pins")
    basis = SpectralBasis.load(path)
    if basis.source_sha256 != entry["sha256"] or basis.dimension != entry["modules"] * entry["rank"]:
        raise SystemExit(f"{entry['basis']['file']} was not computed from checkpoint {entry['label']}")
    return basis


def verify(config: dict, roots, only: "str | None" = None) -> list[dict]:
    """The configured checkpoints (``only``: the one with this label), their stored bases and the GA archive against their pinned hashes."""
    out = []
    for entry in config["checkpoints"]:
        if only is not None and entry["label"] != only:
            continue
        folder = locate_checkpoint(entry, roots)
        adapter = verify_adapter_config(entry, folder)
        basis = stored_basis(entry)
        out.append({"entry": entry, "folder": folder, "adapter": adapter, "basis": basis})
        print(f"{entry['label']}: {folder.as_posix()}, weights hash verified, LoRA multiplier {adapter['multiplier']:g}, basis {entry['basis']['file']} verified "
              f"({basis.dimension} coordinates)")
    ga = ROOT / "data" / "ga_init" / config["ga"]["run"] / "sequences.jsonl"
    if sha256(ga) != config["ga"]["sequences_sha256"]:
        raise SystemExit("the GA archive is not the fixed baseline")
    return out


def ga_prompts(config: dict, n: int) -> list[dict]:
    """The first ``n`` feasible sequences of the GA archive, in file order, as prompts. For forward passes and a short generation; nothing is scored."""
    rows = [r for r in read_jsonl(ROOT / "data" / "ga_init" / config["ga"]["run"] / "sequences.jsonl") if r["feasible"]][:n]
    return [{"sequence": [int(v) for v in r["sequence"]], "prompt": f"<inc> {json.dumps([int(v) for v in r['sequence']])}\n"} for r in rows]


# ---------------------------------------------------------------- the basis stage


def write_basis(args) -> int:
    from llome_es.es.product_svd import ProductSVD

    if not args.adapter_dir or not args.out:
        raise SystemExit("basis needs --adapter-dir and --out")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a stored basis is never rewritten")
    cfg = read_json(args.adapter_dir / "adapter_config.json")
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit("a plain LoRA adapter with one rank and one alpha is required")
    source = sha256(args.adapter_dir / "adapter_model.safetensors")
    space = ProductSVD(adapter_only_model(args.adapter_dir, cfg["lora_alpha"] / cfg["r"]), "additive", source_sha256=source)
    digest = space.basis.save(args.out)
    worst = {k: max(layer.conditioning[k] for layer in space.basis.layers) for k in ("reconstruction_relative_error", "u_orthonormality_error", "v_orthonormality_error",
                                                                                      "lora_a_condition_number", "lora_b_condition_number")}
    print(dump({"file": recorded(args.out), "sha256": digest, "source_sha256": source, "dimension": space.dimension, "layers": len(space.basis.layers), "largest": worst}))
    return 0


# ---------------------------------------------------------------- the check list


def snapshot(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def same(model, state) -> bool:
    import torch

    return all(torch.equal(p.detach(), state[n]) for n, p in model.named_parameters() if "lora_" in n)


def lora_b(space) -> dict[str, np.ndarray]:
    return {b: space.params[b].detach().double().cpu().numpy() for _, b in space.pairs} if hasattr(space, "pairs") else \
        {b: space.params[b].detach().double().cpu().numpy() for b in space.b_names}


def intended_change(arms, arm: str, z: np.ndarray, factors) -> list:
    """Per layer, a function giving the intended change of ``B A`` at ``z`` (float64): ``U diag(w z) V'``, or ``B0 diag(z) A0`` for rank scaling."""
    out = []
    step = z if arm == "rank_scaling" else arms.spaces[arm].weights.numpy() * z
    for f, sl in zip(factors, arms.basis.slices()):
        out.append((lambda f=f, c=step[sl]: (f["b"] * c) @ f["a"]) if arm == "rank_scaling" else (lambda f=f, c=step[sl]: (f["u"] * c) @ f["v"].T))
    return out


def check_list(model, entry: dict, basis, config: dict, *, real: bool, handle=None) -> dict[str, Any]:
    """The correctness checks on one checkpoint. Returns measurements and, under ``passed``, a verdict per item."""
    import torch

    from llome_es.es.optimizer import SearchOptimizer, UpdateSettings, commit_update
    from llome_es.es.parameterization import sample_z
    from llome_es.es.product_svd import ProductSVD, SpectralBasis, compact_svd, realized_change

    tol = config["tolerances"]
    anchor = snapshot(model)
    rng_before = torch.get_rng_state()
    arms = build_arms(model, basis)
    built_without_drawing = bool(torch.equal(torch.get_rng_state(), rng_before))
    d, spaces = arms.dimension, arms.spaces
    factors = basis.factors(spaces["rank_scaling"].reference, arms.pairs)
    slices = basis.slices()
    out: dict[str, Any] = {"label": entry["label"], "real_model": real, "dimension": d, "layers": len(arms.pairs), "ranks": basis.ranks, "lora_multipliers": arms.multipliers}
    passed: dict[str, bool] = {}

    # 1. dimension and layer order
    keys = [layer.layer for layer in basis.layers]
    out["layer_order"] = keys
    passed["1_dimension_and_layer_order"] = (d == entry["modules"] * entry["rank"] and all(s.dimension == d for s in spaces.values()) and keys == sorted(keys, key=natural)
                                             and spaces["product_svd_additive"].b_names == spaces["rank_scaling"].b_names == spaces["product_svd_multiplicative"].b_names)

    # 2, 3. the decomposition against the explicit B A; a basis recomputed now against the stored one
    reconstruction = max(float(np.linalg.norm(f["b"] @ f["a"] - (f["u"] * f["s"]) @ f["v"].T) / np.linalg.norm(f["b"] @ f["a"])) for f in factors)
    explicit_s = max(float(np.abs(np.linalg.svd(f["b"] @ f["a"], compute_uv=False)[: f["s"].size] - f["s"]).max() / f["s"][0]) for f in factors)
    orthonormality = max(max(float(np.abs(f[k].T @ f[k] - np.eye(f["s"].size)).max()) for k in ("u", "v")) for f in factors)
    t_against_pinv = max(float(np.abs(f["t"] - f["v"].T @ np.linalg.pinv(f["a"])).max() / np.abs(f["t"]).max()) for f in factors)
    fresh = SpectralBasis.from_anchor(spaces["rank_scaling"].reference, arms.pairs, arms.multipliers, entry["sha256"])
    recomputed = {"singular_values_relative": max(float(np.abs(a.singular_values - b.singular_values).max() / b.singular_values[0]) for a, b in zip(fresh.layers, basis.layers)),
                  "coefficient_matrices": max(max(float(np.abs(getattr(a, k) - getattr(b, k)).max()) for k in ("left", "right")) for a, b in zip(fresh.layers, basis.layers)),
                  "identical_file": fresh.sha256() == basis.sha256()}
    out["decomposition"] = {"reconstruction_relative_error": reconstruction, "singular_values_against_explicit_svd": explicit_s, "orthonormality_error": orthonormality,
                            "t_against_independent_pseudoinverse": t_against_pinv, "recomputed_on_this_machine": recomputed}
    passed["2_reconstruction"] = reconstruction < tol["decomposition"] and explicit_s < tol["decomposition"] and t_against_pinv < tol["pseudoinverse"]
    passed["3_orthonormality"] = orthonormality < tol["decomposition"]

    # 4. the anchor at zero coordinates, bit for bit
    zero_ok = True
    for arm, space in spaces.items():
        space.set_coordinates(0.3 * sample_z(d, seed_of(config, "commit", 0)))
        zero_ok = zero_ok and not same(model, anchor)
        space.set_coordinates(torch.zeros(d, dtype=torch.float64))
        zero_ok = zero_ok and same(model, anchor) and space.is_restored() and not space.get_coordinates().any()
    passed["4_exact_anchor_at_zero"] = bool(zero_ok)

    # 5, 6. the perturbation of the effective weights against the intended one, and antithetic symmetry (explicit B A, float64)
    explicit: dict[str, Any] = {}
    for arm, space in spaces.items():
        worst_error, worst_symmetry, worst_a = 0.0, 0.0, True
        for q in config["targets"]:
            sigma = sigma_for(arms, arm, q)
            for i in range(config["magnitudes"]["explicit_directions"]):
                z = sigma * sample_z(d, seed_of(config, "direction", i)).numpy()
                tensors = {}
                for sign in (1, -1):
                    with space.candidate(sign * z):
                        tensors[sign] = {b: space.params[b].detach().double().cpu().numpy() for _, b in arms.pairs}
                        worst_a = worst_a and all(torch.equal(space.params[a].detach(), anchor[a]) for a, _ in arms.pairs)
                num = den = sym = 0.0
                for f, (_, b), want in zip(factors, arms.pairs, intended_change(arms, arm, z, factors)):
                    base, target = f["b"] @ f["a"], want()
                    plus, minus = tensors[1][b] @ f["a"] - base, tensors[-1][b] @ f["a"] - base
                    num += float(np.sum((plus - target) ** 2))
                    den += float(np.sum(target**2))
                    sym += float(np.sum((plus + minus) ** 2))
                worst_error, worst_symmetry = max(worst_error, math.sqrt(num / den)), max(worst_symmetry, math.sqrt(sym / den))
        explicit[arm] = {"largest_relative_error_of_the_change": worst_error, "largest_antithetic_asymmetry": worst_symmetry, "lora_a_untouched": bool(worst_a)}
    out["explicit_perturbation"] = explicit
    passed["5_effective_weight_perturbation"] = all(e["largest_relative_error_of_the_change"] < tol["perturbation"] and e["lora_a_untouched"] for e in explicit.values())
    passed["6_antithetic_symmetry"] = all(e["largest_antithetic_asymmetry"] < tol["perturbation"] for e in explicit.values())

    # 7. negative spectral coefficients: the leading direction of every layer reversed to -0.5 s
    negative: dict[str, Any] = {}
    for arm in ARMS[1:]:
        space = spaces[arm]
        z = np.zeros(d)
        for sl in slices:
            z[sl.start] = -1.5 * basis.singular_values()[sl.start] / space.weights.numpy()[sl.start]
        values = space.spectral_values(z).numpy()
        with space.candidate(z):
            finite = all(bool(torch.isfinite(p).all()) for p in space.params.values())
            error = 0.0
            for f, (_, b), sl in zip(factors, arms.pairs, slices):
                realized = compact_svd(f["a"], space.params[b].detach().double().cpu().numpy())["s"]
                error = max(error, float(np.abs(np.sort(realized) - np.sort(np.abs(values[sl]))).max() / f["s"][0]))
        negative[arm] = {"negative_coefficients": int(np.sum(values < 0)), "tensors_finite": finite, "singular_values_are_the_absolute_coefficients_error": error,
                         "restored": bool(space.is_restored())}
    out["negative_coefficients"] = negative
    passed["7_negative_coefficients"] = all(n["negative_coefficients"] == len(slices) and n["tensors_finite"] and n["restored"]
                                            and n["singular_values_are_the_absolute_coefficients_error"] < tol["perturbation"] for n in negative.values())

    # 8, 9. restoration after repeated candidates and exceptions, from the anchor and from a nonzero committed mean
    restoration: dict[str, Any] = {}
    for arm, space in spaces.items():
        raised, verdict = 0, {}
        for committed_mean in (None, 0.05 * sample_z(d, seed_of(config, "commit", 1))):
            ok = True
            if committed_mean is not None:
                space.set_coordinates(committed_mean)
            state = snapshot(model)
            mean = space.get_coordinates()
            for i in range(config["magnitudes"]["restoration_candidates"]):
                z = mean + ((-1) ** i) * sigma_for(arms, arm, config["targets"][-1]) * sample_z(d, seed_of(config, "direction", i))
                try:
                    with space.candidate(z):
                        ok = ok and not same(model, state)
                        if i % 3 == 2:
                            raise RuntimeError("an evaluation that fails")
                except RuntimeError:
                    raised += 1
                ok = ok and same(model, state) and space.is_at_committed() and bool(torch.equal(space.get_coordinates(), mean))
            if committed_mean is not None:
                space.set_coordinates(committed_mean)  # committing the same coordinates again gives the same tensors
                ok = ok and same(model, state)
            space.restore_anchor()
            verdict["anchor" if committed_mean is None else "committed_mean"] = bool(ok and same(model, anchor) and space.is_restored())
        restoration[arm] = {"restored_after_every_candidate_from_the_anchor": verdict["anchor"], "restored_after_every_candidate_from_a_committed_mean": verdict["committed_mean"],
                            "candidates": 2 * config["magnitudes"]["restoration_candidates"], "of_which_raised": raised}
    out["restoration"] = restoration
    passed["8_restoration_after_candidates_and_exceptions"] = all(r["restored_after_every_candidate_from_the_anchor"] and r["of_which_raised"] > 0 for r in restoration.values())
    passed["9_restoration_of_a_nonzero_committed_mean"] = all(r["restored_after_every_candidate_from_a_committed_mean"] for r in restoration.values())

    # 10. resume: the stored basis and a stored optimizer state in a second process's place (a model built again from the adapter file)
    resume_ok = True
    folder = handle["folder"]
    for arm in ARMS[1:]:
        space = spaces[arm]
        optimizer = SearchOptimizer(d, UpdateSettings(step_size=0.05))
        for step in range(2):
            commit_update(space, optimizer, sample_z(d, seed_of(config, "commit", 2 + step)))
        z = optimizer.mean + sigma_for(arms, arm, 0.15) * sample_z(d, seed_of(config, "direction", 0))
        committed = lora_b(space)
        with space.candidate(z):
            candidate = lora_b(space)
        state = json.loads(json.dumps(optimizer.state_dict()))
        space.restore_anchor()
        twin = ProductSVD(adapter_only_model(folder, handle["adapter"]["multiplier"]), space.mode, SpectralBasis.load(ROOT / entry["basis"]["file"]))
        again = SearchOptimizer(d, UpdateSettings(step_size=0.05))
        again.load_state_dict(state)
        twin.set_coordinates(again.mean)
        resume_ok = resume_ok and bool(torch.equal(again.mean, optimizer.mean)) and all(np.array_equal(v, committed[b]) for b, v in lora_b(twin).items())
        with twin.candidate(z):
            resume_ok = resume_ok and all(np.array_equal(v, candidate[b]) for b, v in lora_b(twin).items())
        resume_ok = resume_ok and twin.describe()["basis_sha256"] == entry["basis"]["sha256"]
    passed["10_resume_from_the_stored_basis"] = bool(resume_ok)

    # 11. what must not change
    unchanged = {"adapter_file": sha256(folder / "adapter_model.safetensors") == entry["sha256"], "anchor_copies": all(
        all(torch.equal(space.reference[n], anchor[n]) for n in anchor) for space in spaces.values()), "adapter_in_model": same(model, anchor)}
    if real:
        unchanged["base_weights"] = handle["base_weights_digest"]() == handle["base_digest"]
    out["unchanged"] = unchanged
    passed["11_base_weights_and_sft_files_unchanged"] = all(unchanged.values())

    # 12. independence from the global random state
    hashes = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        np.random.seed(seed)
        before = torch.get_rng_state()
        other = SpectralBasis.from_anchor(spaces["rank_scaling"].reference, arms.pairs, arms.multipliers, entry["sha256"])
        z = sample_z(d, seed_of(config, "direction", 0))
        tensors = spaces["product_svd_multiplicative"].tensors(0.1 * z)
        hashes.append((other.sha256(), z.numpy().tobytes(), [t.numpy().tobytes() for t in tensors.values()], bool(torch.equal(torch.get_rng_state(), before))))
    passed["12_independent_of_the_global_random_state"] = bool(hashes[0] == hashes[1] and hashes[0][3] and built_without_drawing)

    # conditioning of the solve
    cond = lambda key: [layer.conditioning[key] for layer in basis.layers]  # noqa: E731
    out["conditioning"] = {key: {"min": min(cond(key)), "max": max(cond(key))} for key in ("lora_a_condition_number", "lora_b_condition_number", "solve_amplification",
                                                                                         "spectral_norm_of_t", "smallest_relative_gap_of_singular_values")}
    out["conditioning"]["by_layer"] = [dict(layer.conditioning, layer=layer.layer) for layer in basis.layers]

    out["magnitudes"] = magnitudes(arms, config, realized_change)
    out["passed"] = passed
    out["all_passed"] = all(passed.values())
    for space in spaces.values():
        space.restore_anchor()
    return out


def magnitudes(arms, config: dict, realized_change) -> dict[str, Any]:
    """Per arm and target: ``sigma``, the analytic and the realized (float32 tensors) relative change over Gaussian directions, and where the energy goes."""
    from llome_es.es.parameterization import sample_z

    d, n = arms.dimension, config["magnitudes"]["directions"]
    eps = [sample_z(d, seed_of(config, "direction", i)).numpy() for i in range(n)]
    s, m = arms.basis.singular_values(), arms.basis.multipliers()
    slices, bands = arms.basis.slices(), config["bands"]
    rank_index = np.concatenate([np.arange(sl.stop - sl.start) for sl in slices])
    out: dict[str, Any] = {"directions": n, "signs": 2, "sigma": {}, "cells": []}
    for arm in ARMS:
        space = arms.spaces[arm]
        b0_norm = math.sqrt(sum(float(space.reference[b].double().pow(2).sum()) for _, b in arms.pairs))
        for q in config["targets"]:
            sigma = sigma_for(arms, arm, q)
            out["sigma"].setdefault(arm, {})[f"{q:g}"] = sigma
            analytic, realized, layers, deviation, b_change, crossing = [], [], [], 0.0, [], []
            band_energy, relative_by_rank, inside = np.zeros(len(bands) + 1), [], []
            for e in eps:
                for sign in (1, -1):
                    z = sign * sigma * e
                    a = analytic_change(arms, arm, z)
                    with space.candidate(z):
                        r = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)
                        b_change.append(math.sqrt(sum(float((space.params[b].detach().double() - space.reference[b].double()).pow(2).sum()) for _, b in arms.pairs)) / b0_norm)
                    analytic.append(a["global"])
                    realized.append(r["global"])
                    layers.append(a["by_layer"])
                    deviation = max(deviation, abs(r["global"] - a["global"]) / a["global"], max(abs(x - y) / y for x, y in zip(r["by_layer"], a["by_layer"])))
                    step = np.concatenate(spectral_step(arms, arm, z))  # coefficients on the singular directions, in units of B A
                    total = float(np.sum((m * step) ** 2)) if arm != "rank_scaling" else sum(mm * mm * t for mm, t in zip(arms.multipliers, arms.geometry.span_energy(z)["total"]))
                    for k, (low, high) in enumerate(bands):
                        band_energy[k] += float(np.sum((m * step)[(rank_index >= low - 1) & (rank_index < high)] ** 2)) / total
                    band_energy[-1] += 1.0 - float(np.sum((m * step) ** 2)) / total
                    if arm != "rank_scaling":
                        crossing.append(float(np.mean(s + step < 0)))
                        relative_by_rank.append(np.abs(step) / s)
                    else:
                        inside.append(arms.geometry.span_energy(z)["fraction_inside"])
            analytic, realized, layers = np.array(analytic), np.array(realized), np.array(layers)
            cell = {"arm": arm, "target": q, "sigma": sigma, "models": len(analytic),
                    "analytic": {"rms": float(np.sqrt(np.mean(analytic**2))), "mean": float(analytic.mean()), "sd": float(analytic.std(ddof=1)), "min": float(analytic.min()),
                                 "max": float(analytic.max())},
                    "realized": {"rms": float(np.sqrt(np.mean(realized**2))), "mean": float(realized.mean()), "sd": float(realized.std(ddof=1)), "min": float(realized.min()),
                                 "max": float(realized.max())},
                    "largest_relative_deviation_of_realized_from_analytic": deviation,
                    "layer_rms": {"min": float(np.sqrt(np.mean(layers**2, axis=0)).min()), "max": float(np.sqrt(np.mean(layers**2, axis=0)).max())},
                    "single_layer": {"min": float(layers.min()), "max": float(layers.max())},
                    "relative_change_of_lora_b": float(np.mean(b_change)),
                    "energy_by_band": {**{f"{low}-{high}": float(band_energy[k] / len(analytic)) for k, (low, high) in enumerate(bands)},
                                       "outside_the_singular_span": float(band_energy[-1] / len(analytic))}}
            if arm != "rank_scaling":
                by_rank = np.array(relative_by_rank).reshape(len(analytic), -1)
                cell["fraction_of_coefficients_crossing_zero"] = float(np.mean(crossing))
                cell["relative_change_by_singular_rank"] = [float(np.mean(by_rank[:, rank_index == k])) for k in range(int(rank_index.max()) + 1)]
            else:
                cell["fraction_of_energy_inside_the_singular_span"] = {"mean": float(np.mean(inside)), "min": float(np.min(inside)), "max": float(np.max(inside))}
            out["cells"].append(cell)
    return out


# ---------------------------------------------------------------- the estimator on a synthetic quadratic


def toy_validation(config: dict) -> dict[str, Any]:
    """The unchanged antithetic estimator and the RMS-normalized update on ``F = -0.5 ||lambda - lambda_target||^2``, ``lambda = s + w z`` read from the tensors.

    For a quadratic the antithetic difference is exactly ``2 sigma eps'grad``,
    so the estimate is unbiased with ``E||g_hat - grad||^2 = (d + 1) ||grad||^2 / m``.
    """
    import torch

    from llome_es.es.optimizer import IsotropicGaussian, SearchOptimizer, UpdateSettings, commit_update
    from llome_es.es.parameterization import sample_z
    from llome_es.es.product_svd import ProductSVD

    toy = config["toy"]
    state = torch.get_rng_state()
    torch.manual_seed(toy["adapter_seed"])
    model = torch.nn.Module()
    layers = []
    for n_out, r, n_in in toy["shapes"]:
        layer = torch.nn.Module()
        layer.lora_A = torch.nn.ParameterDict({"default": torch.nn.Parameter(torch.randn(r, n_in))})
        layer.lora_B = torch.nn.ParameterDict({"default": torch.nn.Parameter(0.02 * torch.randn(n_out, r))})
        layers.append(layer)
    model.layers = torch.nn.ModuleList(layers)
    torch.set_rng_state(state)

    out: dict[str, Any] = {"shapes": toy["shapes"], "sigma": toy["sigma"], "modes": {}}
    for mode in ("additive", "multiplicative"):
        space = ProductSVD(model, mode)
        d, w, s = space.dimension, space.weights.numpy(), space.basis.singular_values()
        factors = space.basis.factors(space.reference, space.pairs)
        target = s + w * sample_z(d, seed_of(config, "toy_target", 0)).numpy()

        def value() -> float:
            lam = np.concatenate([np.einsum("ij,ij->j", f["u"], (space.params[b].detach().double().numpy() @ f["a"]) @ f["v"]) for f, (_, b) in zip(factors, space.pairs)])
            return -0.5 * float(np.sum((lam - target) ** 2))

        def at(z) -> float:
            with space.candidate(z):
                return value()

        distribution = IsotropicGaussian(toy["sigma"])

        def estimate(mean, seeds):
            directions = [distribution.direction(d, seed) for seed in seeds]
            return distribution.gradient(torch.stack(directions), [at(mean + distribution.offset(e)) - at(mean - distribution.offset(e)) for e in directions]).numpy()

        mean = 0.2 * sample_z(d, seed_of(config, "toy_target", 1))
        exact = -w * (s + w * mean.numpy() - target)
        rows = []
        for k, (m, repetitions) in enumerate(toy["populations"]):
            estimates = np.array([estimate(mean, [seed_of(config, "toy_direction", k, r, i) for i in range(m)]) for r in range(repetitions)])
            pooled = estimates.mean(axis=0)
            rows.append({"directions": m, "repetitions": repetitions, "relative_squared_error": float(np.mean(np.sum((estimates - exact) ** 2, axis=1)) / np.sum(exact**2)),
                         "expected_relative_squared_error": (d + 1) / m,
                         "cosine_of_one_estimate_with_the_gradient_mean": float(np.mean(estimates @ exact / (np.linalg.norm(estimates, axis=1) * np.linalg.norm(exact)))),
                         "cosine_of_the_pooled_estimate": float(pooled @ exact / (np.linalg.norm(pooled) * np.linalg.norm(exact))),
                         "norm_ratio_of_the_pooled_estimate": float(np.linalg.norm(pooled) / np.linalg.norm(exact)),
                         "pooled_squared_error_over_its_expectation": float(np.sum((pooled - exact) ** 2) / ((d + 1) * np.sum(exact**2) / (m * repetitions)))})
        optimizer = SearchOptimizer(d, UpdateSettings(step_size=toy["step_size"], normalize=True))
        trajectory = [value()]
        for step in range(toy["updates"]):
            commit_update(space, optimizer, estimate(optimizer.mean, [seed_of(config, "toy_direction", 100 + step, 0, i) for i in range(toy["update_directions"])]))
            trajectory.append(value())
        before = optimizer.mean.clone()
        zero = commit_update(space, optimizer, distribution.gradient(torch.stack([distribution.direction(d, i) for i in range(8)]), [0.0] * 8))
        errors = [r["relative_squared_error"] for r in rows]
        out["modes"][mode] = {
            "dimension": d, "estimates": rows, "objective_along_normalized_updates": trajectory,
            "zero_differences_skipped_and_mean_unchanged": bool(zero["skipped"] and torch.equal(optimizer.mean, before) and space.is_at_committed()),
            "passed": {"error_matches_theory": all(abs(r["relative_squared_error"] / r["expected_relative_squared_error"] - 1) < toy["error_tolerance"] for r in rows),
                       "error_falls_with_the_population": all(a > b for a, b in zip(errors, errors[1:])),
                       "pooled_estimate_is_the_gradient": all(r["pooled_squared_error_over_its_expectation"] < 9 for r in rows) and rows[-1]["cosine_of_the_pooled_estimate"] > 0.97,
                       "sign_is_correct": all(r["cosine_of_the_pooled_estimate"] > 0 for r in rows),
                       "normalized_updates_approach_the_target": trajectory[-1] > 0.5 * trajectory[0],
                       "zero_differences_make_no_update": bool(zero["skipped"] and torch.equal(optimizer.mean, before))}}
        space.restore_anchor()
    out["same_estimator_in_both_modes"] = "llome_es.es.optimizer.IsotropicGaussian.gradient (gradient.antithetic_gradient_vector), unchanged"
    out["all_passed"] = all(all(mode["passed"].values()) for mode in out["modes"].values())
    return out


# ---------------------------------------------------------------- report


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(summary: dict) -> str:
    lines = ["# ProductSVD: correctness checks on the project checkpoints (CPU, no oracle call)", "",
             f"Configuration `{summary['config']['file']}` (SHA-256 `{summary['config']['sha256'][:16]}`), written by `scripts/product_svd_checks.py cpu`. Oracle evaluations: 0.", "",
             "Per layer `B0 A0 = U diag(s) V'` (compact SVD of the SFT adapter's update, float64). Both modes realize `B(z) A0 = B0 A0 + U diag(w z) V'` through",
             "`lora_B(z) = B0 + (U * (w z)) T`, `T = V' pinv(A0)`, with `lora_A` fixed. Additive: `w = sqrt(sum s^2 / d)` for every coordinate (pooled over all layers).",
             "Multiplicative: `w_i = s_i`. Coordinates: layer by layer in the model's order, by descending singular value within a layer.", ""]
    for cp in summary["checkpoints"]:
        lines += [f"## {cp['label']}", "",
                  f"{cp['layers']} layers, rank {cp['ranks'][0]}, {cp['dimension']} coordinates in every arm; LoRA multiplier {cp['lora_multipliers'][0]:g} in every layer: "
                  f"{len(set(cp['lora_multipliers'])) == 1}. Checked on {'the base model with its adapter' if cp['real_model'] else 'the adapter tensors alone'}.", "",
                  "| Check | Result | Measured |", "|---|---|---|"]
        dec, exp, neg, cond = cp["decomposition"], cp["explicit_perturbation"], cp["negative_coefficients"], cp["conditioning"]
        svd_arms = ARMS[1:]
        measured = {
            "1_dimension_and_layer_order": f"{cp['dimension']} = {cp['layers']} x {cp['ranks'][0]}; the layer order of rank scaling",
            "2_reconstruction": f"relative error {dec['reconstruction_relative_error']:.1e}; singular values against an explicit SVD {dec['singular_values_against_explicit_svd']:.1e}; "
                                f"`T` against an independent pseudoinverse {dec['t_against_independent_pseudoinverse']:.1e}",
            "3_orthonormality": f"largest deviation of `U'U` and `V'V` from the identity {dec['orthonormality_error']:.1e}",
            "4_exact_anchor_at_zero": "bit for bit in all three arms",
            "5_effective_weight_perturbation": "relative error of the realized change against the intended one, largest: "
                                               + ", ".join(f"{ARM_TITLES[a].lower()} {exp[a]['largest_relative_error_of_the_change']:.1e}" for a in ARMS) + "; `lora_A` untouched",
            "6_antithetic_symmetry": "`|dM(+z) + dM(-z)| / |dM(z)|`, largest: " + ", ".join(f"{ARM_TITLES[a].lower()} {exp[a]['largest_antithetic_asymmetry']:.1e}" for a in ARMS),
            "7_negative_coefficients": "; ".join(f"{ARM_TITLES[a].lower()}: {neg[a]['negative_coefficients']} reversed directions, the update's singular values are the "
                                                 f"absolute coefficients within {neg[a]['singular_values_are_the_absolute_coefficients_error']:.1e}" for a in svd_arms),
            "8_restoration_after_candidates_and_exceptions": "; ".join(f"{ARM_TITLES[a].lower()}: {cp['restoration'][a]['candidates']} candidates, {cp['restoration'][a]['of_which_raised']} raised"
                                                                      for a in ARMS),
            "9_restoration_of_a_nonzero_committed_mean": "the committed tensors come back bit for bit after every candidate",
            "10_resume_from_the_stored_basis": "a model built again from the adapter file, the stored basis and the stored optimizer state give the committed tensors and a candidate bit for bit",
            "11_base_weights_and_sft_files_unchanged": ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in cp["unchanged"].items()),
            "12_independent_of_the_global_random_state": "the basis, a direction and a candidate are the same under two global seeds, and none draws from the global generator",
        }
        for key, ok in cp["passed"].items():
            lines.append(f"| {key.split('_', 1)[0]}. {key.split('_', 1)[1].replace('_', ' ')} | {'pass' if ok else '**FAIL**'} | {measured[key]} |")
        rec = dec["recomputed_on_this_machine"]
        lines += ["", f"The basis recomputed on this machine against the stored file: singular values within {rec['singular_values_relative']:.1e} (relative), coefficient matrices within "
                      f"{rec['coefficient_matrices']:.1e}; identical file: {rec['identical_file']}.", "",
                  "### Conditioning of the solve", "",
                  f"`T = V' pinv(A0)` is a triangular solve with the `R` factor of `A0'`. Over the layers: condition number of `lora_A` {cond['lora_a_condition_number']['min']:.2f} to "
                  f"{cond['lora_a_condition_number']['max']:.2f}, of `lora_B` {cond['lora_b_condition_number']['min']:.1f} to {cond['lora_b_condition_number']['max']:.1f}; "
                  f"`1 / s_min(A0)` (the largest `lora_B` change per unit of effective weight change) {cond['solve_amplification']['min']:.3f} to {cond['solve_amplification']['max']:.3f}; "
                  f"smallest gap between neighbouring singular values, relative to `s_1`, {cond['smallest_relative_gap_of_singular_values']['min']:.1e}.", "",
                  "### Matched perturbation sizes", "",
                  f"`q` is the relative change of the pooled effective update. {cp['magnitudes']['directions']} Gaussian directions, both signs, the same coordinate vectors in every arm; "
                  "nothing is rescaled to an exact norm. \"Realized\" is measured on the float32 tensors in the model.", "",
                  "| Arm | Target q | sigma | Analytic q: RMS | mean | sd | min to max | Realized q: RMS | Largest deviation of realized from analytic | Layer RMS: min to max | Change of `lora_B` |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cp["magnitudes"]["cells"]:
            a, r = c["analytic"], c["realized"]
            lines.append(f"| {ARM_TITLES[c['arm']]} | {c['target']:g} | {c['sigma']:.4f} | {a['rms']:.4f} | {a['mean']:.4f} | {a['sd']:.4f} | {a['min']:.4f} to {a['max']:.4f} | {r['rms']:.4f} | "
                         f"{c['largest_relative_deviation_of_realized_from_analytic']:.1e} | {c['layer_rms']['min']:.4f} to {c['layer_rms']['max']:.4f} | {pct(c['relative_change_of_lora_b'])} |")
        bands = list(cp["magnitudes"]["cells"][0]["energy_by_band"])
        lines += ["", "### Where the perturbation energy goes", "",
                  "Share of the squared effective weight change on the singular components of each band (mean over the perturbed models); for rank scaling the rest lies outside",
                  "the span of the singular directions. \"Crossing zero\": coefficients `s + w z` that become negative.", "",
                  "| Arm | Target q | " + " | ".join(f"Components {b}" if "-" in b else "Outside the singular span" for b in bands) + " | Coefficients crossing zero | "
                  "Relative change of component 1, 4, 8, 16 |", "|---|---|" + "---|" * (len(bands) + 2)]
        for c in cp["magnitudes"]["cells"]:
            by_rank = c.get("relative_change_by_singular_rank")
            ranks = ", ".join(f"{by_rank[k - 1]:.3f}" for k in (1, 4, 8, 16) if k <= len(by_rank)) if by_rank else "n/a"
            lines.append(f"| {ARM_TITLES[c['arm']]} | {c['target']:g} | " + " | ".join(pct(c["energy_by_band"][b]) for b in bands) + " | "
                         + (pct(c["fraction_of_coefficients_crossing_zero"]) if "fraction_of_coefficients_crossing_zero" in c else "n/a") + f" | {ranks} |")
        lines.append("")
    toy = summary["toy"]
    lines += ["## The unchanged estimator on a synthetic quadratic", "",
              f"A synthetic full-rank adapter (layers {toy['shapes']}), `F = -0.5 |lambda - lambda_target|^2` with `lambda = s + w z` read from the tensors in the model, sigma {toy['sigma']}.",
              "The estimate is `IsotropicGaussian.gradient` on measured antithetic differences, the code path of the ES runs; the exact gradient is `-w (lambda - lambda_target)`.",
              "For a quadratic, `E|g_hat - grad|^2 = (d + 1) |grad|^2 / m`.", "",
              "| Mode | Directions m | Repetitions | Relative squared error | Expected (d + 1) / m | Cosine of one estimate (mean) | Cosine of the pooled estimate | Norm ratio of the pooled estimate |",
              "|---|---|---|---|---|---|---|---|"]
    for mode, result in toy["modes"].items():
        for r in result["estimates"]:
            lines.append(f"| {mode} | {r['directions']} | {r['repetitions']} | {r['relative_squared_error']:.3f} | {r['expected_relative_squared_error']:.3f} | "
                         f"{r['cosine_of_one_estimate_with_the_gradient_mean']:.3f} | {r['cosine_of_the_pooled_estimate']:.4f} | {r['norm_ratio_of_the_pooled_estimate']:.3f} |")
    lines.append("")
    for mode, result in toy["modes"].items():
        t = result["objective_along_normalized_updates"]
        lines.append(f"- {mode}: RMS-normalized updates take `F` from {t[0]:.4g} to {t[-1]:.4g} in {len(t) - 1} updates; zero reward differences make no update: "
                     f"{result['zero_differences_skipped_and_mean_unchanged']}; checks: " + ", ".join(f"{k.replace('_', ' ')} {'pass' if v else '**FAIL**'}" for k, v in result["passed"].items()) + ".")
    lines += ["", f"All checks passed: {summary['all_passed']}.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the stages


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def run_cpu(config: dict, args, verified: list[dict]) -> int:
    out_dir = args.out_dir or ROOT / config["out_dir"]
    if (out_dir / SUMMARY).exists():
        raise SystemExit(f"{out_dir} holds a result; a finished result is not repeated into")
    started = time.perf_counter()
    checkpoints = []
    for item in verified:
        entry = item["entry"]
        handle = {"folder": item["folder"], "adapter": item["adapter"]}
        if args.adapter_only:
            model = adapter_only_model(item["folder"], item["adapter"]["multiplier"])
        else:
            loaded = load_model(entry, checkpoint_roots(args.checkpoint_root), device="cpu")
            model = loaded.model
            handle.update(base_digest=loaded.base_digest, base_weights_digest=loaded.base_weights_digest)
        result = check_list(model, entry, item["basis"], config, real=not args.adapter_only, handle=handle)
        result["checkpoint"] = {k: entry[k] for k in ("base_model", "revision", "run", "weights", "sha256")}
        result["basis"] = entry["basis"]
        checkpoints.append(result)
        print(f"{entry['label']}: " + ", ".join(f"{k.split('_', 1)[0]} {'ok' if v else 'FAIL'}" for k, v in result["passed"].items()), flush=True)
        del model
    toy = toy_validation(config)
    import importlib.metadata

    summary = {"name": config["name"], "version": VERSION, "config": {"file": recorded(args.config), "sha256": sha256(args.config)}, "checkpoints": checkpoints, "toy": toy,
               "all_passed": all(c["all_passed"] for c in checkpoints) and toy["all_passed"], "oracle_calls_total": 0,
               "record": {"finished": utc_now(), "seconds": round(time.perf_counter() - started, 1), "code": code_state(), "command": " ".join(sys.argv),
                          "packages": {n: importlib.metadata.version(n) for n in ("torch", "numpy", "peft", "transformers")}}}
    write_text(out_dir / SUMMARY, dump(summary))
    write_text(out_dir / REPORT, report(summary))
    print(f"wrote {recorded(out_dir / SUMMARY)} and {recorded(out_dir / REPORT)}; all passed: {summary['all_passed']}")
    return 0 if summary["all_passed"] else 1


def run_model(config: dict, args, verified: list[dict]) -> int:
    """The real-model check: zero coordinates reproduce the SFT model's logits and matched-seed generation; candidates and a committed mean are restored."""
    import torch

    from llome_es.es.parameterization import sample_z
    from llome_es.es.product_svd import realized_change
    from llome_es.es.sampling import generate_texts
    from llome_es.sft.tokenization import encode_text, left_pad

    out_dir = args.out_dir or ROOT / config["model_out_dir"]
    if (out_dir / MODEL_CHECK).exists():
        raise SystemExit(f"{out_dir} holds a result; a finished result is not repeated into")
    item = next(v for v in verified if v["entry"]["label"] == config["primary"])
    entry, mc = item["entry"], config["model_check"]
    started = time.perf_counter()
    handle = load_model(entry, checkpoint_roots(args.checkpoint_root), numerics=config["numerics"], manifest=config["manifest"], smoke=args.smoke)
    model, tokenizer, device = handle.model, handle.tokenizer, handle.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prompts = ga_prompts(config, mc["prompts"])
    texts = [p["prompt"] for p in prompts]
    batch = {k: v.to(device) for k, v in left_pad([encode_text(tokenizer, t) for t in texts], tokenizer.pad_token_id).items()}
    seeds = [seed_of(config, "model_decoding", i) for i in range(mc["decoding_seeds"])]
    attempts = 0

    @torch.no_grad()
    def logits() -> torch.Tensor:
        return model(**batch).logits.detach().clone()

    def generation(seed: int) -> list[list[str]]:
        nonlocal attempts
        attempts += len(texts) * mc["responses"]
        return generate_texts(model, tokenizer, texts, k=mc["responses"], temperature=mc["temperature"], seed=seed, batch_prompts=mc["batch_prompts"],
                              max_new_tokens=mc["max_new_tokens"])[0]

    # the SFT model as loaded from its files, before any search space exists
    sft_logits, sft_outputs = logits(), {seed: generation(seed) for seed in seeds}
    repeatable = bool(torch.equal(logits(), sft_logits)) and all(generation(seed) == sft_outputs[seed] for seed in seeds)
    arms = build_arms(model, item["basis"])
    d = arms.dimension

    def is_sft() -> dict[str, bool]:
        return {"logits_bit_for_bit": bool(torch.equal(logits(), sft_logits)), "generation_identical": all(generation(seed) == sft_outputs[seed] for seed in seeds)}

    results: dict[str, Any] = {}
    for arm, space in arms.spaces.items():
        r: dict[str, Any] = {}
        space.set_coordinates(torch.zeros(d, dtype=torch.float64))
        r["zero_coordinates"] = {**is_sft(), "tensors_bit_for_bit": bool(space.is_restored())}
        sigma = sigma_for(arms, arm, mc["q"])
        changed, sizes = [], []
        for i in range(mc["directions"]):
            eps = sample_z(d, seed_of(config, "direction", i))
            for sign in (1, -1):
                z = sign * sigma * eps
                with space.candidate(z):
                    difference = float((logits() - sft_logits).abs().max())
                    outputs = generation(seeds[0])
                    realized = realized_change(space.params, space.reference, arms.pairs, arms.multipliers)["global"]
                    analytic = analytic_change(arms, arm, z.numpy())["global"]
                changed.append({"direction": i, "sign": sign, "largest_logit_difference": difference,
                                "outputs_changed": sum(a != b for x, y in zip(outputs, sft_outputs[seeds[0]]) for a, b in zip(x, y)), "of": len(texts) * mc["responses"]})
                sizes.append({"analytic_q": analytic, "realized_q": realized, "relative_deviation": abs(realized - analytic) / analytic})
        r["candidates"] = changed
        r["sizes"] = sizes
        r["after_candidates"] = {**is_sft(), "tensors_bit_for_bit": bool(space.is_restored())}
        try:
            with space.candidate(sigma * sample_z(d, seed_of(config, "direction", 0))):
                raise RuntimeError("an evaluation that fails")
        except RuntimeError:
            pass
        r["after_an_exception"] = {**is_sft(), "tensors_bit_for_bit": bool(space.is_restored())}
        mean = 0.05 * sample_z(d, seed_of(config, "commit", 1))
        space.set_coordinates(mean)
        committed_logits, committed_outputs = logits(), generation(seeds[0])
        with space.candidate(mean + sigma * sample_z(d, seed_of(config, "direction", 1))):
            moved = not bool(torch.equal(logits(), committed_logits))
        r["committed_mean"] = {"differs_from_sft": not bool(torch.equal(committed_logits, sft_logits)), "candidate_differs": moved,
                               "restored_logits_bit_for_bit": bool(torch.equal(logits(), committed_logits)), "restored_generation_identical": generation(seeds[0]) == committed_outputs,
                               "tensors_at_committed": bool(space.is_at_committed())}
        space.restore_anchor()
        r["after_restoring_the_anchor"] = {**is_sft(), "tensors_bit_for_bit": bool(space.is_restored())}
        r["passed"] = (all(r["zero_coordinates"].values()) and all(r["after_candidates"].values()) and all(r["after_an_exception"].values())
                       and all(r["after_restoring_the_anchor"].values()) and all(c["largest_logit_difference"] > 0 for c in changed)
                       and all(s["relative_deviation"] < config["tolerances"]["magnitude"] for s in sizes)
                       and r["committed_mean"]["differs_from_sft"] and r["committed_mean"]["candidate_differs"] and r["committed_mean"]["restored_logits_bit_for_bit"]
                       and r["committed_mean"]["restored_generation_identical"] and r["committed_mean"]["tensors_at_committed"])
        results[arm] = r
        print(f"{arm}: {'pass' if r['passed'] else 'FAIL'}", flush=True)
    unchanged = {"base_weights": handle.base_weights_digest() == handle.base_digest, "adapter_file": handle.adapter_file_sha256() == entry["sha256"]}
    out = {"name": config["name"], "stage": "model", "checkpoint": entry["label"], "config": {"file": recorded(args.config), "sha256": sha256(args.config)},
           "basis": entry["basis"], "prompts": len(texts), "responses_per_prompt": mc["responses"], "temperature": mc["temperature"], "decoding_seeds": seeds,
           "sft_model_repeatable": repeatable, "arms": results, "unchanged": unchanged,
           "all_passed": bool(repeatable and all(r["passed"] for r in results.values()) and all(unchanged.values())),
           "generation_attempts": attempts, "oracle_calls_total": 0,
           "record": {"finished": utc_now(), "seconds": round(time.perf_counter() - started, 1), "machine": handle.machine, "code": code_state(), "command": " ".join(sys.argv),
                      "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None}}
    write_text(out_dir / MODEL_CHECK, dump(out))
    print(f"wrote {recorded(out_dir / MODEL_CHECK)}; all passed: {out['all_passed']}; {attempts} generation attempts, 0 oracle calls")
    return 0 if out["all_passed"] else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stage == "basis":
        return write_basis(args)
    if not args.config:
        raise SystemExit("--config is required")
    config = load_config(args.config)
    if args.stage == "model":
        set_numerics_environment(config)
    # The model stage needs the primary checkpoint only: the other one is not on the pod.
    verified = verify(config, checkpoint_roots(args.checkpoint_root), only=config["primary"] if args.stage == "model" else None)
    if args.stage == "check":
        print("check passed; nothing was computed")
        return 0
    return run_cpu(config, args, verified) if args.stage == "cpu" else run_model(config, args, verified)


if __name__ == "__main__":
    sys.exit(main())
