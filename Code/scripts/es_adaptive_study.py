"""CPU studies of the adaptive diagonal Gaussian ES (M5; docs/ES_ADAPTIVE.md, docs/LLOME_ADAPTIVE_ES_INSTRUCTIONS.md, section 16). No model, no oracle call, no GPU.

Three parts, each written to its own file of the output folder:

``synthetic``
    The three configurations (isotropic; adaptive; adaptive with the trace
    renormalized) on a linear and an anisotropic quadratic objective, with the
    same standardized draws in the three, through ``adaptive_es_update`` of
    ``llome_es.es.diagonal``: the code a run uses, not a copy.

``historical``
    The covariance gradient the finished isotropic populations would have
    given (``l = 0``): the fixed-state collections of M4D-V4A and V4B and the
    rounds of the arms of M4D-V5, V6 and V7. The standardized draws are
    regenerated from the saved direction seeds or read from the saved bank,
    and the recorded mean gradient is reproduced from them first; a source
    whose gradient is not reproduced is reported and not analysed.

``calibration``
    The covariance learning rate that gives a first update of a chosen
    coordinate RMS, from the historical gradients, and what one such update
    from ``l = 0`` does to the distribution, with and without the trace
    renormalization.

Everything here is read from finished result folders (never written) and is
diagnostic: no number of it is an input of a run. A historical population was
drawn from the isotropic distribution around the mean its run had then; each
is one hypothetical first update, and the rounds of a run are not replayed as
an adaptive trajectory.

    python scripts/es_adaptive_study.py --config configs/diagnostics/es_adaptive_cpu_v1.json --check
    python scripts/es_adaptive_study.py --config configs/diagnostics/es_adaptive_cpu_v1.json --out-dir results/es/m5-adaptive-cpu-v1 [--parts synthetic,historical,calibration]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llome_es.es.diagonal import (  # noqa: E402
    LOG_SCALE_ESTIMATOR,
    MEAN_ESTIMATOR,
    DistributionError,
    adaptive_es_update,
    component_grams,
    expected_weight_perturbation,
    log_scale_gradient,
    normalize_log_scale,
    scale_summary,
)
from llome_es.es.gradient import antithetic_gradient_vector  # noqa: E402
from llome_es.es.parameterization import sample_z  # noqa: E402

PARTS = ("synthetic", "historical", "calibration")
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
CONFIGURATIONS = {"A": dict(learn=False, normalize=False), "B": dict(learn=True, normalize=False), "C": dict(learn=True, normalize=True)}
REPRODUCED = 1e-12  # a recovered mean gradient is the recorded one within this, relative to its largest entry (sums pass through a BLAS kernel: not bit for bit)


# ---------------------------------------------------------------- small helpers


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=1)
        f.write("\n")


def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x)))


def cosine(a, b) -> "float | None":
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else None


def correlation(a, b) -> "float | None":
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None


def quantiles(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {f"q{int(100 * q):02d}" if 0 < q < 1 else ("min" if q == 0 else "max"): float(np.quantile(x, q)) for q in QUANTILES}


def spread(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else None, "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "standard_error": float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else None}


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def log_gradient(eps: torch.Tensor, pair_means) -> np.ndarray:
    return log_scale_gradient(eps, [float(v) for v in pair_means]).numpy()


# ---------------------------------------------------------------- part 1: synthetic optimization


def objective(kind: str, dimension: int, spec: dict, rng: np.random.Generator) -> dict:
    """A test objective to maximize, with what is known of it in closed form."""
    if kind == "linear":
        a = rng.standard_normal(dimension)
        a = spec["gradient_norm"] * a / np.linalg.norm(a)
        return {"kind": kind, "a": a, "f": lambda z: z @ a, "gradient": lambda mu: a, "expected": lambda mu, s2, sigma: float(mu @ a),
                "log_scale_gradient": lambda s2, sigma: np.zeros(dimension)}
    if kind == "quadratic":
        lo, hi = spec["curvature_range"]
        h = np.exp(rng.permutation(np.linspace(math.log(lo), math.log(hi), dimension)))  # log-spaced curvatures in a random order of the coordinates
        target = rng.standard_normal(dimension)
        target = spec["target_rms"] * target / rms(target)
        return {"kind": kind, "h": h, "target": target, "f": lambda z: -0.5 * (((z - target) ** 2) @ h), "gradient": lambda mu: -h * (mu - target),
                "expected": lambda mu, s2, sigma: float(-0.5 * (((mu - target) ** 2) @ h) - 0.5 * sigma**2 * (s2 @ h)),
                "log_scale_gradient": lambda s2, sigma: -(sigma**2) * h * s2}
    raise ValueError(f"unknown objective {kind!r}")


def synthetic_run(obj: dict, dimension: int, spec: dict, eps_bank: np.ndarray, noise_bank: np.ndarray, config: str, rate: "float | None") -> dict:
    """One trajectory of one configuration on one objective, on a given bank of standardized draws (rounds, directions, coordinates)."""
    sigma, eta_mu, flags = spec["sigma"], spec["mean_update_rms"], CONFIGURATIONS[config]
    mu, log_s = torch.zeros(dimension, dtype=torch.float64), torch.zeros(dimension, dtype=torch.float64)
    rows, failed = [], None
    for t in range(eps_bank.shape[0]):
        eps = torch.from_numpy(eps_bank[t])
        s = torch.exp(log_s)
        offsets = (sigma * (s * eps)).numpy()
        noise = noise_bank[t]  # one value per pair, shared by its two signs: it cancels in D and stays in M (pairwise common random numbers)
        j_plus = np.array([obj["f"](mu.numpy() + o) for o in offsets]) + noise
        j_minus = np.array([obj["f"](mu.numpy() - o) for o in offsets]) + noise
        s2 = np.exp(2 * log_s.numpy())
        truth_mu, truth_l = obj["gradient"](mu.numpy()), obj["log_scale_gradient"](s2, sigma)
        try:
            new_mu, new_log_s, record = adaptive_es_update(mu, log_s, eps, j_plus.tolist(), j_minus.tolist(), sigma, eta_mu, rate if flags["learn"] else None,
                                                           flags["learn"], flags["normalize"])
        except DistributionError as error:
            failed = {"round": t + 1, "error": str(error)}
            break
        state = scale_summary(log_s, sigma)
        rows.append({"round": t + 1, "objective_at_mean": float(obj["f"](mu.numpy())), "expected_objective": obj["expected"](mu.numpy(), s2, sigma),
                     "mean_displacement_rms": rms(mu.numpy()), "trace_over_isotropic": state["trace_over_isotropic"], "sigma_eff": state["sigma_eff"],
                     "scale_min": state["scale"]["min"], "scale_median": state["scale"]["median"], "scale_max": state["scale"]["max"], "condition_number": state["condition_number"],
                     "entropy_change": state["entropy_change"], "mean_gradient_cosine": cosine(record["mean_gradient"].numpy(), truth_mu),
                     "log_scale_gradient_cosine": cosine(record["log_scale_gradient"].numpy(), truth_l),
                     "log_scale_gradient_rms": rms(record["log_scale_gradient"].numpy()),
                     "log_scale_vs_log_curvature": correlation(log_s.numpy(), np.log(obj["h"])) if "h" in obj and log_s.any() else None})
        mu, log_s = new_mu, new_log_s
    s2 = np.exp(2 * log_s.numpy())
    state = scale_summary(log_s, sigma)
    final = {"objective_at_mean": float(obj["f"](mu.numpy())), "expected_objective": obj["expected"](mu.numpy(), s2, sigma), "mean_displacement_rms": rms(mu.numpy()),
             "trace_over_isotropic": state["trace_over_isotropic"], "sigma_eff": state["sigma_eff"], "scale": state["scale"], "condition_number": state["condition_number"],
             "entropy_change": state["entropy_change"], "log_scale_rms": state["log_scale_rms"],
             "log_scale_vs_log_curvature": correlation(log_s.numpy(), np.log(obj["h"])) if "h" in obj and log_s.any() else None}
    return {"rows": rows, "final": final, "failed": failed}


def synthetic(config: dict) -> dict:
    """Part 1. Per case (objective, dimension, noise, horizon): the three configurations on the same draws, over independent replications."""
    spec = config["synthetic"]
    cases = []
    for case_index, case in enumerate(spec["cases"]):
        dimension, rounds, m = case["dimension"], case["rounds"], spec["directions"]
        arms: dict[str, list] = {}
        rates = []
        for rep in range(spec["replications"]):
            rng = np.random.default_rng([spec["seed"], case_index, rep])
            obj = objective(case["objective"], dimension, case, rng)
            eps_bank = rng.standard_normal((rounds, m, dimension))
            # The pair noise: a multiple of the standard deviation the pair averages of the first round have without noise.
            first = np.array([(obj["f"](spec["sigma"] * e) + obj["f"](-spec["sigma"] * e)) / 2 for e in eps_bank[0]])
            scale = case["pair_noise"] * (float(first.std(ddof=1)) if first.std() > 0 else spec["sigma"] * float(np.linalg.norm(obj["gradient"](np.zeros(dimension)))) / math.sqrt(dimension))
            noise_bank = scale * rng.standard_normal((rounds, m))
            # The learning rate of B and C: the one that makes the first update's coordinate RMS the case's target on this bank (the same number in both).
            if "learning_rate" in case:  # a fixed rate: for a case whose covariance gradient is zero up to rounding, where a rate from the first update would be meaningless
                rate = case["learning_rate"]
            else:
                first_gradient = log_gradient(torch.from_numpy(eps_bank[0]), first + noise_bank[0])
                rate = case["first_update_rms"] / rms(first_gradient)
            rates.append(rate)
            for name in CONFIGURATIONS:
                arms.setdefault(name, []).append(synthetic_run(obj, dimension, spec, eps_bank, noise_bank, name, rate if name != "A" else None))
        summary = {}
        for name, runs in arms.items():
            done = [r for r in runs if r["failed"] is None]
            keys = ("objective_at_mean", "expected_objective", "mean_displacement_rms", "trace_over_isotropic", "sigma_eff", "condition_number", "entropy_change", "log_scale_rms",
                    "log_scale_vs_log_curvature")
            summary[name] = {
                "replications": len(runs), "failed": [r["failed"] for r in runs if r["failed"] is not None],
                "final": {k: spread([r["final"][k] for r in done]) for k in keys},
                "final_scale": {k: spread([r["final"]["scale"][k] for r in done]) for k in ("min", "q05", "median", "q95", "max")},
                "mean_gradient_cosine": spread([np.mean([row["mean_gradient_cosine"] for row in r["rows"] if row["mean_gradient_cosine"] is not None]) for r in done]),
                "log_scale_gradient_cosine": spread([np.mean([row["log_scale_gradient_cosine"] for row in r["rows"] if row["log_scale_gradient_cosine"] is not None])
                                                     for r in done if any(row["log_scale_gradient_cosine"] is not None for row in r["rows"])]),
                "by_round": [{"round": t + 1, **{k: float(np.mean([r["rows"][t][k] for r in done if len(r["rows"]) > t]))
                                                 for k in ("objective_at_mean", "expected_objective", "trace_over_isotropic", "sigma_eff", "condition_number", "entropy_change")}}
                             for t in sorted({*range(0, rounds, max(1, rounds // 15)), rounds - 1}) if any(len(r["rows"]) > t for r in done)],
            }
        # Paired over the replications: the same objective, the same draws and the same pair noise in the three configurations.
        paired = {}
        for name in ("B", "C"):
            pairs = [(x["final"], a["final"]) for x, a in zip(arms[name], arms["A"]) if x["failed"] is None and a["failed"] is None]
            paired[f"{name}_minus_A"] = {k: spread([x[k] - a[k] for x, a in pairs]) for k in ("objective_at_mean", "expected_objective")}
        fixed = {"learning_rate_fixed": case["learning_rate"]} if "learning_rate" in case else {}
        cases.append({**{k: v for k, v in case.items() if k != "learning_rate"}, **fixed, "directions": m, "learning_rate": spread(rates), "configurations": summary, "paired": paired})
    return {"what": "synthetic iterative optimization: the three configurations on the same standardized draws; rewards are the objective plus, where stated, a noise term "
                    "shared by the two signs of a pair (as a decoding seed is)",
            "sigma": spec["sigma"], "mean_update_rms": spec["mean_update_rms"], "directions": spec["directions"], "replications": spec["replications"], "seed": spec["seed"],
            "estimators": {"mean": MEAN_ESTIMATOR, "log_scale": LOG_SCALE_ESTIMATOR},
            "learning_rate_rule": "per replication, the rate that gives the first update of the log standard deviations the case's coordinate RMS (first_update_rms); B and C use the same",
            "cases": cases}


# ---------------------------------------------------------------- part 2: historical populations


def describe_gradient(eps: torch.Tensor, pair_means: np.ndarray, rng: np.random.Generator, permutations: int, layers: int) -> dict:
    """The covariance gradient of one population at ``l = 0`` beside what pair averages unrelated to the directions give (the averages permuted over the directions)."""
    m, d = eps.shape
    g = log_gradient(eps, pair_means)
    sd = float(np.std(pair_means, ddof=1))
    by_layer = g.reshape(layers, -1)
    stat = {"rms": rms(g), "mean": float(g.mean()), "max_abs": float(np.abs(g).max()), "largest_layer_mean_abs": float(np.abs(by_layer.mean(axis=1)).max())}
    null = {k: [] for k in stat}
    for _ in range(permutations):
        p = log_gradient(eps, rng.permutation(pair_means))
        null["rms"].append(rms(p)), null["mean"].append(abs(float(p.mean()))), null["max_abs"].append(float(np.abs(p).max()))
        null["largest_layer_mean_abs"].append(float(np.abs(p.reshape(layers, -1).mean(axis=1)).max()))
    observed = {"rms": stat["rms"], "mean": abs(stat["mean"]), "max_abs": stat["max_abs"], "largest_layer_mean_abs": stat["largest_layer_mean_abs"]}
    return {
        "directions": m, "dimension": d, "pair_mean": float(np.mean(pair_means)), "pair_mean_sd": sd,
        "rms": stat["rms"], "norm": float(np.linalg.norm(g)), "mean": stat["mean"], "max_abs": stat["max_abs"], "quantiles": quantiles(g),
        "fraction_positive": float((g > 0).mean()),
        "rms_expected_without_signal": sd * math.sqrt(2.0 / (m - 1)),  # each coordinate is sum_i c_i (eps_ij^2 - 1) / (m - 1): variance 2 S^2 / (m - 1) when c is unrelated to eps
        "rms_over_expected_without_signal": stat["rms"] / (sd * math.sqrt(2.0 / (m - 1))) if sd > 0 else None,
        "permutation": {"permutations": permutations,
                        **{f"{k}_p": (1 + sum(v >= observed[k] for v in null[k])) / (1 + permutations) for k in null},
                        "rms_null_mean": float(np.mean(null["rms"])), "rms_null_q95": float(np.quantile(null["rms"], 0.95))},
        # If a share rho of the variance of the pair averages were a diagonal quadratic function of the directions (M_i = c + sum_j q_j eps_ij^2 + noise), the expected
        # squared size would be 1 + rho (m - 1) / d times the permutations' (the estimate is then 2 q plus the same sampling noise). Solved for rho; it scatters around
        # zero without a signal and is only meaningful averaged over many populations.
        "diagonal_share_estimate": (stat["rms"] ** 2 / float(np.mean(np.square(null["rms"]))) - 1.0) * d / (m - 1) if sd > 0 else None,
        "by_layer": {"mean": by_layer.mean(axis=1).tolist(), "rms": np.sqrt((by_layer**2).mean(axis=1)).tolist()},
        "vector": g.tolist(),
    }


def run_rounds(run_dir: Path, sigma: float, dimension: int) -> "tuple[list[dict], list[str]]":
    """The populations of a run of the V5 loop: per round the standardized draws (from their seeds), the prompt rewards, and the check against the recorded gradient."""
    out, files = [], []
    for path in sorted(run_dir.glob("rounds/round_*/training.json")):
        tr = read_json(path)
        files.append(path.relative_to(ROOT).as_posix())
        eps = torch.stack([sample_z(dimension, seed) for seed in tr["direction_seeds"]])
        plus, minus = np.asarray(tr["prompt_plus"], dtype=np.float64), np.asarray(tr["prompt_minus"], dtype=np.float64)  # direction, replicate, prompt
        if plus.ndim == 2:  # a loop without decoding replicates (M4D-V2): one replicate
            plus, minus = plus[:, None, :], minus[:, None, :]
        j_plus, j_minus = plus.mean(axis=(1, 2)), minus.mean(axis=(1, 2))
        recovered = antithetic_gradient_vector(eps, (j_plus - j_minus).tolist(), sigma).numpy()
        recorded = np.asarray(tr["gradient"], dtype=np.float64)
        scale = float(np.abs(recorded).max())
        error = float(np.abs(recovered - recorded).max())
        out.append({"round": tr["round"], "eps": eps, "plus": plus, "minus": minus, "mean_gradient_error": error, "mean_gradient_scale": scale,
                    "reproduced": error <= REPRODUCED * scale if scale > 0 else error == 0.0, "mean_gradient_norm": float(np.linalg.norm(recorded))})
    return out, files


def historical_run(name: str, config: dict, rng: np.random.Generator) -> dict:
    h = config["historical"]
    run_dir = ROOT / "results" / "es" / name
    if not run_dir.exists():
        return {"run": name, "available": False, "why": "the folder is not on this machine"}
    rounds, files = run_rounds(run_dir, config["sigma"], config["dimension"])
    if not rounds:
        return {"run": name, "available": False, "why": "no rounds/round_NN/training.json (the per-prompt rewards of the population are not in git)"}
    rows, previous = [], None
    for r in rounds:
        row = {"round": r["round"], "mean_gradient_reproduced": bool(r["reproduced"]), "mean_gradient_max_abs_error": r["mean_gradient_error"],
               "mean_gradient_norm": r["mean_gradient_norm"], "replicates": int(r["plus"].shape[1]), "prompts": int(r["plus"].shape[2])}
        if not r["reproduced"]:
            rows.append({**row, "analysed": False})
            continue
        replicate_means = (r["plus"].mean(axis=2) + r["minus"].mean(axis=2)) / 2.0  # direction, replicate
        pair_means = replicate_means.mean(axis=1)
        g = describe_gradient(r["eps"], pair_means, rng, h["permutations"], h["layers"])
        if replicate_means.shape[1] == 2:
            a, b = log_gradient(r["eps"], replicate_means[:, 0]), log_gradient(r["eps"], replicate_means[:, 1])
            g["replicate_agreement"] = {"cosine": cosine(a, b), "pair_mean_correlation": correlation(replicate_means[:, 0], replicate_means[:, 1])}
        half = r["plus"].shape[2] // 2  # two halves of the prompts on the same directions and seeds: not independent of the decoding seed, reported beside the replicates
        ma, mb = (r["plus"][:, :, :half].mean(axis=(1, 2)) + r["minus"][:, :, :half].mean(axis=(1, 2))) / 2, (r["plus"][:, :, half:].mean(axis=(1, 2)) + r["minus"][:, :, half:].mean(axis=(1, 2))) / 2
        g["prompt_halves"] = {"cosine": cosine(log_gradient(r["eps"], ma), log_gradient(r["eps"], mb)), "pair_mean_correlation": correlation(ma, mb)}
        g["cosine_with_the_previous_round"] = cosine(g["vector"], previous) if previous is not None else None
        previous = g["vector"]
        rows.append({**row, "analysed": True, **g})
    done = [r for r in rows if r.get("analysed")]
    p = [r["permutation"]["rms_p"] for r in done]
    return {
        "run": name, "available": True, "rounds": len(rows), "analysed": len(done), "files": len(files),
        "every_mean_gradient_reproduced": all(r["mean_gradient_reproduced"] for r in rows), "largest_mean_gradient_error": max(r["mean_gradient_max_abs_error"] for r in rows),
        "directions": done[0]["directions"] if done else None, "replicates": rows[0]["replicates"], "prompts": rows[0]["prompts"],
        "rms": spread([r["rms"] for r in done]), "rms_by_round": [r["rms"] for r in done], "pair_mean_sd_by_round": [r["pair_mean_sd"] for r in done],
        "rms_over_expected_without_signal": spread([r["rms_over_expected_without_signal"] for r in done]),
        "permutation_p_of_the_rms": {"values": p, "at_most_0.05": sum(v <= 0.05 for v in p), "expected_at_most_0.05_without_signal": 0.05 * len(p)},
        "permutation_p_of_the_mean": {"at_most_0.05": sum(r["permutation"]["mean_p"] <= 0.05 for r in done)},
        "permutation_p_of_the_largest_layer_mean": {"at_most_0.05": sum(r["permutation"]["largest_layer_mean_abs_p"] <= 0.05 for r in done)},
        "replicate_cosine": spread([r["replicate_agreement"]["cosine"] for r in done if "replicate_agreement" in r]),
        "consecutive_round_cosine": spread([r["cosine_with_the_previous_round"] for r in done]),
        "cosine_of_two_unrelated_vectors_sd": 1.0 / math.sqrt(config["dimension"]),
        "by_round": [{k: v for k, v in r.items() if k != "vector"} for r in rows],
        "vectors": {str(r["round"]): r["vector"] for r in done},
    }


def variance_components(m: np.ndarray) -> dict:
    """One-way components of the pair averages ``M[i, r]`` (direction, decoding replicate): how much of their variance belongs to the direction."""
    n, r = m.shape
    between, within = r * float(m.mean(axis=1).var(ddof=1)), float(m.var(axis=1, ddof=1).mean())
    return {"directions": n, "replicates": r, "grand_mean": float(m.mean()), "sd_of_the_replicate_average_over_directions": float(m.mean(axis=1).std(ddof=1)),
            "sd_within_a_direction_over_replicates": math.sqrt(within), "f_ratio": between / within if within > 0 else None,
            "f_ratio_sd_without_a_direction_effect": math.sqrt(2.0 / (n - 1) + 2.0 / (n * (r - 1))),
            "intraclass_correlation": (between - within) / (between + (r - 1) * within) if between + (r - 1) * within > 0 else None,
            "what": "between: r times the variance over directions of the replicate average; within: the variance over decoding replicates of one direction. An F ratio of 1 and an "
                    "intraclass correlation of 0 mean the pair averages differ between directions as decoding noise alone makes them differ"}


def historical_v4a(config: dict, rng: np.random.Generator) -> dict:
    h = config["historical"]
    path = ROOT / h["v4a"]["gradient"]
    if not path.exists():
        return {"source": "m4d-v4a", "available": False, "why": f"{h['v4a']['gradient']} is not on this machine"}
    g = read_json(path)
    eps = torch.tensor(g["directions"], dtype=torch.float64)
    rewards = np.asarray(g["rewards"], dtype=np.float64)  # direction, replicate, sign, prompt
    bank = np.asarray(g["bank"])
    j = rewards.mean(axis=3)
    d = j[:, :, 0] - j[:, :, 1]
    recorded = read_json(ROOT / h["v4a"]["summary"])["estimator"]["full_estimate"]["norm"]
    recovered = float(np.linalg.norm(antithetic_gradient_vector(eps, d.mean(axis=1).tolist(), g["sigma"]).numpy()))
    reproduced = float(np.abs(d - np.asarray(g["D"])).max()) <= 1e-15 and abs(recovered - recorded) <= REPRODUCED * recorded
    out = {"source": "m4d-v4a", "available": True, "file": h["v4a"]["gradient"], "sha256": sha256(path), "state": "the SFT adapter (z = 0), the 64 GA prompts of round 1 of M4D-V3",
           "shape": {"directions": int(rewards.shape[0]), "replicates": int(rewards.shape[1]), "prompts": int(rewards.shape[3])},
           "mean_gradient_reproduced": bool(reproduced), "mean_gradient_norm": {"recovered": recovered, "recorded": recorded},
           "differences_max_abs_error": float(np.abs(d - np.asarray(g["D"])).max())}
    if not reproduced:
        return {**out, "analysed": False}
    m = (j[:, :, 0] + j[:, :, 1]) / 2.0  # direction, replicate
    replicates = m.shape[1]
    selections = {"bank_a": bank == "a", "bank_b": bank == "b", "both": np.ones(len(bank), dtype=bool)}
    out["variance_components"] = {name: variance_components(m[idx]) for name, idx in selections.items()}
    out["estimates"] = {}
    for name, idx in selections.items():
        e = eps[torch.from_numpy(idx)]
        est = describe_gradient(e, m[idx].mean(axis=1), rng, h["permutations"], h["layers"])
        halves = [c for c in itertools.combinations(range(replicates), replicates // 2) if 0 in c]  # every split of the replicates into two halves, once
        est["replicate_halves_cosine"] = spread([cosine(log_gradient(e, m[idx][:, list(c)].mean(axis=1)), log_gradient(e, m[idx][:, [k for k in range(replicates) if k not in c]].mean(axis=1)))
                                                 for c in halves])
        est["replicate_halves_cosine"]["note"] = "the splits share observations: their spread is not a standard error"
        est["single_replicate_pairs_cosine"] = spread([cosine(log_gradient(e, m[idx][:, a]), log_gradient(e, m[idx][:, b])) for a, b in itertools.combinations(range(replicates), 2)])
        est["by_replicate_count"] = {str(k): {"rms": rms(log_gradient(e, m[idx][:, :k].mean(axis=1))), "pair_mean_sd": float(m[idx][:, :k].mean(axis=1).std(ddof=1))}
                                     for k in (1, 2, 4, replicates)}
        out["estimates"][name] = est
    ea, eb = eps[torch.from_numpy(selections["bank_a"])], eps[torch.from_numpy(selections["bank_b"])]
    ma, mb = m[selections["bank_a"]].mean(axis=1), m[selections["bank_b"]].mean(axis=1)
    observed = cosine(log_gradient(ea, ma), log_gradient(eb, mb))
    null = [cosine(log_gradient(ea, rng.permutation(ma)), log_gradient(eb, rng.permutation(mb))) for _ in range(h["permutations"])]
    out["banks"] = {"cosine": observed, "permutation_null": {"permutations": h["permutations"], "sd": float(np.std(null)), "q025": float(np.quantile(null, 0.025)),
                                                             "q975": float(np.quantile(null, 0.975)),
                                                             "p_two_sided": (1 + sum(abs(v) >= abs(observed) for v in null)) / (1 + h["permutations"])},
                    "cosine_of_two_unrelated_vectors_sd": 1.0 / math.sqrt(eps.shape[1]),
                    "by_replicate_count": {str(k): cosine(log_gradient(ea, m[selections["bank_a"]][:, :k].mean(axis=1)), log_gradient(eb, m[selections["bank_b"]][:, :k].mean(axis=1)))
                                           for k in (1, 2, 4, replicates)},
                    "what": "two independent banks of 32 directions at the same state, each with 8 decoding replicates: the cosine of their two covariance gradients"}
    return {**out, "analysed": True}


def historical_v4b(config: dict, rng: np.random.Generator) -> list[dict]:
    h = config["historical"]
    out = []
    for state, relative in h["v4b"]["gradients"].items():
        path = ROOT / relative
        if not path.exists():
            out.append({"source": "m4d-v4b", "state": state, "available": False, "why": f"{relative} is not on this machine (it is not in git)"})
            continue
        g = read_json(path)
        bank = torch.tensor(g["directions"], dtype=torch.float64)
        entry = {"source": "m4d-v4b", "state": state, "available": True, "file": relative, "sha256": sha256(path), "families": {}}
        recorded = read_json(path.parent / "policies.json")["estimators"]  # the study's own estimators: their norms are the check of the recovered observations
        for family, f in g["families"].items():
            if f["estimator"] != "antithetic":
                entry["families"][family] = {"analysed": False, "why": "forward differences: one perturbed model per direction, no antithetic pair, so no pair average M_i"}
                continue
            rewards = np.array(f["reward"], dtype=np.float64)  # direction, sign, prompt; a direction evaluated on fewer prompts has no value beyond them
            counts = np.asarray(f["prompts_per_direction"])
            rows = {}
            for k in sorted(set(counts.tolist())):
                idx = np.where(counts >= k)[0]
                e = bank[torch.from_numpy(idx)]
                part = rewards[idx][:, :, :k]
                pair_means = part.mean(axis=(1, 2))
                label = f"{'S' if f['decoding'] == 'stochastic' else 'G'}-AT-{k}"  # the study's estimator on this allocation: these directions, their first k prompts
                norm = float(np.linalg.norm(antithetic_gradient_vector(e, (part[:, 0].mean(axis=1) - part[:, 1].mean(axis=1)).tolist(), g["sigma"]).numpy()))
                reproduced = label in recorded and recorded[label]["directions"] == len(idx) and abs(norm - recorded[label]["norm"]) <= REPRODUCED * max(recorded[label]["norm"], 1e-300)
                if not reproduced:
                    rows[str(k)] = {"analysed": False, "estimator": label, "mean_gradient_norm": {"recovered": norm, "recorded": recorded.get(label, {}).get("norm")}}
                    continue
                est = {"analysed": True, "estimator": label, "mean_gradient_norm": {"recovered": norm, "recorded": recorded[label]["norm"]},
                       **describe_gradient(e, pair_means, rng, h["permutations"], h["layers"])}
                n = len(idx)
                first, second = log_gradient(e[: n // 2], pair_means[: n // 2]), log_gradient(e[n // 2:], pair_means[n // 2:])
                pa, pb = part[:, :, 0::2].mean(axis=(1, 2)), part[:, :, 1::2].mean(axis=(1, 2))
                est["direction_halves_cosine"] = cosine(first, second)
                est["prompt_halves"] = {"cosine": cosine(log_gradient(e, pa), log_gradient(e, pb)), "pair_mean_correlation": correlation(pa, pb)}
                rows[str(k)] = {k2: v for k2, v in est.items() if k2 != "vector"}
            entry["families"][family] = {"analysed": True, "decoding": f["decoding"], "by_prompt_count": rows,
                                         "note": "nested: the directions evaluated on at least that many prompts, on their first prompts"}
        out.append(entry)
    return out


def historical(config: dict) -> dict:
    """Part 2."""
    h = config["historical"]
    rng = np.random.default_rng(h["seed"])
    runs = [historical_run(name, config, rng) for name in h["runs"]]
    rounds = [r for run in runs if run["available"] for r in run["by_round"] if r.get("analysed")]
    p = [r["permutation"]["rms_p"] for r in rounds]
    pooled = {
        "rounds": len(rounds), "runs": sum(run["available"] for run in runs),
        "rms_over_expected_without_signal": spread([r["rms_over_expected_without_signal"] for r in rounds]),
        "permutation_p_of_the_rms_at_most_0.05": sum(v <= 0.05 for v in p), "expected_without_signal": 0.05 * len(p),
        "permutation_p_of_the_rms_quantiles": quantiles(p) if p else None,
        "diagonal_share_estimate": {**spread([r["diagonal_share_estimate"] for r in rounds]),
                                    "what": "the share of the variance of the pair averages that a diagonal quadratic dependence on the directions would have to carry to give "
                                            "the observed squared size of g_l, (RMS^2 / mean permuted RMS^2 - 1) d / (m - 1), averaged over the rounds; one population cannot "
                                            "resolve it (a share of 1 raises the expected squared size by (m - 1) / d only)"},
        "replicate_cosine": spread([r["replicate_agreement"]["cosine"] for r in rounds if "replicate_agreement" in r]),
        "replicate_pair_mean_correlation": spread([r["replicate_agreement"]["pair_mean_correlation"] for r in rounds if "replicate_agreement" in r]),
        "consecutive_round_cosine": spread([r["cosine_with_the_previous_round"] for r in rounds]),
        "note": "the rounds of a run are not independent draws of one quantity (the mean moves, the panel changes); the standard errors treat them as if they were and are a "
                "rough guide only",
    }
    return {
        "what": "the covariance gradient g_l of finished isotropic populations at l = 0, beside the same statistic with the pair averages permuted over the directions",
        "estimator": LOG_SCALE_ESTIMATOR, "sigma": config["sigma"], "dimension": config["dimension"], "permutations": h["permutations"], "seed": h["seed"],
        "verification": "the recorded mean gradient is recomputed from the recovered draws and rewards first; a source is analysed only when it is reproduced",
        "runs": runs, "pooled": pooled, "v4a": historical_v4a(config, rng), "v4b": historical_v4b(config, rng),
        "unavailable": [{"source": name, "why": why} for name, why in h["not_available"].items()]
                       + [{"source": r["run"], "why": r["why"]} for r in runs if not r["available"]],
    }


# ---------------------------------------------------------------- part 3: learning-rate calibration


def adapter_grams(config: dict) -> "tuple[list[torch.Tensor] | None, dict]":
    """The component Gram matrices of the SFT adapter, from its file (no base model)."""
    a = config["adapter"]
    path = ROOT / a["file"]
    if not path.exists():
        return None, {"available": False, "why": f"{a['file']} is not on this machine"}
    digest = sha256(path)
    if digest != a["sha256"]:
        raise SystemExit(f"{a['file']} is not the adapter the configuration names")
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    b_names = sorted((n for n in tensors if "lora_B" in n), key=lambda n: int(n.split(".layers.")[1].split(".")[0]))
    grams = component_grams(tensors, b_names)
    return grams, {"available": True, "file": a["file"], "sha256": digest, "layers": len(grams), "ranks": [int(g.shape[0]) for g in grams], "lora_scaling": a["alpha"] / a["rank"]}


def one_step(gradient: np.ndarray, rate: float, sigma: float, grams, scaling: float, groups) -> dict:
    """What one update from ``l = 0`` with this gradient and rate leaves, unconstrained and with the trace renormalized."""
    raw = torch.from_numpy(rate * gradient)
    out = {"update_rms": rms(raw.numpy()), "update_max_abs": float(raw.abs().max())}
    for name, log_s, shift in (("unconstrained", raw, None), ("normalized", *normalize_log_scale(raw))):
        state = scale_summary(log_s, sigma, groups)
        entry = {"scale_min": state["scale"]["min"], "scale_q05": state["scale"]["q05"], "scale_median": state["scale"]["median"], "scale_q95": state["scale"]["q95"],
                 "scale_max": state["scale"]["max"], "scale_ratio": state["scale_ratio"], "condition_number": state["condition_number"],
                 "trace_over_isotropic": state["trace_over_isotropic"], "sigma_eff": state["sigma_eff"], "entropy_change": state["entropy_change"],
                 "normalization_shift": shift,
                 "layer_scale_rms": {"min": min(g["rms_scale"] for g in state["by_layer"]), "max": max(g["rms_scale"] for g in state["by_layer"])}}
        if grams is not None:
            entry["expected_weight_perturbation_over_isotropic"] = expected_weight_perturbation(grams, log_s, sigma, scaling)["ratio_to_isotropic"]
        out[name] = entry
    return out


def calibration(config: dict, history: dict) -> dict:
    """Part 3. From the historical gradients of the reference allocation: the rate for each target update size, and one-step updates at those rates."""
    c = config["calibration"]
    sigma, d = config["sigma"], config["dimension"]
    grams, adapter = adapter_grams(config)
    scaling = adapter.get("lora_scaling", 1.0)
    groups = adapter.get("ranks") or [d // config["historical"]["layers"]] * config["historical"]["layers"]
    runs = {r["run"]: r for r in history["runs"] if r["available"] and r["analysed"]}
    missing = [name for name in c["reference_runs"] if name not in runs]
    reference = [runs[name] for name in c["reference_runs"] if name in runs]
    if not reference:
        return {"available": False, "why": f"none of the reference runs is available: {missing}"}
    sizes = {r["run"]: r["rms_by_round"] for r in reference}
    pooled = np.array([v for values in sizes.values() for v in values])
    first = np.array([values[0] for values in sizes.values()])
    primary = runs.get(c["primary_run"])
    out = {
        "what": "the covariance learning rate eta_l that gives RMS(eta_l g_l) a target value, from the covariance gradients of the finished runs with the reference allocation "
                "(32 directions, 64 prompts, two decoding replicates at 0.6); each round is one hypothetical first update from l = 0, not a step of a trajectory",
        "reference_runs": list(sizes), "missing_reference_runs": missing, "adapter": adapter,
        "gradient_rms": {"round_1": spread(first), "all_rounds": spread(pooled), "by_run": {name: {"round_1": v[0], "median": float(np.median(v)), "min": min(v), "max": max(v),
                                                                                              "largest_over_round_1": max(v) / v[0]} for name, v in sizes.items()},
                         "note": "the gradient's size follows the spread of the pair averages, which grows with the rounds as the rewards do: a fixed rate gives larger updates later"},
        "targets": [],
    }
    for target in c["targets"]:
        entry = {"target_update_rms": target, "rate_at_round_1": target / float(np.median(first)), "rate_at_the_median_round": target / float(np.median(pooled)),
                 "rate_at_the_largest_round": target / float(pooled.max())}
        out["targets"].append(entry)
    # One-step updates at each candidate rate, over the rounds of the primary run.
    out["candidate_rates"] = []
    for rate in c["candidate_rates"]:
        entry = {"rate": rate, "update_rms": {name: {"round_1": rate * v[0], "median": rate * float(np.median(v)), "max": rate * max(v)} for name, v in sizes.items()}}
        if primary is not None:
            steps = [one_step(np.asarray(primary["vectors"][k]), rate, sigma, grams, scaling, groups) for k in sorted(primary["vectors"], key=int)]
            entry["one_step_updates_of_the_primary_run"] = {
                "run": primary["run"], "rounds": len(steps), "update_rms": spread([s["update_rms"] for s in steps]),
                **{mode: {k: spread([s[mode][k] for s in steps]) for k in ("scale_min", "scale_max", "scale_ratio", "condition_number", "trace_over_isotropic", "sigma_eff",
                                                                           "entropy_change", *(["expected_weight_perturbation_over_isotropic"] if grams is not None else []))}
                   for mode in ("unconstrained", "normalized")},
                "round_1": steps[0], "largest": max(steps, key=lambda s: s["update_rms"]),
            }
            # If the gradients of the rounds were independent noise of the sizes measured, the log standard deviations after the horizon would have this coordinate RMS
            # (variances add). An arithmetic bound from the sizes alone: the vectors are not applied one after another.
            total = rate * math.sqrt(sum(v * v for v in primary["rms_by_round"][: c["horizon"]]))
            entry["accumulated_noise"] = {
                "rounds": min(c["horizon"], len(primary["rms_by_round"])), "log_scale_rms": total,
                "trace_over_isotropic_unconstrained": math.exp(2.0 * total**2),  # E exp(2 l) for l ~ N(0, v)
                "scale_q05_q95": [math.exp(-1.645 * total), math.exp(1.645 * total)],
                "scale_ratio_expected": math.exp(2.0 * expected_range_half(d) * total),
                "consistent_signal_reference": "a coordinate whose gradient had one sign and the size of the round's RMS in every round would have moved by "
                                               f"{rate * sum(primary['rms_by_round'][: c['horizon']]):.3f} instead",
            }
        out["candidate_rates"].append(entry)
    out["recommended"] = c["recommended"]
    return out


def expected_range_half(n: int) -> float:
    """About the expected largest of ``n`` standard normal values (Blom's approximation)."""
    from statistics import NormalDist

    return NormalDist().inv_cdf((n - 0.375) / (n + 0.25))


# ---------------------------------------------------------------- report


def fmt(x, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if x != 0 and (abs(x) < 10 ** (-digits) or abs(x) >= 1e5):
        return f"{x:.{digits - 1}e}"
    return f"{x:.{digits}f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|", *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def report_synthetic(s: dict) -> list[str]:
    lines = ["## 1. Synthetic iterative optimization", "",
             f"Sigma {s['sigma']}, mean update of coordinate RMS {s['mean_update_rms']}, {s['directions']} antithetic pairs, {s['replications']} replications per case; the three "
             "configurations see the same objective, the same standardized draws and the same pair noise. A: isotropic; B: adaptive; C: adaptive, trace renormalized. "
             "The covariance learning rate of B and C is set per replication so that the first update has the stated coordinate RMS. Means over the replications, the "
             "standard deviation over them in parentheses.", ""]
    for case in s["cases"]:
        lines += [f"### {case['label']}", "",
                  f"Objective {case['objective']}, {case['dimension']} coordinates, {case['rounds']} rounds, pair noise {case['pair_noise']} times the spread of the first round's "
                  f"pair averages, " + (f"covariance learning rate {case['learning_rate_fixed']} (fixed)" if "learning_rate_fixed" in case else
                                         f"first covariance update of RMS {case['first_update_rms']} (rate: mean {fmt(case['learning_rate']['mean'])})") + ".", ""]
        rows = []
        for name, c in case["configurations"].items():
            f = c["final"]
            rows.append([name, f"{fmt(f['objective_at_mean']['mean'])} ({fmt(f['objective_at_mean']['sd'])})", f"{fmt(f['expected_objective']['mean'])} ({fmt(f['expected_objective']['sd'])})",
                         fmt(f["mean_displacement_rms"]["mean"]), fmt(f["trace_over_isotropic"]["mean"]), fmt(f["sigma_eff"]["mean"], 4),
                         f"{fmt(c['final_scale']['min']['mean'])} / {fmt(c['final_scale']['median']['mean'])} / {fmt(c['final_scale']['max']['mean'])}",
                         fmt(f["condition_number"]["mean"]), fmt(f["entropy_change"]["mean"]), fmt(c["mean_gradient_cosine"].get("mean")),
                         fmt(c["log_scale_gradient_cosine"].get("mean")), fmt(f["log_scale_vs_log_curvature"].get("mean")), len(c["failed"])])
        lines += table(["configuration", "objective at the mean", "expected objective", "mean displacement RMS", "trace / isotropic", "sigma_eff", "s min / median / max",
                        "condition number", "entropy change", "cos(g_mu, truth)", "cos(g_l, truth)", "corr(l, log curvature)", "failed"], rows)
        p = case["paired"]
        lines += ["Paired with A over the replications (mean, standard error): " + "; ".join(
            f"{name.replace('_minus_', ' minus ')}: objective at the mean {fmt(v['objective_at_mean']['mean'])} ({fmt(v['objective_at_mean']['standard_error'])}), "
            f"expected objective {fmt(v['expected_objective']['mean'])} ({fmt(v['expected_objective']['standard_error'])})" for name, v in p.items()) + ".", ""]
    return lines


def report_historical(h: dict) -> list[str]:
    lines = ["## 2. Covariance gradients of the finished isotropic populations", "",
             "Each population was drawn from the isotropic distribution around the mean its run had then; `g_l` is the covariance gradient the adaptive loop would have computed "
             "from it at `l = 0`. \"Expected without signal\" is the coordinate RMS the estimator has when the pair averages are unrelated to the directions, "
             "`sd(M) sqrt(2 / (m - 1))`; the permutation p-value is the share of permutations of the pair averages over the directions whose RMS is at least the observed one.", "",
             "### Runs of the iterative loop", ""]
    rows = []
    for r in h["runs"]:
        if not r["available"]:
            rows.append([r["run"], "not available", "", "", "", "", "", "", "", ""])
            continue
        rows.append([r["run"], f"{r['analysed']} of {r['rounds']}", fmt(r["largest_mean_gradient_error"]), f"{r['directions']} x {r['prompts']} x {r['replicates']}",
                     f"{fmt(r['rms']['min'])} to {fmt(r['rms']['max'])}", f"{fmt(r['rms_over_expected_without_signal']['mean'])} ({fmt(r['rms_over_expected_without_signal']['min'])} to "
                     f"{fmt(r['rms_over_expected_without_signal']['max'])})", f"{r['permutation_p_of_the_rms']['at_most_0.05']} of {r['analysed']}",
                     f"{r['permutation_p_of_the_mean']['at_most_0.05']} / {r['permutation_p_of_the_largest_layer_mean']['at_most_0.05']}",
                     f"{fmt(r['replicate_cosine'].get('mean'))} ({fmt(r['replicate_cosine'].get('standard_error'))})" if r["replicate_cosine"]["n"] else "one replicate",
                     f"{fmt(r['consecutive_round_cosine'].get('mean'))} ({fmt(r['consecutive_round_cosine'].get('standard_error'))})"])
    lines += table(["run", "rounds analysed", "largest error of the recovered mean gradient", "directions x prompts x replicates", "RMS of g_l over the rounds",
                    "RMS over expected without signal: mean (range)", "rounds with p <= 0.05 (RMS)", "the same for the mean of g_l / the largest layer mean",
                    "cosine of the two replicates' g_l: mean (s.e.)", "cosine of consecutive rounds: mean (s.e.)"], rows)
    q = h["pooled"]
    lines += [f"Two unrelated vectors of {h['dimension']} coordinates have a cosine of standard deviation {fmt(1 / math.sqrt(h['dimension']))}; without a signal 5% of the rounds "
              "are expected at p <= 0.05.", "",
              f"Over all {q['rounds']} rounds of the {q['runs']} runs: RMS over expected without signal {fmt(q['rms_over_expected_without_signal']['mean'])} (range "
              f"{fmt(q['rms_over_expected_without_signal']['min'])} to {fmt(q['rms_over_expected_without_signal']['max'])}); {q['permutation_p_of_the_rms_at_most_0.05']} rounds at "
              f"p <= 0.05 (expected without signal: {fmt(q['expected_without_signal'], 1)}); cosine of the two decoding replicates' covariance gradients, over the "
              f"{q['replicate_cosine']['n']} rounds that have two: mean {fmt(q['replicate_cosine']['mean'])} (s.e. {fmt(q['replicate_cosine']['standard_error'])}), and the "
              f"correlation of their pair averages {fmt(q['replicate_pair_mean_correlation']['mean'])} (s.e. {fmt(q['replicate_pair_mean_correlation']['standard_error'])}); "
              f"cosine of consecutive rounds {fmt(q['consecutive_round_cosine']['mean'])} (s.e. {fmt(q['consecutive_round_cosine']['standard_error'])}). The size of one "
              "population's estimate is a weak test: if a share rho of the variance of the pair averages were a diagonal quadratic function of the directions, the expected "
              "squared size would exceed the permutations' by the factor 1 + rho (m - 1) / d, 1.16 at most for 32 directions. Solved for rho and averaged over the rounds: "
              f"{fmt(q['diagonal_share_estimate']['mean'])} (s.e. {fmt(q['diagonal_share_estimate']['standard_error'])}). {q['note'].capitalize()}.", ""]
    a = h["v4a"]
    lines += ["### M4D-V4A: two banks of 32 directions with 8 decoding replicates at the SFT state", ""]
    if not a.get("analysed"):
        lines += [f"Not analysed: {a.get('why', 'the recorded mean gradient was not reproduced')}.", ""]
    else:
        lines += [f"The recorded differences and the norm of the recorded mean gradient are reproduced (largest error of a difference {fmt(a['differences_max_abs_error'])}; norm "
                  f"{fmt(a['mean_gradient_norm']['recovered'], 6)} against {fmt(a['mean_gradient_norm']['recorded'], 6)}).", ""]
        rows = [[name, fmt(v["sd_of_the_replicate_average_over_directions"], 6), fmt(v["sd_within_a_direction_over_replicates"], 6), fmt(v["f_ratio"]),
                 fmt(v["f_ratio_sd_without_a_direction_effect"]), fmt(v["intraclass_correlation"])] for name, v in a["variance_components"].items()]
        lines += table(["directions", "sd over directions of the 8-replicate pair average", "sd over replicates within a direction", "F ratio", "its sd without a direction effect",
                        "intraclass correlation"], rows)
        rows = [[name, e["directions"], fmt(e["rms"], 6), fmt(e["rms_expected_without_signal"], 6), fmt(e["permutation"]["rms_p"]), fmt(e["permutation"]["mean_p"]),
                 fmt(e["permutation"]["largest_layer_mean_abs_p"]), f"{fmt(e['replicate_halves_cosine']['mean'])} ({fmt(e['replicate_halves_cosine']['min'])} to "
                 f"{fmt(e['replicate_halves_cosine']['max'])})", fmt(e["single_replicate_pairs_cosine"]["mean"])] for name, e in a["estimates"].items()]
        lines += table(["directions", "m", "RMS of g_l", "expected without signal", "p (RMS)", "p (mean of g_l)", "p (largest layer mean)",
                        "cosine of replicate halves on the same directions: mean (range)", "cosine of single replicates: mean"], rows)
        b = a["banks"]
        lines += [f"Cosine of the covariance gradients of bank A and bank B: {fmt(b['cosine'])} (permutation null: sd {fmt(b['permutation_null']['sd'])}, 95% interval "
                  f"{fmt(b['permutation_null']['q025'])} to {fmt(b['permutation_null']['q975'])}, two-sided p {fmt(b['permutation_null']['p_two_sided'])}); by the number of "
                  "replicates averaged: " + ", ".join(f"{k}: {fmt(v)}" for k, v in b["by_replicate_count"].items()) + ".", ""]
    lines += ["### M4D-V4B: 128 directions at two fixed states", ""]
    rows = []
    for entry in h["v4b"]:
        if not entry["available"]:
            rows.append([entry["state"], "not available", "", "", "", "", "", "", ""])
            continue
        for family, f in entry["families"].items():
            if not f["analysed"]:
                rows.append([entry["state"], family, "not analysed: " + f["why"], "", "", "", "", "", ""])
                continue
            for k, e in f["by_prompt_count"].items():
                if not e["analysed"]:
                    rows.append([entry["state"], f"{family} ({f['decoding']})", f"{e['estimator']}: the recorded mean gradient was not reproduced", "", "", "", "", "", ""])
                    continue
                rows.append([entry["state"], f"{family} ({f['decoding']})", f"{e['directions']} x {k}", fmt(e["rms"], 6), fmt(e["rms_expected_without_signal"], 6),
                             fmt(e["permutation"]["rms_p"]), fmt(e["permutation"]["mean_p"]), fmt(e["direction_halves_cosine"]), fmt(e["prompt_halves"]["cosine"])])
    lines += table(["state", "family", "directions x prompts", "RMS of g_l", "expected without signal", "p (RMS)", "p (mean of g_l)", "cosine of two halves of the directions",
                    "cosine of two halves of the prompts"], rows)
    lines += ["### Not available", ""] + [f"- {u['source']}: {u['why']}" for u in h["unavailable"]] + [""]
    return lines


def report_calibration(c: dict) -> list[str]:
    lines = ["## 3. Covariance learning rate", ""]
    if not c.get("reference_runs"):
        return lines + [f"Not available: {c.get('why')}.", ""]
    g = c["gradient_rms"]
    lines += [f"Reference: the covariance gradients of {', '.join(c['reference_runs'])} (32 directions, 64 prompts, two decoding replicates). Coordinate RMS of `g_l`: round 1 "
              f"{fmt(g['round_1']['min'])} to {fmt(g['round_1']['max'])} (median {fmt(g['round_1']['median'])}); all rounds {fmt(g['all_rounds']['min'])} to "
              f"{fmt(g['all_rounds']['max'])} (median {fmt(g['all_rounds']['median'])}). " + g["note"] + ".", ""]
    lines += table(["run", "round 1", "median", "largest", "largest / round 1"], [[name, fmt(v["round_1"]), fmt(v["median"]), fmt(v["max"]), fmt(v["largest_over_round_1"])]
                                                                                 for name, v in g["by_run"].items()])
    lines += table(["target RMS of the first update", "rate if calibrated at round 1", "at the median round", "at the largest round"],
                   [[t["target_update_rms"], fmt(t["rate_at_round_1"], 1), fmt(t["rate_at_the_median_round"], 1), fmt(t["rate_at_the_largest_round"], 1)] for t in c["targets"]])
    rows, noise = [], []
    for r in c["candidate_rates"]:
        o = r.get("one_step_updates_of_the_primary_run")
        if o is None:
            continue
        for mode in ("unconstrained", "normalized"):
            v = o[mode]
            rows.append([fmt(r["rate"], 0), mode, f"{fmt(o['update_rms']['min'])} / {fmt(o['update_rms']['median'])} / {fmt(o['update_rms']['max'])}",
                         f"{fmt(v['scale_min']['min'])} to {fmt(v['scale_max']['max'])}", f"{fmt(v['scale_ratio']['median'])} ({fmt(v['scale_ratio']['max'])})",
                         f"{fmt(v['condition_number']['median'])} ({fmt(v['condition_number']['max'])})",
                         f"{fmt(v['trace_over_isotropic']['min'], 4)} to {fmt(v['trace_over_isotropic']['max'], 4)}",
                         f"{fmt(v['entropy_change']['min'])} to {fmt(v['entropy_change']['max'])}",
                         (f"{fmt(v['expected_weight_perturbation_over_isotropic']['min'], 4)} to {fmt(v['expected_weight_perturbation_over_isotropic']['max'], 4)}"
                          if "expected_weight_perturbation_over_isotropic" in v else "n/a")])
        n = r["accumulated_noise"]
        noise.append([fmt(r["rate"], 0), n["rounds"], fmt(n["log_scale_rms"]), f"{fmt(n['scale_q05_q95'][0])} to {fmt(n['scale_q05_q95'][1])}", fmt(n["scale_ratio_expected"]),
                      fmt(n["trace_over_isotropic_unconstrained"], 4), n["consistent_signal_reference"]])
    if rows:
        run = c["candidate_rates"][0]["one_step_updates_of_the_primary_run"]["run"]
        lines += [f"One hypothetical update from `l = 0` with the covariance gradient of each round of {run} (each round by itself; not a trajectory):", ""]
        lines += table(["rate", "", "RMS of the update: smallest / median / largest round", "s over all rounds: smallest to largest", "max s / min s: median (largest)",
                        "condition number of the covariance: median (largest)", "trace / isotropic", "entropy change (sum of l)", "expected weight perturbation / isotropic"], rows)
        lines += ["If the covariance gradients of the rounds were independent noise of the measured sizes (their variances add; an arithmetic bound, the vectors are not applied "
                  "in sequence):", ""]
        lines += table(["rate", "rounds", "RMS of l after them", "5% to 95% of s", "expected max s / min s", "trace / isotropic, unconstrained", "for comparison"], noise)
    rec = c["recommended"]
    lines += [f"**Recommended initial rate (not frozen; for review): {rec['rate']}.** {rec['reason']}", ""]
    return lines


def render(result: dict) -> str:
    lines = [f"# {result['name']}: CPU studies of the adaptive diagonal Gaussian ES", "",
             "No model, no oracle call, no GPU. Diagnostic: nothing here is an input of a run. Estimators: mean `" + MEAN_ESTIMATOR + "`; log standard deviations `"
             + LOG_SCALE_ESTIMATOR + "`.", ""]
    if "synthetic" in result:
        lines += report_synthetic(result["synthetic"])
    if "historical" in result:
        lines += report_historical(result["historical"])
    if "calibration" in result:
        lines += report_calibration(result["calibration"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main


def check(config: dict) -> dict:
    h = config["historical"]
    present = {name: (ROOT / "results" / "es" / name / "rounds").exists() for name in h["runs"]}
    adapter = ROOT / config["adapter"]["file"]
    return {"config": config["name"], "runs_with_round_files_here": present, "v4a_gradient_here": (ROOT / h["v4a"]["gradient"]).exists(),
            "v4b_gradients_here": {k: (ROOT / v).exists() for k, v in h["v4b"]["gradients"].items()},
            "adapter_here": adapter.exists(), "adapter_matches": sha256(adapter) == config["adapter"]["sha256"] if adapter.exists() else None,
            "synthetic_cases": len(config["synthetic"]["cases"]), "model_loaded": False, "oracle_calls": 0}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--parts", default=",".join(PARTS))
    args = parser.parse_args(argv)
    config = read_json(args.config)
    if args.check:
        print(json.dumps(check(config), indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir or --check")
    parts = [p for p in args.parts.split(",") if p]
    if set(parts) - set(PARTS):
        parser.error(f"parts are {PARTS}")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    result = {"name": config["name"]}
    for part in PARTS:  # a part that is not asked for is read from the folder if it is there
        path = out / f"{part}.json"
        if part in parts:
            if part == "synthetic":
                result[part] = synthetic(config)
            elif part == "historical":
                result[part] = historical(config)
            else:
                history = result.get("historical") or (read_json(out / "historical.json") if (out / "historical.json").exists() else None)
                if history is None:
                    parser.error("the calibration reads the historical part: run it first")
                result[part] = calibration(config, history)
            write_json(path, result[part])
            print(f"wrote {path.as_posix()}")
        elif path.exists():
            result[part] = read_json(path)
    write_json(out / "run.json", {"name": config["name"], "config": args.config.as_posix(), "config_sha256": sha256(args.config), "parts_written": parts, "git": git_state(),
                                 "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "torch": torch.__version__, "numpy": np.__version__,
                                 "model_loaded": False, "oracle_calls": 0, "gpu": False})
    with open(out / "report.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(render(result))
    print(f"wrote {(out / 'report.md').as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
