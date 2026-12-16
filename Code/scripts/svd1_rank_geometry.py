#!/usr/bin/env python
"""Experiment SVD-1: geometry of the existing rank-scaling search space. CPU, no model, no oracle call.

The rank-scaling parameterization of the ES runs (``llome_es.es.parameterization.RankScaling``) is
``B(z) = B_SFT * (1 + z)``: one coefficient per LoRA rank component, ``lora_A`` frozen. With ``b_i`` the
``i``-th column of ``lora_B`` and ``a_i`` the ``i``-th row of ``lora_A``, a layer's adapter is

    B A = sum_i M_i,    M_i = b_i a_i^T,

and a search vector ``z`` changes it by ``sum_i z_i M_i``. The search directions of a layer are therefore the
``r`` rank-one matrices ``M_i``, and their Gram matrix under the Frobenius inner product is

    G = (B^T B) * (A A^T)        (entrywise product),

because ``<M_i, M_j> = (b_i . b_j) (a_i . a_j)``. ``C_ij = G_ij / sqrt(G_ii G_jj)`` is the same matrix with
every component scaled to norm one: it holds the nonorthogonality and none of the differences in magnitude.

The script reads the adapter files only (no base model is loaded, so it does not depend on the architecture:
any PEFT LoRA adapter with one ``lora_A`` and one ``lora_B`` per module works), computes in float64 and writes,
for every layer: the off-diagonal cosines, the eigenvalues and condition numbers of ``G`` and ``C``, the
component norms, the numerical and effective rank and ``|B A|_F``; the same for the whole search space (its Gram
matrix is block diagonal: components of different layers change different weight matrices); the matrices
themselves; and heatmaps of ``C`` on one colour scale (part ``gram``, section 1.1 of the instruction).

Two further parts, chosen by a configuration's ``parts`` (a configuration without it runs ``gram``):

* ``spectrum`` (1.2): the compact singular value decomposition ``B A = U S V^T`` of every layer, its singular
  values, the cumulative spectral energy ``E(k)`` and the number of singular components that hold 50%, 90%,
  95% and 99% of ``|B A|_F^2``. Nothing is truncated.
* ``subspaces`` (1.3): the principal angles between the subspace rank scaling searches, ``span{b_i a_i^T}``,
  and the one a scaling of the singular values would search, ``span{u_j v_j^T}``. The rank components are
  orthonormalized with their Gram matrix and the cross inner products are ``(b_i . u_j) (a_i . v_j)``.

Usage:
    python scripts/svd1_rank_geometry.py --config configs/diagnostics/svd1_rank_geometry_v1.json --check
    python scripts/svd1_rank_geometry.py --config configs/diagnostics/svd1_rank_geometry_v1.json \
        --out-dir results/es/svd1-rank-geometry-v1 --figures docs/figures/svd1-rank-geometry-v1 \
        [--checkpoint-root ../model-capacity]

A checkpoint is looked up under the repository and then under every ``--checkpoint-root``; it is identified by
the hash of its weights, whatever folder it is found in. Nothing is written outside ``--out-dir`` and ``--figures``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1
WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
SUMMARY, REPORT = "summary.json", "report.md"
PARTS = ("gram", "spectrum", "subspaces")
ENERGY_LEVELS = (0.5, 0.9, 0.95, 0.99)
#: A principal angle whose cosine is at least this is counted as a direction the two subspaces share.
SHARED_COSINE = 1.0 - 1e-9
#: Diverging scale of the heatmaps: blue for negative cosines, red for positive ones, a neutral gray at zero.
DIVERGING = ("#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e")
INK, INK_SECONDARY = "#191919", "#666666"


# ---------------------------------------------------------------- numerics (NumPy only)


def gram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gram matrix of the rank components ``M_i = b_i a_i^T``: ``(B^T B) * (A A^T)``. ``a`` is ``(r, n_in)``, ``b`` is ``(n_out, r)``."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"expected lora_A (r, n_in) and lora_B (n_out, r), got {a.shape} and {b.shape}")
    return (b.T @ b) * (a @ a.T)


def normalized(g: np.ndarray) -> np.ndarray:
    """``C_ij = G_ij / sqrt(G_ii G_jj)``. Every diagonal entry of ``g`` must be positive."""
    d = np.sqrt(np.diag(g))
    if not np.all(d > 0):
        raise ValueError("a rank component has norm zero: its cosines are not defined")
    c = g / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return c


def spectrum(m: np.ndarray) -> np.ndarray:
    """Eigenvalues of a symmetric matrix, largest first (as computed: not clipped at zero)."""
    return np.linalg.eigvalsh((m + m.T) / 2.0)[::-1]


def rank_tolerance(eigenvalues: np.ndarray) -> float:
    """Eigenvalues at or below this are not distinguishable from zero in float64: ``n * eps * largest``."""
    return float(len(eigenvalues) * np.finfo(np.float64).eps * max(float(eigenvalues[0]), 0.0))


def spectrum_summary(eigenvalues: np.ndarray) -> dict[str, Any]:
    """Condition number and ranks of a positive semidefinite matrix from its eigenvalues (largest first).

    ``numerical_rank``: eigenvalues above ``rank_tolerance``. ``effective_rank_entropy``: the exponential of
    the Shannon entropy of the eigenvalues divided by their sum (Roy and Vetterli, 2007). ``participation_ratio``:
    ``(sum)^2 / sum of squares``. Both equal ``n`` for equal eigenvalues and 1 for a single nonzero one.
    The condition number is ``None`` when the smallest eigenvalue is not above the tolerance.
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    tol = rank_tolerance(lam)
    pos = np.clip(lam, 0.0, None)
    p = pos / pos.sum()
    nz = p[p > 0]
    return {
        "largest": float(lam[0]),
        "smallest": float(lam[-1]),
        "condition_number": float(lam[0] / lam[-1]) if lam[-1] > tol else None,
        "rank_tolerance": tol,
        "numerical_rank": int(np.sum(lam > tol)),
        "effective_rank_entropy": float(np.exp(-np.sum(nz * np.log(nz)))),
        "participation_ratio": float(pos.sum() ** 2 / np.sum(pos**2)),
    }


def off_diagonal(c: np.ndarray) -> dict[str, Any]:
    """Mean, root mean square and maximum of ``|c_ij|`` over the pairs ``i < j``, and the pair of the maximum."""
    i, j = np.triu_indices(c.shape[0], k=1)
    values = np.abs(c[i, j])
    k = int(np.argmax(values))
    return {"mean_abs": float(values.mean()), "rms": float(np.sqrt(np.mean(values**2))), "max_abs": float(values[k]),
            "max_pair": [int(i[k]), int(j[k])], "max_signed": float(c[i[k], j[k]])}


def layer_geometry(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Everything the report gives for one layer, with the matrices ``G`` and ``C``."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    g = gram(a, b)
    c = normalized(g)
    norms = np.sqrt(np.diag(g))
    eig_g, eig_c = spectrum(g), spectrum(c)
    ba = b @ a
    explicit = float(np.linalg.norm(ba))
    from_gram = float(np.sqrt(g.sum()))
    # The identity checked on explicit rank-one matrices: the pair with the largest cosine, and the first pair.
    off = off_diagonal(c)
    pairs = [tuple(off["max_pair"]), (0, min(1, g.shape[0] - 1))]
    worst = 0.0
    for i, j in pairs:
        inner = float(np.vdot(np.outer(b[:, i], a[i]), np.outer(b[:, j], a[j])))
        worst = max(worst, abs(inner - g[i, j]) / float(norms[i] * norms[j]))
    return {
        "rank": int(g.shape[0]), "n_in": int(a.shape[1]), "n_out": int(b.shape[0]),
        "cosine": off,
        "cosine_of_b_columns": off_diagonal(normalized(b.T @ b)),
        "cosine_of_a_rows": off_diagonal(normalized(a @ a.T)),
        "component_norms": [float(x) for x in norms],
        "component_norm_min": float(norms.min()), "component_norm_max": float(norms.max()),
        "component_norm_ratio": float(norms.max() / norms.min()),
        "b_column_norms": [float(x) for x in np.linalg.norm(b, axis=0)],
        "a_row_norms": [float(x) for x in np.linalg.norm(a, axis=1)],
        "eigenvalues_of_g": [float(x) for x in eig_g],
        "eigenvalues_of_c": [float(x) for x in eig_c],
        "g": spectrum_summary(eig_g),
        "c": spectrum_summary(eig_c),
        "ba_frobenius": explicit,
        "ba_frobenius_from_gram": from_gram,
        "sum_of_squared_component_norms": float(np.trace(g)),
        "ba_squared_over_sum_of_squared_component_norms": float(g.sum() / np.trace(g)),
        "checks": {
            "ba_norm_relative_difference": abs(explicit - from_gram) / explicit,
            "explicit_pairs_checked": [list(map(int, p)) for p in pairs],
            "explicit_pairs_max_cosine_difference": worst,
        },
        "matrices": {"g": g, "c": c},
    }


def whole_space(layers: list[dict[str, Any]]) -> dict[str, Any]:
    """The search space of all layers together. Its Gram matrix is block diagonal, so its eigenvalues are the layers' eigenvalues together."""
    eig_g = np.sort(np.concatenate([np.asarray(layer["eigenvalues_of_g"]) for layer in layers]))[::-1]
    eig_c = np.sort(np.concatenate([np.asarray(layer["eigenvalues_of_c"]) for layer in layers]))[::-1]
    norms = np.concatenate([np.asarray(layer["component_norms"]) for layer in layers])
    total = float(np.sqrt(sum(layer["ba_frobenius"] ** 2 for layer in layers)))
    return {
        "dimension": int(len(eig_g)),
        "g": spectrum_summary(eig_g),
        "c": spectrum_summary(eig_c),
        "component_norm_min": float(norms.min()), "component_norm_max": float(norms.max()),
        "component_norm_ratio": float(norms.max() / norms.min()),
        "ba_frobenius_all_layers": total,
        "sum_of_squared_component_norms": float(np.sum(norms**2)),
    }


def compact_svd(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``B A = U diag(s) V^T`` with ``r`` singular values, largest first: ``u`` is ``(n_out, r)``, ``v`` is ``(n_in, r)``.

    From the thin QR factorizations ``B = Q_B R_B`` and ``A^T = Q_A R_A``: ``B A = Q_B (R_B R_A^T) Q_A^T``, and
    the decomposition of the ``r x r`` core gives that of the product. The product itself is never decomposed.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    q_b, r_b = np.linalg.qr(b)
    q_a, r_a = np.linalg.qr(a.T)
    u_core, s, vt_core = np.linalg.svd(r_b @ r_a.T)
    return q_b @ u_core, s, q_a @ vt_core.T


def components_for(energy: np.ndarray, level: float) -> int:
    """The smallest ``k`` whose cumulative energy ``E(k)`` reaches ``level``."""
    return int(np.argmax(energy >= level)) + 1


def singular_spectrum(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Section 1.2 for one layer: singular values of ``B A``, cumulative energy, components per energy level, rank. Nothing is truncated."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    u, s, v = compact_svd(a, b)
    ba = b @ a
    energy = np.cumsum(s**2) / np.sum(s**2)
    energy[-1] = 1.0
    tol = float(max(ba.shape) * np.finfo(np.float64).eps * s[0])
    p = s**2 / np.sum(s**2)
    nz = p[p > 0]
    r = len(s)
    return {
        "singular_values": [float(x) for x in s],
        "cumulative_energy": [float(x) for x in energy],
        "components_for_energy": {f"{level:g}": components_for(energy, level) for level in ENERGY_LEVELS},
        "energy_of_the_first_component": float(energy[0]),
        "ratio_first_to_last": float(s[0] / s[-1]) if s[-1] > tol else None,
        # A scaling of the singular values moves B A along s_j u_j v_j^T: orthogonal directions of norm s_j, Gram matrix diag(s^2).
        "condition_number_of_singular_value_scaling": float((s[0] / s[-1]) ** 2) if s[-1] > tol else None,
        "rank_tolerance": tol,
        "numerical_rank": int(np.sum(s > tol)),
        "full_rank": bool(np.sum(s > tol) == r),
        "effective_rank_entropy": float(np.exp(-np.sum(nz * np.log(nz)))),
        "participation_ratio": float(np.sum(s**2) ** 2 / np.sum(s**4)),
        "ba_frobenius": float(np.linalg.norm(ba)),
        "checks": {
            "reconstruction_relative_error": float(np.linalg.norm((u * s) @ v.T - ba) / np.linalg.norm(ba)),
            "u_orthonormality_error": float(np.abs(u.T @ u - np.eye(r)).max()),
            "v_orthonormality_error": float(np.abs(v.T @ v - np.eye(r)).max()),
            "energy_relative_difference": float(abs(np.sum(s**2) - np.linalg.norm(ba) ** 2) / np.linalg.norm(ba) ** 2),
        },
    }


def subspace_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Section 1.3 for one layer: principal angles between ``span{b_i a_i^T}`` and ``span{u_j v_j^T}``.

    ``X_ij = <b_i a_i^T, u_j v_j^T> = (b_i . u_j) (a_i . v_j)``. With ``G = L L^T`` the rows of ``L^-1 M`` are an
    orthonormal basis of the rank components' span, the ``u_j v_j^T`` are orthonormal already, and the cosines of
    the principal angles are the singular values of ``L^-1 X``. ``B A`` lies in both subspaces, so the first
    angle is zero. Both subspaces lie in the ``r^2``-dimensional space of the matrices with the column space of
    ``B`` and the row space of ``A``; two independent uniformly random ``r``-dimensional subspaces of it have an
    expected sum of squared cosines of 1 (``r * r / r^2``).
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    u, s, v = compact_svd(a, b)
    g = gram(a, b)
    r = g.shape[0]
    cross = (b.T @ u) * (a @ v)
    chol = np.linalg.cholesky(g)
    cosines = np.linalg.svd(np.linalg.solve(chol, cross), compute_uv=False)
    clipped = np.clip(cosines, 0.0, 1.0)
    angles = np.degrees(np.arccos(clipped))
    # Share of each direction's squared norm that lies inside the other subspace (its squared cosine with that subspace).
    singular_in_rank = np.einsum("ij,ij->j", cross, np.linalg.solve(g, cross))
    rank_in_singular = np.sum(cross**2, axis=1) / np.diag(g)
    i = int(np.argmax(np.abs(cross)))
    i, j = divmod(i, r)
    explicit = float(np.vdot(np.outer(b[:, i], a[i]), np.outer(u[:, j], v[:, j])))
    # B A in the two bases: the all-ones combination of the rank components, the singular values in the other.
    ones = np.ones(r)
    return {
        "cosines": [float(x) for x in cosines],
        "angles_degrees": [float(x) for x in angles],
        "shared_directions": int(np.sum(cosines >= SHARED_COSINE)),
        "sum_of_squared_cosines": float(np.sum(clipped**2)),
        "mean_squared_cosine": float(np.mean(clipped**2)),
        "expected_sum_of_squared_cosines_of_random_subspaces": 1.0,
        "smallest_cosine": float(cosines[-1]),
        "largest_angle_degrees": float(angles[-1]),
        "median_angle_degrees": float(np.median(angles)),
        "angles_below_30_degrees": int(np.sum(angles < 30.0)),
        "angles_above_60_degrees": int(np.sum(angles > 60.0)),
        "share_of_each_singular_direction_inside_the_rank_span": [float(x) for x in singular_in_rank],
        "share_of_each_rank_component_inside_the_singular_span": [float(x) for x in rank_in_singular],
        "checks": {
            "largest_cosine_minus_one": float(cosines[0] - 1.0),
            "explicit_cross_product_pair": [i, j],
            "explicit_cross_product_difference": abs(explicit - float(cross[i, j])),
            "ba_in_both_relative_difference": float(np.linalg.norm(cross.T @ ones - s) / np.linalg.norm(s)),
        },
    }


# ---------------------------------------------------------------- files


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_json(path: Path, value: Any) -> None:
    write_text(Path(path), json.dumps(value, indent=1, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded(path: Path) -> str:
    """A path as it is written into a record: relative to the repository where it is inside it, with forward slashes."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def code_state() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "tracked_files_modified": bool(status) if status is not None else None,
            "script_sha256": sha256(Path(__file__))}


def versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "safetensors", "matplotlib"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def load_adapter(folder: Path) -> list[dict[str, Any]]:
    """The LoRA modules of a PEFT adapter folder, in the order of their names (numbers compared as numbers): ``name``, ``a`` (r, n_in), ``b`` (n_out, r), float64."""
    from safetensors.numpy import load_file

    tensors = load_file(str(folder / WEIGHTS))
    a_keys = {k[: -len(".lora_A.weight")]: k for k in tensors if k.endswith(".lora_A.weight")}
    b_keys = {k[: -len(".lora_B.weight")]: k for k in tensors if k.endswith(".lora_B.weight")}
    other = sorted(set(tensors) - set(a_keys.values()) - set(b_keys.values()))
    if not a_keys or set(a_keys) != set(b_keys) or other:
        raise SystemExit(f"{folder}: expected one lora_A.weight and one lora_B.weight per module and nothing else (unpaired or other tensors: {other[:3]})")
    modules = []
    for name in sorted(a_keys, key=natural_key):
        a, b = tensors[a_keys[name]].astype(np.float64), tensors[b_keys[name]].astype(np.float64)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise SystemExit(f"{folder}: {name} has lora_A {a.shape} and lora_B {b.shape}")
        modules.append({"name": name, "a": a, "b": b, "stored_dtype": str(tensors[a_keys[name]].dtype)})
    return modules


def locate(entry: dict[str, Any], roots: list[Path]) -> Path:
    """The folder of a configured checkpoint: the first root under which its weights have the pinned hash."""
    seen = []
    for root in roots:
        folder = root / entry["path"]
        if (folder / WEIGHTS).is_file():
            digest = sha256(folder / WEIGHTS)
            if digest == entry["weights_sha256"]:
                return folder
            seen.append(f"{recorded(folder)} has {digest[:16]}")
    raise SystemExit(f"checkpoint {entry['label']}: no {entry['path']}/{WEIGHTS} with SHA-256 {entry['weights_sha256'][:16]} under "
                     f"{[recorded(r) for r in roots]}" + (f" ({'; '.join(seen)})" if seen else "") + "; name its location with --checkpoint-root")


def verify(config: dict[str, Any], roots: list[Path]) -> list[dict[str, Any]]:
    """Every configured checkpoint, located and checked against its pins. Returns label, folder, adapter settings and the modules."""
    if config.get("version") != VERSION:
        raise SystemExit(f"this script is version {VERSION}; the configuration is for version {config.get('version')}")
    parts = config.get("parts", ["gram"])
    if not parts or len(set(parts)) != len(parts) or any(part not in PARTS for part in parts):
        raise SystemExit(f"the configuration's parts must be distinct names of {PARTS}, got {parts}")
    labels = [entry["label"] for entry in config["checkpoints"]]
    if len(set(labels)) != len(labels):
        raise SystemExit("the checkpoint labels are not distinct")
    out = []
    for entry in config["checkpoints"]:
        folder = locate(entry, roots)
        settings = read_json(folder / ADAPTER_CONFIG)
        problems = [f"{key} is {settings.get(key)!r}, configured {entry[key]!r}" for key in ("r", "lora_alpha") if settings.get(key) != entry[key]]
        if settings.get("base_model_name_or_path") != entry["base_model"]:
            problems.append(f"base model is {settings.get('base_model_name_or_path')!r}, configured {entry['base_model']!r}")
        if settings.get("peft_type") != "LORA" or settings.get("use_dora") or settings.get("use_rslora") or settings.get("rank_pattern") or settings.get("alpha_pattern"):
            problems.append("not a plain LoRA adapter with one rank and one alpha (DoRA, rsLoRA or a rank or alpha pattern)")
        modules = load_adapter(folder)
        if any(m["a"].shape[0] != entry["r"] for m in modules):
            problems.append("a module's rank is not the configured one")
        if len(modules) != entry["modules"]:
            problems.append(f"{len(modules)} LoRA modules, configured {entry['modules']}")
        if problems:
            raise SystemExit(f"checkpoint {entry['label']}: " + "; ".join(problems))
        out.append({"entry": entry, "folder": folder, "modules": modules, "scaling": settings["lora_alpha"] / settings["r"],
                    "adapter_config_sha256": sha256(folder / ADAPTER_CONFIG)})
    return out


# ---------------------------------------------------------------- analysis


def analyse(checkpoint: dict[str, Any], parts: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The summary of one checkpoint for the configured parts and, apart, its matrices (``G`` and ``C`` per layer; empty without the part ``gram``)."""
    layers, matrices = [], {}
    for index, module in enumerate(checkpoint["modules"]):
        a, b = module["a"], module["b"]
        layer = {"index": index, "name": module["name"]}
        if "gram" in parts:
            geometry = layer_geometry(a, b)
            m = geometry.pop("matrices")
            matrices[module["name"]] = {"g": m["g"].tolist(), "c": m["c"].tolist()}
            layer.update(geometry)
        else:
            layer.update({"rank": int(a.shape[0]), "n_in": int(a.shape[1]), "n_out": int(b.shape[0])})
        if "spectrum" in parts:
            layer["spectrum"] = singular_spectrum(a, b)
        if "subspaces" in parts:
            layer["subspaces"] = subspace_comparison(a, b)
        layers.append(layer)
    entry = checkpoint["entry"]
    summary = {
        "label": entry["label"], "base_model": entry["base_model"], "path": entry["path"], "found_in": recorded(checkpoint["folder"]),
        "weights_sha256": entry["weights_sha256"], "adapter_config_sha256": checkpoint["adapter_config_sha256"],
        "rank": entry["r"], "lora_alpha": entry["lora_alpha"], "lora_scaling": checkpoint["scaling"],
        "stored_dtype": checkpoint["modules"][0]["stored_dtype"],
        "layers": layers,
    }
    if "gram" in parts:
        total_ba = sum(layer["ba_frobenius"] ** 2 for layer in layers)
        total_components = sum(layer["sum_of_squared_component_norms"] for layer in layers)
        for layer in layers:
            layer["share_of_squared_ba"] = layer["ba_frobenius"] ** 2 / total_ba
            # An isotropic z changes B A by sigma^2 * trace(G) in expected squared norm: the share of it that falls on this layer.
            layer["share_of_isotropic_perturbation"] = layer["sum_of_squared_component_norms"] / total_components
        summary["whole_space"] = whole_space(layers)
        summary["checks"] = {
            "largest_ba_norm_relative_difference": max(layer["checks"]["ba_norm_relative_difference"] for layer in layers),
            "largest_explicit_pair_cosine_difference": max(layer["checks"]["explicit_pairs_max_cosine_difference"] for layer in layers),
        }
    if "spectrum" in parts:
        spectra = [layer["spectrum"] for layer in layers]
        # All singular components of the adapter together, by their energy: how many of them hold a share of the whole adapter's squared norm.
        pooled = np.sort(np.concatenate([np.asarray(sp["singular_values"]) ** 2 for sp in spectra]))[::-1]
        energy = np.cumsum(pooled) / pooled.sum()
        energy[-1] = 1.0
        summary["spectrum"] = {
            "coordinates": int(len(pooled)),
            "all_layers_numerically_full_rank": all(sp["full_rank"] for sp in spectra),
            "numerical_rank_all_layers": int(sum(sp["numerical_rank"] for sp in spectra)),
            "truncated": False,
            "components_for_energy_all_layers": {f"{level:g}": components_for(energy, level) for level in ENERGY_LEVELS},
            "largest_ratio_first_to_last": max(sp["ratio_first_to_last"] or float("inf") for sp in spectra) if all(sp["full_rank"] for sp in spectra) else None,
            "checks": {key: max(sp["checks"][key] for sp in spectra) for key in spectra[0]["checks"]},
        }
    if "subspaces" in parts:
        subs = [layer["subspaces"] for layer in layers]
        summary["subspaces"] = {
            "shared_directions_by_layer": [sub["shared_directions"] for sub in subs],
            "sum_of_squared_cosines_min": min(sub["sum_of_squared_cosines"] for sub in subs),
            "sum_of_squared_cosines_max": max(sub["sum_of_squared_cosines"] for sub in subs),
            "checks": {
                "largest_abs_largest_cosine_minus_one": max(abs(sub["checks"]["largest_cosine_minus_one"]) for sub in subs),
                "largest_explicit_cross_product_difference": max(sub["checks"]["explicit_cross_product_difference"] for sub in subs),
                "largest_ba_in_both_relative_difference": max(sub["checks"]["ba_in_both_relative_difference"] for sub in subs),
            },
        }
    return summary, matrices


def layer_label(name: str, index: int) -> str:
    found = re.search(r"layers?\.(\d+)\.", name)
    return f"layer {found.group(1)}" if found else f"module {index}"


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "not defined"
    if value != 0 and (abs(value) >= 10**5 or abs(value) < 10**-3):
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}" if abs(value) < 100 else f"{value:,.0f}"


def gram_sections(cp: dict[str, Any]) -> list[str]:
    whole = cp["whole_space"]
    lines = [
        "### Cosines between rank components",
        "",
        "| Layer | Mean abs. cosine | Max abs. cosine (pair, sign) | Mean abs. cosine of the `b_i` | Mean abs. cosine of the `a_i` |",
        "|---|---|---|---|---|",
    ]
    for layer in cp["layers"]:
        cos = layer["cosine"]
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | {cos['mean_abs']:.4f} | {cos['max_abs']:.4f} ({cos['max_pair'][0]}, {cos['max_pair'][1]}; "
                     f"{'+' if cos['max_signed'] > 0 else '-'}) | {layer['cosine_of_b_columns']['mean_abs']:.4f} | {layer['cosine_of_a_rows']['mean_abs']:.4f} |")
    lines += [
        "",
        "### Spectrum, norms and rank",
        "",
        "| Layer | Cond. of `G` | Cond. of `C` | Largest, smallest eigenvalue of `G` | Component norm min, max (ratio) | Numerical rank | Effective rank of `G` (participation ratio) | Effective rank of `C` |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layer in cp["layers"]:
        g, c = layer["g"], layer["c"]
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | {fmt(g['condition_number'])} | {fmt(c['condition_number'])} | {fmt(g['largest'])}, {fmt(g['smallest'])} | "
                     f"{fmt(layer['component_norm_min'])}, {fmt(layer['component_norm_max'])} ({fmt(layer['component_norm_ratio'])}) | {g['numerical_rank']} of {layer['rank']} | "
                     f"{g['effective_rank_entropy']:.2f} ({g['participation_ratio']:.2f}) | {c['effective_rank_entropy']:.2f} |")
    g, c = whole["g"], whole["c"]
    lines.append(f"| **whole space** | {fmt(g['condition_number'])} | {fmt(c['condition_number'])} | {fmt(g['largest'])}, {fmt(g['smallest'])} | "
                 f"{fmt(whole['component_norm_min'])}, {fmt(whole['component_norm_max'])} ({fmt(whole['component_norm_ratio'])}) | {g['numerical_rank']} of {whole['dimension']} | "
                 f"{g['effective_rank_entropy']:.2f} ({g['participation_ratio']:.2f}) | {c['effective_rank_entropy']:.2f} |")
    lines += [
        "",
        "### Size of each layer's adapter",
        "",
        "| Layer | `\\|B A\\|_F` | Share of `\\|B A\\|^2` | `sqrt(trace G)` | Share of an isotropic step | `\\|B A\\|^2 / trace G` |",
        "|---|---|---|---|---|---|",
    ]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | {fmt(layer['ba_frobenius'], 4)} | {100 * layer['share_of_squared_ba']:.1f}% | "
                     f"{fmt(layer['sum_of_squared_component_norms'] ** 0.5, 4)} | {100 * layer['share_of_isotropic_perturbation']:.1f}% | {layer['ba_squared_over_sum_of_squared_component_norms']:.3f} |")
    lines += [
        f"| **all layers** | {fmt(whole['ba_frobenius_all_layers'], 4)} | 100% | {fmt(whole['sum_of_squared_component_norms'] ** 0.5, 4)} | 100% | "
        f"{whole['ba_frobenius_all_layers'] ** 2 / whole['sum_of_squared_component_norms']:.3f} |",
        "",
        "### Eigenvalues of `G`, largest first",
        "",
        "| Layer | Eigenvalues |",
        "|---|---|",
    ]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | " + ", ".join(fmt(x) for x in layer["eigenvalues_of_g"]) + " |")
    lines += [
        "",
        f"Checks: `sqrt(sum of G)` against the norm of the explicit product `B A`, largest relative difference {cp['checks']['largest_ba_norm_relative_difference']:.1e}; "
        f"`G_ij` against the inner product of the explicit rank-one matrices (two pairs per layer), largest difference in cosine units {cp['checks']['largest_explicit_pair_cosine_difference']:.1e}.",
        "",
    ]
    if cp.get("figure"):
        lines += [f"Heatmaps of `C`, one colour scale from -1 to 1: `{cp['figure']}`" + (f"; the same without the diagonal, scale {cp['figure_off_diagonal_limit']:.2f}: `{cp['figure_off_diagonal']}`." if cp.get("figure_off_diagonal") else "."), ""]
    return lines


def spectrum_sections(cp: dict[str, Any]) -> list[str]:
    whole = cp["spectrum"]
    lines = [
        "### Singular values of `B A` (1.2)",
        "",
        "| Layer | `s_1` | `s_r` | `s_1 / s_r` | `E(1)` | Components for 50% | 90% | 95% | 99% | Numerical rank | Effective rank (participation ratio) | Cond. of singular-value scaling |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for layer in cp["layers"]:
        sp = layer["spectrum"]
        k = sp["components_for_energy"]
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | {fmt(sp['singular_values'][0])} | {fmt(sp['singular_values'][-1])} | {fmt(sp['ratio_first_to_last'])} | "
                     f"{100 * sp['energy_of_the_first_component']:.1f}% | {k['0.5']} | {k['0.9']} | {k['0.95']} | {k['0.99']} | {sp['numerical_rank']} of {layer['rank']} | "
                     f"{sp['effective_rank_entropy']:.2f} ({sp['participation_ratio']:.2f}) | {fmt(sp['condition_number_of_singular_value_scaling'])} |")
    k = whole["components_for_energy_all_layers"]
    lines += [
        f"| **all layers, components pooled** | | | | | {k['0.5']} | {k['0.9']} | {k['0.95']} | {k['0.99']} | {whole['numerical_rank_all_layers']} of {whole['coordinates']} | | |",
        "",
        (f"All {len(cp['layers'])} layers are numerically full rank: all {whole['coordinates']} coordinates are kept." if whole["all_layers_numerically_full_rank"]
         else f"Not every layer is numerically full rank ({whole['numerical_rank_all_layers']} of {whole['coordinates']}).") + " Nothing is truncated.",
        "",
        "Singular values, largest first:",
        "",
        "| Layer | Singular values |",
        "|---|---|",
    ]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | " + ", ".join(fmt(x) for x in layer["spectrum"]["singular_values"]) + " |")
    lines += ["", "Cumulative spectral energy `E(k)` in percent, `k = 1` to `r`:", "", "| Layer | `E(k)` |", "|---|---|"]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | " + ", ".join(f"{100 * x:.1f}" for x in layer["spectrum"]["cumulative_energy"]) + " |")
    c = whole["checks"]
    lines += [
        "",
        f"Checks: `U S V^T` against the explicit product `B A`, largest relative error {c['reconstruction_relative_error']:.1e}; orthonormality of `U` and of `V`, largest deviation "
        f"{max(c['u_orthonormality_error'], c['v_orthonormality_error']):.1e}; sum of the squared singular values against `|B A|_F^2`, largest relative difference {c['energy_relative_difference']:.1e}.",
        "",
    ]
    return lines


def subspace_sections(cp: dict[str, Any]) -> list[str]:
    lines = [
        "### Principal angles between the rank-scaling span and the singular span (1.3)",
        "",
        "| Layer | Shared directions | Sum of squared cosines (of `r`) | Median angle | Largest angle | Angles below 30 degrees | Angles above 60 degrees | Share of `u_1 v_1^T` inside the rank span |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layer in cp["layers"]:
        sub = layer["subspaces"]
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | {sub['shared_directions']} | {sub['sum_of_squared_cosines']:.2f} of {layer['rank']} | {sub['median_angle_degrees']:.1f} | "
                     f"{sub['largest_angle_degrees']:.1f} | {sub['angles_below_30_degrees']} | {sub['angles_above_60_degrees']} | {100 * sub['share_of_each_singular_direction_inside_the_rank_span'][0]:.1f}% |")
    lines += ["", "Cosines of the principal angles, largest first:", "", "| Layer | Cosines |", "|---|---|"]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | " + ", ".join(f"{x:.3f}" for x in layer["subspaces"]["cosines"]) + " |")
    lines += ["", "Share of each singular direction `u_j v_j^T` that lies inside the rank-scaling span, `j = 1` to `r` (percent):", "", "| Layer | Shares |", "|---|---|"]
    for layer in cp["layers"]:
        lines.append(f"| {layer_label(layer['name'], layer['index'])} | " + ", ".join(f"{100 * x:.0f}" for x in layer["subspaces"]["share_of_each_singular_direction_inside_the_rank_span"]) + " |")
    c = cp["subspaces"]["checks"]
    lines += [
        "",
        f"Checks: the largest cosine against 1 (`B A` lies in both subspaces), largest deviation {c['largest_abs_largest_cosine_minus_one']:.1e}; the cross inner product against the explicit matrices "
        f"(one pair per layer), largest difference {c['largest_explicit_cross_product_difference']:.1e}; `B A` written in both bases, largest relative difference {c['largest_ba_in_both_relative_difference']:.1e}.",
        "",
    ]
    return lines


GRAM_DEFINITIONS = [
    "- A layer's adapter is `B A = sum_i M_i` with `M_i = b_i a_i^T` (`b_i` a column of `lora_B`, `a_i` a row of `lora_A`). Rank scaling, `B(z) = B_SFT (1 + z)`, changes it by `sum_i z_i M_i`: the `M_i` are the search directions.",
    "- `G = (B^T B) * (A A^T)` (entrywise) is their Gram matrix under the Frobenius inner product; `C_ij = G_ij / sqrt(G_ii G_jj)` is the matrix of their cosines.",
    "- **Component norm**: `|M_i|_F = |b_i| |a_i| = sqrt(G_ii)`. **Norm ratio**: largest over smallest in the layer.",
    "- **Condition number**: largest over smallest eigenvalue. Of `G` it holds the differences in norm and the nonorthogonality together, of `C` the nonorthogonality alone.",
    "- **Numerical rank**: eigenvalues of `G` above `n * eps * largest` (float64). **Effective rank**: the exponential of the entropy of the eigenvalues divided by their sum; **participation ratio**: `(sum)^2 / sum of squares`. Both are `n` for equal eigenvalues.",
    "- `|B A|_F` is given without the LoRA factor `alpha / r`; the weight change the model sees is that factor times `B A`.",
    "- **Share of `|B A|^2`**: the layer's part of the squared norm of the whole adapter. **Share of an isotropic step**: the layer's part of `trace(G)`, the expected squared change of `B A` under `z ~ N(0, sigma^2 I)`.",
    "- **Whole space**: the Gram matrix of all components is block diagonal (components of different layers change different weight matrices), so its eigenvalues are those of the layers together.",
]
SPECTRUM_DEFINITIONS = [
    "- `B A = U S V^T` is the compact singular value decomposition of a layer's adapter, `r` singular values `s_1 >= ... >= s_r` (computed from the QR factors of `B` and of `A^T`, in float64).",
    "- **Cumulative spectral energy**: `E(k) = (s_1^2 + ... + s_k^2) / (s_1^2 + ... + s_r^2)`, the share of `|B A|_F^2` in the first `k` singular components. **Components for a level**: the smallest `k` with `E(k)` at or above it.",
    "- **Numerical rank**: singular values above `max(n_out, n_in) * eps * s_1`. **Effective rank** and **participation ratio**: as for a Gram matrix, of the energies `s_j^2` (both are `r` for equal singular values).",
    "- **Cond. of singular-value scaling**: `(s_1 / s_r)^2`. A scaling of the singular values, `S (1 + z)`, moves `B A` along the directions `s_j u_j v_j^T`, which are orthogonal with norms `s_j`: their Gram matrix is `diag(s^2)`. It is the counterpart of the condition number of `G` for rank scaling.",
    "- **All layers, components pooled**: the singular components of every layer together, ordered by energy; how many of them hold the given share of the squared norm of the whole adapter.",
]
SUBSPACE_DEFINITIONS = [
    "- Rank scaling searches `span{b_i a_i^T}`, a scaling of the singular values would search `span{u_j v_j^T}`: two subspaces of dimension `r` of the space of `n_out x n_in` matrices. `B A` lies in both.",
    "- **Principal angles**: the rank components are orthonormalized with their Gram matrix (`G = L L^T`), the `u_j v_j^T` are orthonormal, and the cosines are the singular values of `L^-1 X` with `X_ij = (b_i . u_j) (a_i . v_j)`. An angle of 0 is a direction both subspaces contain, 90 degrees one that the other subspace does not reach at all.",
    "- **Shared directions**: cosines of at least `1 - 1e-9`. **Sum of squared cosines**: `r` for equal subspaces. Both subspaces lie in the `r^2`-dimensional space of matrices with the column space of `B` and the row space of `A`; two independent uniformly random `r`-dimensional subspaces of it would give 1 in expectation.",
    "- **Share of a singular direction inside the rank span**: the squared norm of the projection of `u_j v_j^T` onto `span{b_i a_i^T}` (its squared cosine with that subspace). Their sum over `j` is the sum of squared cosines.",
]


def report(summary: dict[str, Any]) -> str:
    parts = summary.get("parts", ["gram"])
    lines = [
        f"# Experiment SVD-1: geometry of the rank-scaling search space (`{summary['name']}`)",
        "",
        "CPU, no model, no oracle call. Written by `scripts/svd1_rank_geometry.py`; the numbers are in `summary.json`" + (", the matrices in `gram_<checkpoint>.json`." if "gram" in parts else "."),
        "",
        "## Definitions",
        "",
        *(GRAM_DEFINITIONS if "gram" in parts else ["- A layer's adapter is `B A` with `b_i` the columns of `lora_B` and `a_i` the rows of `lora_A`; rank scaling, `B(z) = B_SFT (1 + z)`, changes it by `sum_i z_i b_i a_i^T`."]),
        *(SPECTRUM_DEFINITIONS if "spectrum" in parts else []),
        *(SUBSPACE_DEFINITIONS if "subspaces" in parts else []),
        "",
    ]
    for cp in summary["checkpoints"]:
        lines += [
            f"## {cp['label']} (`{cp['base_model']}`)",
            "",
            f"`{cp['path']}`, weights SHA-256 `{cp['weights_sha256'][:16]}`; {len(cp['layers'])} layers of rank {cp['rank']} ({sum(layer['rank'] for layer in cp['layers'])} search coordinates), "
            f"`alpha / r` = {fmt(cp['lora_scaling'])}; stored as {cp['stored_dtype']}, computed in float64.",
            "",
        ]
        if "gram" in parts:
            lines += gram_sections(cp)
        if "spectrum" in parts:
            lines += spectrum_sections(cp)
        if "subspaces" in parts:
            lines += subspace_sections(cp)
    rec = summary["record"]
    lines += [
        "## Record",
        "",
        f"Configuration `{summary['config']}` (SHA-256 `{summary['config_sha256'][:16]}`), commit `{rec['code']['commit']}` on `{rec['code']['branch']}`"
        f"{' with modified tracked files' if rec['code']['tracked_files_modified'] else ''}, {rec['created_utc']}; NumPy {rec['versions']['numpy']}, Python {rec['versions']['python']}.",
        "Eigenvalues come from the machine's linear algebra library: another machine reproduces them to rounding, not bit for bit.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures


def heatmaps(cp: dict[str, Any], matrices: dict[str, Any], path: Path, limit: float, mask_diagonal: bool) -> None:
    """Small multiples of ``C``, one panel per layer, one colour scale (``-limit`` to ``limit``) for all of them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("svd1_diverging", DIVERGING).with_extremes(bad="#ffffff")
    layers = cp["layers"]
    columns = 4
    rows = -(-len(layers) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.75 * columns + 0.9, 2.95 * rows + 1.3), squeeze=False)
    image = None
    for ax in axes.flat[len(layers):]:
        ax.axis("off")
    for ax, layer in zip(axes.flat, layers):
        c = np.array(matrices[layer["name"]]["c"])
        if mask_diagonal:
            c = np.where(np.eye(len(c), dtype=bool), np.nan, c)
        image = ax.imshow(c, cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_title(f"{layer_label(layer['name'], layer['index']).capitalize()}", fontsize=10, color=INK, loc="left", pad=16)
        ax.text(0, 1.03, f"mean |cos| {layer['cosine']['mean_abs']:.2f}, max {layer['cosine']['max_abs']:.2f}", transform=ax.transAxes, fontsize=7.5, color=INK_SECONDARY)
        ticks = [t for t in (0, 5, 10, 15, 20, 25, 30) if t < len(c)]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(length=2, labelsize=7, colors=INK_SECONDARY)
        for spine in ax.spines.values():
            spine.set_color("#c2c2c2")
            spine.set_linewidth(0.6)
    fig.subplots_adjust(left=0.04, right=0.89, top=1 - 1.2 / fig.get_figheight(), bottom=0.3 / fig.get_figheight(), wspace=0.22, hspace=0.42)
    bar = fig.colorbar(image, cax=fig.add_axes([0.915, 0.25, 0.014, 0.5]))
    bar.set_label("cosine between rank components", fontsize=8, color=INK_SECONDARY)
    bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY, length=2)
    bar.outline.set_linewidth(0)
    title = f"Normalized Gram matrix C of the rank components, {cp['label']} ({cp['base_model']})"
    fig.suptitle(title + (": off-diagonal entries" if mask_diagonal else ""), fontsize=11, color=INK, x=0.04, ha="left", va="top", y=1 - 0.15 / fig.get_figheight())
    fig.text(0.04, 1 - 0.48 / fig.get_figheight(), "Rows and columns: rank component index. One colour scale for all layers" + (" (diagonal left out)." if mask_diagonal else "."),
             fontsize=8, color=INK_SECONDARY, ha="left", va="top")
    fig.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------- command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="verify the configuration and the checkpoints; writes nothing")
    p.add_argument("--out-dir", type=Path, help="a new folder for summary.json, report.md and the matrices")
    p.add_argument("--figures", type=Path, help="a folder for the heatmaps (PNG)")
    p.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="another folder under which the configured checkpoint paths are looked up (repeatable)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = read_json(args.config)
    roots = [ROOT, *[root.resolve() for root in args.checkpoint_root]]
    checkpoints = verify(config, roots)
    for cp in checkpoints:
        shapes = sorted({(m["b"].shape[0], m["a"].shape[0], m["a"].shape[1]) for m in cp["modules"]})
        print(f"{cp['entry']['label']}: {recorded(cp['folder'])}, {len(cp['modules'])} LoRA modules, (n_out, r, n_in) {shapes}, weights hash verified")
    if args.check:
        print("check passed; nothing was computed")
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required without --check")
    if (args.out_dir / SUMMARY).exists():
        raise SystemExit(f"{recorded(args.out_dir)} holds a result; a diagnostic is not repeated into it")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "name": config["name"], "version": VERSION, "config": recorded(args.config), "config_sha256": sha256(args.config),
        "oracle_calls_total": 0, "oracle_calls_unique": 0, "gpu_seconds": 0.0,
        "checkpoints": [],
        "record": {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code": code_state(), "versions": versions()},
    }
    parts = config.get("parts", ["gram"])
    if "parts" in config:
        summary["parts"] = parts
    all_matrices = {}
    for cp in checkpoints:
        result, matrices = analyse(cp, parts)
        if "gram" in parts:
            all_matrices[result["label"]] = matrices
            write_json(args.out_dir / f"gram_{result['label']}.json", {"label": result["label"], "weights_sha256": result["weights_sha256"],
                                                                     "note": "g: Gram matrix of the rank components of the layer; c: the same with every component scaled to norm one", "layers": matrices})
        summary["checkpoints"].append(result)
    if args.figures is not None and "gram" not in parts:
        raise SystemExit("--figures draws the heatmaps of the part 'gram', which this configuration does not run")
    if args.figures is not None:
        args.figures.mkdir(parents=True, exist_ok=True)
        # One limit for the off-diagonal figures of every checkpoint, so that they can be read side by side.
        largest = max(layer["cosine"]["max_abs"] for cp in summary["checkpoints"] for layer in cp["layers"])
        limit = float(np.ceil(largest * 20) / 20)
        for cp in summary["checkpoints"]:
            full, off = args.figures / f"normalized_gram_{cp['label']}.png", args.figures / f"normalized_gram_off_diagonal_{cp['label']}.png"
            heatmaps(cp, all_matrices[cp["label"]], full, 1.0, mask_diagonal=False)
            heatmaps(cp, all_matrices[cp["label"]], off, limit, mask_diagonal=True)
            cp["figure"], cp["figure_off_diagonal"], cp["figure_off_diagonal_limit"] = recorded(full), recorded(off), limit
    write_json(args.out_dir / SUMMARY, summary)
    write_text(args.out_dir / REPORT, report(summary))
    for cp in summary["checkpoints"]:
        layers = cp["layers"]
        if "gram" in parts:
            w = cp["whole_space"]
            print(f"{cp['label']}: mean |cos| by layer {min(l['cosine']['mean_abs'] for l in layers):.3f} to {max(l['cosine']['mean_abs'] for l in layers):.3f}, "
                  f"max |cos| {max(l['cosine']['max_abs'] for l in layers):.3f}, cond(G) by layer {fmt(min(l['g']['condition_number'] for l in layers))} to "
                  f"{fmt(max(l['g']['condition_number'] for l in layers))}, whole space {fmt(w['g']['condition_number'])}")
        if "spectrum" in parts:
            print(f"{cp['label']}: E(1) by layer {min(l['spectrum']['energy_of_the_first_component'] for l in layers):.3f} to {max(l['spectrum']['energy_of_the_first_component'] for l in layers):.3f}, "
                  f"components for 90% {min(l['spectrum']['components_for_energy']['0.9'] for l in layers)} to {max(l['spectrum']['components_for_energy']['0.9'] for l in layers)}, "
                  f"numerical rank {cp['spectrum']['numerical_rank_all_layers']} of {cp['spectrum']['coordinates']}")
        if "subspaces" in parts:
            print(f"{cp['label']}: sum of squared cosines by layer {cp['subspaces']['sum_of_squared_cosines_min']:.2f} to {cp['subspaces']['sum_of_squared_cosines_max']:.2f} of {cp['rank']}, "
                  f"shared directions {sorted(set(cp['subspaces']['shared_directions_by_layer']))}")
    print(f"wrote {recorded(args.out_dir / SUMMARY)} and {recorded(args.out_dir / REPORT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
