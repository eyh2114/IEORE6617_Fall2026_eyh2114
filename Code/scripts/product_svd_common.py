"""Shared pieces of the ProductSVD scripts (docs/ES_PRODUCT_SVD.md): checkpoints, the three arms, matched perturbation sizes.

The three arms are three search spaces of one model and one anchor (the SFT
adapter): the existing rank scaling, and ProductSVD in its additive and its
multiplicative mode on one stored basis. A target ``q`` is the relative
root-mean-square change of the pooled effective update ``B A`` that
``z ~ N(0, sigma^2 I)`` makes: ``sigma = q`` in both ProductSVD modes and
``sigma = q sqrt(sum ||B A||^2 / sum tr G)`` for rank scaling, computed from
the checkpoint.

Nothing here is imported by an optimization run, and nothing calls the oracle.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from es_v2_followup_common import read_json, sha256  # noqa: E402

ARMS = ("rank_scaling", "product_svd_additive", "product_svd_multiplicative")
ARM_TITLES = {"rank_scaling": "Rank scaling", "product_svd_additive": "Additive ProductSVD", "product_svd_multiplicative": "Multiplicative ProductSVD"}
WEIGHTS = "adapter_model.safetensors"
CHECKPOINT_KEYS = {"label", "base_model", "revision", "run", "weights", "sha256", "modules", "rank", "lora_alpha"}


def natural(text: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


# ---------------------------------------------------------------- checkpoints


def checkpoint_roots(extra: Sequence[Path]) -> list[Path]:
    """Where the configured checkpoint paths are looked up: the repository, then every ``--checkpoint-root``."""
    return [ROOT, *[Path(root).resolve() for root in extra]]


def locate_checkpoint(entry: Mapping[str, Any], roots: Sequence[Path]) -> Path:
    """The folder of a configured checkpoint: ``checkpoints/sft/<run>/<weights>`` under the first root where its weights file has the pinned hash."""
    seen = []
    for root in roots:
        folder = Path(root) / "checkpoints" / "sft" / entry["run"] / entry["weights"]
        if (folder / WEIGHTS).exists():
            if sha256(folder / WEIGHTS) == entry["sha256"]:
                return folder
            seen.append(f"{folder.as_posix()} holds other weights")
    raise SystemExit(f"checkpoint {entry['label']} ({entry['run']}/{entry['weights']}) was not found with its pinned hash under {[Path(r).as_posix() for r in roots]}"
                     + (f" ({'; '.join(seen)})" if seen else "") + "; name its location with --checkpoint-root")


def verify_adapter_config(entry: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """The adapter is a plain LoRA of the configured rank and alpha on the configured base model; returns its multiplier ``alpha / r``."""
    cfg = read_json(folder / "adapter_config.json")
    problems = []
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("use_rslora"):
        problems.append("not a plain LoRA adapter (DoRA or rank-stabilized scaling changes the multiplier)")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        problems.append("per-module ranks or alphas: the layers' multipliers differ; they are read from the model, check them explicitly")
    if cfg.get("r") != entry["rank"] or cfg.get("lora_alpha") != entry["lora_alpha"]:
        problems.append(f"rank {cfg.get('r')} and alpha {cfg.get('lora_alpha')}, configured {entry['rank']} and {entry['lora_alpha']}")
    if cfg.get("base_model_name_or_path") != entry["base_model"]:
        problems.append(f"base model {cfg.get('base_model_name_or_path')}, configured {entry['base_model']}")
    if problems:
        raise SystemExit(f"checkpoint {entry['label']}: " + "; ".join(problems))
    return {"rank": cfg["r"], "lora_alpha": cfg["lora_alpha"], "multiplier": cfg["lora_alpha"] / cfg["r"], "target_modules": cfg.get("target_modules")}


def adapter_only_model(folder: Path, multiplier: float):
    """A module that holds only the LoRA tensors of a saved adapter, under the parameter names and in the order a PEFT model gives them.

    Enough for a search space (which sees the model's ``lora_`` parameters and
    the layers' ``scaling``) and for every check on tensors; it cannot generate.
    """
    import torch
    from safetensors.torch import load_file

    tensors = load_file(str(folder / WEIGHTS))
    modules: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        match = re.fullmatch(r"(.+)\.(lora_[AB])\.weight", key)
        if not match:
            raise SystemExit(f"{folder}: unexpected tensor {key}")
        modules.setdefault(match.group(1), {})[match.group(2)] = value
    model = torch.nn.Module()
    for path in sorted(modules, key=natural):
        if set(modules[path]) != {"lora_A", "lora_B"}:
            raise SystemExit(f"{folder}: {path} does not have exactly one lora_A and one lora_B")
        node = model
        for part in path.split("."):
            if not hasattr(node, part):
                node.add_module(part, torch.nn.Module())
            node = getattr(node, part)
        for kind in ("lora_A", "lora_B"):
            holder = torch.nn.Module()
            holder.weight = torch.nn.Parameter(modules[path][kind].clone().float(), requires_grad=False)
            node.add_module(kind, torch.nn.ModuleDict({"default": holder}))
        node.scaling = {"default": float(multiplier)}
    return model


def load_model(entry: Mapping[str, Any], roots: Sequence[Path], *, numerics: "Mapping[str, Any] | None" = None, manifest: "Mapping[str, Any] | None" = None,
               smoke: bool = False, device: "str | None" = None) -> SimpleNamespace:
    """The base model with a configured SFT adapter, as the ES runs load it (float32, evaluation mode), and what must not change afterwards.

    With ``manifest`` the machine is compared with it (the GPU, the packages
    and the numerical settings of the ES runs); a mismatch stops the job unless
    ``smoke`` is set, which marks a functional check on another machine.
    """
    import torch

    from llome_es.es.sampling import base_weights_digest
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import file_sha256, weights_file

    if numerics and numerics.get("deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)
    if numerics and numerics.get("disable_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    folder = locate_checkpoint(entry, roots)
    adapter = verify_adapter_config(entry, folder)
    cfg = read_json(folder.parent / "run.json")["config"]
    if (cfg["model_name"], cfg["revision"]) != (entry["base_model"], entry["revision"]):
        raise SystemExit(f"checkpoint {entry['label']} was trained on another base model or revision than the configuration names")
    target = torch.device(device) if device else default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(folder, cfg).to(target).eval()
    gpu = torch.cuda.get_device_name(target) if target.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    machine: dict[str, Any] = {"device": gpu, "packages": packages, "smoke": bool(smoke)}
    if manifest is not None:
        from run_marge import manifest_mismatches

        from llome_es.marge import numerics_settings

        found = {**numerics_settings(model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
        mismatches = manifest_mismatches(manifest, {"device": gpu, "packages": packages, "numerics": found})
        if mismatches and not smoke:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
        machine.update(numerics=found, manifest_matches=not mismatches, manifest_mismatches=mismatches)
    return SimpleNamespace(model=model, tokenizer=tokenizer, device=target, machine=machine, adapter_dir=folder, adapter=adapter, adapter_sha256=file_sha256(weights_file(folder)),
                           base_digest=base_weights_digest(model), base_weights_digest=lambda: base_weights_digest(model),
                           adapter_file_sha256=lambda: file_sha256(weights_file(folder)), sft_config=cfg)


# ---------------------------------------------------------------- the three arms


def build_arms(model, basis=None, *, source_sha256: "str | None" = None) -> SimpleNamespace:
    """The three search spaces of one model at the SFT anchor, the stored (or a new) spectral basis, and rank scaling's Frobenius geometry.

    Each space keeps its own copy of the anchor and its own committed
    coordinates; only one is moved at a time, and each is back at the anchor
    when another is used.
    """
    from llome_es.es.parameterization import RankScaling
    from llome_es.es.product_svd import ProductSVD, RankGeometry

    additive = ProductSVD(model, "additive", basis, source_sha256=source_sha256)
    multiplicative = ProductSVD(model, "multiplicative", additive.basis)
    rank = RankScaling(model)
    if rank.b_names != additive.b_names or rank.ranks != additive.ranks:
        raise SystemExit("rank scaling and ProductSVD do not order the layers alike")
    geometry = RankGeometry(rank.reference, additive.pairs, additive.lora_multipliers, additive.basis)
    spaces = {"rank_scaling": rank, "product_svd_additive": additive, "product_svd_multiplicative": multiplicative}
    return SimpleNamespace(spaces=spaces, basis=additive.basis, geometry=geometry, pairs=additive.pairs, multipliers=additive.lora_multipliers, dimension=rank.dimension)


def sigma_for(arms: SimpleNamespace, arm: str, q: float) -> float:
    """The ``sigma`` of an arm for a target relative root-mean-square change ``q`` of the pooled effective update."""
    return arms.geometry.sigma_for(q) if arm == "rank_scaling" else float(q)


def analytic_change(arms: SimpleNamespace, arm: str, dz) -> dict[str, Any]:
    """The analytic relative change of the effective update a displacement ``dz`` makes in an arm: ``global`` and ``by_layer``."""
    dz = np.asarray(dz, dtype=np.float64)
    return arms.geometry.effective_change(dz) if arm == "rank_scaling" else arms.spaces[arm].basis.effective_change(arms.spaces[arm].mode, dz)


def effective_metric(arms: SimpleNamespace, arm: str) -> np.ndarray:
    """The matrix ``M`` of an arm with ``u' M v`` the Frobenius inner product of the effective weight changes of two coordinate displacements.

    Rank scaling: the layers' ``m^2 G`` on the diagonal blocks (``G`` of
    Experiment SVD-1). ProductSVD: diagonal, ``(m w)^2`` (the singular
    directions are orthonormal). ``sqrt(u' M u / sum of the layers' m^2 ||B A||^2)``
    is ``analytic_change(u)["global"]``.
    """
    metric = np.zeros((arms.dimension, arms.dimension))
    if arm == "rank_scaling":
        geometry = arms.geometry
        for m, sl, gram in zip(geometry.multipliers, geometry.slices(), geometry.gram):
            metric[sl, sl] = m * m * gram
        return metric
    space = arms.spaces[arm]
    np.fill_diagonal(metric, (space.basis.multipliers() * space.basis.weights(space.mode)) ** 2)
    return metric


def effective_update_norm_squared(arms: SimpleNamespace) -> float:
    """``sum of the layers' m^2 ||B A||_F^2``: the squared norm of the pooled effective update of the anchor, the same for every arm."""
    return float(sum(m * m * n for m, n in zip(arms.geometry.multipliers, arms.geometry.update_norms_squared)))


def effective_inner(arms: SimpleNamespace, arm: str, u, v) -> float:
    """The Frobenius inner product of the effective weight changes two coordinate displacements ``u`` and ``v`` make in an arm."""
    u, v = np.asarray(u, dtype=np.float64).reshape(-1), np.asarray(v, dtype=np.float64).reshape(-1)
    return float(u @ effective_metric(arms, arm) @ v)


def effective_cosine(arms: SimpleNamespace, arm: str, u, v) -> "float | None":
    """The cosine of two coordinate displacements in the effective weights of an arm; ``None`` if one of them changes nothing."""
    norm = effective_inner(arms, arm, u, u) * effective_inner(arms, arm, v, v)
    return effective_inner(arms, arm, u, v) / float(np.sqrt(norm)) if norm > 0 else None


def spectral_step(arms: SimpleNamespace, arm: str, dz) -> list[np.ndarray]:
    """Per layer, the coefficients of an arm's effective weight change on the singular directions ``u_j v_j'`` (in units of ``B A``).

    For the ProductSVD arms this is the whole change, ``w * dz``. For rank
    scaling it is the part of the change inside the span of the singular
    directions; the rest is outside it (``RankGeometry.span_energy``).
    """
    dz = np.asarray(dz, dtype=np.float64)
    if arm == "rank_scaling":
        return arms.geometry.spectral_coefficients(dz)
    step = arms.spaces[arm].weights.numpy() * dz
    return [step[sl] for sl in arms.basis.slices()]


def dump(value: Any) -> str:
    return json.dumps(value, indent=1, allow_nan=False) + "\n"
