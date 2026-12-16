"""Shared pieces of the follow-up diagnostics of the M4D-V2 pilot (docs/ES_V2_FOLLOWUP.md).

The diagnostics read finished pilot runs (``results/es/m4d-v2-arm-{a,b,c}-v1``)
and never write to them: the mean a run reached, the elite seeds, panels and
directions of its rounds. Every file they read is pinned by hash in the
diagnostic's configuration and verified before anything is generated.

``load_model`` loads the selected SFT adapter the way ``scripts/iterative_es_v2.py``
does (deterministic numerics, the same manifest check), so that a diagnostic's
model is the pilot's model on the pilot's machine.

Nothing here is imported by an optimization run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

GA_ROOT = ROOT / "data" / "ga_init"
SELECTED = ROOT / "results" / "sft" / "selected_checkpoints.json"
#: Blocks a diagnostic's configuration copies from the pilot's configurations; they must be equal to those of every run it reads.
SHARED_BLOCKS = ("checkpoint", "instance_id", "numerics", "manifest")


# ---------------------------------------------------------------- files


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_json(path: Path, value: Any) -> None:
    _write_atomic(Path(path), json.dumps(value, indent=1, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_atomic(Path(path), "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded(path: Path) -> str:
    """A path as it is written into a record: relative to the repository, with forward slashes."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def code_state() -> dict:
    """The commit and whether a tracked file differs from it. Untracked files (a diagnostic's own outputs among them) are not code."""

    def git(*args: str) -> "str | None":
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "tracked_files_modified": bool(status) if status is not None else None}


def vector_sha256(z: Sequence[float]) -> str:
    """16 hex digits identifying a coordinate vector (float64 bytes): the value ``llome_es.es.iterative_v2.vector_sha256`` gives for the same vector."""
    return hashlib.sha256(np.asarray(z, dtype=np.float64).tobytes()).hexdigest()[:16]


def derived_seed(master: int, *key: int) -> int:
    """A seed of the diagnostic: ``numpy.random.SeedSequence(master, spawn_key=key)``, first 32-bit word. A function of its arguments only."""
    return int(np.random.SeedSequence(entropy=master, spawn_key=tuple(int(k) for k in key)).generate_state(1)[0])


# ---------------------------------------------------------------- the pilot runs


def load_run(spec: Mapping[str, Any], root: Path = ROOT) -> dict:
    """A finished pilot run as a diagnostic reads it. ``spec`` names its folder, the hash of its configuration and the hashes of the files the diagnostic uses.

    Raises ``SystemExit`` if the run is not finished, was made with another
    configuration, or a pinned file is missing or differs. Returns the folder,
    the run's record, its configuration, its settings and its round summaries.
    """
    from llome_es.es.iterative_v2 import V2Settings

    folder = (root / spec["folder"]).resolve()
    if not (folder / "run.json").exists():
        raise SystemExit(f"{spec['folder']} holds no run")
    state = read_json(folder / "run.json")
    if state["config_sha256"] != spec["config_sha256"]:
        raise SystemExit(f"{spec['folder']} was made with another configuration than the one this diagnostic pins")
    for name, digest in spec["files"].items():
        path = folder / name
        if not path.exists():
            raise SystemExit(f"{spec['folder']}/{name} is missing (the run's large files are not in git: they are on the machine the run was made on and on the laptop)")
        if sha256(path) != digest:
            raise SystemExit(f"{spec['folder']}/{name} is not the file this diagnostic pins")
    settings = V2Settings.from_config(state["config"])
    rounds = read_json(folder / "checkpoint" / "rounds.json") if "checkpoint/rounds.json" in spec["files"] else None
    if rounds is not None:
        if len(rounds) != settings.rounds or state["sessions"][-1].get("stopped"):
            raise SystemExit(f"{spec['folder']} is not a finished run")
        for r in rounds:
            if vector_sha256(r["z"]) != r["z_sha256"]:
                raise SystemExit(f"{spec['folder']}: the stored mean of round {r['round']} does not have its recorded hash")
    return {"folder": folder, "name": spec["folder"], "state": state, "config": state["config"], "settings": settings, "rounds": rounds, "arm": state["arm"]}


def mean_after(run: Mapping[str, Any], round: int) -> list[float]:
    """The mean a run held after ``round`` rounds (0: the SFT adapter, ``z = 0``)."""
    if run["rounds"] is None:
        raise SystemExit(f"{run['name']}: checkpoint/rounds.json is not among the pinned files")
    dimension = len(run["rounds"][0]["z"])  # the dimension of the search space the run was made in
    if round == 0:
        return [0.0] * dimension
    z = run["rounds"][round - 1]["z"]
    if len(z) != dimension:
        raise SystemExit(f"{run['name']}: the stored mean has {len(z)} coordinates")
    return z


def round_file(run: Mapping[str, Any], round: int, name: str) -> Path:
    return run["folder"] / "rounds" / f"round_{round:02d}" / name


def shared_block_mismatches(config: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Where the diagnostic's model, instance, numerics or manifest differ from those of a run it reads. Notes are not compared."""

    def plain(block):
        return {k: v for k, v in block.items() if k not in ("note", "selected_in")} if isinstance(block, dict) else block

    return [f"{key} differs from that of {name}" for name, run in runs.items() for key in SHARED_BLOCKS if plain(config[key]) != plain(run["config"][key])]


# ---------------------------------------------------------------- the model


def set_numerics_environment(config: Mapping[str, Any]) -> None:
    """Before torch is imported: cuBLAS reads this when its handle is made."""
    if config["numerics"]["deterministic_algorithms"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def load_model(config: Mapping[str, Any], *, smoke: bool = False) -> SimpleNamespace:
    """The selected SFT adapter on this machine, as the pilot loaded it; its rank-scaling search space at ``z = 0``.

    The machine is compared with the configuration's manifest. A mismatch stops
    the diagnostic unless ``smoke`` is set (a functional check on another
    machine; its outputs are marked and are not part of the diagnostic).
    """
    import torch
    from run_marge import manifest_mismatches

    from llome_es.es.parameterization import RankScaling
    from llome_es.es.sampling import base_weights_digest
    from llome_es.marge import numerics_settings
    from llome_es.sft.modeling import default_device, load_tokenizer, load_trained
    from llome_es.sft.training import file_sha256, weights_file

    if config["numerics"]["deterministic_algorithms"]:
        torch.use_deterministic_algorithms(True)
    if config["numerics"].get("disable_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    ck = config["checkpoint"]
    adapter_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    cfg = read_json(adapter_dir.parent / "run.json")["config"]
    if (cfg["model_name"], cfg["revision"]) != (ck["base_model"], ck["revision"]):
        raise SystemExit("the checkpoint was trained on another base model or revision than the configuration names")
    device = default_device()
    tokenizer = load_tokenizer(cfg["model_name"], cfg["revision"])
    model = load_trained(adapter_dir, cfg).to(device).eval()
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": packages, "numerics": numerics})
    if mismatches and not smoke:
        raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))
    space = RankScaling(model)
    if space.dimension != config["parameterization"]["dim"]:
        raise SystemExit(f"the adapter has {space.dimension} rank components, not {config['parameterization']['dim']}")
    machine = {"device": gpu, "packages": packages, "numerics": numerics, "manifest_matches": not mismatches, "manifest_mismatches": mismatches, "smoke": bool(smoke)}
    return SimpleNamespace(model=model, tokenizer=tokenizer, space=space, device=device, machine=machine, adapter_dir=adapter_dir, adapter_sha256=adapter_hash,
                           base_digest=base_weights_digest(model), sft_config=cfg, base_weights_digest=lambda: base_weights_digest(model),
                           adapter_file_sha256=lambda: file_sha256(weights_file(adapter_dir)))


def warm_up(handle: SimpleNamespace, sequences: Sequence[Sequence[int]]) -> None:
    """A short generation before the first timed one; the decoding seed is set before every generation, so this changes no output."""
    from llome_es.es.sampling import generate_parsed

    prompts = [f"<inc> {json.dumps([int(v) for v in s])}\n" for s in sequences[:4]]
    generate_parsed(handle.model, handle.tokenizer, prompts, k=2, temperature=1.0, seed=0, batch_prompts=4, max_new_tokens=8)


def integrity(handle: SimpleNamespace) -> dict:
    """After the work: the model is the SFT adapter again and nothing that must not change has changed. Restores the anchor first."""
    import torch

    space = handle.space
    a_unchanged = all(torch.equal(p.detach(), space.reference[n]) for n, p in space.params.items() if "lora_A" in n)
    space.set_coordinates(space.initial_coordinates())
    space.restore_anchor()
    return {"lora_a_unchanged": bool(a_unchanged), "sft_adapter_restored_bit_for_bit_at_the_end": bool(space.is_restored()),
            "base_weights_unchanged": handle.base_weights_digest() == handle.base_digest, "adapter_file_unchanged": handle.adapter_file_sha256() == handle.adapter_sha256}


def put_mean(handle: SimpleNamespace, z: Sequence[float], expected_sha: str) -> None:
    """Commit ``z`` as the model's coordinates and check that the model holds it."""
    import torch

    vector = torch.tensor(np.asarray(z, dtype=np.float64))
    if vector_sha256(vector.numpy()) != expected_sha:
        raise SystemExit("the mean is not the one the configuration pins")
    handle.space.set_coordinates(vector)
    if not handle.space.is_at_committed() or not torch.equal(handle.space.get_coordinates(), vector):
        raise SystemExit("the model does not hold the committed mean")
