"""The iterative MargE baseline: rounds of oracle-free refinement, deferred scoring, pair construction and one MargE epoch.

    python scripts/run_marge.py --config configs/marge/b4_integration.json --check
    python scripts/run_marge.py --config configs/marge/b4_integration.json --out-dir results/marge/b4-integration-v1
    python scripts/run_marge.py --config ... --out-dir ... --resume
    python scripts/run_marge.py --config ... --out-dir ... --report-only
    python scripts/run_marge.py --compare results/marge/<run> results/marge/<the same run, interrupted and resumed>

The round is ``llome_es.marge.runner`` (read its docstring): seeds from labels
that exist, refinement and candidate selection without the oracle, one oracle
call for the selected candidates, pairs from the round's scored dataset only,
one MargE epoch against the adapter that generated the candidates. This script
checks the configuration and its inputs, builds the model, the archive and the
oracle, and writes the report.

**What it starts from.** A selected SFT adapter (read, never written; its
file hash is checked) and the GA archive (read-only). The adapter is the one
a selection record names: the Pythia-160M checkpoint of
``results/sft/selected_checkpoints.json``, or the Pythia-1B checkpoint of the
model-capacity work package
(``results/sft/model-capacity-v1/selected_checkpoint.json``); no other
checkpoint starts a run. The archive is the
initial scored dataset and its labels answer a selected candidate the GA had
scored without a new evaluation. Nothing else: no calibration checkpoint, no
label of a calibration or exploration ledger, no development, ES or
confirmatory prompt. New evaluations go to the run's own ledger
(``oracle_ledger.jsonl`` in the output folder) under the experiment id
``marge-iterative-<output folder name>``, with a hard cap of rounds x selected
candidates.

**Other benchmarks** (docs/EHRLICH_OOS.md). A configuration without a
``benchmark`` block runs on the development benchmark (Ehrlich instance
50494), as every configuration made before the block existed: its checks,
records and ledger fingerprint are unchanged. With the block, which names a
benchmark registry, one of its benchmarks and that benchmark's instance, the
run is made on that instance: the oracle, the GA archive and the SFT adapter
must be the ones the registry entry names (the instance by its pinned file
and id, the archive and the adapter by their hashes, the adapter also by the
dataset it was trained on), and the master seed, the numerical settings and
the manifest must be the registry's. Nothing is reconstructed: a benchmark
that the registry does not hold complete cannot be run.

**Approval.** A configuration runs only if its ``approval.approved`` is true.
``--check`` and ``--report-only`` work for any configuration. The five-cycle
pilot's configuration is a proposal until the search settings
have been reviewed.

**Reproducibility.** On a GPU one MargE epoch does not end at the same adapter
in two processes (``scripts/marge_training_reproducibility.py``: differences
of about 0.1% of the update), and sampling carries the difference into the
next round. With ``numerics.deterministic_algorithms: true`` in the
configuration the run sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` and
``torch.use_deterministic_algorithms(True)``, which made the epoch
reproducible bit for bit on the RTX 4090. The loss, the attention kernel and
the data are unchanged by it. A run is resumed with the configuration it was
started with, or not at all.

**The frozen-adapter control.** With ``training.mode: "frozen"`` the run does
everything but train: the same seeds, search, selection, acquisition and
archive, with the SFT adapter in every round (its digest and every parameter
of the model are verified each round). Run with the same master seed as a
MargE run, it is that run's control: the first round of the two is the same
round, and after it the archives evolve independently. Each arm has its own
output folder, ledger and experiment id.

**Search variants** (docs/DIVERSITY_HYBRID.md). Optional blocks of a
configuration; without them the search is the original one and its records
and ledger fingerprints are unchanged. ``seed_selection.policy``:
``latest_fitness`` (the original), ``cumulative_fitness`` or
``cumulative_diverse``. ``acquisition``: the round's selected candidates
divided between proposal channels (the model, uniform single and double
substitutions of the seeds), evaluated in one seeded order. ``stopping``:
end the run after the round in which the best known fitness reaches a value.
``run_with`` lists the output folders of the other runs made in the same
session at the same commit, which each run finds untracked.

**Manifest and inputs.** A configuration may carry a ``manifest`` (GPU,
package versions, numerical settings); the run refuses to start on a machine
that differs from it. Every file the process opens under ``data/``,
``results/`` and ``checkpoints/`` is recorded, and the run stops before its
next oracle call if one of them is not among its inputs (the GA archive, the
selected SFT checkpoint, its own folders): no development, ES or confirmatory
prompt, no calibration, exploration or integration-test ledger or adapter.

``--preflight`` does what a run does up to that point and stops: it loads the
model with the configuration's numerical settings, verifies the adapter and
the archive, compares the machine with the manifest and prints the record. It
writes nothing, runs no round and makes no oracle call.

**Extending a finished run.** A configuration with an ``extends`` block
continues a finished run for more rounds, in its own output and adapter
folders. It names the parent's configuration file, result folder and adapter
folder and pins the parent's final state (the hashes of its record, ledger and
last adapter, its round count, evaluation count, experiment id and
fingerprint). Before anything is run the parent on disk must be in exactly
that state, and the two configurations must differ in nothing but the number
of rounds, the oracle cap that follows from it and descriptive metadata
(``EXTENSION_MAY_DIFFER``): not in the model, the loss, the learning rate, the
search, the selection, the seeds, the numerics or the manifest. On its first
start the extension copies the parent's ledger, round folders and adapters,
verifies every copy and then continues as a resumed run
(``marge.runner.extend_run``): the next round starts from the parent's
archive, latest scored dataset, cache and last adapter, with the seeds the
longer run would have had. The ledger keeps the parent's experiment id and the
fingerprint of the configuration the experiment was started with, so the
oracle count continues and the cap is measured from round 1. The parent run is
read once and never written. An interrupted run is resumed, not extended.

**Interruptions.** ``--resume`` continues a run: completed rounds are read
back, an interrupted round continues after its last recorded stage, and the
oracle is never asked twice for a round. ``--stop-after ROUND[:STAGE]`` stops
a run on purpose (after a round, or after a stage of it: seeds, refinement,
selection, acquisition, pairs, training); it exists to test resumption.
``--compare`` checks that two runs of one configuration, one of them
interrupted and resumed, are the same run.

Outputs, in the output folder: ``run.json`` (configuration, provenance and one
record per completed round; rewritten after every round) and ``report.md``;
per round, in ``round_NN/`` (not in git): ``seeds.json``, ``occurrences.jsonl``
(every generation attempt), ``refinement.json``, ``selected.jsonl``,
``scored.jsonl`` (the round's scored dataset), ``pairs.jsonl``,
``training.json`` (every optimizer step) and ``progress.json``. Adapters:
``<checkpoints root>/<output folder name>/round_NN/`` (none in the frozen
mode).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sft_checkpoints import git_state, read_jsonl, sha256  # noqa: E402
from validate_marge_loss import recorded_command, recorded_path  # noqa: E402

GA_ROOT = ROOT / "data" / "ga_init"
SELECTED = ROOT / "results" / "sft" / "selected_checkpoints.json"
#: The record of the model-capacity work package (docs/MODEL_CAPACITY.md): the Pythia-1B SFT checkpoint its Part A selected. The second checkpoint a run may start from.
CAPACITY_SELECTED = ROOT / "results" / "sft" / "model-capacity-v1" / "selected_checkpoint.json"
KINDS = ("integration_test", "pilot")
#: The registries whose benchmarks a configuration may name in its optional ``benchmark`` block (docs/EHRLICH_OOS.md). Without the block: the development benchmark.
#: The registries a run may name: the out-of-sample benchmarks with their Pythia-160M adapters, and the Pythia-1B companion (scripts/ehrlich_oos_1b.py).
BENCHMARK_REGISTRIES = ("configs/benchmarks/ehrlich_oos_v1.json", "configs/benchmarks/ehrlich_oos_1b_v1.json")
#: Folders an iterative run never writes adapters to, and never reads one from.
PROTECTED_CHECKPOINTS = ("checkpoints/sft", "checkpoints/marge-calibration")
LEDGER = "oracle_ledger.jsonl"
#: What the configuration of an extension may change against its parent's: the horizon, the oracle cap that follows from it, and descriptive metadata. Nothing else.
EXTENSION_MAY_DIFFER = ("name", "status", "purpose", "approval", "paired_with", "extends", "rounds")
EXTENSION_MAY_DIFFER_IN = {"oracle": ("budget", "note")}
#: The parent's final state an extension's configuration pins. Every entry is compared with what is on disk before anything is run.
EXTENSION_PINS = ("run_json_sha256", "ledger_sha256", "ledger_lines", "completed_rounds", "new_oracle_evaluations", "best_fitness", "experiment_id", "config_fingerprint",
                  "final_adapter", "final_adapter_saved_to", "final_adapter_file_sha256")
#: Top-level folders whose files an iterative run may open only if they are among its inputs or its own outputs.
AUDITED = ("data", "results", "checkpoints")


class InputAudit:
    """Records every file this process opens under ``data/``, ``results/`` and ``checkpoints/`` (Python's ``open`` audit event).

    A run's inputs are the GA archive, the selected SFT checkpoint and the
    record that names it; its outputs are its own result and adapter folders.
    Anything else under the three folders is a file the run must not read:
    development, ES and confirmatory prompts, the SFT dataset, calibration,
    exploration and integration-test ledgers, labels and adapters, other runs.
    Files opened by native code without Python's ``open`` (the safetensors
    reader) are not seen; the adapter's path is checked by the caller.
    """

    def __init__(self) -> None:
        self.opened: dict[str, None] = {}
        self.allowed: list[str] = []
        self._root = str(ROOT) + os.sep

    def install(self) -> "InputAudit":
        sys.addaudithook(self._hook)
        return self

    def _hook(self, event: str, args) -> None:
        if event != "open":
            return
        try:
            path = args[0]
            if isinstance(path, bytes):
                path = os.fsdecode(path)
            if not isinstance(path, str):
                path = os.fspath(path) if isinstance(path, os.PathLike) else None
            if path is None:
                return
            path = os.path.realpath(path)
            if path.startswith(self._root):
                relative = path[len(self._root):].replace(os.sep, "/")
                if relative.split("/", 1)[0] in AUDITED:
                    self.opened.setdefault(relative)
        except Exception:  # an audit hook must never break the program it watches
            return

    def allow(self, *paths: Path) -> None:
        """Files, or folders with everything under them, that the run may open."""
        self.allowed += [os.path.realpath(p)[len(self._root):].replace(os.sep, "/") for p in paths]

    def violations(self) -> list[str]:
        return sorted(f for f in self.opened if not any(f == a or f.startswith(a.rstrip("/") + "/") for a in self.allowed))

    def guard(self) -> None:
        bad = self.violations()
        if bad:
            raise RuntimeError(f"the run opened files that are not among its inputs: {bad[:5]}")

    def summary(self, own: tuple[str, ...]) -> dict:
        """What was opened: the inputs by name, the run's own files as a count."""
        mine = [f for f in self.opened if any(f == o or f.startswith(o.rstrip("/") + "/") for o in own)]
        return {"folders_audited": list(AUDITED), "inputs_opened": sorted(f for f in self.opened if f not in mine), "own_files_opened": len(mine),
                "files_outside_the_runs_inputs": self.violations(),
                "note": "every file opened through Python under the audited folders; the adapter weights are read by the safetensors library and are named in the checkpoint entry"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--check", action="store_true", help="verify the configuration and its inputs, then stop")
    p.add_argument("--resume", action="store_true", help="continue the run in --out-dir")
    p.add_argument("--stop-after", metavar="ROUND[:STAGE]", help="stop on purpose after a round, or after a stage of it (to test resumption)")
    p.add_argument("--preflight", action="store_true", help="load the model as the run would and compare this machine with the configuration's manifest; prints a record, writes nothing, runs no round")
    p.add_argument("--report-only", action="store_true", help="rewrite report.md from run.json")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN", "RESUMED_RUN"), help="check that two runs of one configuration are the same run")
    return p.parse_args()


# ---------------------------------------------------------------- configuration


def selected_checkpoints() -> dict[str, tuple]:
    """The SFT checkpoints an iterative run may start from, by the record that selected each: (run, weights folder, base model, revision, sha256 of the adapter file)."""
    first = json.loads(SELECTED.read_text(encoding="utf-8"))["checkpoints"]["primary_es_initialization"]
    out = {recorded_path(SELECTED): (first["run"], first["weights_folder"], first["base_model"], first["base_model_revision"],
                                     first["files_sha256"][f"{first['weights_folder']}/adapter_model.safetensors"])}
    if CAPACITY_SELECTED.is_file():
        second = json.loads(CAPACITY_SELECTED.read_text(encoding="utf-8"))
        if second.get("dry_run") is False:
            out[recorded_path(CAPACITY_SELECTED)] = (second["run"], second["weights_folder"], second["base_model"], second["base_model_revision"], second["weights_sha256"])
    return out


def load_benchmark(config: dict) -> tuple:
    """The oracle instance a configuration runs on and, for a registered benchmark, the registry and its entry: ``(instance, registry, entry)``.

    Without a ``benchmark`` block the instance is the development benchmark
    (``load_f2()``) and the other two are ``None``. With one, the instance is
    the registry entry's, loaded by its pinned name (``load_instance`` refuses
    a file that is not the pinned one). No oracle call.
    """
    block = config.get("benchmark")
    if block is None:
        from llome_es.oracle import load_f2

        return load_f2(), None, None
    from llome_es.benchmarks import load_instance

    if not isinstance(block, dict) or set(block) - {"registry", "id", "instance", "note"} or not all(isinstance(block.get(k), str) for k in ("registry", "id", "instance")):
        raise SystemExit("benchmark names a registry, the id of one of its benchmarks and that benchmark's instance")
    if block["registry"] not in BENCHMARK_REGISTRIES:
        raise SystemExit(f"benchmark.registry must be one of {BENCHMARK_REGISTRIES}")
    registry = json.loads((ROOT / block["registry"]).read_text(encoding="utf-8"))
    entry = registry["benchmarks"].get(block["id"])
    if entry is None:
        raise SystemExit(f"{block['registry']} holds no benchmark {block['id']!r}")
    if entry["instance"]["name"] != block["instance"]:
        raise SystemExit(f"benchmark {block['id']} is on the instance {entry['instance']['name']}, the configuration names {block['instance']}")
    try:
        instance = load_instance(block["instance"])
    except (KeyError, ValueError) as error:
        raise SystemExit(f"the instance of benchmark {block['id']} cannot be loaded: {error}")
    if instance.instance_id != entry["instance"]["instance_id"] or sha256(ROOT / entry["instance"]["path"]) != entry["instance"]["file_sha256"]:
        raise SystemExit(f"the instance file of benchmark {block['id']} is not the one its registry entry names")
    return instance, registry, entry


def verify_benchmark(config: dict, registry: dict, entry: dict) -> dict:
    """A configuration against the registry entry of its benchmark: the GA archive, the SFT adapter, the master seed and the machine must all be that benchmark's."""
    block, ck, ia = config["benchmark"], config["checkpoint"], config["initial_archive"]
    ga, dataset, sft = entry["ga_initialization"], entry["sft_dataset"], entry["sft_checkpoint"]
    if ga.get("status") != "generated" or dataset.get("status") != "built" or sft.get("status") != "trained":
        raise SystemExit(f"benchmark {block['id']} is not complete in its registry: GA archive {ga.get('status')}, SFT dataset {dataset.get('status')}, SFT adapter {sft.get('status')}")
    if (GA_ROOT / ia["ga_run"]).resolve() != (ROOT / ga["path"]).resolve() or ia["sequences_sha256"] != ga["sequences_sha256"] or ia["historical_oracle"] != ga["historical_oracle"]:
        raise SystemExit(f"the configured GA archive is not the one of benchmark {block['id']}")
    if (ck["run"], ck["weights"], ck["base_model"], ck["revision"], ck["sha256"]) != (sft["run"], Path(sft["path"]).name, sft["base_model"], sft["revision"], sft["weights_sha256"]):
        raise SystemExit(f"the configured checkpoint is not the SFT adapter of benchmark {block['id']}")
    record = ROOT / sft["record"]
    if not record.is_file() or sha256(record) != sft["record_sha256"]:
        raise SystemExit(f"{sft['record']} is not the training record the registry names")
    trained_on = json.loads(record.read_text(encoding="utf-8"))["dataset"]["sha256"]["train.jsonl"]
    if trained_on != dataset["files"]["train.jsonl"] or dataset["source_ga_sequences_sha256"] != ga["sequences_sha256"]:
        raise SystemExit(f"the SFT adapter of benchmark {block['id']} was not trained on the dataset built from its GA archive")
    if config["seed"]["master"] != registry["optimization"]["master_seed"]:
        raise SystemExit(f"the master seed of a run on a registered benchmark is the registry's, {registry['optimization']['master_seed']}")
    environment = registry["environment"]
    strip = lambda d: {k: v for k, v in (d or {}).items() if k != "note"}  # noqa: E731
    if strip(config.get("manifest")) != strip(environment["manifest"]) or strip(config.get("numerics")) != strip(environment["numerics"]):
        raise SystemExit("a run on a registered benchmark carries the registry's manifest and numerical settings")
    return {"id": block["id"], "registry": block["registry"], "registry_name": registry["name"], "stage": entry["stage"], "instance": entry["instance"]["name"],
            "instance_id": entry["instance"]["instance_id"], "ga_archive_is_the_benchmarks": True, "sft_adapter_is_the_benchmarks": True,
            "sft_adapter_was_trained_on_the_benchmarks_dataset": True, "master_seed_is_the_registrys": True, "manifest_and_numerics_are_the_registrys": True}


def benchmark_identity(config: dict, registry: dict) -> dict:
    """What a run's record and ledger fingerprint say about a registered benchmark."""
    block = config["benchmark"]
    return {"id": block["id"], "instance": block["instance"], "registry": block["registry"], "registry_name": registry["name"]}


def verify(config: dict) -> dict:
    """Check the configuration against the benchmark, the selected checkpoint and the GA archive. Loads no model and makes no oracle call."""
    from llome_es.marge.runner import MargeRunSettings

    instance, registry, entry = load_benchmark(config)
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the configuration names another Ehrlich instance than the benchmark")
    if config["kind"] not in KINDS:
        raise SystemExit(f"kind must be one of {KINDS}")
    ck = config["checkpoint"]
    if entry is None:
        record = next((name for name, documented in selected_checkpoints().items() if documented == (ck["run"], ck["weights"], ck["base_model"], ck["revision"], ck["sha256"])), None)
        if record is None:
            raise SystemExit("the configured checkpoint is not the selected SFT checkpoint of results/sft/selected_checkpoints.json, nor the Pythia-1B checkpoint selected in "
                             "results/sft/model-capacity-v1/selected_checkpoint.json")
        original, benchmark = record == recorded_path(SELECTED), None
    else:  # a registered benchmark: its own SFT adapter and GA archive, as the registry names them
        benchmark, original, record = verify_benchmark(config, registry, entry), False, None
    ia = config["initial_archive"]
    ga_dir = GA_ROOT / ia["ga_run"]
    if sha256(ga_dir / "sequences.jsonl") != ia["sequences_sha256"]:
        raise SystemExit("the GA archive is not the one named in the configuration")
    summary = json.loads((ga_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["instance_id"] != instance.instance_id or summary["counters"] != ia["historical_oracle"]:
        raise SystemExit("the GA archive was scored on another Ehrlich instance, or its historical oracle cost is not the one stated")
    try:
        settings = MargeRunSettings.from_config(config)
    except (KeyError, ValueError) as error:
        raise SystemExit(f"the configuration's settings are not valid: {error!r}")
    if settings.attempts_per_round() != config["search"]["scheduled_generation_attempts_per_round"]:
        raise SystemExit(f"the settings give {settings.attempts_per_round()} generation attempts per round, the configuration states "
                         f"{config['search']['scheduled_generation_attempts_per_round']}")
    variant = verify_variant(config, settings, instance)
    if config["oracle"]["budget"] != settings.rounds * settings.candidates:
        raise SystemExit("the oracle cap must be rounds x selected candidates: a round cannot need more new evaluations than it selects")
    root = Path(config["checkpoints"]["root"]).as_posix().rstrip("/")
    if Path(root).is_absolute() or any(root == p or root.startswith(p + "/") for p in PROTECTED_CHECKPOINTS) or not root.startswith("checkpoints/"):
        raise SystemExit(f"adapters of an iterative run go under checkpoints/, never into {PROTECTED_CHECKPOINTS}")
    approval = config.get("approval", {})
    if not isinstance(approval.get("approved"), bool):
        raise SystemExit("the configuration must say whether it is approved (approval.approved: true or false)")
    if not isinstance(config.get("numerics", {}).get("deterministic_algorithms", False), bool) or not isinstance(config.get("numerics", {}).get("disable_tf32", False), bool):
        raise SystemExit("numerics.deterministic_algorithms and numerics.disable_tf32 must be true or false")
    manifest = config.get("manifest")
    if manifest is not None and (not isinstance(manifest, dict) or set(manifest) - {"device", "packages", "numerics", "note"} or not isinstance(manifest.get("device"), str)
                                 or not isinstance(manifest.get("packages"), dict) or not isinstance(manifest.get("numerics"), dict)):
        raise SystemExit("a manifest names the device, the package versions and the numerical settings the run must find")
    extension = verify_extension(config) if "extends" in config else None
    return {**({"extends": extension} if extension else {}), **({"benchmark": benchmark} if benchmark else {}),
            "config": config["name"], "kind": config["kind"], "mode": settings.mode, "approved": approval["approved"], "instance_id": instance.instance_id,
            "has_manifest": manifest is not None, "tf32_disabled_by_the_run": bool(config.get("numerics", {}).get("disable_tf32", False)),
            "checkpoint_matches_selected_checkpoints_json": original,
            **({} if original else {"checkpoint_registered_in": f"{benchmark['registry']} ({benchmark['id']})"} if benchmark else {"checkpoint_selected_in": record}), "ga_archive_matches": True, "initial_archive_sequences": summary["counters"]["oracle_calls_unique"],
            "rounds": settings.rounds, "generation_attempts_per_round": settings.attempts_per_round(), "generation_attempts": settings.rounds * settings.attempts_per_round(),
            "selected_per_round_at_most": settings.candidates, "oracle_cap": config["oracle"]["budget"], "continuation": settings.continuation,
            "temperatures": list(settings.temperatures), "learning_rate": settings.learning_rate, "lambda_reg": settings.lambda_reg, "master_seed": settings.master_seed,
            "selection_method": settings.selection_method, "deterministic_algorithms": deterministic(config), **({"search_variant": variant} if variant else {}),
            "development_prompts_read": False, "es_prompts_read": False, "confirmatory_prompts_read": False, "calibration_labels_read": False}


def verify_variant(config: dict, settings, instance) -> "dict | None":
    """The optional search-variant blocks of a configuration. ``None`` for the original search."""
    if set(config.get("seed_selection", {})) - {"policy", "note"}:
        raise SystemExit("seed_selection names a policy")
    acquisition = config.get("acquisition")
    if acquisition is not None:
        if set(acquisition) - {"channels", "evaluation_order", "mutation", "note"} or acquisition.get("evaluation_order") != "seeded_priority":
            raise SystemExit("acquisition names the channels' allowances, the evaluation order 'seeded_priority' and, with a mutation channel, the mutation settings")
        if set(acquisition.get("mutation", {})) - {"states", "max_proposal_attempts_per_slot", "note"}:
            raise SystemExit("acquisition.mutation names the number of states and the proposal limit")
        if settings.allowances().mutations and settings.num_states != instance.config.num_states:
            raise SystemExit(f"acquisition.mutation.states must be the number of states of the benchmark, {instance.config.num_states}")
    if set(config.get("stopping", {})) - {"fitness", "note"}:
        raise SystemExit("stopping names a fitness")
    run_with = config.get("run_with", [])
    if not isinstance(run_with, list) or not all(isinstance(f, str) and f.startswith("results/") for f in run_with):
        raise SystemExit("run_with lists result folders, as paths from the repository's root")
    return settings.variant()


def deterministic(config: dict) -> bool:
    return bool(config.get("numerics", {}).get("deterministic_algorithms", False))


def extension_differences(parent: dict, config: dict) -> list[str]:
    """Where an extension's configuration differs from its parent's and may not (``EXTENSION_MAY_DIFFER``, ``EXTENSION_MAY_DIFFER_IN``). Empty for a valid extension."""
    bad = []
    for key in sorted(set(parent) | set(config)):
        if key in EXTENSION_MAY_DIFFER or (key in parent and key in config and same_configuration(parent[key], config[key])):
            continue
        inner = EXTENSION_MAY_DIFFER_IN.get(key)
        if inner and isinstance(parent.get(key), dict) and isinstance(config.get(key), dict):
            bad += [f"{key}.{k}" for k in sorted(set(parent[key]) | set(config[key]))
                    if k not in inner and not (k in parent[key] and k in config[key] and same_configuration(parent[key][k], config[key][k]))]
        else:
            bad.append(key)
    return bad


def parent_state(parent_dir: Path, checkpoints: Path) -> dict:
    """The final state of a run, as an extension pins it (``EXTENSION_PINS``): its record, ledger and last adapter."""
    record = parent_dir / "run.json"
    state = json.loads(record.read_text(encoding="utf-8"))
    last = state["rounds"][-1]["adapter"] if state["rounds"] else {"after": state["initial_adapter"], "saved_to": None}
    saved = [r["adapter"]["saved_to"] for r in state["rounds"] if r["adapter"]["saved_to"] is not None]
    weights = checkpoints / saved[-1] / "adapter_model.safetensors" if saved else None
    ledger = parent_dir / state["oracle"]["ledger"]
    return {"run_json_sha256": sha256(record), "ledger_sha256": sha256(ledger) if ledger.exists() else None,
            "ledger_lines": sum(1 for _ in ledger.open(encoding="utf-8")) if ledger.exists() else None,
            "completed_rounds": state["completed_rounds"], "new_oracle_evaluations": state["oracle"]["oracle_calls_unique"], "best_fitness": state["totals"]["best_fitness"],
            "experiment_id": state["oracle"]["experiment_id"], "config_fingerprint": state["oracle"]["config_fingerprint"], "final_adapter": last["after"],
            "final_adapter_saved_to": saved[-1] if saved else None, "final_adapter_file_sha256": sha256(weights) if weights is not None and weights.exists() else None}


def verify_extension(config: dict) -> dict:
    """An extension against the run it continues. Loads no model, makes no oracle call and writes nothing.

    The parent's configuration file, record, ledger and last adapter must be
    the ones the extension pins, the parent must have finished, and the two
    configurations must differ only in the horizon, the oracle cap and
    descriptive metadata: a run is not continued under other settings,
    numerics, inputs or a manifest of another machine.
    """
    from llome_es.marge.runner import MargeRunSettings

    ext = config["extends"]
    if not isinstance(ext, dict) or set(ext) - {"configuration", "configuration_sha256", "run", "checkpoints", "state", "note"} \
            or not all(isinstance(ext.get(k), str) for k in ("configuration", "configuration_sha256", "run", "checkpoints")) or not isinstance(ext.get("state"), dict):
        raise SystemExit("extends names the parent's configuration file and its sha256, the parent's result and adapter folders, and the parent's final state")
    if set(ext["state"]) != set(EXTENSION_PINS):
        raise SystemExit(f"extends.state pins exactly {EXTENSION_PINS}")
    parent_file = ROOT / ext["configuration"]
    if not parent_file.is_file() or sha256(parent_file) != ext["configuration_sha256"]:
        raise SystemExit(f"{ext['configuration']} is not the parent configuration the extension pins")
    parent = json.loads(parent_file.read_text(encoding="utf-8"))
    if "extends" in parent:
        raise SystemExit("the parent of an extension is an original run, not another extension")
    bad = extension_differences(parent, config)
    if bad:
        raise SystemExit(f"an extension changes the number of rounds, the oracle cap and descriptive metadata only; it differs from {ext['configuration']} in: {bad}")
    settings, parent_settings = MargeRunSettings.from_config(config), MargeRunSettings.from_config(parent)
    if settings.rounds <= parent_settings.rounds:
        raise SystemExit(f"an extension has more rounds than its parent ({parent_settings.rounds}), not {settings.rounds}")
    parent_dir, checkpoints = ROOT / ext["run"], ROOT / ext["checkpoints"]
    if checkpoints != ROOT / parent["checkpoints"]["root"] / parent_dir.name:
        raise SystemExit("extends.checkpoints is not the folder the parent run saved its adapters to")
    if not (parent_dir / "run.json").is_file():
        raise SystemExit(f"{ext['run']} holds no run")
    state = json.loads((parent_dir / "run.json").read_text(encoding="utf-8"))
    if not same_configuration(state["config"], parent):
        raise SystemExit(f"{ext['run']} was not made with {ext['configuration']}")
    if not state["finished"] or state["completed_rounds"] != parent_settings.rounds:
        raise SystemExit(f"{ext['run']} did not finish its {parent_settings.rounds} rounds; an interrupted run is resumed, not extended")
    found = parent_state(parent_dir, checkpoints)
    if found["ledger_sha256"] is None or (found["final_adapter_saved_to"] is not None and found["final_adapter_file_sha256"] is None):
        raise SystemExit(f"the ledger or the last adapter of {ext['run']} is not on this machine (they are not in git): an extension runs where its parent ran")
    differing = [f"{k}: pinned {ext['state'][k]!r}, found {found[k]!r}" for k in EXTENSION_PINS if found[k] != ext["state"][k]]
    if differing:
        raise SystemExit(f"{ext['run']} is not in the state the extension pins:\n  " + "\n  ".join(differing))
    if found["new_oracle_evaluations"] != sum(r["acquisition"]["new_oracle_evaluations"] for r in state["rounds"]) or found["new_oracle_evaluations"] >= config["oracle"]["budget"]:
        raise SystemExit("the parent's ledger count is not the sum of its rounds' new evaluations, or the extension's cap leaves no evaluation")
    return {"parent_configuration": ext["configuration"], "parent_run": ext["run"], "parent_rounds": parent_settings.rounds, "rounds": settings.rounds,
            "parent_state_is_the_pinned_one": True, "configurations_differ_only_in": sorted(k for k in set(parent) | set(config) if not (k in parent and k in config and same_configuration(parent[k], config[k]))),
            "new_oracle_evaluations_so_far": found["new_oracle_evaluations"], "oracle_cap_from_round_1": config["oracle"]["budget"],
            "new_oracle_evaluations_left": config["oracle"]["budget"] - found["new_oracle_evaluations"], "ledger_continues_experiment": found["experiment_id"],
            "starts_from_adapter": found["final_adapter"], "adapter_saved_in": found["final_adapter_saved_to"]}


def manifest_mismatches(manifest: dict, actual: dict) -> list[str]:
    """Where this machine differs from a configuration's manifest. Every value the manifest names must be found; what it does not name is not compared."""
    out = []
    if manifest["device"] != actual["device"]:
        out.append(f"device: manifest {manifest['device']!r}, found {actual['device']!r}")
    for section in ("packages", "numerics"):
        for key, expected in manifest[section].items():
            found = actual[section].get(key, "<absent>")
            if found != expected:
                out.append(f"{section}.{key}: manifest {expected!r}, found {found!r}")
    return out


def same_configuration(recorded: dict, config: dict) -> bool:
    """Is ``config`` the configuration a run was started with? Everything must be equal; a run is not continued under other settings, numerics or inputs."""
    return json.loads(json.dumps(recorded)) == json.loads(json.dumps(config))


def oracle_config(config: dict, settings, lora: dict, adapter_hash: str) -> dict:
    """What the ledger's fingerprint covers: instance, checkpoint and adapter, algorithm and hyperparameters, seeds, reward, initial dataset."""
    ck = config["checkpoint"]
    # The numerics entry is added only when it is set, so that the ledgers of runs made before the option existed keep their fingerprint.
    numerics = {"numerics": {"deterministic_algorithms": True, **({"disable_tf32": True} if config.get("numerics", {}).get("disable_tf32") else {})}} if deterministic(config) else {}
    method = ("frozen-adapter control: no training, the initial SFT adapter in every round; oracle-free iterative refinement; uniform candidate selection" if settings.frozen else
              "MargE (published loss) on PropEn pairs of the round's scored dataset; oracle-free iterative refinement; uniform candidate selection")
    # The variant entry is added only when a variant is set, so that the ledgers of the original search keep their fingerprint.
    variant = {"search_variant": settings.variant()} if settings.variant() else {}
    # The benchmark entry is added only for a registered benchmark, so that the ledgers of the development benchmark keep their fingerprint.
    benchmark = {"benchmark": benchmark_identity(config, load_benchmark(config)[1])} if "benchmark" in config else {}
    return {**numerics, **variant, **benchmark, "purpose": "marge_iterative", "kind": config["kind"], "name": config["name"], "instance_id": config["instance_id"],
            "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash, "lora": lora},
            "algorithm": {"method": method, "settings": settings.to_dict()},
            "seeds": {"master": settings.master_seed, "streams": "numpy SeedSequence(master, spawn_key=(stream, round, index)); see marge.runner.SEED_STREAMS"},
            "reward": {"transform": "max(0, f(target) - f(input)) with an infeasible input counted as fitness 0 (marge.loss.improvement_rewards); raw scores are stored",
                       "infeasible_reward": config["oracle"]["infeasible_reward"]},
            "initial_dataset": {k: config["initial_archive"][k] for k in ("ga_run", "sequences_sha256")}}


def session_git(out_dir: Path, paired: "str | None" = None, run_with: "list[str] | None" = None) -> dict:
    """The commit, and whether the tree differs from it anywhere but in this run's own output folder (which a resumed session finds untracked).

    ``paired`` is the output folder of the other arm of a paired experiment: the
    two arms run at one commit, one after the other, so each finds the other's
    result files untracked. ``run_with`` are the output folders of further runs
    made in the same session at the same commit.
    """
    state = git_state()
    ignored = [recorded_path(out_dir)] + ([paired] if paired else []) + [f for f in (run_with or []) if f not in (recorded_path(out_dir), paired)]
    try:
        status = subprocess.run(["git", "status", "--porcelain", "--", ".", *[f":(exclude){f}" for f in ignored]], cwd=ROOT, capture_output=True, text=True, check=True,
                                timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return state
    return {**state, "dirty": bool(status), "dirty_ignores": ignored if len(ignored) > 1 else ignored[0]}


def parse_stop(text: "str | None", rounds: int):
    from llome_es.marge.runner import STAGES

    if text is None:
        return None
    head, _, stage = text.partition(":")
    if not head.isdigit() or not 1 <= int(head) <= rounds or (stage and stage not in STAGES):
        raise SystemExit(f"--stop-after takes ROUND or ROUND:STAGE with a round of 1 to {rounds} and a stage of {STAGES}")
    return (int(head), stage or None)


# ---------------------------------------------------------------- report


def num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


def render_report(r: dict) -> str:
    s, rounds = r["settings"], r["rounds"]
    ia, orc = r["initial_archive"], r["oracle"]
    frozen = r.get("mode", "marge") == "frozen"
    new = sum(x["acquisition"]["new_oracle_evaluations"] for x in rounds)
    training_line = ("**no training: the frozen-adapter control.** The SFT adapter generates in every round; its digest and every parameter of the model are verified each round"
                     if frozen else f"one MargE epoch at lambda {s['lambda_reg']:g}, learning rate {s['learning_rate']:g}, normalization batch {s['batch_size']}")
    ext = r.get("extends")
    done_by_parent = ext["parent_new_oracle_evaluations"] if ext else 0
    lines = [
        f"# Iterative {'frozen-SFT control' if frozen else 'MargE'} run `{r['run']}`", "",
        f"Configuration `{r['config_name']}` ({r['kind'].replace('_', ' ')}{', frozen-adapter control arm' if frozen else ''}); {len(rounds)} of {s['rounds']} rounds complete"
        f"{'' if r['finished'] else ' (**not finished**)'}; {r['sessions']} session(s). Written by `scripts/run_marge.py`.", "",
        f"- **Starts from** the selected SFT adapter `{r['checkpoint']['run']}/{r['checkpoint']['weights']}` (file sha256 `{r['checkpoint']['sha256'][:16]}`, trainable-tensor digest "
        f"`{r['initial_adapter'][:16]}`) and the GA archive `{ia['ga_run']}`: {ia['sequences']:,} sequences, {ia['feasible']:,} feasible, best fitness {num(ia['best_fitness'], 6)}. "
        "No calibration checkpoint and no calibration or exploration label is read; no development, ES or confirmatory prompt.",
        f"- **A round:** {s['seeds']} seeds; {'greedy and ' if s['greedy'] else ''}{s['samples']} samples at each of T {', '.join(f'{t:g}' for t in s['temperatures'])}; "
        f"{s['depth']} steps; continuation `{s['continuation']}`: {r['attempts_per_round']:,} generation attempts; up to {s['candidates']:,} distinct candidates selected "
        f"({s['selection_method']}) and scored; pairs from the scored dataset only; {training_line}. Master seed {s['master_seed']}.",
        *variant_lines(r),
        *([f"- **Benchmark:** `{r['benchmark']['id']}` of the registry `{r['benchmark']['registry']}`: Ehrlich instance `{r['benchmark']['instance']}` (id `{r['instance_id']}`). The oracle, "
           "the GA archive and the SFT adapter are that benchmark's, verified against its registry entry; nothing of the development benchmark (instance 50494) is read."]
          if r.get("benchmark") else []),
        f"- **Oracle:** {new:,} new evaluations by this run (cap {orc['budget']:,}"
        + (f", measured from round 1: {done_by_parent:,} in rounds 1 to {ext['parent_rounds']}, made by the parent run, and {new - done_by_parent:,} in the rounds after them" if ext else "")
        + f"); ledger `{orc['ledger']}`, experiment `{orc['experiment_id']}`, fingerprint `{orc['config_fingerprint']}`"
        + (" (the parent's ledger, copied and continued: its experiment id and the fingerprint of the configuration the experiment was started with). " if ext else ". ") +
        f"The initial archive cost the GA run {ia['historical_oracle']['oracle_calls_unique']:,} evaluations ({ia['historical_oracle']['oracle_calls_total']:,} submissions), none repeated "
        f"here: {ia['historical_oracle']['oracle_calls_unique'] + new:,} end to end.",
        f"- **Hardware and numerics:** {r['device']['name']}; float32 model, likelihood attention kernel `{r['numerics']['likelihood_attention_kernel']}`, generation with the default kernel; "
        f"deterministic algorithms {'on' if r['numerics'].get('deterministic_algorithms') else 'off'}; TF32 matmul {r['numerics'].get('cuda_matmul_allow_tf32')}, "
        f"cuDNN {r['numerics'].get('cudnn_allow_tf32')}.",
    ]
    if ext:
        saved = ext["pinned_state"]["final_adapter_saved_to"] if "pinned_state" in ext else None
        lines.insert(4, f"- **Extends** `{ext.get('parent_run_folder', ext['parent_run'])}` (configuration `{ext.get('parent_configuration', ext.get('parent_config_name'))}`, record sha256 "
                        f"`{ext['parent_run_json_sha256'][:16]}`) from {ext['parent_rounds']} to {ext['rounds']} rounds. Rounds 1 to {ext['parent_rounds']} below are the parent's, as it "
                        f"recorded them: its ledger ({ext['copied']['ledger']['lines']:,} lines, sha256 `{ext['copied']['ledger']['sha256'][:16]}`), its round folders and "
                        f"{len(ext['copied']['adapters'])} saved adapter(s) were copied and every copy verified; the parent run is unchanged. The rounds after them start from the parent's "
                        f"final state: its archive and latest scored dataset, its ledger and cache, the same master seed and seed derivation, and the adapter `{ext['parent_final_adapter'][:16]}` "
                        + (f"(saved by the parent in `{saved}`)" if saved else "(the SFT adapter: nothing was ever trained)") + ". The configuration differs from the parent's in the number of "
                        "rounds, the oracle cap and descriptive metadata only.")
    lines.append("")
    if not rounds:
        return "\n".join(lines + ["No round is complete.", ""])
    lines += [
        "## Search behaviour, round by round", "",
        "What the search did and found. *New* means not in the run's archive before the round (the GA archive at the start). A new sequence *improves* if it is fitter than a seed it was "
        "reached from; *above the incumbent* means fitter than the best sequence known before the round.", "",
        "| Round | Generation adapter | Attempts | Parseable % | Copies of the parent % | Trajectories that left their seed | Distinct pool | Selected | Cache hits | New evaluations | Cumulative | "
        "New feasible | New improving on a seed | Seeds improved | Above the incumbent | Best new fitness | Cumulative best |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in rounds:
        g, a, o = x["generation"], x["acquisition"], x["optimization"]
        lines.append(f"| {x['round']} | `{x['adapter']['generation'][:12]}`{' (SFT)' if x['adapter']['generation'] == r['initial_adapter'] else ''} | {g['attempts']:,} | "
                     f"{100 * g['parse_rate']:.1f} | {100 * g['copies_of_the_parent'] / g['attempts']:.1f} | {g['trajectories_that_left_their_seed']} of {g['trajectories']} | "
                     f"{g['distinct_pool']:,} | {a['selected']:,} | {a['cache_hits']:,} | {a['new_oracle_evaluations']:,} | {a['cumulative_new_oracle_evaluations']:,} | {a['new_feasible']:,} | "
                     f"{o['new_sequences_improving_on_a_seed_they_came_from']} | {o['seeds_with_an_improving_new_sequence']} of {x['seeds']['count']} | "
                     f"{o['new_sequences_above_the_incumbent']} | {num(o['best_new_fitness'], 6)} | {num(o['cumulative_best_fitness'], 6)} |")
    lines += ["", "### Seeds", "", "| Round | Seeds | From the latest scored dataset | From the cumulative archive (fallback) | Fitness: min | median | mean | max | Count by fitness |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in rounds:
        sd = x["seeds"]
        counts = ", ".join(f"{k}: {v}" for k, v in sd["fitness_counts"].items()) if "fitness_counts" in sd else "n/a"
        lines.append(f"| {x['round']} | {sd['count']} | {sd['from_latest_dataset']} | {sd['from_cumulative_archive']} | {num(sd['fitness_min'], 6)} | {num(sd.get('fitness_median'), 6)} | "
                     f"{num(sd['fitness_mean'])} | {num(sd['fitness_max'], 6)} | {counts} |")
    if any("policy" in x["seeds"] for x in rounds):
        lines += ["", "Under a cumulative seed policy the two origin columns describe the seeds and are not a rule: the seeds are chosen from the whole cumulative archive. "
                  "Fitness tiers the selection took, fittest first (members: selected, and how):", ""]
        for x in rounds:
            tiers = x["seeds"].get("tiers") or []
            lines.append(f"- Round {x['round']}: " + ("; ".join(f"{num(k['fitness'], 6)}: {k['selected']} of {k['members']:,} ({k['rule']})" for k in tiers) or "the fittest of the archive, ties by a seeded order"))
    if any("channels" in x["acquisition"] for x in rounds):
        lines += ["", "### Proposal channels", "",
                  "A selected sequence counts for the channel that acquired it. *Frontier yield*: new sequences above the incumbent of the start of the round per new oracle evaluation "
                  "of the channel. All channels are evaluated in one seeded order that does not depend on the channel.", "",
                  "| Round | Channel | Allowance | Proposal attempts | Selected | as backfill | Cache hits | New evaluations | New feasible | Mean fitness of new feasible | "
                  "New improving on a seed | New at the incumbent | New above the incumbent | Frontier yield | Best new fitness | Also generated by another channel |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in rounds:
            for channel, c in x["acquisition"].get("channels", {}).items():
                if c["allowance"] == 0 and c["selected"] == 0:
                    continue
                lines.append(f"| {x['round']} | {channel} | {c['allowance']:,} | {c['proposal_attempts']:,} | {c['selected']:,} | {c['selected_as_backfill']} | {c['cache_hits']} | "
                             f"{c['new_oracle_evaluations']:,} | {c['new_feasible']:,} | {num(c['mean_fitness_of_new_feasible'])} | {c['new_improving_on_a_seed_they_came_from']} | "
                             f"{c['new_at_the_incumbent']} | {c['new_above_the_incumbent']} | {num(c['frontier_yield'])} | {num(c['best_new_fitness'], 6)} | "
                             f"{c['also_generated_by_another_channel']} |")
    lines += ["", "### Fitness of the new sequences", ""]
    for x in rounds:
        lines.append(f"- Round {x['round']}: " + ", ".join(f"{k}: {v}" for k, v in x["optimization"]["fitness_of_new"].items()))
    lines += [
        "", "## Runtime and memory", "",
        "| Round | Generation s | Likelihood rescoring s | Oracle s | Pair construction s | Reference s | Training s | GPU s (generation, rescoring, reference, training) | "
        "Peak memory: generation MiB | training MiB |", "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in rounds:
        g, t = x["generation"], x["training"]
        sec = x.get("seconds") or {"generation": g["generation_seconds"], "rescoring": g["rescoring_seconds"], **{k: (t["seconds"] or {}).get(k) for k in ("reference", "training")}}
        lines.append(f"| {x['round']} | {num(sec.get('generation'))} | {num(sec.get('rescoring'))} | {num(sec.get('oracle'))} | {num(sec.get('pairs'))} | {num(sec.get('reference'))} | "
                     f"{num(sec.get('training'))} | {num(sec.get('gpu'))} | {num(g['peak_gpu_memory_mib'], 6)} | {num(t['gpu_peak_memory_mib'], 6)} |")

    lines += ["", "## Datasets" + ("" if frozen else " and training (teacher-forced metrics)"), ""]
    if frozen:
        lines += ["This arm never trains. The pairs below are what the PropEn construction gives on each round's scored dataset, recorded for comparison with the trained arm; no "
                  "optimizer was created and no adapter was saved.", "",
                  "| Round | Scored dataset | Pairs | with a new sequence | Distinct inputs | Distinct targets | Infeasible-input fraction | Mean reward x1000 | Adapter after the round |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for x in rounds:
            d = x["dataset"]
            lines.append(f"| {x['round']} | {d['sequences']:,} | {d['pairs']:,} | {d.get('pairs_with_a_new_sequence')} | {d.get('distinct_inputs')} | {d.get('distinct_targets')} | "
                         f"{num(d.get('infeasible_input_fraction'), 3)} | {num(1000 * d['reward']['mean']) if d.get('reward') else 'n/a'} | "
                         f"`{x['adapter']['after'][:12]}` ({'the SFT adapter' if x['adapter']['after'] == r['initial_adapter'] else 'CHANGED'}) |")
    else:
        lines += [
            "These are properties of the training data and of the optimization of the loss, not of what the search finds: a round's training is evaluated by search only in the round "
            "after it. Pairs are built from the round's scored dataset only. The reference of a round is the adapter that generated its candidates. ESS is the relative effective sample "
            "size of the importance weights in a normalization batch (1 at the reference).", "",
            "| Round | Scored dataset | Pairs | with a new sequence | Distinct inputs | Distinct targets | Infeasible-input fraction | Reward x1000: mean | max | Optimizer steps | "
            "ESS: first | median | min | last | Steps with ESS below 0.5 | Max weight x batch | Loss: first | last | Gradient norm: first | last | Clipped steps | "
            "Adapter change in the round | from SFT |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for x in rounds:
            d, t = x["dataset"], x["training"]
            if not t["trained"]:
                lines.append(f"| {x['round']} | {d['sequences']:,} | {d['pairs']:,} | | | | | | | 0: {t['reason']} | | | | | | | | | | | | 0 | {num(x['adapter']['change_from_the_initial_adapter'])} |")
                continue
            ess, grad = t["relative_ess_by_step"], t["grad_norm_by_step"]
            lines.append(f"| {x['round']} | {d['sequences']:,} | {d['pairs']:,} | {d.get('pairs_with_a_new_sequence')} | {d.get('distinct_inputs')} | {d.get('distinct_targets')} | "
                         f"{num(d['infeasible_input_fraction'], 3)} | {num(1000 * d['reward']['mean'])} | {num(1000 * d['reward']['max'])} | {t['optimizer_steps']} | {num(ess[0])} | "
                         f"{num(sorted(ess)[len(ess) // 2])} | {num(min(ess))} | {num(ess[-1])} | {sum(v < 0.5 for v in ess)} of {len(ess)} | "
                         f"{num(max(t['max_weight_times_batch_by_step']))} | {num(t['loss_first'])} | {num(t['loss_last'])} | {num(grad[0])} | {num(grad[-1])} | {t['clipped_steps']} | "
                         f"{num(t['update']['effective_weight_change'])} | {num(x['adapter']['change_from_the_initial_adapter'])} |")
        lines += ["", "Rewards of the pairs (count by value):", ""]
        for x in rounds:
            if x["dataset"].get("reward_counts"):
                lines.append(f"- Round {x['round']}: " + ", ".join(f"{k}: {v}" for k, v in x["dataset"]["reward_counts"].items()))
        for x in rounds:
            t = x["training"]
            if not t["trained"]:
                continue
            ess = t["relative_ess_by_step"]
            lines += ["", f"### Round {x['round']}: the epoch", "",
                      f"{x['dataset']['pairs']:,} pairs, {t['optimizer_steps']} optimizer steps (batches of {t['schedule']['batch_size']}, the last of {t['schedule']['last_batch_size']}). "
                      f"Reference: adapter `{x['adapter']['reference'][:16]}`, the one that generated the round's candidates; reference likelihoods recomputed before the first update differ by at most "
                      f"{num(t['reference']['discrepancy_before_training'].get('max_abs') if isinstance(t['reference']['discrepancy_before_training'], dict) else None)} nats.", "",
                      "Relative ESS by optimizer step: " + ", ".join(f"{v:.3f}" for v in ess) + ".", ""]
            if t["gradient_parts"]:
                keys = [k for k in ("total_norm", "reward_norm", "likelihood_norm", "regularization_norm", "reward_over_total", "cosine_reward_total", "cosine_reward_likelihood",
                                    "cosine_reward_regularization") if k in t["gradient_parts"][0]]
                lines += ["Gradient parts of the MargE loss (`loss.gradient_decomposition`; every measured value is in `run.json`):", "",
                          "| Step | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
                for row in t["gradient_parts"]:
                    lines.append(f"| {row['step']} | " + " | ".join(num(row[k]) if isinstance(row[k], (int, float)) or row[k] is None else str(row[k]) for k in keys) + " |")
        if r.get("adapters"):
            lines += ["", "### Which adapters the search has evaluated", "",
                      "An adapter is evaluated by search only when a round generates its candidates with it. The adapter trained in the last round has generated nothing: the results above "
                      "do not include it.", "", "| Adapter | Produced by | Generated the candidates of round |", "|---|---|---|"]
            for a in r["adapters"]:
                used = ", ".join(str(v) for v in a["generated_the_candidates_of_rounds"]) or "**none: not evaluated by search**"
                lines.append(f"| `{a['adapter'][:16]}` | {a['produced_by']} | {used} |")
    checks = sorted({k for x in rounds for k in x["checks"]})
    audits = [x.get("inputs_audit") for x in r["session_log"] if x.get("inputs_audit")]
    lines += [
        "", "## Checks", "",
        "Every round, or the run stops: no oracle call during refinement, candidate selection, pair construction or training; new evaluations equal the new labels; only selected "
        "candidates were scored; the archive grew by exactly the new evaluations; the reference is the generating adapter; round 1 generates with the SFT adapter; every later round "
        "starts from the adapter the round before ended with" + ("; the adapter and every parameter of the model are the initial ones before and after every round." if frozen else "."), "",
        "Recorded as true in every round: " + ", ".join(f"`{k}`" for k in checks) + ".", "",
    ]
    if audits:
        opened = sorted({f for a in audits for f in a["inputs_opened"]})
        if ext and "parent_run_folder" in ext:  # the parent's final state, read once to be copied: named as folders, not file by file
            parents = (ext["parent_run_folder"].rstrip("/") + "/", ext["parent_checkpoints"].rstrip("/") + "/")
            of_parent = [f for f in opened if f.startswith(parents)]
            opened = [f for f in opened if not f.startswith(parents)] + ([f"{len(of_parent)} files of the parent run under {parents[0]} and {parents[1]} (read once, to be copied)"] if of_parent else [])
        outside = sorted({f for a in audits for f in a["files_outside_the_runs_inputs"]})
        lines += [f"Files opened under `data/`, `results/` and `checkpoints/` other than the run's own, over all sessions: " + (", ".join(f"`{f}`" for f in opened) or "none") + ". "
                  f"Files outside the run's inputs: {', '.join(f'`{f}`' for f in outside) if outside else '**none**'} (no calibration, exploration or integration-test ledger, label or "
                  "adapter; no development, ES or confirmatory prompt).", ""]
    manifests = [x.get("manifest") for x in r["session_log"] if x.get("manifest")]
    if manifests:
        lines += [f"The machine matched the configuration's manifest (device, package versions, numerical settings) in {len(manifests)} of {len(r['session_log'])} session(s).", ""]
    lines += [
        "Fitness is reported as measured; an improvement is a research outcome, not a check. Sessions: " +
        "; ".join(f"{x['session']} ({'resumed after round ' + str(x['completed_rounds_at_start']) if x['resumed'] else 'start'}, commit `{(x.get('git') or {}).get('commit', '?')[:7]}`"
                  f"{', dirty tree' if (x.get('git') or {}).get('dirty') else ''}{', stopped on purpose after ' + x['stop_after'] if x.get('stop_after') else ''})" for x in r["session_log"]) + ".", "",
    ]
    return "\n".join(lines)


def variant_lines(r: dict) -> list[str]:
    """The search variant of a run, for the head of its report. Nothing for the original search."""
    v = r.get("search_variant")
    if not v:
        return []
    policy = {"latest_fitness": "the fittest of the latest scored dataset, topped up from the cumulative archive (the original selection)",
              "cumulative_fitness": "the fittest of the cumulative archive, equal fitness in a seeded order",
              "cumulative_diverse": f"fitness tiers of the cumulative archive, fittest first; the tier that does not fit is thinned by farthest-point Hamming selection (selector version "
                                    f"{v['seed_selector_version']})"}[v["seed_policy"]]
    lines = [f"- **Search variant. Seeds:** {policy}. The cumulative archive is the GA archive and every sequence this run scored; pairs are still built from the round's scored dataset only."]
    c = v.get("channels")
    if c:
        lines.append(f"- **Search variant. Acquisition:** of the {c['total']:,} selected per round, {c['llm']:,} are the model's candidates in priority order"
                     + (f", {c['single']:,} uniform single substitutions and {c['double']:,} uniform double substitutions of the round's seeds (a seed, the positions and the new states "
                        f"drawn uniformly; at most {c['attempts_per_slot']} proposals per wanted sequence; mutation version {v['mutation_version']})" if c["single"] + c["double"] else "")
                     + f". The list is evaluated in one seeded order that does not depend on the channel (acquisition version {v['acquisition_version']}).")
    if v.get("stop_at_fitness") is not None:
        early = r.get("stopped_early")
        lines.append(f"- **Stopping:** the run ends after the round in which the best known fitness reaches {v['stop_at_fitness']:g}"
                     + (f"; **it did, in round {early['after_round']}**, and {early['rounds_not_run']} round(s) were not run." if early else "; it did not."))
    return lines


def write_report(out_dir: Path) -> None:
    state = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    (out_dir / "report.md").write_text(render_report(state), encoding="utf-8")


# ---------------------------------------------------------------- comparing two runs


COMPARED = (("adapter", "generation"), ("adapter", "after"), ("seeds", "fitness_mean"), ("generation", "attempts"), ("generation", "parseable_occurrences"), ("generation", "distinct_pool"),
            ("acquisition", "selected"), ("acquisition", "cache_hits"), ("acquisition", "new_oracle_evaluations"), ("acquisition", "scored_feasible"), ("dataset", "pairs"),
            ("training", "optimizer_steps"), ("training", "loss_first"), ("training", "loss_last"), ("training", "relative_ess_by_step"), ("optimization", "best_new_fitness"),
            ("optimization", "cumulative_best_fitness"), ("archive", "size"))


def update_difference(start: Path, a: Path, b: Path) -> "dict | None":
    """How far two adapters trained from the same start are from each other, relative to the update: |dA - dB| / |dA| and the cosine of the two updates."""
    import torch
    from safetensors.torch import load_file

    files = [d / "adapter_model.safetensors" for d in (start, a, b)]
    if not all(f.exists() for f in files):
        return None
    w0, wa, wb = (load_file(str(f)) for f in files)
    da = torch.cat([(wa[k].double() - w0[k].double()).flatten() for k in sorted(w0)])
    db = torch.cat([(wb[k].double() - w0[k].double()).flatten() for k in sorted(w0)])
    return {"update_norm": float(da.norm()), "difference_over_update": float((da - db).norm() / da.norm()), "cosine": float(da @ db / (da.norm() * db.norm())),
            "tensors_bit_identical": all(torch.equal(wa[k], wb[k]) for k in sorted(w0))}


def stage_agreement(a_dir: Path, b_dir: Path, t: int, selection_seed: int, candidates: int) -> dict:
    """Where two runs' round ``t`` agree, stage by stage, from the files of the round. No oracle: the labels are read, nothing is scored."""
    from llome_es.search import select_candidates

    def load(d: Path, name: str):
        return read_jsonl(d / f"round_{t:02d}" / name)

    oa, ob = load(a_dir, "occurrences.jsonl"), load(b_dir, "occurrences.jsonl")
    pool_a, pool_b = ({tuple(o["sequence"]) for o in occ if o["parsed"]} for occ in (oa, ob))
    scored_a, scored_b = ({tuple(r["sequence"]): r["raw_score"] for r in load(d, "scored.jsonl")} for d in (a_dir, b_dir))
    by_priority = [set(select_candidates(occ, candidates, selection_seed, method="priority").selected) for occ in (oa, ob)]
    logp = [abs(x["logp"] - y["logp"]) for x, y in zip(oa, ob) if x["logp"] is not None and y["logp"] is not None and x["sequence"] == y["sequence"] and x["parent"] == y["parent"]]
    return {"generation_attempts": len(oa), "attempts_with_the_same_output": sum(x["parsed"] == y["parsed"] and x["sequence"] == y["sequence"] for x, y in zip(oa, ob)),
            "largest_likelihood_difference_of_the_same_output": max(logp, default=None),
            "distinct_pool": [len(pool_a), len(pool_b)], "distinct_pool_in_common": len(pool_a & pool_b),
            "selected": [len(scored_a), len(scored_b)], "selected_in_common": len(set(scored_a) & set(scored_b)),
            "labels_agree_where_both_scored": all(scored_a[s] == scored_b[s] for s in set(scored_a) & set(scored_b)),
            "selected_in_common_had_the_selection_been_by_priority": len(by_priority[0] & by_priority[1]), "selected_by_priority": [len(x) for x in by_priority]}


def compare(a_dir: Path, b_dir: Path) -> dict:
    """Are two runs of one configuration the same run? Round records, the files of every round, the adapters, and where the first difference is."""
    from llome_es.marge.runner import derive_seed

    a, b = (json.loads((d / "run.json").read_text(encoding="utf-8")) for d in (a_dir, b_dir))
    out = {"run": a["run"], "other": b["run"], "same_settings": a["settings"] == b["settings"], "same_initial_adapter": a["initial_adapter"] == b["initial_adapter"],
           "sessions": {"run": a["sessions"], "other": b["sessions"]}, "interruptions_of_the_other": [x for x in b["session_log"] if x["resumed"]],
           "both_finished": a["finished"] and b["finished"], "rounds": []}
    for x, y in zip(a["rounds"], b["rounds"]):
        t = x["round"]
        fields = {".".join(k): {"equal": x[k[0]][k[1]] == y[k[0]][k[1]], "run": x[k[0]][k[1]], "other": y[k[0]][k[1]]} for k in COMPARED}
        files = {name: sha256(a_dir / f"round_{t:02d}" / name) == sha256(b_dir / f"round_{t:02d}" / name)
                 for name in ("seeds.json", "occurrences.jsonl", "selected.jsonl", "mutations.jsonl", "scored.jsonl", "pairs.jsonl")
                 if (a_dir / f"round_{t:02d}" / name).exists()}
        differing = [k for k, v in fields.items() if not v["equal"]]
        ess = fields["training.relative_ess_by_step"]
        gap = max((abs(p - q) for p, q in zip(ess["run"], ess["other"])), default=0.0) if len(ess["run"]) == len(ess["other"]) else None
        folders = [ROOT / run["checkpoint"]["adapters_of_this_run"] / f"round_{t:02d}" for run in (a, b)] if "adapters_of_this_run" in a.get("checkpoint", {}) else None
        start = (ROOT / "checkpoints" / "sft" / a["checkpoint"]["run"] / a["checkpoint"]["weights"]) if t == 1 else (folders[0].parent / f"round_{t - 1:02d}" if folders else None)
        same_start = x["adapter"]["generation"] == y["adapter"]["generation"]
        out["rounds"].append({"round": t, "identical_fields": len(fields) - len(differing), "fields": len(fields), "differing_fields": differing,
                              "files_identical": files, "largest_ess_difference": gap,
                              # float64 likelihoods differ in the last digits between two passes on a GPU; a difference above 1e-9 is a different trajectory
                              "first_optimizer_step_whose_ess_differs": next((i + 1 for i, (p, q) in enumerate(zip(ess["run"], ess["other"])) if abs(p - q) > 1e-9), None),
                              "stages": stage_agreement(a_dir, b_dir, t, derive_seed(a["settings"]["master_seed"], "candidate_selection", t), a["settings"]["candidates"]),
                              "trained_adapters": update_difference(start, *folders) if folders and same_start and x["training"]["trained"] and y["training"]["trained"] else None,
                              "differences": {k: {"run": fields[k]["run"], "other": fields[k]["other"]} for k in differing if k != "training.relative_ess_by_step"}})
    out["ledgers_hold_the_same_evaluations"] = sorted(json.dumps(r["sequence"]) for r in read_jsonl(a_dir / LEDGER) if not r.get("cache_hit")) == \
        sorted(json.dumps(r["sequence"]) for r in read_jsonl(b_dir / LEDGER) if not r.get("cache_hit"))
    out["identical"] = bool(out["same_settings"] and out["same_initial_adapter"] and out["both_finished"] and len(a["rounds"]) == len(b["rounds"]) and out["ledgers_hold_the_same_evaluations"]
                            and all(not x["differing_fields"] and all(x["files_identical"].values()) for x in out["rounds"]))
    return out


# ---------------------------------------------------------------- main


def main() -> int:
    args = parse_args()
    if args.compare:
        result = compare(*args.compare)
        result.update(git=git_state(), command=recorded_command(sys.argv))
        (args.compare[1] / "resume_check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("rounds", "interruptions_of_the_other")}, indent=2))
        for x in result["rounds"]:
            print(f"round {x['round']}: {x['identical_fields']} of {x['fields']} fields identical; files {x['files_identical']}; differing {x['differing_fields']}")
            print(f"   stages: {x['stages']}")
            print(f"   first optimizer step whose ESS differs: {x['first_optimizer_step_whose_ess_differs']}; trained adapters: {x['trained_adapters']}")
        return 0 if result["identical"] else 1
    if args.config is None:
        raise SystemExit("--config is required")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checks = verify(config)
    if args.check:
        print(json.dumps(checks, indent=2))
        print("inputs verified; nothing was run" + ("" if checks["approved"] else "; this configuration is NOT approved and cannot be run"))
        return 0
    if args.out_dir is None and not args.preflight:
        raise SystemExit("--out-dir is required")
    out_dir = args.out_dir.resolve() if args.out_dir is not None else None
    if args.preflight and (out_dir is not None or args.resume or args.report_only or args.stop_after):
        raise SystemExit("--preflight takes the configuration only: it writes nothing and runs no round")
    if args.report_only:
        write_report(out_dir)
        print(f"wrote {recorded_path(out_dir / 'report.md')}")
        return 0
    if not checks["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved ({config['approval'].get('note', 'no note')}); nothing was run")
    if not args.preflight and args.resume and (out_dir / "run.json").exists() and not same_configuration(json.loads((out_dir / "run.json").read_text(encoding="utf-8"))["config"], config):
        raise SystemExit(f"{recorded_path(out_dir)} was started with another configuration than {recorded_path(args.config)}; a run is resumed with its own configuration")
    if not args.preflight and args.resume and not (out_dir / "run.json").exists():
        raise SystemExit(f"{recorded_path(out_dir)} holds no run to resume")
    if deterministic(config):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # read by cuBLAS when its handle is made: before the first GPU operation
    audit = InputAudit().install()  # from here on, every file opened under data/, results/ and checkpoints/ is recorded

    import torch

    from llome_es import env_info
    from llome_es.es.archive import SeededOracle
    from llome_es.marge import numerics_settings
    from llome_es.marge.archive import ScoredArchive
    from llome_es.marge.runner import LoraModel, MargeRunSettings, Stopped, extend_run, run, write_json
    from llome_es.oracle import TrackedOracle, fingerprint_config
    from llome_es.sft.modeling import default_device
    from llome_es.sft.training import file_sha256, weights_file

    if deterministic(config):
        torch.use_deterministic_algorithms(True)
    if config.get("numerics", {}).get("disable_tf32", False):  # matmul TF32 is off by default; the cuDNN flag is on by default and is turned off as well
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    settings = MargeRunSettings.from_config(config)
    instance, registry, benchmark_entry = load_benchmark(config)  # the development benchmark unless the configuration names a registered one
    name = out_dir.name if out_dir is not None else "preflight"
    own_folders: list[Path] = []
    # An extension continues a finished run: on its first start the parent's final state is copied into its own folders (and only then are the parent's folders read).
    extension = config.get("extends")
    parent_folders = [ROOT / extension["run"], ROOT / extension["checkpoints"]] if extension else []
    fork = bool(extension) and not args.preflight and not args.resume
    if not args.preflight:
        stop_after = parse_stop(args.stop_after, settings.rounds)
        checkpoint_dir = ROOT / config["checkpoints"]["root"] / out_dir.name
        if not args.resume:
            held = (out_dir.exists() and any(out_dir.iterdir())) if extension else ((out_dir / "run.json").exists() or (out_dir / LEDGER).exists())
            if held or (checkpoint_dir.exists() and any(checkpoint_dir.iterdir())):
                raise SystemExit(f"{recorded_path(out_dir)} or {recorded_path(checkpoint_dir)} already holds a run; use a new folder, or --resume")
        if extension and out_dir in [f.resolve() for f in parent_folders]:
            raise SystemExit("an extension has its own output folder; its parent's is left as it is")
        own_folders = [out_dir, checkpoint_dir]

    ck = config["checkpoint"]
    adapter_dir = (ROOT / "checkpoints" / "sft" / ck["run"] / ck["weights"]).resolve()
    audit.allow(GA_ROOT / config["initial_archive"]["ga_run"], adapter_dir.parent, SELECTED, *([ROOT / checks["checkpoint_selected_in"]] if "checkpoint_selected_in" in checks else []), *own_folders, *(parent_folders if fork or (extension and args.preflight) else []))
    adapter_hash = file_sha256(weights_file(adapter_dir))
    if adapter_hash != ck["sha256"]:
        raise SystemExit("the adapter file is not the selected SFT checkpoint")
    sft_run = json.loads((adapter_dir.parent / "run.json").read_text(encoding="utf-8"))
    cfg = sft_run["config"]
    if benchmark_entry is not None and (sft_run["dataset"]["sha256"]["train.jsonl"] != benchmark_entry["sft_dataset"]["files"]["train.jsonl"]
                                        or sha256(adapter_dir.parent / "run.json") != benchmark_entry["sft_checkpoint"]["run_json_sha256"]):
        raise SystemExit("the adapter on this machine was not trained on the benchmark's registered dataset, or its training record is not the registered one")
    device = default_device()
    handle = LoraModel.from_adapter(adapter_dir, cfg, device, max_new_tokens=settings.max_new_tokens, batch_prompts=settings.batch_prompts, score_batch=settings.score_batch,
                                    identity={"base_model": cfg["model_name"], "revision": cfg["revision"], "sft_adapter_sha256": adapter_hash, "run": name})

    # The machine against the configuration's manifest, before anything is written: a mismatch leaves no folder and no ledger behind.
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    packages = {name_: importlib.metadata.version(name_) for name_ in ("torch", "transformers", "peft", "numpy")}
    numerics = {**numerics_settings(handle.model), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    manifest_check, mismatches = None, []
    if config.get("manifest") is not None:
        mismatches = manifest_mismatches(config["manifest"], {"device": gpu, "packages": packages, "numerics": numerics})
        manifest_check = {"matches": not mismatches, "compared": {"device": 1, "packages": len(config["manifest"]["packages"]), "numerics": len(config["manifest"]["numerics"])}}
        if mismatches and not args.preflight:
            raise SystemExit("this machine is not the one the configuration's manifest describes; nothing was run:\n  " + "\n  ".join(mismatches))

    # The ledger's identity. An extension's ledger is its parent's, continued: the same experiment id and the fingerprint of the configuration the experiment was started
    # with, so that the tracker goes on counting from the parent's count and the cap is measured from the first round.
    if extension:
        parent_config = json.loads((ROOT / extension["configuration"]).read_text(encoding="utf-8"))
        ledger_config, experiment = oracle_config(parent_config, MargeRunSettings.from_config(parent_config), cfg["lora"], adapter_hash), extension["state"]["experiment_id"]
        if fingerprint_config(ledger_config) != extension["state"]["config_fingerprint"]:
            raise SystemExit("the parent's ledger was not written under the fingerprint of the parent configuration; nothing was run")
    else:
        ledger_config, experiment = oracle_config(config, settings, cfg["lora"], adapter_hash), f"marge-iterative-{name}"
    oracle_block = {"experiment_id": experiment, "config_fingerprint": fingerprint_config(ledger_config), "ledger": LEDGER, "budget": config["oracle"]["budget"],
                    "infeasible_reward": config["oracle"]["infeasible_reward"],
                    **({"continues": f"the ledger of {extension['run']}, copied and continued under its experiment id and fingerprint: the cap of {config['oracle']['budget']:,} "
                                     "is measured from round 1"} if extension else {})}

    ia = config["initial_archive"]
    archive = ScoredArchive(read_jsonl(GA_ROOT / ia["ga_run"] / "sequences.jsonl"))
    if args.preflight:
        handle_digest = handle.digest()
        extension_check = None
        if extension:  # the adapter the next round would generate with: the parent's last saved adapter (trained arm), or the SFT adapter (frozen arm)
            saved = extension["state"]["final_adapter_saved_to"]
            if saved is not None and not settings.frozen:
                handle.load(parent_folders[1] / saved)
            extension_check = {**checks["extends"], "ledger_fingerprint_is_the_parents": True, "adapter_of_the_next_round": handle.digest(),
                               "adapter_of_the_next_round_is_the_parents_final_adapter": handle.digest() == extension["state"]["final_adapter"],
                               "adapter_of_the_next_round_is_the_sft_adapter": handle.digest() == handle_digest}
        if settings.frozen:
            handle.freeze()
        result = {
            "configuration": config["name"], "mode": settings.mode, "approved": checks["approved"], "inputs": checks, **({"extends": extension_check} if extension else {}),
            "sft_adapter": {"file_sha256": adapter_hash, "is_the_selected_checkpoint": adapter_hash == ck["sha256"], "trainable_digest": handle_digest,
                            "file_unchanged_after_loading": handle.source_intact(), "every_parameter_unchanged_after_freezing": handle.frozen_intact()},
            "ga_archive": {"sequences": len(archive), "feasible": len(archive.feasible()), "best_fitness": archive.best().fitness, "sequences_sha256": ia["sequences_sha256"],
                           "is_the_recorded_archive": len(archive) == ia["historical_oracle"]["oracle_calls_unique"]},
            "device": gpu, "packages": packages, "numerics": numerics,
            "manifest": {**(manifest_check or {"matches": None}), "mismatches": mismatches},
            "inputs_audit": audit.summary(()), "git": git_state(),
            "oracle_calls": 0, "rounds_run": 0, "files_written": 0,
        }
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if (not mismatches and not audit.violations() and checks["approved"]
                     and (extension_check is None or extension_check["adapter_of_the_next_round_is_the_parents_final_adapter"])) else 1

    own = tuple(os.path.realpath(p)[len(str(ROOT)) + 1:] for p in (out_dir, checkpoint_dir))
    git_now = session_git(out_dir, (config.get("paired_with") or {}).get("out_dir"), config.get("run_with"))
    header = {
        "run": out_dir.name, "config_name": config["name"], "kind": config["kind"], "config": config, "config_file": recorded_path(args.config),
        **({"benchmark": benchmark_identity(config, registry), "instance_id": instance.instance_id} if benchmark_entry is not None else {}),
        "checkpoint": {**{k: ck[k] for k in ("base_model", "revision", "run", "weights")}, "sha256": adapter_hash, "lora": cfg["lora"],
                       "read_only": True, "adapters_of_this_run": recorded_path(checkpoint_dir)},
        "initial_archive": {"ga_run": ia["ga_run"], "sequences_sha256": ia["sequences_sha256"], "sequences": len(archive), "feasible": len(archive.feasible()),
                            "best_fitness": archive.best().fitness, "historical_oracle": ia["historical_oracle"],
                            "note": "read-only; the GA's evaluations are historical and none is repeated: its labels answer a selected candidate without a new evaluation"},
        "oracle": oracle_block,
        "inputs_not_read": {"development_prompts": True, "es_prompts": True, "confirmatory_prompts": True, "calibration_and_exploration_labels": True, "calibration_checkpoints": True,
                            "verified_by": "an audit of every file the process opens under data/, results/ and checkpoints/ (session_log[].inputs_audit)"},
        "numerics": numerics, "device": {"type": device.type, "name": gpu},
        "git": git_now, "packages": packages, "environment": env_info.collect(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    session = {"git": git_now, "command": recorded_command(sys.argv), "device": gpu, "started_utc": header["created_utc"], "stop_after": args.stop_after,
               "process_id": os.getpid(), "manifest": manifest_check, "numerics": numerics, "packages": packages, **({"extension_forked_from": extension["run"]} if fork else {})}

    out_dir.mkdir(parents=True, exist_ok=True)
    if fork:  # the parent's final state, copied and verified; from here on the extension is a run that is resumed
        extend_run(parent_folders[0], parent_folders[1], out_dir, checkpoint_dir, settings, header=header,
                   lineage={"parent_configuration": extension["configuration"], "parent_configuration_sha256": extension["configuration_sha256"], "parent_run_folder": extension["run"],
                            "parent_checkpoints": extension["checkpoints"], "pinned_state": extension["state"], "configuration_may_differ_in": checks["extends"]["configurations_differ_only_in"],
                            "forked_utc": header["created_utc"]})
    tracked = TrackedOracle(instance, infeasible_reward=config["oracle"]["infeasible_reward"], budget=config["oracle"]["budget"], ledger_path=out_dir / LEDGER,
                            experiment_id=experiment, config=ledger_config, resume=args.resume or fork)
    oracle = SeededOracle(tracked, archive.initial_labels())
    if (tracked.experiment_id, tracked.config_fingerprint, tracked.budget) != tuple(oracle_block[k] for k in ("experiment_id", "config_fingerprint", "budget")):
        raise SystemExit("the tracker is not the one the run's record describes")
    if instance.instance_id != config["instance_id"]:
        raise SystemExit("the oracle is not the instance the configuration names")
    if not args.resume and (tracked.oracle_calls_unique != (extension["state"]["new_oracle_evaluations"] if fork else 0)
                            or len(archive) != config["initial_archive"]["historical_oracle"]["oracle_calls_unique"]):
        raise SystemExit("a new run must start with an empty ledger and the GA archive's labels only; an extension with its parent's ledger")
    audit.guard()  # nothing but the run's inputs was opened while the model, the archive and the oracle were built

    def close_session() -> None:
        """Add what the session opened to its entry in run.json. A file outside the run's inputs is an error even if no oracle call followed it."""
        state = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        state["session_log"][-1].update(inputs_audit=audit.summary(own), ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        write_json(out_dir / "run.json", state)
        audit.guard()

    try:
        state = run(settings, handle, oracle, archive, out_dir, checkpoint_dir, header=header, session=session, resume=args.resume or fork,
                    log=lambda message: print(message, flush=True), stop_after=stop_after, guard=audit.guard)
    except Stopped as stopped:
        close_session()
        write_report(out_dir)
        print(f"{stopped}; continue with --resume")
        return 0
    close_session()
    write_report(out_dir)
    print(f"finished: {state['completed_rounds']} rounds, {state['totals']['new_oracle_evaluations']:,} new oracle evaluations, best fitness {state['totals']['best_fitness']:.6g}; "
          f"wrote {recorded_path(out_dir / 'run.json')} and report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
