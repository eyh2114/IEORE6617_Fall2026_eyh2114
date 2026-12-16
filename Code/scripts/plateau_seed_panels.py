"""The seed panels of the plateau-state experiments: the seeds each finished arm would have started its next round from.

One panel per arm, built with the runner's own selector and seed derivation
on the arm's final archive and latest scored dataset (``round_seeds`` in
``diagnostics_common.py``). The panels are fixed here once, so that the
landscape follow-up, the mutation baseline and the crossed generation
experiment (docs/BOTTLENECK.md, second instruction) all start from the same
sequences.

Only what the primary optimizer knows is used: the GA archive and the run's
own ledger. No label of a diagnostic and no motif information enters a panel.
No model, no GPU, no oracle call.

    python scripts/plateau_seed_panels.py --config configs/diagnostics/NAME.json --check
    python scripts/plateau_seed_panels.py --config configs/diagnostics/NAME.json --out-dir results/marge/NEW_FOLDER
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnostics_common import diversity, load_arm, round_seeds  # noqa: E402
from score_unselected_pools import git_state, level, read_json, recorded  # noqa: E402

RECORD = "panels.json"
CONFIG_KEYS = {"name", "purpose", "approval", "arms"}


def load_config(path: Path) -> dict:
    config = read_json(path)
    if set(config) != CONFIG_KEYS:
        raise SystemExit(f"the configuration must have exactly the fields {sorted(CONFIG_KEYS)}")
    return config


def panel_digest(seeds) -> str:
    """The identity of a panel: SHA-256 of its sequences as a JSON list, in order."""
    return hashlib.sha256(json.dumps([list(map(int, s)) for s in seeds]).encode()).hexdigest()


def build(config: dict) -> dict:
    panels = {}
    for name, spec in config["arms"].items():
        arm = load_arm({k: v for k, v in spec.items() if k != "diagnostic"})  # the diagnostics' labels are not loaded
        last = arm["record"]["completed_rounds"]
        made, _ = round_seeds(arm, last)
        if [list(s) for s in made] != arm["pools"][last]["seeds"]:
            raise SystemExit(f"{name}: the selector does not reproduce the seeds the run recorded for round {last}")
        seeds, info = round_seeds(arm, last + 1)
        panels[name] = {
            "run": arm["run"], "ledger_sha256": arm["hashes"]["ledger_sha256"], "for_round": last + 1, "selection_seed": info["seed"],
            "the_run_s_seeds_of_its_last_round_reproduced": True, "from_latest_dataset": info["from_latest_pool"], "from_cumulative_archive": info["from_cumulative_archive"],
            "fitness_counts": {level(f): n for f, n in sorted(Counter(info["fitness"]).items())}, "diversity": diversity(seeds),
            "sha256": panel_digest(seeds), "fitness": info["fitness"], "seeds": [list(s) for s in seeds],
        }
    names = list(panels)
    shared = len(set(map(tuple, panels[names[0]]["seeds"])) & set(map(tuple, panels[names[1]]["seeds"]))) if len(names) == 2 else None
    return {"panels": panels, "sequences_in_both_panels": shared}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="build the panels and print their summary; writes nothing")
    args = parser.parse_args()
    config = load_config(args.config)
    built = build(config)
    summary = {name: {k: v for k, v in p.items() if k not in ("seeds", "fitness")} for name, p in built["panels"].items()}
    if args.check:
        print(json.dumps({"name": config["name"], "needs_a_gpu": False, "oracle_evaluations": 0, "panels": summary, "sequences_in_both_panels": built["sequences_in_both_panels"]}, indent=1))
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if not config["approval"]["approved"]:
        raise SystemExit(f"configuration {config['name']} is not approved")
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{recorded(out_dir)} must be a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": config["name"], "purpose": config["purpose"], "approval": config["approval"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": git_state(), "device": "cpu", "model_loaded": False, "oracle_evaluations": 0,
              "rule": "search.select_seeds on the feasible sequences of the run's last scored dataset and of its whole archive, with the seed marge.runner.derive_seed gives "
                      "the stream 'seed_selection' for the round after the last: what the runner would have done",
              "labels_of_diagnostics_read": False, **built}
    (out_dir / RECORD).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {recorded(out_dir / RECORD)}")
    return 0


def load_panels(folder: str, expected: "dict | None" = None) -> dict:
    """The panels of a result folder, by arm: ``seeds`` (tuples), ``fitness``, ``sha256``, ``run``. ``expected`` maps an arm to the digest a configuration pins."""
    record = read_json((ROOT / folder).resolve() / RECORD)
    out = {}
    for name, p in record["panels"].items():
        seeds = [tuple(s) for s in p["seeds"]]
        if panel_digest(seeds) != p["sha256"] or (expected is not None and expected.get(name) != p["sha256"]):
            raise SystemExit(f"the {name} panel in {folder} is not the one recorded or pinned")
        out[name] = {"seeds": seeds, "fitness": p["fitness"], "sha256": p["sha256"], "run": p["run"], "ledger_sha256": p["ledger_sha256"]}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
