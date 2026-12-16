"""Registry of serialized Ehrlich instances, each pinned to its instance id.

``f2_seed50494`` is the canonical benchmark (see docs/ORACLE.md). The others
have the same structure, Ehr(32,32)-4-4-4, with different seeds, and exist to
check that conclusions drawn on the benchmark are not peculiar to one fitness
landscape. They were generated once by the original pytorch-holo code with
``scripts/make_ehrlich_instance.py``; from then on the files are the instances.

Loading uses numpy only and regenerates nothing. A file whose contents do not
match its pinned id is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from llome_es.oracle import F2_INSTANCE_ID, F2_INSTANCE_PATH, EhrlichOracle

_CONFIG_DIR = F2_INSTANCE_PATH.parent


@dataclass(frozen=True)
class PinnedInstance:
    name: str
    path: Path
    instance_id: str
    seed: int
    role: str


INSTANCES: dict[str, PinnedInstance] = {
    p.name: p
    for p in (
        PinnedInstance("f2_seed50494", F2_INSTANCE_PATH, F2_INSTANCE_ID, 50494, "canonical benchmark"),
        # Seed 0 is the value written in LLOME's config (which its generator then
        # overrides); seed 1 is the next integer. Both were fixed before any run.
        PinnedInstance("f2_seed0", _CONFIG_DIR / "f2_seed0.json", "fd5cba4b3d344e00", 0, "additional landscape A"),
        PinnedInstance("f2_seed1", _CONFIG_DIR / "f2_seed1.json", "9e8d6e103e1dfbd5", 1, "additional landscape B"),
        # The out-of-sample benchmarks (docs/EHRLICH_OOS.md, registry configs/benchmarks/ehrlich_oos_v1.json). The seeds
        # were fixed on 2026-12-08, before any of them was generated: random.Random(20261208).sample(range(2, 100000), 5).
        # None is replaced because its starting fitness is low or its optimization is hard.
        PinnedInstance("f2_seed66984", _CONFIG_DIR / "f2_seed66984.json", "518f12100d56ecf5", 66984, "out-of-sample OOS-01 (pilot)"),
        PinnedInstance("f2_seed21911", _CONFIG_DIR / "f2_seed21911.json", "f410d9b7bf650d33", 21911, "out-of-sample OOS-02 (pilot)"),
        PinnedInstance("f2_seed88226", _CONFIG_DIR / "f2_seed88226.json", "ef6a04a3f2ae2e9a", 88226, "out-of-sample OOS-03 (confirmation)"),
        PinnedInstance("f2_seed4128", _CONFIG_DIR / "f2_seed4128.json", "678ad45cd225deae", 4128, "out-of-sample OOS-04 (confirmation)"),
        PinnedInstance("f2_seed70217", _CONFIG_DIR / "f2_seed70217.json", "1e4b330cfbaa5291", 70217, "out-of-sample OOS-05 (confirmation)"),
    )
}


def load_instance(name: str) -> EhrlichOracle:
    """Load a registered instance and verify it is the pinned one."""
    try:
        pinned = INSTANCES[name]
    except KeyError:
        raise ValueError(f"unknown instance {name!r}; known: {', '.join(INSTANCES)}") from None
    return EhrlichOracle.load(pinned.path, expected_instance_id=pinned.instance_id)
