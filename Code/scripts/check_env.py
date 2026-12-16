#!/usr/bin/env python
"""M0: print environment / GPU info as JSON. Exit 1 if CUDA is unavailable."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llome_es import env_info  # noqa: E402

info = env_info.collect()
print(json.dumps(info, indent=2))
sys.exit(0 if info["cuda_available"] else 1)
