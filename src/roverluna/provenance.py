"""Stable identities for the code, terrain and weights used in a run."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def provenance(policy=None):
    src = Path(__file__).parent
    h = sha256()
    for path in sorted(src.rglob("*.py")):
        h.update(str(path.relative_to(src)).encode())
        h.update(path.read_bytes())
    return dict(source_sha256=h.hexdigest(), policy_sha256=digest(policy) if policy else None,
                python=platform.python_version(),
                packages={key: version(key) for key in ("numpy", "scipy", "torch", "mujoco", "mujoco-warp", "warp-lang")})


def terrain_digest(world):
    h = sha256()
    for a in (world.S, world.F, world.C, world.hole, world.rock, world.horizon, world.centerline):
        if a is not None:
            h.update(np.asarray(a, dtype="<f4").tobytes())
    return h.hexdigest()
