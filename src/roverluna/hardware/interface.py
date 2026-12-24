"""The boundary between the driving code and a roverling. Implement RobotInterface for new hardware."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch

from ..sensors import ELEV, MAX_RANGE, N_AZ, SensorFrame


class RobotInterface(Protocol):
    period: float  # seconds between commands

    def read(self) -> SensorFrame | None:
        """The latest readings (no batch dimension), or None if any sensor is missing or stale."""

    def send(self, v: float, w: float) -> None:
        """Command forward speed (m/s) and turn rate (rad/s, positive left)."""

    def stop(self) -> None:
        """Stop the wheels. Must work even when read() returns None."""


def cloud_to_beams(points: np.ndarray) -> np.ndarray:
    """Resample a lidar or depth-camera point cloud (n, 3), in the sensor frame, to the policy's beams.

    Each beam takes the nearest return in its angular bin. Beams with no return read MAX_RANGE.
    """
    p = np.asarray(points, np.float32).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    r = np.linalg.norm(p, axis=1)
    p, r = p[(r > 0.05) & (r < MAX_RANGE)], r[(r > 0.05) & (r < MAX_RANGE)]
    out = np.full((len(ELEV), N_AZ), MAX_RANGE, np.float32)
    if len(p) == 0:
        return out.reshape(-1)
    el = np.arcsin(np.clip(p[:, 2] / r, -1, 1))
    az = np.arctan2(p[:, 1], p[:, 0])
    ia = np.round(az / (2 * np.pi / N_AZ)).astype(int) % N_AZ
    gap = np.abs(el[:, None] - ELEV[None])
    ie = gap.argmin(1)
    ok = gap[np.arange(len(p)), ie] < np.radians(3.0)
    np.minimum.at(out, (ie[ok], ia[ok]), r[ok])
    return out.reshape(-1)


class SimRobot:
    """One simulated roverling behind the hardware interface, for rehearsing a deployment."""

    def __init__(self, world, start, noise=1.0, seed=0, *, design=None, gravity=1.62, body=None):
        from ..bodies import resolve_body
        from ..physics import Sim
        from ..power import PowerSystem
        from ..robots import build_scene
        from ..sensors import Onboard

        from ..design import Design, number

        b = resolve_body(body) if body is not None else None
        g = b.gravity_m_s2 if (b is not None and gravity is None) else gravity
        design = design or Design(noise=noise)
        scene = build_scene(scout=design.scout())
        scene.model.opt.gravity[2] = -number(g, "gravity", 0.05, 25)
        self.sim = Sim(scene, [world], 1, seed=seed, body=b)
        self.sim.reset([0], [0], torch.as_tensor(start, dtype=torch.float32).reshape(1, 3))
        self.power = PowerSystem(self.sim, body=b)
        generator = torch.Generator(self.sim.tdev).manual_seed(seed)
        self.onboard = Onboard(self.sim, design.noise, generator, design.drift, design.lidar_m)
        self.onboard.reset(torch.tensor([0], device=self.sim.tdev))
        self.period = self.sim.control_dt
        self.fail = False  # set True to imitate a dead sensor

    def read(self):
        if self.fail:
            return None
        return self.onboard.read(self.power).map(lambda t: t[0, 0].cpu())

    def send(self, v, w):
        self.sim.step(torch.tensor([[[v, w]]], device=self.sim.tdev))
        self.power.step()

    def stop(self):
        self.send(0.0, 0.0)
