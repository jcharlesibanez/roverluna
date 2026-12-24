import numpy as np
import pytest
import torch

from roverluna.terrain import RES, World, _flat_layers


def plane(slope_deg=0.0, n=512, rock=0.0, step_at=None, step_h=0.0):
    """A tilted plane rising along +x, optionally with a wall."""
    x = np.arange(n) * RES
    z = x * np.tan(np.radians(slope_deg))
    if step_at is not None:
        z = z + step_h * (x >= step_at)
    S = np.tile(z.astype(np.float32), (n, 1))
    F, C, hole = _flat_layers(S)
    pts = np.array([[25.0, 25.0, 0.0]], np.float32)
    return World(S, F, C, hole, np.full_like(S, rock), pts, pts, "plane")


@pytest.fixture(scope="session")
def drive():
    """drive(worlds, cmd, seconds, ...) -> (sim, start xyz, end xyz) for a single roverling or rover."""
    from roverluna.physics import Sim
    from roverluna.robots import build_scene

    def run(worlds, cmd, seconds, rover=False, yaw=0.0, settle=3.0, start=(25.0, 25.0)):
        n = len(worlds)
        s = Sim(build_scene(rover, 0 if rover else 1), worlds, n)
        s.reset(torch.arange(n), torch.arange(n), torch.tensor([[*start, yaw]]).repeat(n, 1))
        c = torch.zeros(n, 1, 2, device=s.tdev)
        for _ in range(int(settle / s.control_dt)):
            s.step(c)
        p0 = s.pose()[0][:, 0].clone()
        c[:] = torch.tensor(cmd, device=s.tdev)
        s.total_energy = torch.zeros(n, device=s.tdev)
        for _ in range(int(seconds / s.control_dt)):
            s.step(c)
            s.total_energy += s.motor_energy[:, 0]
        return s, p0, s.pose()[0][:, 0].clone()

    return run
