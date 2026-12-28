"""Roverling dynamics against hand calculations."""

import numpy as np
import pytest
import torch
from conftest import plane

from roverluna.physics import Sim, quat_rotate, yaw_of
from roverluna.robots import build_scene

G = 1.62


def test_free_fall_matches_half_g_t_squared():
    s = Sim(build_scene(False, 1), [plane()], 1)
    s.reset(torch.tensor([0]), torch.tensor([0]), torch.tensor([[25.0, 25.0, 0.0]]))
    s.qpos[0, 2] += 10.0
    z0 = float(s.qpos[0, 2])
    for _ in range(10):
        s.step(torch.zeros(1, 1, 2, device=s.tdev))
    t = 10 * s.control_dt
    assert z0 - float(s.pose()[0][0, 0, 2]) == pytest.approx(0.5 * G * t * t, rel=0.01)


def test_start_beside_a_tube_wall_stands_on_the_tube_floor():
    """A wheel under the low edge of the roof must not get the height of the surface above."""
    w = plane()
    w.F[:], w.C[:] = -6.0, -6.0
    w.C[230:251] = -4.0  # a tube along x whose roof comes down at y = 25
    s = Sim(build_scene(False, 1), [w], 2)
    e = torch.arange(2)
    at = torch.tensor([[25.0, 24.85, 0.0], [25.0, 24.85, 1.2]])
    s.reset(e, torch.zeros(2, dtype=torch.long), at)
    p, q = s.pose()
    up = quat_rotate(q[:, 0], torch.tensor([[0.0, 0, 1]] * 2, device=s.tdev))
    assert (up[:, 2] > 0.99).all() and ((p[:, 0, 2] + 6.0) < 0.4).all()
    s.reset(e, torch.zeros(2, dtype=torch.long), at, under=torch.zeros(2, dtype=torch.bool, device=s.tdev))
    assert (s.pose()[0][:, 0, 2] > 0).all(), "the same place on the surface"


@pytest.mark.parametrize("rover", [False, True])
def test_wheels_carry_the_weight(drive, rover):
    s, _, _ = drive([plane()], [0.0, 0.0], 1.0, rover)
    assert float(s.wheel_state[0, :, 0].sum()) == pytest.approx(s.masses[0] * G, rel=0.03)


def test_static_sinkage_matches_bekker(drive):
    """Integrate Bekker pressure round a rigid wheel: W = b k (4/3) sqrt(2 r) z^1.5."""
    s, _, _ = drive([plane()], [0.0, 0.0], 1.0, rover=True)
    w, spec = s.wheel_state[0], s.scene.specs[0]
    k = 1400.0 / spec.wheel_width + 820000.0
    want = (w[:, 0] / (spec.wheel_width * k * 4 / 3 * np.sqrt(2 * spec.wheel_radius))) ** (2 / 3)
    assert torch.allclose(w[:, 2], want, rtol=0.45), (w[:, 2].tolist(), want.tolist())


@pytest.mark.parametrize("rover", [False, True])
def test_drives_straight_at_the_commanded_speed(drive, rover):
    s, a, b = drive([plane()], [0.3, 0.0], 10.0, rover)
    assert float(b[0, 0] - a[0, 0]) == pytest.approx(3.0, rel=0.08)
    assert abs(float(b[0, 1] - a[0, 1])) < 0.1


def test_flat_ground_power_is_small(drive):
    s, _, _ = drive([plane()], [0.3, 0.0], 10.0, rover=True)
    assert float(s.total_energy[0]) / 10 < 60


@pytest.mark.parametrize("rover", [False, True])
def test_turns_the_right_way(drive, rover):
    s, _, _ = drive([plane()], [0.0, 0.3], 4.0, rover)
    assert 0.6 < float(yaw_of(s.pose()[1][0, 0])) < 1.5


def test_slip_rises_with_slope_and_steep_slopes_stop_the_roverling(drive):
    s, a, b = drive([plane(x) for x in (0, 10, 20, 38)], [0.25, 0.0], 12.0)
    along = (b[:, 0] - a[:, 0]) / torch.cos(torch.deg2rad(torch.tensor([0.0, 10, 20, 38], device=b.device)))
    slip = 1 - along / 3.0
    assert slip[0] < slip[1] < slip[2] < slip[3]
    assert slip[0] < 0.1 and slip[2] < 0.45 and slip[3] > 0.6, slip.tolist()


def test_parked_roverling_holds_on_a_moderate_slope(drive):
    s, a, b = drive([plane(12)], [0.0, 0.0], 10.0)
    assert float((b - a).norm()) < 0.1


def test_spinning_wheels_dig_in(drive):
    s, _, _ = drive([plane(38)], [0.4, 0.0], 15.0)
    assert float(s.dig[0].max()) > 0.01


def test_small_step_is_climbed_and_wall_stops_the_roverling(drive):
    s, a, b = drive([plane(rock=1.0, step_at=26.0, step_h=0.05), plane(rock=1.0, step_at=26.0, step_h=0.6)], [0.25, 0.0], 14.0)
    assert float(b[0, 0]) > 27.0, "a 5 cm step should be climbable with 10 cm wheels"
    assert float(b[1, 0]) < 26.1, "a 60 cm wall should not"


def test_nothing_explodes_on_rough_ground():
    from roverluna.terrain import make_world

    ws = [make_world("surface", 3, 1.0), make_world("cave", 3, 1.0)]
    s = Sim(build_scene(False, 1), ws, 64)
    idx = torch.arange(64) % 2
    pose = torch.stack([torch.tensor(ws[int(i)].spawn[k]) for k, i in enumerate(idx)])
    s.reset(torch.arange(64), idx, pose)
    g = torch.Generator(s.tdev).manual_seed(0)
    for k in range(75):
        if k % 10 == 0:
            c = (torch.rand(64, 1, 2, device=s.tdev, generator=g) * 2 - 1) * torch.tensor([0.5, 1.2], device=s.tdev)
        s.step(c)
    assert torch.isfinite(s.qpos).all()
    assert float(s.velocity()[0].norm(dim=-1).max()) < 5.0


def test_roverlings_ride_stowed_then_release():
    s = Sim(build_scene(True, 4), [plane()], 1)
    s.reset(torch.tensor([0]), torch.tensor([0]), torch.tensor([[25.0, 25.0, 0.0]]))
    c = torch.zeros(1, 5, 2, device=s.tdev)
    c[0, 0, 0] = 0.3
    for _ in range(25):
        s.step(c)
    p, q = s.pose()
    assert (p[0, 1:, 2] > 0.7).all(), "stowed roverlings should be off the ground"
    c[:] = 0
    bays = torch.tensor(s.scene.bay_act, device=s.tdev)
    for k in range(60):
        s.ctrl[:, bays] = -0.85 * min(1.0, k / 40)
        s.step(c)
    s.eq_active[0, torch.tensor(s.scene.welds, device=s.tdev)] = False
    s.ctrl[:, bays] = 0
    for _ in range(25):
        s.step(c)
    p, q = s.pose()
    assert (p[0, 1:, 2] < 0.3).all() and (p[0, 1:, 2] > 0.1).all(), p[0, :, 2].tolist()
    up = quat_rotate(q, torch.tensor([0.0, 0.0, 1.0], device=s.tdev))
    assert (up[0, :, 2] > 0.98).all()
