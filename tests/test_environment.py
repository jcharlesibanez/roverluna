"""Sun, shadows, heat and terrain against known values."""

from datetime import datetime, timezone

import numpy as np
import pytest
import torch
from conftest import plane

from roverluna import sun, thermal
from roverluna.physics import Sim
from roverluna.robots import build_scene
from roverluna.terrain import cave_world, make_world


def test_subsolar_point_matches_meeus_example_53a():
    l0, b0, _ = sun.subsolar_point(2448724.5)
    assert l0 == pytest.approx(67.89, abs=0.1)
    assert b0 == pytest.approx(1.46, abs=0.05)


@pytest.mark.parametrize("when,lon", [(datetime(2024, 4, 8, 18, 21, tzinfo=timezone.utc), 180.0), (datetime(2025, 3, 14, 6, 55, tzinfo=timezone.utc), 0.0)])
def test_new_and_full_moon(when, lon):
    l0, _, _ = sun.subsolar_point(sun.julian_day(when))
    assert abs((l0 - lon + 180) % 360 - 180) < 7.0  # libration moves the Earth-facing side


def test_polar_sun_stays_low():
    jd = 2461000.0 + np.arange(0, 365, 0.5)
    v, _ = sun.sun_enu(jd, -90.0, 0.0)
    el = np.degrees(np.arcsin(v[:, 2]))
    assert 1.4 < el.max() < 1.7 and -1.7 < el.min() < -1.4


def _light_sim(worlds, n):
    s = Sim(build_scene(False, 1), worlds, n)
    s.map_id[:] = torch.arange(n) % len(worlds)
    return s


def test_shadow_length_of_a_wall():
    """A wall of height h with the Sun at elevation e casts a shadow h / tan(e) long."""
    h, el = 1.0, 10.0
    s = _light_sim([plane(step_at=30.0, step_h=h)], 1)
    x = torch.arange(15.0, 29.9, 0.05, device=s.tdev)
    pos = torch.stack([x, torch.full_like(x, 25.0), torch.full_like(x, 0.002)], 1)[None]
    nrm = torch.tensor([0.0, 0, 1], device=s.tdev).expand_as(pos)
    d = torch.tensor(sun.direction(0.0, el), device=s.tdev)[None]
    direct, _ = s.light(pos, nrm, d, torch.tensor([1361.0], device=s.tdev), 0)
    lit = direct[0] > 0.5 * 1361 * np.sin(np.radians(el))
    edge = float(x[lit].max())
    assert 30.0 - edge == pytest.approx(h / np.tan(np.radians(el)), rel=0.03)
    assert float(direct[0, 0]) == pytest.approx(1361 * np.sin(np.radians(el)), rel=0.01)


def test_reflected_light_over_sunlit_plain():
    """A downward plate over an endless sunlit plain sees albedo x E of radiance over its whole view."""
    s = _light_sim([plane()], 1)
    pos = torch.tensor([[[25.0, 25.0, 0.5]]], device=s.tdev).expand(1, 256, 3)
    nrm = torch.tensor([0.0, 0, -1.0], device=s.tdev).expand(1, 256, 3)
    _, diff = s.light(pos, nrm, torch.tensor([[0.0, 0, 1]], device=s.tdev), torch.tensor([1361.0], device=s.tdev), 16)
    assert float(diff.mean()) == pytest.approx(0.12 * 1361, rel=0.03)


def test_deep_cave_is_dark_and_entrance_is_not():
    w = cave_world(1, difficulty=0.3)
    s = _light_sim([w], 1)
    c = w.centerline
    k = len(c) - 1
    if w.hole[int(c[k, 1] / 0.1), int(c[k, 0] / 0.1)]:
        k -= 12
    pts = torch.tensor(np.stack([c[1], c[k]])[None], dtype=torch.float32, device=s.tdev)
    pts[..., 2] += 0.3
    up = torch.tensor([0.0, 0, 1], device=s.tdev).expand_as(pts)
    direct, _ = s.light(pts, up, torch.tensor([[0.0, 0, 1]], device=s.tdev), torch.tensor([1361.0], device=s.tdev), 8)
    assert float(direct[0, 0]) > 1000
    assert float(direct[0, 1]) == 0


def test_lidar_range_to_a_wall():
    s = _light_sim([plane(step_at=30.0, step_h=2.0)], 1)
    o = torch.tensor([[[25.0, 25.0, 0.5]]], device=s.tdev)
    q = torch.tensor([[[1.0, 0, 0, 0]]], device=s.tdev)
    d = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, -1.0]], device=s.tdev)
    r = s.lidar(o, q, d, 12.0)[0, 0]
    assert float(r[0]) == pytest.approx(5.0, abs=0.1)
    assert float(r[1]) == 12.0
    assert float(r[2]) == pytest.approx(0.5, abs=0.02)


def test_equator_day_and_night_temperatures():
    """Diviner measured about 385 to 390 K at noon and 95 to 100 K before dawn."""
    T = thermal.diurnal(lambda t: 1361 * np.cos(2 * np.pi * t / thermal.LUNAR_DAY), days=6, steps=1200)
    assert 380 < T.max() < 395
    assert 88 < T.min() < 102


@pytest.mark.parametrize("seed", range(6))
def test_caves_are_connected_and_tall_enough(seed):
    from scipy.ndimage import label

    w = cave_world(seed, difficulty=0.6)
    free = (w.hole > 0.5) | (w.C - w.F > 0.8)
    lab, _ = label(free)
    main = lab[(w.centerline[4:, 1] / w.res).astype(int), (w.centerline[4:, 0] / w.res).astype(int)]
    assert (main == main[-1]).mean() > 0.97
    roofed = (w.hole < 0.5) & (w.C - w.F > 0.05)
    assert (w.S - w.C)[roofed].min() > 0.3, "roof must have thickness"


def test_maps_are_reproducible():
    for kind in ("surface", "cave"):
        a, b = make_world(kind, 5, 0.5), make_world(kind, 5, 0.5)
        assert np.array_equal(a.S, b.S) and np.array_equal(a.F, b.F)


@pytest.mark.parametrize("seed", range(3))
def test_trench_rim_meets_the_surface(seed):
    """Along the side walls of the entrance trench the pit floor must rise to the surface without a gap."""
    w = cave_world(seed, difficulty=0.4)
    c = w.centerline
    trench = (w.hole > 0.5) & (np.abs(w.S - w.F) < 1e-3)
    ramp = np.nonzero(w.hole[(c[:, 1] / 0.1).astype(int), (c[:, 0] / 0.1).astype(int)] > 0.5)[0]
    mid = c[ramp[len(ramp) // 4 : len(ramp) // 2], :2]
    side = np.array([-(c[3, 1] - c[0, 1]), c[3, 0] - c[0, 0]]) / np.linalg.norm(c[3, :2] - c[0, :2])
    for p in mid:
        line = p + side * np.arange(-9, 9, 0.1)[:, None]
        ij = np.clip((line / 0.1).round().astype(int), 0, 511)
        z, h = w.S[ij[:, 1], ij[:, 0]], trench[ij[:, 1], ij[:, 0]]
        assert h.any()
        assert np.abs(np.diff(z)).max() < 0.8, "the rim should not have a cliff or a spike"


@pytest.mark.parametrize("seed", range(4))
def test_tube_floors_have_no_sharp_steps_except_rocks(seed):
    w = cave_world(seed, difficulty=0.5)
    tube = (w.hole < 0.5) & (w.C - w.F > 0.8) & (w.rock < 0.1)
    both = tube[:, 1:] & tube[:, :-1]
    # Leave out cells beside rocks, which are meant to be steep.
    from scipy.ndimage import binary_dilation

    clear = ~binary_dilation(w.rock > 0.1, iterations=2)
    jump = np.abs(np.diff(w.F, axis=1))[both & clear[:, 1:] & clear[:, :-1]]
    assert np.percentile(jump, 99.9) < 0.12
