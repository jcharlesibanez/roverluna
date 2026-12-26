"""Whether generated ground and caves have the shapes that are known from the Moon."""

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter

from roverluna.sites import mission_world, reachable
from roverluna.terrain import RES, add_craters, add_rocks, bumps, cave_world, crater_shapes, slope_deg, surface_world


def test_craters_wear_down():
    shapes = crater_shapes()
    depth = np.ptp(shapes, axis=1)
    assert depth[0] == pytest.approx(0.17, abs=0.01), "rim to floor, as a share of the width"
    assert (np.diff(depth) < 0).all() and depth[-1] < 0.06
    # The rim crest goes sooner than the bowl does.
    rim = shapes.max(1)
    assert rim[12] / rim[0] < (depth - rim)[12] / (depth - rim)[0]


def test_small_craters_and_rocks_far_outnumber_large_ones():
    rng = np.random.default_rng(0)
    flat = lambda: np.zeros((1024, 1024), np.float32)
    fresh = add_craters(flat(), RES, rng, 0.08, dmin=2.5)
    assert len(fresh) > 15 and np.median(2 * fresh[:, 2]) < 5
    small, large = (add_rocks(flat(), flat(), RES, np.random.default_rng(1), 0.05, dmin=d) for d in (0.15, 0.6))
    assert np.mean(small > 0.02) < 0.3 * np.mean(large > 0.02)


def test_rocks_lie_around_fresh_craters():
    z, rock = np.zeros((2, 640, 640), np.float32)
    add_rocks(z, rock, RES, np.random.default_rng(2), 0.005, craters=np.array([[32.0, 32.0, 6.0]]))
    y, x = np.indices(rock.shape) * RES
    r = np.hypot(x - 32, y - 32)
    assert rock[(r > 4) & (r < 12)].mean() > 5 * rock[r > 20].mean()


def test_ground_is_steeper_when_harder_but_rarely_beyond_repose():
    steep = [slope_deg(gaussian_filter(surface_world(4, 640, d).S, 5), RES) for d in (0.0, 0.5, 1.0)]
    assert steep[0].mean() < steep[1].mean() < steep[2].mean()
    assert np.percentile(steep[2], 99) < 36, "loose ground does not stand steeper than about 35 degrees"


@pytest.mark.parametrize("seed", range(4))
def test_tubes_are_wider_than_high_and_can_be_driven_through(seed):
    w, start = mission_world("cave", seed, 0.5, 64)
    tube = (w.hole < 0.5) & (w.C - w.F > 0.5)
    c = w.centerline
    i = tuple((c[:, 1::-1] / RES).astype(int).T)
    inside = tube[i]
    width = 2 * distance_transform_edt(tube)[i][inside] * RES
    height = (w.C - w.F)[i][inside]
    assert 1.3 < np.median(width) / np.median(height) < 5
    out, cave = reachable(w, start)
    assert cave[i][inside].mean() > 0.9, "a team must be able to follow the tube"
    assert bumps(w.S, w.res)[int(start[1] / RES), int(start[0] / RES)] < 0.3


def test_large_caves_branch_and_have_skylights():
    from scipy.ndimage import label

    holes = []
    for seed in range(4):
        w = cave_world(seed, 1280, 0.6)
        c = w.centerline
        tube = (w.hole < 0.5) & (w.C - w.F > 0.5)
        y, x = np.nonzero(tube[::5, ::5])
        far = np.min(np.hypot(x[:, None] * 5 * RES - c[None, :, 0], y[:, None] * 5 * RES - c[None, :, 1]), 1)
        assert far.max() > 6, "there should be passages away from the main tube"
        holes.append(label(w.hole > 0.5)[1])
        assert w.F[w.hole > 0.5].min() < w.S[w.hole > 0.5].max() - 3
    assert max(holes) > 1


@pytest.mark.parametrize("kind", ["cave", "surface"])
def test_the_ground_seen_from_above_has_no_gaps(kind):
    w, _ = mission_world(kind, 2, 0.5, 64)
    assert all(np.isfinite(z).all() for z in (w.S, w.F, w.C, w.ground))
    assert np.ptp(w.ground) < 25


@pytest.mark.parametrize("seed,size", [(1, 128), (2, 128), (7, 96)])
def test_hub_cave_has_one_way_in_and_four_ways_on(seed, size):
    from scipy.ndimage import label

    w, start = mission_world("hub-cave", seed, 0.4, size)
    tube = (w.hole < 0.5) & (w.C - w.F > 0.5)
    assert label(w.hole > 0.5)[1] == 1
    _, cave = reachable(w, start)
    at = {name: (int(y / RES), int(x / RES)) for name, x, y in w.marks}
    assert len(at) == 5
    for name, (y, x) in at.items():
        assert cave[y - 15 : y + 15, x - 15 : x + 15].any(), f"{name} must be reachable"
    down = {name: float(w.S[i] - w.F[i]) for name, i in at.items()}
    assert down["The Well"] == max(down.values()) > 0.17 * size and down["The Balcony"] < 0.7 * down["The Hub"]
    # Without the hall, the tunnel and the four ways on are separate.
    y, x = np.indices(tube.shape) * RES
    hub = w.marks[0][1:]
    parts, n = label(tube & (np.hypot(x - hub[0], y - hub[1]) > 0.14 * size))
    assert (np.bincount(parts.ravel())[1:] > 2000).sum() == 5
    with pytest.raises(ValueError):
        mission_world("hub-cave", seed, 0.4, 64)
