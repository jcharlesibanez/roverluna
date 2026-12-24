"""Where a rover can start on a world, and which ground can be reached from there.

This needs only numpy, so the interface can make worlds without waiting for torch and the simulator.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label, maximum_filter, minimum_filter, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .terrain import KINDS, RES, World, bumps, make_world, slope_deg

RELIEF = 0.46  # m of height change over 0.75 m, the same limit the route planner uses
HALF_WIDTH = 0.25  # m
EDGE = 1.5  # m at the map border where the robots do not go
SOLID = 1e3
MIN_CAVE_SIZE = 48  # m. A way in and a tube do not fit on less.


def reachable(world: World, start_xy):
    """Masks (outside, cave) of the ground that can be driven to from start_xy, at the world's resolution."""
    hole = world.hole > 0.5
    open_tube = hole | (world.C - world.F > 0.5)
    outside, tube = np.where(hole, world.F, world.S), np.where(open_tube, world.F, SOLID)
    k, w = max(int(round(0.75 / world.res)) | 1, 3), max(int(round(HALF_WIDTH / world.res)), 1)
    m = int(EDGE / world.res)
    inner = np.zeros(hole.shape, bool)
    inner[m:-m, m:-m] = True
    free = [(maximum_filter(z, k) - minimum_filter(z, k) < RELIEF) & (z < SOLID / 2) & inner for z in (outside, tube)]
    names, count = zip(*(label(f, np.ones((3, 3))) for f in free))
    # Both layers are the same ground where the roof is missing, which is how the two connect.
    both = hole & free[0] & free[1]
    a, b = names[0][both], names[1][both] + count[0]
    n = count[0] + count[1] + 1
    _, group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    x, y = (np.asarray(start_xy[:2]) / world.res).astype(int)
    r = int(4.0 / world.res)
    near = names[0][max(y - r, 0) : y + r, max(x - r, 0) : x + r]
    near = near[near > 0]
    if len(near) == 0:
        raise ValueError("the start is not on ground a roverling can drive on")
    home = group[np.bincount(near).argmax()]
    hit = [free[0] & (group[names[0]] == home), free[1] & (group[np.where(names[1] > 0, names[1] + count[0], 0)] == home)]
    # The wheels reach a little past the centre line.
    hit = [binary_dilation(h, iterations=w) & inner for h in hit]
    return hit[0] & ~hole | hole & (hit[0] | hit[1]), hit[1] & open_tube & ~hole


def mission_world(kind="cave", seed=0, difficulty=0.4, size=64, body=None) -> tuple[World, np.ndarray]:
    """A map with room for the rover, and the rover's start pose. size is in metres."""
    if kind not in KINDS:
        raise ValueError(f"unknown terrain kind {kind!r}: use {', '.join(KINDS)}")
    n = int(round(size / RES))
    if "cave" in kind:
        if size < MIN_CAVE_SIZE:
            raise ValueError(f"a cave needs a map of at least {MIN_CAVE_SIZE} m, got {size}")
        for k in range(40):
            # Some maps have no room for a tube, or a way in that cannot be driven. Take the next one instead.
            try:
                w = make_world(kind, seed + 1_000_003 * k, difficulty, n, inset=14.0, body=body)
                c = w.centerline
                d = c[4, :2] - c[0, :2]
                d /= np.linalg.norm(d)
                p = c[0, :2] - d * 8.0
                tube = (w.hole < 0.5) & (w.C - w.F > 0.5)
                if reachable(w, p)[1].sum() > 0.6 * tube.sum():
                    return w, np.array([p[0], p[1], np.arctan2(d[1], d[0])], np.float32)
            except ValueError:
                continue
        raise ValueError("No cave fits on this map. Use a larger size or less noise.")
    w = make_world(kind, seed, difficulty, n, body=body)
    # Park on the smoothest 4 m patch near the middle, well away from the map edge.
    slope = slope_deg(gaussian_filter(w.S, 2), w.res)[::4, ::4]
    rough = uniform_filter(slope, 11) + 0.5 * maximum_filter(slope, 11) + 150 * bumps(w.S, w.res)[::4, ::4]
    g = np.arange(rough.shape[0]) * 4 * w.res
    X, Y = np.meshgrid(g, g)
    away = np.hypot(X - w.size / 2, Y - w.size / 2)
    y, x = np.unravel_index(np.argmin(np.where(away < w.size / 4, rough + 0.3 * away, np.inf)), rough.shape)
    return w, np.array([X[y, x], Y[y, x], 0.0], np.float32)
