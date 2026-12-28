"""Lunar terrain: generated surface, lava tubes, and NASA LOLA elevation maps.

A world is 2.5D with three height layers, which is enough for a cave under a roof:

    surface S   the ground seen from orbit
    ceiling C   the roof of a tube (below S)
    floor   F   the floor of a tube

`hole` marks cells where the roof is missing (skylights and entrance trenches). There, the
ground is F and the sky is open. Where there is no tube, F == C, so everything below S is rock.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

RES = 0.1  # metres per cell
DATA = Path(__file__).resolve().parents[2] / "data"
LOLA_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/{s}/{s}_final_adj_5mpp_surf.tif"
MOON_R = 1737.4e3
MARE = (14.09, -56.77)  # latitude and longitude of the Marius Hills pit, where maps with a sheer skylight are placed
N_HORIZON = 360


@dataclass
class World:
    S: np.ndarray
    F: np.ndarray
    C: np.ndarray
    hole: np.ndarray
    rock: np.ndarray  # 0 = loose regolith, 1 = solid rock
    spawn: np.ndarray  # (n, 3) x, y, yaw: safe start poses
    goals: np.ndarray  # (m, 3) x, y, z: reachable places
    name: str = "world"
    lat: float = -89.45
    lon: float = -137.3
    res: float = RES
    # Rotation from local east/north to map x/y. Zero for generated maps.
    grid_rot: float = 0.0
    # Elevation angle (rad) of the distant skyline per degree of map azimuth (0 = +x, CCW).
    horizon: np.ndarray = field(default_factory=lambda: np.zeros(N_HORIZON, np.float32))
    centerline: np.ndarray | None = None  # (k, 3) the main tube, from the top of the way in
    body_id: str = "moon"
    marks: tuple = ()  # (name, x, y) of places in a cave, for people. The robots are not told.
    landing: np.ndarray | None = None  # (x, y) of clear floor under a sheer pit. None where every cave can be driven into.

    @property
    def ground(self) -> np.ndarray:
        """What is seen from straight above: the floor where there is no roof, else the surface."""
        return np.where(self.hole > 0.5, self.F, self.S)

    @property
    def size(self) -> float:
        return self.S.shape[0] * self.res


# --------------------------------------------------------------------------- surface


def fbm(n: int, res: float, rng: np.random.Generator, hurst=0.8, rms=0.25, max_wave=40.0):
    """Self-affine roughness. The Moon's Hurst exponent is roughly 0.7 to 0.95."""
    f = np.hypot(np.fft.fftfreq(n, res)[:, None], np.fft.rfftfreq(n, res)[None])
    f[0, 0] = np.inf
    amp = np.maximum(f, 1.0 / max_wave) ** (-(hurst + 1.0))
    amp[0, 0] = 0
    z = np.fft.irfft2(amp * np.exp(2j * np.pi * rng.random(f.shape)), s=(n, n))
    return (z * rms / z.std()).astype(np.float32)


WEAR = 24  # stages between a fresh crater and one that has all but vanished
REACH = 3.5  # crater radii over which a crater changes the ground


@lru_cache(maxsize=1)
def crater_shapes():
    """Height / diameter against radius, from fresh to worn out. Shape (WEAR, samples), radius 0 to REACH.

    A fresh bowl is 0.17 diameters deep from rim to floor. Small impacts then wear it down, which acts like diffusion:
    the rim goes first, and the bowl becomes shallow and wide.
    """
    r = np.linspace(0, REACH, 141)
    dr = r[1]
    z = np.where(r < 1, 0.17 * (r**2 - 1) + 0.035, 0.035 * np.maximum(r, 1) ** -3.0 * np.clip((REACH - r) / 1.5, 0, 1))
    out, dt, t = [], 0.2 * dr * dr, 0.0
    mid = r[:-1] + dr / 2
    for k in range(WEAR):
        while t < 0.45 * (k / (WEAR - 1)) ** 1.5:
            flux = mid * np.diff(z) / dr
            z[1:-1] += dt * np.diff(flux) / (r[1:-1] * dr)
            z[0], z[-1], t = z[1], 0.0, t + dt
        out.append(z.copy())
    return np.array(out, np.float32)


def _window(cx, cy, ext_m, n, res):
    """Slices of the cells within ext_m of a point, and their offsets from it. None if off the map."""
    ext, ix, iy = int(np.ceil(ext_m / res)), int(cx / res), int(cy / res)
    x0, x1, y0, y1 = max(ix - ext, 0), min(ix + ext + 1, n), max(iy - ext, 0), min(iy + ext + 1, n)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1)), (np.arange(x0, x1) * res - cx)[None], (np.arange(y0, y1) * res - cy)[:, None]


def add_craters(z, res, rng, density=0.04, dmin=0.8, dmax=30.0):
    """Craters of every age. Returns the fresh ones as rows of x, y, radius, which is where boulders lie.

    density is the number per m^2 wider than 1 m. Ground so old that new craters only replace worn ones has about
    0.08, and on any ground the number wider than D falls as D^-2. Some arrive as clusters thrown out by a distant impact.
    """
    n, size = z.shape[0], z.shape[0] * res
    shapes, pad = crater_shapes(), 0.1 * size  # craters just off the map still reach into it
    count = rng.poisson(density * dmin**-2 * (size + 2 * pad) ** 2)
    d = dmin * (1 - rng.random(count) * (1 - (dmin / dmax) ** 2)) ** -0.5
    xy = rng.uniform(-pad, size + pad, (count, 2))
    wear = rng.random(count) ** 0.8
    # Nothing keeps a large bowl fresh for long enough to be likely on a patch this small.
    wear = np.where(d > 10, 0.25 + 0.75 * wear, wear)
    squash = rng.uniform(0.0, 0.10, count)
    for _ in range(rng.poisson(density * size * size / 250)):
        k = rng.integers(0, max(count, 1), min(int(rng.integers(5, 14)), count))
        k = k[d[k] < 4]
        a, along = rng.uniform(0, np.pi), rng.normal(0, 5.0, len(k))
        xy[k] = rng.uniform(0, size, 2) + np.outer(along, [np.cos(a), np.sin(a)]) + rng.normal(0, 1.2, (len(k), 2))
        wear[k], squash[k] = np.clip(rng.uniform(0.2, 0.7) + rng.normal(0, 0.05, len(k)), 0, 1), rng.uniform(0.1, 0.3)
    fresh = []
    for i in np.argsort(-d):
        R, (cx, cy) = d[i] / 2, xy[i]
        w = _window(cx, cy, REACH * R, n, res)
        if w is None:
            continue
        at, X, Y = w
        a, b = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
        r2 = X * X + Y * Y
        # No crater is a perfect circle.
        lean = (X * np.cos(a) + Y * np.sin(a)) ** 2 / np.maximum(r2, 1e-9)
        r = np.sqrt(r2) / R * (1 + squash[i] * (lean - 0.5))
        if R > 1:
            r = r * (1 + 0.05 * np.sin(3 * np.arctan2(Y, X) + b))
        s = wear[i] * (WEAR - 1)
        k = min(int(s), WEAR - 2)
        shape = shapes[k] * (1 - s + k) + shapes[k + 1] * (s - k)
        u = np.minimum(r * ((len(shape) - 1) / REACH), len(shape) - 1.001)
        j = u.astype(np.int32)
        dz = d[i] * (shape[j] + (shape[j + 1] - shape[j]) * (u - j))
        if R > 1.5 and wear[i] < 0.5:
            # An impact wipes out what was there before.
            old = z[at]
            dz = dz + (float(old.mean()) - old) * (0.7 * np.clip(1.2 - r, 0, 1))
        z[at] += dz.astype(np.float32)
        if wear[i] < 0.22 and R > 1.2:
            fresh.append((cx, cy, R))
    return np.array(fresh).reshape(-1, 3)


def add_rocks(z, rock, res, rng, density=0.03, dmin=0.15, dmax=1.6, chance=None, craters=(), steep=2.6):
    """Angular, half-buried boulders. The number wider than D falls as D^-steep.

    chance is an optional map of how likely a rock is to stay where it lands. Fresh craters are ringed by the blocks
    that they threw out, more and larger ones for larger craters.
    """
    n, size = z.shape[0], z.shape[0] * res
    k = rng.poisson(density * size * size)
    sizes = lambda k, top: dmin * (1 - rng.random(k) * (1 - (dmin / np.maximum(top, dmin * 1.01)) ** steep)) ** (-1 / steep)
    xy, D = [rng.uniform(0, size, (k, 2))], [sizes(k, dmax)]
    for cx, cy, R in craters:
        k = rng.poisson(min(density * 60 * R**1.6, 150))
        a = rng.uniform(0, 2 * np.pi, k)
        r = R * (0.75 + rng.exponential(0.55, k))
        xy.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))
        D.append(sizes(k, min(0.3 + 0.12 * R, dmax)))
    for (cx, cy), D in zip(np.concatenate(xy), np.concatenate(D)):
        if not (0 <= cx < size and 0 <= cy < size):
            continue
        if chance is not None and rng.random() >= chance[int(cy / res), int(cx / res)]:
            continue
        at, X, Y = _window(cx, cy, 0.75 * D + res, n, res)
        yaw, h = rng.uniform(0, np.pi), D * rng.uniform(0.35, 0.7)
        u = (X * np.cos(yaw) + Y * np.sin(yaw)) / (D / 2 * rng.uniform(0.9, 1.25))
        v = (-X * np.sin(yaw) + Y * np.cos(yaw)) / (D / 2 * rng.uniform(0.65, 1.0))
        bump = 1.15 * np.sqrt(np.clip(1 - u * u - v * v, 0, None))
        for a in rng.uniform(0, 2 * np.pi, 4):  # broken faces
            bump = np.minimum(bump, rng.uniform(0.6, 1.0) - rng.uniform(0.2, 1.1) * (u * np.cos(a) + v * np.sin(a)))
        bump = (h * np.clip(bump, 0, None)).astype(np.float32)
        z[at] += bump
        rock[at] = np.maximum(rock[at], (bump > 0.02).astype(np.float32))
    return z


def slope_deg(z, res):
    gy, gx = np.gradient(z, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def bumps(z, res, reach=1.9):
    """The largest stone or dip within reach of each cell, in metres. A rover lowers its roverlings that far to each side."""
    k = 0.6 / res
    return maximum_filter(np.abs(gaussian_filter(z, 0.5) - gaussian_filter(z, k)), 2 * int(reach / res) + 1)


def _safe_points(z, res, rng, count, max_slope=9.0, margin=5.0, clearance=0.7, mask=None):
    """Random points whose neighbourhood is flat enough to stand on."""
    s = slope_deg(gaussian_filter(z, 1.0), res)
    k = int(clearance / res)
    ok = maximum_filter(s, 2 * k + 1) < max_slope * 1.8
    ok &= gaussian_filter(s, k) < max_slope
    m = int(margin / res)
    edge = np.zeros_like(ok)
    edge[m:-m, m:-m] = True
    ok &= edge
    if mask is not None:
        ok &= mask
    ys, xs = np.nonzero(ok)
    if len(xs) == 0:
        raise ValueError("no safe ground on this map")
    pick = rng.integers(0, len(xs), count)
    x, y = xs[pick] * res, ys[pick] * res
    return x.astype(np.float32), y.astype(np.float32), z[ys[pick], xs[pick]]


def _flat_layers(S):
    deep = S.min() - 30.0
    return np.full_like(S, deep), np.full_like(S, deep), np.zeros_like(S)


def _on_surface(S, rock, rng, name, max_slope=9.0, **place) -> World:
    """A world without caves, with places to start and to drive to."""
    F, C, hole = _flat_layers(S)
    x, y, _ = _safe_points(S, RES, rng, 256, max_slope)
    goals = np.stack(_safe_points(S, RES, rng, 512, max_slope), 1).astype(np.float32)
    spawn = np.stack([x, y, rng.uniform(-np.pi, np.pi, 256)], 1).astype(np.float32)
    return World(S, F, C, hole, rock, spawn, goals, name, **place)


def surface_world(seed=0, n=512, difficulty=0.5, name=None, body=None) -> World:
    """Generated ground. difficulty 0 is a nearly empty plain, 1 is old, hilly, cratered to saturation and bouldery."""
    from .bodies import resolve_body

    b = resolve_body(body)
    tp = b.terrain
    rng = np.random.default_rng(seed)
    d, size = float(np.clip(difficulty, 0, 1)), n * RES
    S = fbm(n, RES, rng, hurst=0.95, rms=(0.05 + 0.5 * d) * tp.roughness_scale, max_wave=45.0)
    craters = add_craters(S, RES, rng, (0.006 + 0.074 * d) * tp.crater_density_scale, dmax=min(6 + 40 * d, 0.45 * size))
    S += fbm(n, RES, rng, hurst=0.6, rms=(0.003 + 0.004 * d) * tp.roughness_scale, max_wave=1.5)
    rock = np.zeros_like(S)
    add_rocks(S, rock, RES, rng, (0.01 + 0.06 * d) * tp.rock_density_scale, craters=craters)
    S -= S.mean()
    default_name = f"surface-{seed}" if b.id == "moon" else f"{b.id}-surface-{seed}"
    return _on_surface(S, rock, rng, name or default_name, body_id=b.id)


# --------------------------------------------------------------------------- caves

STRIDE = 0.5  # m between points of a passage
WALL_ROOM = 0.5  # m from a start or goal point to the nearest rock wall or low roof. Closer than 0.3 m, a wheel starts inside it


def _smooth_noise(rng, k, scale, amount):
    """Noise along a passage: standard deviation `amount`, varying over `scale` metres."""
    v = gaussian_filter1d(rng.normal(0, 1, k + 200), scale / STRIDE)[100 : 100 + k]
    return v * amount * np.sqrt(2 * np.sqrt(np.pi) * scale / STRIDE)


def _wander(rng, size, start, heading, length, margin, avoid, gap, straight=0.0):
    """A sinuous path that bends away from the map edge and from other passages, and ends where it cannot.

    avoid is a (k, 2) array of points to stay `gap` metres away from. The path also stays clear of itself.
    """
    p, h, curv, pts = np.array(start, float), heading, 0.0, []
    mid, own = np.array([size / 2, size / 2]), int(3.0 * gap / STRIDE)
    for i in range(int(length / STRIDE)):
        pts.append(p.copy())
        if i * STRIDE >= straight:
            curv = 0.92 * curv + rng.normal(0, 0.02)
            look = p + 8.0 * np.array([np.cos(h), np.sin(h)])
            if np.any(look < margin) or np.any(look > size - margin):
                want = np.arctan2(*(mid - p)[::-1])
                curv += 0.06 * np.sign(np.sin(want - h))
            near = np.concatenate([avoid, np.array(pts[:-own]).reshape(-1, 2)]) if i > own else avoid
            if len(near):
                away = near - p
                r = np.hypot(*away.T)
                j = r.argmin()
                if r[j] < gap and i > own:
                    break
                if r[j] < 1.8 * gap:
                    curv -= 0.05 * np.sign(np.sin(np.arctan2(away[j, 1], away[j, 0]) - h))
            curv = np.clip(curv, -0.14, 0.14)
            h += curv * STRIDE
        p = p + STRIDE * np.array([np.cos(h), np.sin(h)])
        if np.any(p < margin * 0.6) or np.any(p > size - margin * 0.6):
            break
    return np.array(pts)


@dataclass
class _Passage:
    path: np.ndarray  # (k, 2), STRIDE metres apart
    level: np.ndarray  # height of the floor
    width: np.ndarray
    height: np.ndarray
    steps: tuple = ()  # (kind, place on the path, height): a "step" up or down, or a "dam" of boulders across the passage

    def sealed(self):
        """The same passage, going on a little further to where hardened lava closes it off."""
        k = int(self.width[-1] / STRIDE)
        t = np.arange(1, k + 1)[:, None] * STRIDE
        d = self.path[-1] - self.path[-4]
        fade = 1 - np.linspace(0, 1, k) ** 1.5
        join = np.concatenate
        return _Passage(join([self.path, self.path[-1] + t * d / np.hypot(*d)]), join([self.level, np.full(k, self.level[-1])]),
                        join([self.width, self.width[-1] * (0.4 + 0.6 * fade)]), join([self.height, self.height[-1] * fade]), self.steps)


def _along(path, X, Y, warp, reach):
    """Distance from each cell to a path, and the place on it that is nearest. warp shifts cells, which roughens walls."""
    fine = np.arange(0, len(path) - 1 + 1e-9, 0.2)
    pts = np.stack([np.interp(fine, np.arange(len(path)), path[:, i]) for i in (0, 1)], 1)
    lo, hi = pts.min(0) - reach - 2, pts.max(0) + reach + 2
    box = np.ix_(np.nonzero((Y[:, 0] >= lo[1]) & (Y[:, 0] <= hi[1]))[0], np.nonzero((X[0] >= lo[0]) & (X[0] <= hi[0]))[0])
    dist, at = np.full(X.shape, reach, np.float32), np.zeros(X.shape, np.float32)
    q = np.stack([(X[box] + (warp[0][box] if warp else 0)).ravel(), (Y[box] + (warp[1][box] if warp else 0)).ravel()], 1)
    d, i = cKDTree(pts).query(q, distance_upper_bound=reach, workers=4)
    shape = X[box].shape
    dist[box] = np.minimum(d, reach).reshape(shape)
    at[box] = fine[np.minimum(i, len(fine) - 1)].reshape(shape)
    return dist, at


def _barriers(steps, at):
    """How far steps and dams raise the floor and the roof at places along a passage. The roof always rises first."""
    lift, vault = np.zeros_like(at, float), np.zeros_like(at, float)
    for kind, place, h in steps:
        s = (at - place) * STRIDE
        if kind == "dam":
            lift += h * np.exp(-((s / 0.45) ** 2) / 2)
            vault += h * np.exp(-((s / 1.5) ** 2) / 2)
        else:
            lift += h * np.clip(s / 0.15, 0, 1)
            vault += h * np.clip(s / 2.0 + (h > 0), 0, 1)
    return lift, vault


def _pit_wall(x, H):
    """Height above the floor at x metres outside the foot of a collapsed wall that is H metres high.

    From the bottom: a slope of fallen rock, a cliff in the solid lava, and loose soil at its angle of repose. A low
    wall has no cliff.
    """
    foot, soil = 0.35 * H, np.minimum(1.3, 0.65 * H)
    x1 = foot / 0.65
    x2 = x1 + (H - foot - soil) / 2.6
    return np.where(x < x1, 0.65 * np.maximum(x, 0), np.where(x < x2, foot + 2.6 * (x - x1), H - soil + 0.7 * (x - x2)))


def _entrance(S, land, rng, size, inset, ramp, along=(0.25, 0.75), bend=0.25):
    """Where a collapsed tube reaches the surface, and which way it heads.

    Of several places near the map edge, this takes the one with the flattest ground and the least downhill ahead.
    along is the part of each edge to look at, and bend how far the way in may turn from straight inwards.
    """
    rough = gaussian_filter(slope_deg(gaussian_filter(S, 2), RES)[::4, ::4], 5) + 150 * bumps(S, RES, 2.4)[::4, ::4]
    best = None
    for _ in range(40):
        side, a, turn = int(rng.integers(4)), rng.uniform(*along) * size, rng.uniform(-bend, bend)
        x, y, h = [(inset, a, 0.0), (size - inset, a, np.pi), (a, inset, np.pi / 2), (a, size - inset, -np.pi / 2)][side]
        h += turn
        back = min(5.0, inset - 3)  # the rover parks here
        j, i = (np.clip(np.array([y - back * np.sin(h), x - back * np.cos(h)]) / RES / 4, 0, len(rough) - 1)).astype(int)
        ahead = np.array([[x, y], [x + ramp * np.cos(h), y + ramp * np.sin(h)]])
        score = rough[j, i] + 3 * max(float(-np.diff(land(ahead))[0]), 0)
        if best is None or score < best[0]:
            best = score, (x, y), h
    return best[1:]


@dataclass
class _Pit:
    """A sheer hole in the roof of a deep tube."""

    centre: np.ndarray
    radius: float
    stretch: tuple  # (angle of the long axis, length over width)
    landing: np.ndarray
    mouth: int  # where on the main path the roof begins
    mound: tuple  # (x, y, height, radius) of the heap of fallen roof
    funnel: tuple  # (depth, width) of the loose soil that has slumped in around the rim


@dataclass
class _Plan:
    """The layout of a cave, before it is carved."""

    path: np.ndarray  # (m, 2) the main tube, from the top of the way in
    floor: np.ndarray
    k: int  # where on the path the ramp ends and the roof begins
    main: _Passage
    passages: list
    taken: list  # paths whose middle stays free of boulders
    width: float
    depth: float  # of the floor under the ground, where the roof begins
    roof: float
    pillars: list = field(default_factory=list)  # (x, y, radius)
    heaps: list = field(default_factory=list)  # (x, y, height, radius) of fallen roof
    marks: tuple = ()  # (name, x, y)
    lanes: list = field(default_factory=list)  # (path, from, to, side): boulders on one side of a passage, or on both for side 0
    tilts: list = field(default_factory=list)  # (path, from, to, grade): floor that slopes sideways
    sags: list = field(default_factory=list)  # (path, from, to, clearance): roof that hangs low
    pit: _Pit | None = None  # a sheer way in. Otherwise the way in is a ramp.


def _tube_plan(rng, S, land, size, inset, d, tp, deep):
    """A winding tube with random side passages."""
    # Small maps only have room for a small tube.
    room = np.clip((size - 32) / 32, 0, 1)
    width = ((5.0 if deep else 4.5) + room * rng.uniform(1.0 if deep else 0.8, 4.0)) * tp.cave_width_scale
    height = np.clip(width * rng.uniform(0.40 if deep else 0.38, 0.52 if deep else 0.5), 2.5 if deep else 2.3, 4.4 if deep else 4.2)
    roof = 1.4 + room * rng.uniform(0.6, 2.4)
    depth = height + roof + 0.6
    ramp = depth / np.tan(np.radians(rng.uniform(12, 15 + d) + 3 * (1 - room)))
    start, heading = _entrance(S, land, rng, size, inset, ramp)
    margin = 4.0 + width / 2
    trunk_scale = rng.uniform(1.8, 2.6) if deep else rng.uniform(1.1, 1.6)
    gap_main = (1.35 if deep else 1.6) * width + 2
    tries = [_wander(rng, size, start, heading, ramp + size * trunk_scale, margin, np.zeros((0, 2)), gap_main, ramp + 3) for _ in range(10 if deep else 6)]
    k = int(ramp / STRIDE)
    clear = 0.4 * width + 1.4 * depth + width / 2  # from the ramp to any tube that does not cut into its pit

    paths = []
    for p in tries:
        near = cKDTree(p[: k + 1]).query(p)[0] < clear
        out = np.nonzero(~near)[0]
        back = np.nonzero(near & (np.arange(len(p)) > out[0]))[0] if len(out) else []
        paths.append(p[: back[0]] if len(back) else p)
    path = max(paths, key=len)
    m = len(path)
    if m < k + 20:
        raise ValueError("no room for a cave on this map")

    # Lava runs downhill, so the tube follows the broad slope of the land, at a depth that varies a little.
    arc = np.arange(m) * STRIDE
    above = gaussian_filter1d(land(path), 6.0 / STRIDE, mode="nearest")
    t = np.clip(arc / ramp, 0, 1)
    ease = np.where(t < 0.1, 5 * t * t, np.where(t > 0.9, 0.9 - 5 * (1 - t) ** 2, t - 0.05)) / 0.9
    top = map_coordinates(gaussian_filter(S, 0.8 / RES), [path[:1, 1] / RES, path[:1, 0] / RES], order=1)[0]
    floor = np.where(arc < ramp, top + (above[k] - depth - top) * ease, above - depth) + np.clip(_smooth_noise(rng, m, 8.0, 0.25), -0.5, 0.5) * (arc > ramp + 4)
    floor = gaussian_filter1d(floor, 1.0 / STRIDE, mode="nearest")
    swell = 1 + np.clip(_smooth_noise(rng, m, 5.0, 0.2), -0.3, 0.45)
    main = _Passage(path, floor, width * swell, height * (0.5 + 0.5 * swell))
    passages = [main.sealed()]

    # Side passages: some join the tube again around a pillar, the rest wander off.
    taken, pit_reach = [path], cKDTree(path[: k + 1])
    n_branches = (int(rng.integers(3, 6)) + int(size // 40)) if deep else (int(rng.integers(1, 3)) + int(size // 60))
    for _ in range(n_branches):
        j = int(rng.integers(k + 12, max(k + 13, m - 10)))
        side, w = rng.choice([-1, 1]), width * rng.uniform(0.55 if deep else 0.5, 0.8 if deep else 0.75)
        tangent = path[min(j + 1, m - 1)] - path[j - 1]
        j2 = j + int(rng.uniform(4.5, 6.5) * width / STRIDE)
        gap = (width + w) / 2 * (1.15 if deep else 1.3) + 1.5
        rejoins = rng.random() < (0.3 if deep else 0.4) and j2 < m - 4
        if rejoins:
            run = path[j : j2 + 1]
            normal = np.gradient(gaussian_filter1d(run, 3, axis=0, mode="nearest"), axis=0)[:, ::-1] * [-1, 1]
            normal /= np.hypot(*normal.T)[:, None]
            u = np.linspace(0, 1, len(run))
            br = run + side * normal * (1.25 * gap * np.sin(np.pi * u) ** 0.7)[:, None]
            mid = br[len(br) // 4 : -len(br) // 4]
            others = np.concatenate([path[: j - 8], path[j2 + 8 :], *taken[1:]])
            if br.min() < margin * 0.7 or br.max() > size - margin * 0.7 or cKDTree(others).query(mid)[0].min() < gap:
                continue
            level = main.level[j : j2 + 1].copy()
        else:
            h = np.arctan2(tangent[1], tangent[0]) + side * rng.uniform(0.7, 1.2)
            others = np.concatenate([path[np.abs(np.arange(m) - j) > 2 * gap / STRIDE], *taken[1:]])
            br_len = rng.uniform(22, 28 + 0.45 * size) if deep else rng.uniform(16, 20 + 0.3 * size)
            br = _wander(rng, size, path[j], h, br_len, margin, others, gap)
            # It must get clear of the tube it left, or it would only widen it.
            if len(br) < 24 or cKDTree(path).query(br[-1])[0] < gap:
                continue
            level = main.level[j] + gaussian_filter1d(land(br) - land(br[:1]), 12, mode="nearest") * np.linspace(0, 1, len(br))
        if (pit_reach.query(br)[0] < clear).any():
            continue
        u = np.minimum(np.arange(len(br)) * STRIDE / 5, 1)
        part = _Passage(br, level, w * (1 + np.clip(_smooth_noise(rng, len(br), 4.0, 0.18), -0.3, 0.4)), height * (1 - u * rng.uniform(0.1, 0.35)))
        taken.append(br)
        passages.append(part if rejoins else part.sealed())
    return _Plan(path, floor, k, main, passages, taken, width, depth, roof)


APPROACH = 5.0  # m from the top of the path to the rim of a sheer pit


def _pit_plan(rng, S, land, size, inset, d, tp, steps, funnel):
    """A skylight: a sheer hole where the roof of a deep tube fell in, with passages leading away from its floor.

    The path starts on the surface, crosses the rim and the hole, and goes on into the main tube. A second tube leaves
    the pit on another side, and others branch off the main one. Steps and dams lie past the places where passages
    split, so that a roverling on wheels can still see much of the cave from the landing place.
    """
    room = np.clip((size - 48) / 48, 0, 1)
    R = rng.uniform(4.4, 5.4 + 2.0 * room)
    width = min(rng.uniform(4.6, 5.4 + 2.0 * room) * tp.cave_width_scale, 1.6 * R)
    height, drop = rng.uniform(3.7, 5.2), rng.uniform(14.0, 24.0)
    near = APPROACH + R
    start, heading = _entrance(S, land, rng, size, inset, near + R, along=(0.3, 0.7))
    ahead = np.array([np.cos(heading), np.sin(heading)])
    centre = np.asarray(start) + near * ahead
    margin, gap = 4.0 + width / 2, 1.5 * width + 2
    k, mouth = int(round(near / STRIDE)), int(np.ceil((near + R) / STRIDE))
    # No tube may come back to the pit, or run under the ground that the rover drives up on.
    approach = np.asarray(start) + np.arange(-10, near - R, STRIDE)[:, None] * ahead

    def clear(p, avoid=None, after=0):
        """The part of a path before it first comes back to the pit, the approach or another passage."""
        r = np.hypot(*(p - centre).T)
        bad = (r < R + width / 2 + 2) | (cKDTree(approach).query(p)[0] < width)
        if avoid is not None and len(avoid):
            bad |= cKDTree(avoid).query(p)[0] < gap
        out = np.nonzero(bad & (np.arange(len(p)) > after))[0]
        return p[: out[0]] if len(out) else p

    away = mouth + int((width / 2 + 3) / STRIDE)  # by here a passage has left the pit
    path = max((clear(_wander(rng, size, start, heading, near + R + size * rng.uniform(0.7, 1.1), margin, np.zeros((0, 2)), gap, near + R + 3), after=away)
                for _ in range(8)), key=len)
    m = len(path)
    if m < mouth + 30:
        raise ValueError("no room for a cave under this pit")
    arc = np.arange(m) * STRIDE
    base = float(land(centre[None])[0]) - drop
    inside = np.clip((arc - near - R - 3) / 4, 0, 1)
    wavy = np.clip(_smooth_noise(rng, m, 8.0, 0.25), -0.5, 0.5) - rng.uniform(0, 0.03) * np.clip(arc - near - R - 3, 0, None)
    floor = np.where(arc < APPROACH, land(path), base + inside * wavy)
    swell = 1 + np.clip(_smooth_noise(rng, m, 5.0, 0.15), -0.25, 0.3)
    main = _Passage(path, floor, width * swell, height * (0.6 + 0.4 * swell))
    taken, passages, last = [path], [], mouth

    def add(p, level, w, first, chance):
        """A side passage, perhaps with something in the way that wheels cannot pass."""
        a = np.arange(len(p))
        at = rng.uniform(0.45, 0.6) * (len(p) - first) + first
        lucky, dam, way, tall = rng.random() < chance, rng.random() < 0.5, rng.choice([-1, 1]), rng.uniform(0, 1)
        barrier = ("dam", at, 1.5 + 0.9 * tall) if dam else ("step", at, way * (1.5 + 1.5 * tall))
        found = (barrier,) if steps and lucky and first + 12 < at < len(p) - 12 else ()
        roof = np.maximum(height * (1 - np.minimum(a * STRIDE / 5, 1) * rng.uniform(0.05, 0.2)), 3.1)
        passages.append(_Passage(p, level, w * (1 + np.clip(_smooth_noise(rng, len(p), 4.0, 0.12), -0.2, 0.3)), roof, found).sealed())
        taken.append(p)

    other = heading + rng.choice([-1, 1]) * rng.uniform(1.75, 2.2)
    leave = int((R + width / 2 + 3) / STRIDE)
    p = clear(_wander(rng, size, centre, other, R + size * rng.uniform(0.25, 0.5), margin, approach, gap, R + 3), path[mouth:], leave)
    if len(p) > leave + 14:
        add(p, np.full(len(p), base), 0.85 * width, leave, 0.6)
    for _ in range(int(rng.integers(1, 3)) + int(size // 64)):
        j = int(rng.integers(mouth + 14, max(mouth + 15, int(mouth + 0.6 * (m - mouth)))))
        side, w = rng.choice([-1, 1]), width * rng.uniform(0.6, 0.8)
        tangent = path[min(j + 1, m - 1)] - path[j - 1]
        others = np.concatenate([path[np.abs(np.arange(m) - j) > 2 * gap / STRIDE], *taken[1:]])
        p = clear(_wander(rng, size, path[j], np.arctan2(tangent[1], tangent[0]) + side * rng.uniform(0.7, 1.2),
                          rng.uniform(16, 20 + 0.3 * size), margin, others, gap), others)
        if len(p) < 24 or cKDTree(path).query(p[-1])[0] < gap:
            continue
        add(p, np.full(len(p), floor[j]), w, int(gap / STRIDE), 0.7)
        last = max(last, j)
    j = int(max(last + 16, mouth + rng.uniform(0.62, 0.75) * (m - mouth)))
    barrier = ("step", j, rng.choice([-1, 1]) * rng.uniform(1.5, 3.0))
    if steps and j < m - 12:
        main.steps = (barrier,)

    left = np.array([-ahead[1], ahead[0]])
    heap = centre - 0.32 * R * ahead + rng.uniform(-0.15, 0.15) * R * left
    # Each choice is drawn whether it is used or not, so that `steps` and `funnel` change nothing else about a map.
    slump, usual = (rng.uniform(0.4, 1.0), rng.uniform(1.8, 2.8)), rng.random() < 0.75
    slump = slump if (usual if funnel is None else funnel) else (0.0, 1.0)
    pit = _Pit(centre, R, (rng.uniform(0, np.pi), rng.uniform(1.0, 1.2)), centre + 0.45 * R * ahead, mouth,
               (*heap, rng.uniform(0.19, 0.26) * R, 0.36 * R), slump)
    return _Plan(path, floor, k, main, [main.sealed(), *passages], taken, width, drop, drop - height, pit=pit)


HUB_SIZE = 96  # m: the least that the hub cave fits on
# The hub cave on a 128 m map, as places that each path goes through.
_HUB = (62.0, 66.0)
_WAY_IN = [(14, 22), (39, 22), (58, 19), (76, 22), (86, 34), (77, 48), _HUB]
_WELL = [_HUB, (51, 80), (40, 92), (26, 97), (18, 109)]
_NARROWS = [_HUB, (46, 63), (34, 61), (24, 54), (17, 46)]
_GALLERY = [_HUB, (71, 82), (83, 94), (97, 101), (111, 107)]
_BALCONY = [_HUB, (80, 68), (96, 64), (108, 52), (111, 35), (101, 17)]


def _curve(points):
    """A smooth path through places, with points STRIDE metres apart."""
    from scipy.interpolate import CubicSpline

    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    fine = CubicSpline(s, p)(np.linspace(0, s[-1], 4000))
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(fine, axis=0).T))])
    at = np.arange(0, arc[-1], STRIDE)
    return np.stack([np.interp(at, arc, fine[:, i]) for i in (0, 1)], 1)


def _hub_plan(rng, S, land, size, d, tp):
    """One way in, a long tunnel down to a great hall, and four ways on from it.

    The Well goes on down to the deepest point. The Narrows squeeze through to a hidden chamber. The Gallery is broad, with
    pillars down its middle. The Balcony is the longest, and climbs back up. The layout is turned, mirrored and bent by the seed.
    """
    if size < HUB_SIZE:
        raise ValueError(f"The hub cave needs a map of at least {HUB_SIZE} m.")
    f = size / 128
    width, height, roof = 4.8 * tp.cave_width_scale, 3.2, 2.2
    depth = height + roof + 0.6
    rough = gaussian_filter(slope_deg(gaussian_filter(S, 2), RES)[::4, ::4], 5)

    # Of the eight ways to turn and mirror it, take the one with the best ground to park on and drive in over.
    def lay(points, way):
        p = (np.asarray(points, float) - 64) * f
        p = p * [-1 if way & 4 else 1, 1]
        for _ in range(way & 3):
            p = p[:, ::-1] * [-1, 1]
        return p + size / 2

    def ground(way):
        a, b = lay([(8, 22), (26, 22)], way)
        q = a + np.linspace(0, 1, 12)[:, None] * (b - a)
        i = np.clip(q / RES / 4, 0, len(rough) - 1).astype(int)
        return rough[i[:, 1], i[:, 0]].max() + rng.uniform(0, 2)

    way = min(range(8), key=ground)
    bend = lambda pts, fixed: [p if i < fixed else tuple(np.add(p, rng.uniform(-1.8, 1.8, 2))) for i, p in enumerate(pts)]
    way_in = _WAY_IN[:2] + bend(_WAY_IN[2:-1], 0) + [_HUB]
    well = bend(_WELL, 1)
    path = _curve(lay(way_in + well[1:], way))
    others = [_curve(lay(bend(p, 1), way)) for p in (_NARROWS, _GALLERY, _BALCONY)]
    hub = lay([_HUB], way)[0]

    # Heights. The main path goes from the way in to the hall, and on to the bottom of the well.
    m, arc = len(path), np.arange(len(path)) * STRIDE
    ramp = depth / np.tan(np.radians(14.0))
    k, mid = int(ramp / STRIDE), int(np.hypot(*(path - hub).T).argmin())
    above = gaussian_filter1d(land(path), 6.0 / STRIDE, mode="nearest")
    top = map_coordinates(gaussian_filter(S, 0.8 / RES), [path[:1, 1] / RES, path[:1, 0] / RES], order=1)[0]
    hall, flat = 13.5 * f, 11.0 * f  # radius of the hall, and of its level part
    low = above[mid] - 17.0 * f
    first = above[k] - depth
    t = np.clip(arc / ramp, 0, 1)
    ease = np.where(t < 0.1, 5 * t * t, np.where(t > 0.9, 0.9 - 5 * (1 - t) ** 2, t - 0.05)) / 0.9
    down = np.interp(arc, [ramp + 3, arc[mid] - flat, arc[mid] + flat, arc[-1] - 5], [first, low, low, low - 8.0 * f])
    down = gaussian_filter1d(down, 3.0 / STRIDE, mode="nearest")
    floor = gaussian_filter1d(np.where(arc < ramp, top + (first - top) * ease, down), 1.0 / STRIDE, mode="nearest")
    swell = 1 + np.clip(_smooth_noise(rng, m, 5.0, 0.13), -0.2, 0.3)
    main = _Passage(path, floor, width * swell, height * (0.5 + 0.5 * swell))

    def branch(p, end, wide, tall):
        """end: how far it climbs. wide and tall: values along the way."""
        a, u = np.arange(len(p)) * STRIDE, np.linspace(0, 1, len(p))
        level = gaussian_filter1d(np.interp(a, [flat, a[-1] - 5], [low, low + end * f]), 3.0 / STRIDE, mode="nearest")
        along = lambda v: np.interp(u, np.linspace(0, 1, len(v)), v)
        return _Passage(p, level, along(wide) * tp.cave_width_scale * (1 + np.clip(_smooth_noise(rng, len(p), 4.0, 0.08), -0.12, 0.2)), along(tall))

    def chamber(at, toward, level, w, tall, long=3.0):
        way_ = (toward - at) / np.hypot(*(toward - at))
        n_ = int(long / STRIDE) + 5
        p = at + (np.arange(n_)[:, None] - n_ / 2) * STRIDE * way_
        return _Passage(p, np.full(n_, level), np.full(n_, w * f * tp.cave_width_scale), np.full(n_, tall))

    narrows, gallery, balcony = (branch(p, *shape) for p, shape in zip(others, [
        (-2.0, [5.0, 4.6, 3.2, 3.1, 4.5], [3.4, 3.0, 2.4, 2.4, 3.0]), (-3.0, [7.0, 9.5, 10.0, 9.0], [4.0, 5.2, 5.5, 4.6]), (7.0, [5.0, 4.4, 5.2, 4.2, 5.0], [3.2, 3.0, 3.4, 2.8, 3.0])]))
    branches = [narrows, gallery, balcony]
    rooms = [_Passage(hub + np.linspace(-2, 2, 9)[:, None] * [1.0, 0.4], np.full(9, low), np.full(9, 2 * hall), np.full(9, 8.0)),
             chamber(path[-1], path[-4], floor[-1], 13.0, 5.5), chamber(others[0][-1], others[0][-4], narrows.level[-1], 12.0, 4.6),
             chamber(others[2][-1], others[2][-4], balcony.level[-1], 10.0, 3.8)]

    # No two passages may come so close that their walls meet, except in the hall.
    far = [p[np.hypot(*(p - hub).T) > hall + 1.0] for p in (path[:mid], path[mid:], *others)]
    for i, p in enumerate(far):
        for q in far[i + 1 :]:
            if cKDTree(p).query(q)[0].min() < 7.5 * tp.cave_width_scale:
                raise ValueError("the passages of the hub cave run into each other")

    # Columns that hold up the hall stand between the ways out of it, and more run down the middle of the gallery.
    gates = [p[np.hypot(*(p - hub).T).searchsorted(0.7 * hall) if j else np.nonzero(np.hypot(*(p - hub).T) > 0.7 * hall)[0][-1]] - hub
             for j, p in enumerate((path[:mid], path[mid:], *others))]
    turn = np.sort(np.mod([np.arctan2(g[1], g[0]) for g in gates], 2 * np.pi))
    wide = np.diff(np.append(turn, turn[0] + 2 * np.pi))
    pillars = [(*(hub + 0.6 * hall * np.array([np.cos(a), np.sin(a)])), rng.uniform(1.1, 1.6)) for a in (turn + wide / 2)[np.argsort(-wide)[:3]]]
    g = others[1]
    pillars += [(*g[int(u * len(g))], rng.uniform(0.9, 1.4)) for u in (0.5, 0.66, 0.82)]
    a = turn[np.argmin(wide)] + wide.min() / 2
    heaps = [(*(hub + 0.45 * hall * np.array([np.cos(a), np.sin(a)])), 0.9, 2.2)]
    spot = lambda name, p: (name, float(p[0]), float(p[1]))
    marks = (spot("The Hub", hub), spot("The Well", path[-1]), spot("The Narrows", others[0][-1]), spot("The Gallery", others[1][int(0.7 * len(g))]),
             spot("The Balcony", others[2][-1]))
    clear = [path, others[0], others[2]]
    return _Plan(path, floor, k, main, [main.sealed(), narrows, gallery.sealed(), balcony, *rooms], clear, width, depth, roof, pillars, heaps, marks)


def _course_plan(rng, S, land, size, inset, d, tp):
    """An obstacle course for training: a steep way in, then a loop with easy and hard ground side by side.

    One half of the loop is wide, with smooth floor along one wall and boulders along the other, and drops down a short
    ramp. The other half slopes sideways, and has a stretch that is bouldery from wall to wall. Four spurs lead outwards: a
    chamber behind a narrow portal, a chamber behind a low roof, a dead end barely wider than a roverling can turn in, and
    an alcove whose floor falls away into a pit.
    """
    wide, height, roof, neck, margin = 4.4 * tp.cave_width_scale, 2.5, 1.2, 5.0, 3.5
    depth = height + roof + 0.6
    slim = 3.0 * tp.cave_width_scale
    # The ramp is as steep as the difficulty asks for, or steeper if the loop would not fit otherwise.
    half_min = 0.5 * (wide + slim) / 2 + 1.4
    longest = size - inset - neck - margin - wide / 2 - 2 * half_min
    grade = np.clip(14 + 6 * d + rng.uniform(0, 1), 14, 21)
    # Its ends are rounded off, so the middle is a ninth steeper than the average.
    grade = max(grade, np.degrees(np.arctan2(depth / 0.9, max(longest, 1.0))))
    if grade > 22:
        raise ValueError("no room for a cave course on this map")
    ramp = depth / 0.9 / np.tan(np.radians(grade))
    start, heading = _entrance(S, land, rng, size, inset, ramp, along=(0.44, 0.56), bend=0.05)
    ahead, left = np.array([np.cos(heading), np.sin(heading)]), np.array([-np.sin(heading), np.cos(heading)])
    side = rng.choice([-1, 1])  # which half is the wide one
    b = float(np.clip((size - inset - ramp - neck - margin - wide / 2) / 2, half_min, 9.0))
    a = float(np.clip(0.44 * size - margin - 9.5, 6.5, 12.0))
    foot = np.asarray(start) + (ramp + neck) * ahead
    at = lambda f, l: foot + f * ahead + l * side * left
    ring = lambda angle, sign: at(b * (1 - np.cos(angle)), sign * a * np.sin(angle))
    angles = np.linspace(0, np.pi, 9)
    way_in = [np.asarray(start) + u * (ramp + neck) * ahead for u in np.linspace(0, 1, 5)[:-1]]
    k = int(ramp / STRIDE)
    path = _curve(way_in + [ring(t, 1) for t in angles])
    other = _curve([ring(t, -1) for t in angles])
    m, arc = len(path), np.arange(len(path)) * STRIDE

    above = gaussian_filter1d(land(path), 6.0 / STRIDE, mode="nearest")
    top = map_coordinates(gaussian_filter(S, 0.8 / RES), [path[:1, 1] / RES, path[:1, 0] / RES], order=1)[0]
    first = above[k] - depth
    t = np.clip(arc / ramp, 0, 1)
    ease = np.where(t < 0.1, 5 * t * t, np.where(t > 0.9, 0.9 - 5 * (1 - t) ** 2, t - 0.05)) / 0.9
    # The wide half goes down in one short ramp with a clear brow. The other half spreads the same drop over its length.
    drop, near = 0.8 + 1.0 * d, ramp + neck
    run = drop / np.tan(np.radians(12 + 6 * d))
    middle = near + 0.62 * (arc[-1] - near)
    floor = np.where(arc < ramp, top + (first - top) * ease, first - drop * np.clip((arc - middle) / run + 0.5, 0, 1))
    floor = gaussian_filter1d(floor, 0.6 / STRIDE, mode="nearest")
    swell = 1 + np.clip(_smooth_noise(rng, m, 5.0, 0.10), -0.12, 0.2)
    main = _Passage(path, floor, wide * swell, np.full(m, height + 0.4))
    n = len(other)
    second = _Passage(other, first + (floor[-1] - first) * np.linspace(0, 1, n), slim * (1 + np.clip(_smooth_noise(rng, n, 4.0, 0.08), -0.1, 0.2)), np.full(n, height))

    def spur(sign, angle, fan, length):
        """A way outwards from the loop: its path, and the height of the loop's floor where it starts."""
        on = ring(angle, sign)
        host, level = (path, floor) if sign > 0 else (other, second.level)
        away = np.cos(fan) * sign * side * left + np.sin(fan) * ahead
        p = on + np.arange(int(length / STRIDE) + 1)[:, None] * STRIDE * away
        if p.min() < 0.6 * margin or p.max() > size - 0.6 * margin:
            return None
        return p, level[np.hypot(*(host - on).T).argmin()]

    passages, marks, sags, doors = [main, second], [], [], []
    # Alternate which side gets which pair, so that no feature always follows from the same turn.
    first_pair = rng.choice([-1, 1])
    beside = lambda sign: (wide if sign > 0 else slim) / 2
    for sign, room_, stub in ((first_pair, "portal", "pocket"), (-first_pair, "overhang", "pit")):
        door = beside(sign) + 0.8
        made = spur(sign, 1.15, -0.30, door + 7.5)
        if made:
            p, level = made
            s_ = np.arange(len(p)) * STRIDE
            tight = rng.uniform(1.42, 1.60) - 0.12 * d if room_ == "portal" else rng.uniform(1.7, 2.2)
            shape = np.interp(s_, [door, door + 0.9, door + 2.4, door + 5.5], [tight, tight, 4.4, 4.0]) * tp.cave_width_scale
            doors.append(p)
            passages.append(_Passage(p, np.full(len(p), level), shape, np.interp(s_, [door, door + 2.4], [1.9, height])).sealed())
            marks.append(("The Portal" if room_ == "portal" else "The Low Roof", float(p[-3][0]), float(p[-3][1])))
            if room_ == "overhang":
                sags.append((p, door / STRIDE, (door + 1.0) / STRIDE, rng.uniform(1.0, 1.15) - 0.15 * d))
        made = spur(sign, 2.05, 0.35, beside(sign) + rng.uniform(3.0, 4.0))
        if made:
            p, level = made
            levels = np.full(len(p), level)
            if stub == "pit":
                levels[-3:] -= 1.4 + 0.8 * d
            else:
                marks.append(("The Pocket", float(p[-1][0]), float(p[-1][1])))
            passages.append(_Passage(p, levels, np.full(len(p), rng.uniform(1.6, 2.2) if stub == "pocket" else 2.6) * tp.cave_width_scale, np.full(len(p), 2.0)).sealed())

    i0 = int(near / STRIDE)
    span = m - i0
    lane = rng.choice([-1, 1])
    lanes = [(path, i0 + 0.12 * span, i0 + 0.50 * span, lane), (path, i0 + 0.74 * span, i0 + 0.95 * span, -lane), (other, 0.72 * n, 0.84 * n, 0)]
    slant = rng.choice([-1, 1]) * np.tan(np.radians(5 + 9 * d))  # level again where the spurs leave
    tilts = [(other, 0.06 * n, 0.30 * n, slant), (other, 0.44 * n, 0.60 * n, -slant)]
    j = int(0.90 * n)
    heaps = [(*(other[j] + 0.35 * slim * left * rng.choice([-1, 1])), 0.25 + 0.15 * d, 0.8)]
    return _Plan(path, floor, k, main, passages, [path[: i0 + 1], *doors], wide, depth, roof, heaps=heaps, marks=tuple(marks), lanes=lanes, tilts=tilts, sags=sags)


def _beside(path, X, Y, reach):
    """Distance to a path, the place along it, and how far to its left (positive) or right each cell lies."""
    dist, at = _along(path, X, Y, None, reach)
    along = np.gradient(gaussian_filter1d(path, 2, axis=0, mode="nearest"), axis=0)
    along /= np.hypot(*along.T)[:, None]
    take = lambda v: np.interp(at, np.arange(len(v)), v)
    return dist, at, take(along[:, 0]) * (Y - take(path[:, 1])) - take(along[:, 1]) * (X - take(path[:, 0]))


def cave_world(seed=0, n=512, difficulty=0.5, name=None, inset=6.0, ground="surface", skylights=True, deep=False, hub=False, course=False, pit=False, steps=True, funnel=None, body=None) -> World:
    """A lava tube under generated or NASA ground, entered where its roof has fallen in.

    The tube winds, widens and narrows, and splits into side passages that end in hardened lava or join up again. Its
    floor has ripples, ledges and heaps of fallen roof. Skylights open where the roof fell all the way in unless
    `skylights=False`. With `deep=True`, generates a larger multi-branch sealed cave with a single surface opening.
    With `hub=True`, the layout is _hub_plan's: one tunnel, a great hall and four ways on from it. With `course=True` it is
    _course_plan's: a compact loop for training, where easy ground lies beside hard ground.
    With `pit=True` it is _pit_plan's: a deep tube under a sheer skylight, which cannot be driven into. There, `steps`
    puts drops and boulder dams in the passages, and `funnel` chooses whether soil has slumped in around the rim.
    inset is the distance from the map edge to the top of the way in.
    """
    from .bodies import resolve_body

    b = resolve_body(body)
    tp = b.terrain
    rng = np.random.default_rng(seed + 77_000)
    d, size = float(np.clip(difficulty, 0, 1)), n * RES
    base = surface_world(seed + 500_000, n, 0.8 * d, body=b) if ground == "surface" else lola_world(seed=seed + 500_000, n=n, difficulty=difficulty, body=b)
    S, rock_s = base.S.copy(), base.rock

    broad = gaussian_filter(S[::5, ::5], 4.0 / (5 * RES))
    land = lambda p: map_coordinates(broad, [p[:, 1] / (5 * RES), p[:, 0] / (5 * RES)], order=1, mode="nearest")
    room = np.clip((size - 32) / 32, 0, 1)
    plan = _hub_plan(rng, S, land, size, d, tp) if hub else _course_plan(rng, S, land, size, inset, d, tp) if course else _pit_plan(rng, S, land, size, inset, d, tp, steps, funnel) if pit else _tube_plan(rng, S, land, size, inset, d, tp, deep)
    path, floor, k, main, passages, taken = plan.path, plan.floor, plan.k, plan.main, plan.passages, plan.taken
    width, depth, roof, m = plan.width, plan.depth, plan.roof, len(plan.path)
    sheer = plan.pit
    brow_at = sheer.mouth if sheer else k  # where on the path the roof begins

    g = np.arange(n, dtype=np.float32) * RES
    X, Y = np.meshgrid(g, g)
    # The course has doors barely wider than a roverling, which ragged walls would close.
    warp = [fbm(n, RES, rng, hurst=1.1, rms=(0.3 + 0.12 * d) * (0.35 if course else 1), max_wave=6.0) for _ in range(2)]
    rough = fbm(n, RES, rng, hurst=0.8, rms=0.03 + 0.04 * d, max_wave=6.0)
    crust = fbm(n, RES, rng, hurst=0.6, rms=0.13, max_wave=3.0)

    # A crater deep enough to reach the tube would have opened it, so there are none. The roof has sagged instead.
    over, _ = _along(path[k:], X, Y, warp, 2.5 * width)
    calm = np.clip(2.2 - over / (0.7 * width), 0, 1)
    wide = map_coordinates(broad, [Y / (5 * RES), X / (5 * RES)], order=1, mode="nearest")
    S = S + calm * (np.clip(S - wide, -0.5, 0.8) - (S - wide)) - rng.uniform(0.15, 0.5) * np.exp(-((over / (0.6 * width)) ** 2))

    F, C = np.full((n, n), np.inf), np.full((n, n), -np.inf)
    walls, share = np.zeros((n, n), np.float32), np.zeros((n, n), np.uint8)  # walls: 1 beside a wall, 0 in the middle
    ledge, phase = rng.uniform(0.0, 0.26), rng.uniform(0, 9)
    for p, first in zip(passages, [k - 0.5] + [0] * len(passages)):  # the main tube begins where the ramp ends
        dist, at = _along(p.path, X, Y, warp, 0.8 * p.width.max())
        here = np.nonzero(dist < 0.8 * p.width.max() - 1e-3)
        r, a = dist[here], at[here]
        take = lambda v: np.interp(a, np.arange(len(v)), v)
        half, s = take(p.width) / 2, a * STRIDE
        x = r / half
        # A flat floor with ripples left by the last lava, a ledge that marks an older level, and rubble along the walls.
        ripple = 0.012 * np.sin(2 * np.pi * (s - 1.6 * x * x * half / 3) / 0.9 + 5 * crust[here])
        old = ledge * (1 + np.sin(s / 7 + phase)) / 2 / (1 + np.exp(-(x - 0.7) * half / 0.2))
        fl = take(p.level) + ripple + old + np.clip(r - 0.75 * half, 0, None) * (0.4 + 0.15 * np.sin(s / 3 + phase))
        ce = take(p.level) + take(p.height) * np.sqrt(np.clip(1 - x**2.4, 0, 1)) + crust[here] * np.clip(1.4 - x, 0, 1)
        if p.steps:
            lift, vault = _barriers(p.steps, a)
            fl, ce = fl + lift, ce + vault
        ok = (x < 1) & (ce > fl + 0.05) & (a >= first)
        i = here[0][ok], here[1][ok]
        walls[i] = np.where(share[i] > 0, np.minimum(walls[i], x[ok]), x[ok])
        F[i], C[i] = np.minimum(F[i], fl[ok]), np.maximum(C[i], ce[ok])
        share[i] += 1
    for x, y, radius in plan.pillars:
        share[np.hypot(X + 0.8 * warp[0] - x, Y + 0.8 * warp[1] - y) < radius] = 0
    tube = share > 0
    # Where passages meet, their floors blend, since lava leaves no sharp steps.
    inner = tube.astype(np.float32)
    F = np.where(tube, F, 0.0)
    even = gaussian_filter(F, 8) / np.maximum(gaussian_filter(inner, 8), 1e-6)
    meet = np.clip(4 * gaussian_filter((share > 1).astype(np.float32), 10), 0, 1)
    F = np.where(tube, F + meet * (even - F) + rough, 0.0)

    for p, start, end, grade in plan.tilts:
        dist, at, off = _beside(p, X, Y, 4.0)
        fade = np.clip(np.minimum(at - start, end - at) * STRIDE / 1.5, 0, 1) * (dist < 3.9)
        F = np.where(tube, F + grade * np.clip(off, -2.5, 2.5) * fade, F)

    # Heaps of fallen roof. The ceiling is higher above each one, and at a skylight it is gone.
    rubble = np.zeros((n, n), np.float32)
    hole = np.zeros((n, n), bool)
    normal = np.gradient(gaussian_filter1d(path, 3, axis=0, mode="nearest"), axis=0)[:, ::-1] * [-1, 1]
    normal /= np.hypot(*normal.T)[:, None]
    spots = lambda first: int(rng.integers(min(brow_at + first, m - 6), m - 4))

    def around(c, wobble=1.0):
        return np.hypot(X + wobble * warp[0] - c[0], Y + wobble * warp[1] - c[1])

    for _ in range(rng.poisson((m - k) * STRIDE / 22 * (0.6 + 0.8 * d))):
        j = spots(8)
        r = around(path[j] + normal[j] * rng.choice([-1, 1]) * 0.42 * main.width[j], 1.5)
        s = rng.uniform(0.7, 1.3)
        F += rng.uniform(0.25, 0.4) * s * np.exp(-((r / s) ** 2) / 2)
        C += rng.uniform(0.3, 0.9) * np.exp(-((r / (1.2 * s)) ** 2) / 2)
        rubble = np.maximum(rubble, np.exp(-((r / (1.5 * s)) ** 2)))
    for x, y, tall, radius in plan.heaps:
        r = around((x, y), 1.2)
        F += tall * np.exp(-((r / radius) ** 2) / 2)
        rubble = np.maximum(rubble, np.exp(-((r / (1.3 * radius)) ** 2)))
    for p, start, end, clearance in plan.sags:
        dist, at = _along(p, X, Y, None, 3.0)
        low = (dist < 2.9) & (at > start) & (at < end)
        C = np.where(low & tube, np.minimum(C, F + clearance), C)
    n_skylights = (int(rng.random() < 0.85) + int(rng.random() < (size - 48) / 100)) if skylights else 0
    for _ in range(n_skylights):
        j = spots(24)
        r, R = around(path[j] + normal[j] * rng.uniform(-0.2, 0.2) * main.width[j]), rng.uniform(0.9, 1.5 + 0.8 * room)
        lip = np.minimum(1.0, 0.45 * roof)
        S = S - np.where(r > R, lip * np.exp(-(r - R) / 1.1), lip).astype(np.float32)
        hole |= (r < R) & tube
        s = R + rng.uniform(0.3, 0.7)
        F += 0.3 * s * np.exp(-((r / s) ** 2) / 2)
        rubble = np.maximum(rubble, 0.8 * np.exp(-((r / (1.3 * s)) ** 2)))

    if sheer:
        # The hole goes straight down through the roof. Its floor is that of the tube, under a heap of what fell in.
        (cx, cy), (turn, ratio), (hx, hy, tall, spread) = sheer.centre, sheer.stretch, sheer.mound
        # Rock breaks along smooth faces. Finer raggedness would stand out as fins, all the way down.
        x, y = X + 1.4 * gaussian_filter(warp[0], 6) - cx, Y + 1.4 * gaussian_filter(warp[1], 6) - cy
        r = np.hypot((x * np.cos(turn) + y * np.sin(turn)) / ratio**0.5, (y * np.cos(turn) - x * np.sin(turn)) * ratio**0.5)
        hole |= r < sheer.radius
        rim = np.clip(r - sheer.radius, 0, None)
        S = S + np.clip(2 - rim / 4, 0, 1) * (np.clip(S - wide, -0.25, 0.35) - (S - wide)) - sheer.funnel[0] * np.exp(-rim / sheer.funnel[1])
        side = distance_transform_edt(tube | hole) * RES  # to the nearest wall
        F = np.where(hole, floor[k] + 0.5 * np.clip(1.1 - side, 0, None) + rough, F)
        heap = np.hypot(X + warp[0] - hx, Y + warp[1] - hy) / spread
        F = F + tall * np.exp(-(heap**2) / 2)
        rubble = np.maximum(rubble, 0.7 * np.exp(-((heap / 1.4) ** 2)))
        ramp, tube = np.zeros_like(hole), tube & ~hole
        chance = np.where(hole, 0.12 + 0.5 * np.clip(1 - side / 1.5, 0, 1), 0.08 + 0.35 * np.clip(walls, 0, 1) ** 3) + 0.9 * rubble
        chance[np.hypot(X - sheer.landing[0], Y - sheer.landing[1]) < 1.7] = 0
    else:
        # The way in. Its walls have slumped, and the roof ends in a ragged brow where the tube goes underground.
        dist, at = _along(path[: k + 1], X, Y, warp, 6.0 + 2.2 * depth)
        take = lambda v: np.interp(at, np.arange(k + 1), v[: k + 1])
        H = np.maximum(wide - take(floor), 0.05)
        core = np.clip((dist - 0.25 * width) / 1.5, 0, 1)  # fine debris has filled in the middle of the ramp
        cut = take(floor) + _pit_wall(dist - 0.4 * take(main.width), H) + (0.25 + 0.6 * core) * rough
        fill = 1 - np.clip((dist - 0.3 * width) / 1.5, 0, 1)
        S = S + fill * np.clip(take(floor) + 0.25 * rough - S, 0, None)
        pit = (cut < S) & (dist < 5.9 + 2.2 * depth)
        S = np.where(pit, cut, S)
        beyond = tube & (at >= k - 0.5)  # past the end of the ramp, inside the tube
        S = np.where(pit & beyond & (S < C + 0.8), np.minimum(F, S), S)
        brow = pit & beyond & (S > F)
        hole |= pit & ~brow
        if not skylights and hole.any():
            from scipy.ndimage import label as cc_label
            lab, cnt = cc_label(hole)
            if cnt > 1:
                sizes = np.bincount(lab.ravel())
                sizes[0] = 0
                hole = lab == int(sizes.argmax())
        F = np.where(pit & ~brow, S, F)
        tube &= ~(pit & ~brow)
        foot = np.clip((dist - 0.35 * width) / 2, 0, 1) * np.clip((H - 1.5) / 3, 0, 1) * (cut < wide - 0.45 * H)
        chance = np.where(pit, 0.1 + 0.6 * foot, 0.08 + 0.35 * np.clip(walls, 0, 1) ** 3) + 0.9 * rubble
        ramp = pit

    inside = tube | hole
    solid = ~inside
    F = np.where(inside, F, S.min() - depth - 3).astype(np.float32)
    S = S.astype(np.float32)
    # Tube cells keep a real roof even where the surface dips.
    C = np.where(tube & ~hole, np.minimum(C, S - 0.6), F)
    rock_f = np.zeros_like(F)
    # Boulders lie along the walls and on the heaps. The middle of each passage stays open.
    for p, start, end, side in plan.lanes:
        dist, at, off = _beside(p, X, Y, 3.5)
        here = (dist < 3.4) & (at > start) & (at < end)
        hard = here & ((off * side > 0.4) if side else True)
        chance = np.where(hard, 0.45 + 0.45 * d, np.where(here, 0.0, chance))
    for p in taken:
        chance[_along(p, X, Y, None, 1.0)[0] < 0.9] = 0
    add_rocks(F, rock_f, RES, rng, (0.35 + 0.5 * d) * tp.rock_density_scale, dmax=1.0, chance=chance * inside)
    S = np.where(ramp & hole, F, S)
    C = np.where(tube & ~hole, np.maximum(C, F), F)

    # Inside solid rock, copy the nearest tube or pit edge, so interpolated walls stay vertical and rims meet the surface.
    near = distance_transform_edt(solid, return_distances=False, return_indices=True)
    F = np.where(solid, np.minimum(F[near[0], near[1]], S), F).astype(np.float32)
    C = np.where(solid, F, C).astype(np.float32)
    # Where a roof ends, carry it one cell on over the opening, or its edge would be drawn down to the floor.
    roofed = tube & ~hole
    far, near = distance_transform_edt(~roofed, return_indices=True)
    lip = hole & (far < 2.5)
    S, C = (np.where(lip, v[near[0], near[1]], v) for v in (S, C))

    inner = tube & ~hole & (C - F > 1.2)
    inner &= distance_transform_edt(hole | (tube & (C - F > 0.6))) * RES >= WALL_ROOM
    goals = np.stack(_safe_points(F, RES, rng, 512, max_slope=11, margin=3.0, clearance=0.4, mask=inner), 1).astype(np.float32)
    # Roverlings start inside the tube mouth, on the ramp, or deeper in, for training variety.
    i = rng.integers(k + int(0.45 * sheer.radius / STRIDE) if sheer else max(k - 8, 2), max(m - 6, k), 256)
    sp, nx = path[i], path[np.minimum(i + 2, m - 1)]
    yaw = np.arctan2(nx[:, 1] - sp[:, 1], nx[:, 0] - sp[:, 0]) + np.pi * (rng.random(256) < 0.3)
    prefix = "" if b.id == "moon" else f"{b.id}-"
    default_name = f"{prefix}skylight-cave-{seed}" if sheer else f"{prefix}cave-course-{seed}" if course else f"{prefix}deep-cave-{seed}" if deep else f"{prefix}hub-cave-{seed}" if hub else f"{prefix}{'cave' if ground == 'surface' else 'polar-cave'}-{seed}"
    place = dict(lat=MARE[0], lon=MARE[1]) if sheer and b.id == "moon" else {}
    return replace(base, S=S, F=F, C=C, hole=hole.astype(np.float32), rock=np.where(inside, rock_f, rock_s).astype(np.float32),
                   spawn=np.stack([sp[:, 0], sp[:, 1], yaw], 1).astype(np.float32), goals=goals,
                   name=name or default_name, body_id=b.id, marks=plan.marks,
                   centerline=np.concatenate([path, floor[:, None]], 1).astype(np.float32),
                   landing=np.asarray(sheer.landing, np.float32) if sheer else None, **place)


# --------------------------------------------------------------------------- NASA LOLA


def load_lola(site="Site01"):
    """Return (heights, x0, y0, pixel) for a 5 m south pole map, downloading it once."""
    import tifffile

    path = DATA / "lola" / f"{site}.tif"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(LOLA_URL.format(s=site), tmp)
        tmp.rename(path)
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        z = page.asarray().astype(np.float32)
        tie, scale = page.tags["ModelTiepointTag"].value, page.tags["ModelPixelScaleTag"].value
    return z[::-1].copy(), tie[3], tie[4] - scale[1] * z.shape[0], scale[0]


def polar_latlon(x, y):
    """South polar stereographic metres to latitude and longitude in degrees."""
    return np.degrees(2 * np.arctan(np.hypot(x, y) / (2 * MOON_R))) - 90, np.degrees(np.arctan2(x, y))


def far_horizon(z, px, py, pixel, eye=1.0, near=40.0):
    """Skyline angle in every direction from the full map, with lunar curvature."""
    az = np.radians(np.arange(N_HORIZON))
    r = near * (1.035 ** np.arange(180))
    r = r[r < 15e3]
    X, Y = px + r[None] * np.cos(az)[:, None] / pixel, py + r[None] * np.sin(az)[:, None] / pixel
    h = map_coordinates(z, [Y, X], order=1, mode="constant", cval=np.nan)
    h0 = map_coordinates(z, [[py], [px]], order=1)[0] + eye
    ang = np.arctan2(h - h0 - r[None] ** 2 / (2 * MOON_R), r[None])
    return np.nan_to_num(np.nanmax(ang, axis=1), nan=0.0).astype(np.float32)


def lola_world(site="Site01", cx=None, cy=None, n=512, seed=0, difficulty=0.4, name=None, body=None) -> World:
    """A patch of real terrain. LOLA gives the 5 m shape; finer detail is generated.

    cx, cy are pixel coordinates in the map. If omitted, a random gentle patch is used.
    """
    from .bodies import resolve_body

    celestial = resolve_body(body)
    rng = np.random.default_rng(seed + 31_000)
    z, x0, y0, pixel = load_lola(site)
    m = int(np.ceil(n * RES / pixel)) + 4
    if cx is None:
        sl = gaussian_filter(slope_deg(z, pixel), m / 3)
        ok = np.zeros_like(sl, bool)
        b = 200
        ok[b:-b, b:-b] = sl[b:-b, b:-b] < 9
        ys, xs = np.nonzero(ok)
        i = rng.integers(len(xs))
        cx, cy = int(xs[i]), int(ys[i])
    size = n * RES
    g = (np.arange(n) * RES - size / 2) / pixel
    Y, X = np.meshgrid(cy + g, cx + g, indexing="ij")
    S = map_coordinates(z, [Y, X], order=3).astype(np.float32)
    S -= S.mean()
    d = float(np.clip(difficulty, 0, 1))
    S += fbm(n, RES, rng, hurst=0.95, rms=0.02 + 0.08 * d, max_wave=2 * pixel)
    craters = add_craters(S, RES, rng, 0.006 + 0.074 * d, dmax=pixel * 1.5)
    rock = np.zeros_like(S)
    add_rocks(S, rock, RES, rng, 0.01 + 0.06 * d, craters=craters)
    lat, lon = polar_latlon(x0 + (cx + 0.5) * pixel, y0 + (cy + 0.5) * pixel)
    # In this projection local north points away from the pole, along (sin lon, cos lon).
    return _on_surface(S, rock, rng, name or f"{site}-{cx}-{cy}", max_slope=14, lat=float(lat), lon=float(lon),
                       grid_rot=float(-np.radians(lon)), horizon=far_horizon(z, cx, cy, pixel), body_id=celestial.id)


KINDS = ("surface", "cave", "lola", "lola-cave", "deep-cave", "hub-cave", "cave-course", "skylight-cave")


def make_world(kind="surface", seed=0, difficulty=0.5, n=512, body=None, **kw) -> World:
    """kind is surface, cave, lola (real south pole ground), lola-cave, deep-cave (large single-opening sealed tube),
    hub-cave (one long tunnel down to a great hall with four ways on), cave-course (a compact obstacle course for training), or
    skylight-cave (a deep tube under a sheer collapse pit, with no way to drive in)."""
    if kind == "surface":
        return surface_world(seed, n, difficulty, body=body, **kw)
    if kind == "lola":
        return lola_world(seed=seed, n=n, difficulty=difficulty, body=body, **kw)
    if kind in ("cave", "lola-cave", "deep-cave", "hub-cave", "cave-course", "skylight-cave"):
        if kind == "skylight-cave":
            kw.update(skylights=False, pit=True)
        if kind == "cave-course":
            kw.update(skylights=False, course=True)
        if kind == "hub-cave":
            kw.update(skylights=False, hub=True)
        if kind == "deep-cave":
            kw.setdefault("skylights", False)
            kw.setdefault("deep", True)
        return cave_world(seed, n, difficulty, ground="lola" if kind == "lola-cave" else "surface", body=body, **kw)
    raise ValueError(f"unknown terrain kind {kind!r}: use {', '.join(KINDS)}")
