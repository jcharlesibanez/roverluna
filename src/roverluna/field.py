"""Terrain on the GPU: height queries, ray marching, sunlight and lidar (NVIDIA Warp)."""

from __future__ import annotations

import numpy as np
import warp as wp
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter

from .sun import SUN_ANGULAR_RADIUS
from .terrain import N_HORIZON, World
from .thermal import ALBEDO

FAR = 1.0e6
TILE = 16  # cells per coarse tile


wp.init()
wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class Terrain:
    # Per cell: surface, floor, ceiling, and rock + 2 * hole.
    cells: wp.array3d(dtype=wp.vec4)
    # Highest surface point in each tile and its neighbours: rays above this can take long steps.
    coarse: wp.array3d(dtype=wp.float32)
    horizon: wp.array2d(dtype=wp.float32)
    ztop: wp.array(dtype=wp.float32)
    # For maps with a sheer pit: metres from the edge of the opening, negative inside it.
    edge: wp.array3d(dtype=wp.float32)
    sheer: wp.array(dtype=wp.int32)
    n: wp.int32
    res: wp.float32


def upload(worlds: list[World], device=None) -> Terrain:
    shapes = {w.S.shape for w in worlds}
    if len(shapes) != 1:
        raise ValueError(f"all worlds in a batch must have the same size, got {shapes}")
    t = Terrain()
    a = np.stack([np.stack([w.S, w.F, w.C, w.rock + 2.0 * w.hole], -1) for w in worlds]).astype(np.float32)
    t.cells = wp.array(a, dtype=wp.vec4, device=device)
    n = worlds[0].S.shape[0]
    if n % TILE:
        raise ValueError(f"map size must be a multiple of {TILE} cells, got {n}")
    tiles = np.stack([maximum_filter(w.S.reshape(n // TILE, TILE, n // TILE, TILE).max((1, 3)), 3) for w in worlds])
    t.coarse = wp.array(tiles.astype(np.float32), dtype=wp.float32, device=device)
    t.horizon = wp.array(np.stack([w.horizon for w in worlds]), dtype=wp.float32, device=device)
    t.ztop = wp.array([float(w.S.max()) for w in worlds], dtype=wp.float32, device=device)
    sheer = [w.landing is not None for w in worlds]
    edge = np.stack([_edge(w) if s else np.zeros((n, n) if any(sheer) else (1, 1), np.float32) for w, s in zip(worlds, sheer)])
    t.edge = wp.array(edge, dtype=wp.float32, device=device)
    t.sheer = wp.array(np.array(sheer, np.int32), dtype=wp.int32, device=device)
    t.n, t.res = worlds[0].S.shape[0], worlds[0].res
    return t


def _edge(w: World):
    hole = w.hole > 0.5
    return gaussian_filter((distance_transform_edt(~hole) - distance_transform_edt(hole)) * w.res, 0.7).astype(np.float32)


@wp.func
def cell(t: Terrain, m: int, x: float, y: float) -> wp.vec4:
    """Bilinear heights, with the rock and hole code from the nearest cell."""
    gx = wp.clamp(x / t.res, 0.0, float(t.n) - 1.001)
    gy = wp.clamp(y / t.res, 0.0, float(t.n) - 1.001)
    ix, iy = int(gx), int(gy)
    fx, fy = gx - float(ix), gy - float(iy)
    a = t.cells[m, iy, ix] * (1.0 - fx) + t.cells[m, iy, ix + 1] * fx
    b = t.cells[m, iy + 1, ix] * (1.0 - fx) + t.cells[m, iy + 1, ix + 1] * fx
    r = a * (1.0 - fy) + b * fy
    near = t.cells[m, iy + int(fy + 0.5), ix + int(fx + 0.5)]
    return wp.vec4(r[0], r[1], r[2], near[3])


@wp.func
def layer(c: wp.vec4, z: float) -> int:
    """0: above the surface. 1: under a roof. 2: in an open pit."""
    if c[3] >= 1.5:
        return 2
    if z < 0.5 * (c[0] + c[2]):
        return 1
    return 0


@wp.func
def ground(t: Terrain, m: int, p: wp.vec3) -> wp.vec3:
    """Floor height, roof height, and rock fraction seen from point p."""
    c = cell(t, m, p[0], p[1])
    k = layer(c, p[2])
    if k == 0:
        return wp.vec3(c[0], FAR, c[3])
    if k == 1:
        return wp.vec3(c[1], c[2], c[3])
    return wp.vec3(c[1], FAR, c[3] - 2.0)


@wp.func
def floor_normal(t: Terrain, m: int, p: wp.vec3) -> wp.vec3:
    e = t.res * 0.5
    dx = ground(t, m, p + wp.vec3(e, 0.0, 0.0))[0] - ground(t, m, p - wp.vec3(e, 0.0, 0.0))[0]
    dy = ground(t, m, p + wp.vec3(0.0, e, 0.0))[0] - ground(t, m, p - wp.vec3(0.0, e, 0.0))[0]
    return wp.normalize(wp.vec3(-dx, -dy, 2.0 * e))


@wp.func
def pit_edge(t: Terrain, m: int, p: wp.vec3) -> wp.vec3:
    """Direction in the plane towards the opening of a sheer pit (x, y), and the distance to its edge, negative inside."""
    gx = wp.clamp(p[0] / t.res, 0.0, float(t.n) - 1.001)
    gy = wp.clamp(p[1] / t.res, 0.0, float(t.n) - 1.001)
    ix, iy = int(gx), int(gy)
    fx, fy = gx - float(ix), gy - float(iy)
    a, b = t.edge[m, iy, ix], t.edge[m, iy, ix + 1]
    c, d = t.edge[m, iy + 1, ix], t.edge[m, iy + 1, ix + 1]
    dx = (b - a) * (1.0 - fy) + (d - c) * fy
    dy = (c - a) * (1.0 - fx) + (d - b) * fx
    s = wp.max(wp.sqrt(dx * dx + dy * dy), 1.0e-6)
    return wp.vec3(-dx / s, -dy / s, (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy)


@wp.func
def pit_wall(t: Terrain, m: int, p: wp.vec3) -> wp.vec4:
    """How a point that has sunk into the wall of a sheer pit gets out: the direction (x, y, 0) and the distance.

    Heights alone can only push things up or down, which is wrong part way down a cliff. The distance is 0 where the
    point is not in rock, or where up or down is the shorter way out.
    """
    none = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if t.sheer[m] == 0:
        return none
    c = cell(t, m, p[0], p[1])
    if c[3] >= 1.5 or p[2] >= c[0] or p[2] <= c[1]:
        return none
    out = pit_edge(t, m, p)
    depth = wp.max(out[2], 1.0e-3)
    if depth > 1.0 or depth > c[0] - p[2]:
        return none
    if c[2] - c[1] > 0.05 and depth > p[2] - c[2]:  # under a roof, or only just into it
        return none
    return wp.vec4(out[0], out[1], 0.0, depth)


@wp.func
def surface_normal(t: Terrain, m: int, p: wp.vec3) -> wp.vec3:
    """Normal at a hit point, for either the floor or the roof."""
    g = ground(t, m, p)
    if t.sheer[m] != 0 and g[1] >= FAR and p[2] - g[0] > 0.15:
        out = pit_edge(t, m, p)
        if wp.abs(out[2]) < 0.25 and cell(t, m, p[0], p[1])[0] - p[2] > 0.05:
            return wp.vec3(out[0], out[1], 0.0)
    if g[1] - p[2] < p[2] - g[0]:
        e = t.res * 0.5
        dx = ground(t, m, p + wp.vec3(e, 0.0, 0.0))[1] - ground(t, m, p - wp.vec3(e, 0.0, 0.0))[1]
        dy = ground(t, m, p + wp.vec3(0.0, e, 0.0))[1] - ground(t, m, p - wp.vec3(0.0, e, 0.0))[1]
        return wp.normalize(wp.vec3(wp.clamp(dx, -1.0, 1.0), wp.clamp(dy, -1.0, 1.0), -2.0 * e))
    return floor_normal(t, m, p)


@wp.func
def gap(t: Terrain, m: int, p: wp.vec3) -> float:
    """Vertical distance to the nearest solid. Negative inside rock."""
    g = ground(t, m, p)
    return wp.min(p[2] - g[0], g[1] - p[2])


@wp.func
def march(t: Terrain, m: int, o: wp.vec3, d: wp.vec3, tmax: float) -> float:
    """Distance to the first solid along a ray, or -1 if it reaches open space."""
    s = float(0.0)
    prev = float(0.0)
    size = float(t.n) * t.res
    for _ in range(420):
        p = o + d * s
        if (p[2] > t.ztop[m] and d[2] >= 0.0) or s > tmax:
            return -1.0
        if p[0] < 0.0 or p[1] < 0.0 or p[0] > size or p[1] > size:
            return -1.0
        h = gap(t, m, p)
        if h < 0.0:
            lo = float(prev)
            hi = float(s)
            for _k in range(7):
                mid = 0.5 * (lo + hi)
                if gap(t, m, o + d * mid) < 0.0:
                    hi = mid
                else:
                    lo = mid
            return lo
        prev = s
        top = t.coarse[m, wp.min(int(p[1] / t.res) / int(TILE), t.n / int(TILE) - 1), wp.min(int(p[0] / t.res) / int(TILE), t.n / int(TILE) - 1)]
        if p[2] > top:
            # Clear of everything nearby, so skip ahead by up to one tile.
            s = s + wp.max(wp.min(p[2] - top, 1.0) * 1.4, 0.15)
        else:
            s = s + wp.clamp(0.55 * h, 0.03 + 0.003 * s, 0.13)
    return -1.0


@wp.func
def above_skyline(t: Terrain, m: int, d: wp.vec3) -> bool:
    az = wp.degrees(wp.atan2(d[1], d[0]))
    i = int(az + 360.0) % 360
    return wp.asin(wp.clamp(d[2], -1.0, 1.0)) > t.horizon[m, i]


@wp.func
def sun_visible(t: Terrain, m: int, p: wp.vec3, sun: wp.vec3, rays: int) -> float:
    """Fraction of the solar disc visible from p, using rays spread across its height."""
    total = float(0.0)
    r = float(SUN_ANGULAR_RADIUS)
    for i in range(rays):
        d = sun
        if rays > 1:
            u = 2.0 * (float(i) + 0.5) / float(rays) - 1.0
            d = wp.normalize(sun + wp.vec3(0.0, 0.0, r * u))
        if above_skyline(t, m, d) and march(t, m, p, d, 200.0) < 0.0:
            total += 1.0
    return total / float(rays)


@wp.func
def hemisphere(n: wp.vec3, u: float, v: float) -> wp.vec3:
    """Cosine-weighted direction about n."""
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.7:
        a = wp.vec3(0.0, 1.0, 0.0)
    x = wp.normalize(wp.cross(a, n))
    y = wp.cross(n, x)
    r, phi = wp.sqrt(u), 6.2831853 * v
    return wp.normalize(x * (r * wp.cos(phi)) + y * (r * wp.sin(phi)) + n * wp.sqrt(wp.max(0.0, 1.0 - u)))


@wp.func
def body_occluded(p: wp.vec3, d: wp.vec3, bodies: wp.array2d(dtype=wp.vec4), e: int, nrob: int, skip: int) -> bool:
    """True if ray (p, d) hits another robot's bounding sphere."""
    for j in range(nrob):
        if j == skip:
            continue
        b = bodies[e, j]
        if b[3] <= 0.0:
            continue
        oc = p - wp.vec3(b[0], b[1], b[2])
        bb = wp.dot(oc, d)
        disc = bb * bb - (wp.dot(oc, oc) - b[3] * b[3])
        if disc > 0.0 and (-bb - wp.sqrt(disc) > 0.02 or -bb + wp.sqrt(disc) > 0.02):
            return True
    return False


@wp.kernel
def light_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), pos: wp.array2d(dtype=wp.vec3), nrm: wp.array2d(dtype=wp.vec3),
                 sun: wp.array(dtype=wp.vec3), flux: wp.array(dtype=wp.float32), bounce_rays: int, seed: int,
                 bodies: wp.array2d(dtype=wp.vec4), nrob: int, owner: wp.array(dtype=wp.int32), albedo: float,
                 direct: wp.array2d(dtype=wp.float32), diffuse: wp.array2d(dtype=wp.float32)):
    """Direct sunlight, and sunlight reflected once off the ground (W/m^2), on small flat plates."""
    e, i = wp.tid()
    m = map_id[e]
    p, n, s = pos[e, i], nrm[e, i], sun[e]
    c = wp.dot(n, s)
    direct[e, i] = 0.0
    if c > 0.0:
        skip = owner[i] if nrob > 0 else -1
        if nrob == 0 or not body_occluded(p, s, bodies, e, nrob, skip):
            direct[e, i] = flux[e] * c * sun_visible(t, m, p, s, 4)
    rng = wp.rand_init(seed, e * 131 + i)
    acc = float(0.0)
    for _k in range(bounce_rays):
        d = hemisphere(n, wp.randf(rng), wp.randf(rng))
        h = march(t, m, p, d, 40.0)
        if h > 0.0:
            q = p + d * h
            qn = surface_normal(t, m, q)
            cs = wp.dot(qn, s)
            if cs > 0.0:
                acc += cs * sun_visible(t, m, q + qn * 0.03, s, 1)
    if bounce_rays > 0:
        diffuse[e, i] = flux[e] * albedo * acc / float(bounce_rays)


@wp.kernel
def lidar_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), pos: wp.array2d(dtype=wp.vec3), rot: wp.array2d(dtype=wp.quat),
                 dirs: wp.array(dtype=wp.vec3), max_range: float, bodies: wp.array2d(dtype=wp.vec4), nrob: int,
                 out: wp.array3d(dtype=wp.float32)):
    """Range along each beam. Misses return max_range. Other robots appear as spheres."""
    e, r, k = wp.tid()
    o = pos[e, r]
    d = wp.quat_rotate(rot[e, r], dirs[k])
    h = march(t, map_id[e], o, d, max_range)
    if h < 0.0:
        h = max_range
    for j in range(nrob):
        if j != r:
            b = bodies[e, j]
            oc = o - wp.vec3(b[0], b[1], b[2])
            bb = wp.dot(oc, d)
            disc = bb * bb - (wp.dot(oc, oc) - b[3] * b[3])
            if disc > 0.0:
                s = -bb - wp.sqrt(disc)
                if s > 0.0 and s < h:
                    h = s
    out[e, r, k] = wp.min(h, max_range)


@wp.kernel
def los_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), ant: wp.array2d(dtype=wp.vec3), out: wp.array3d(dtype=wp.float32)):
    """Metres of rock between two antennas, for the radio model."""
    e, i, j = wp.tid()
    if i == j:
        out[e, i, j] = 0.0
        return
    a, b = ant[e, i], ant[e, j]
    L = wp.length(b - a)
    steps = 96
    inside = int(0)
    for k in range(steps):
        p = a + (b - a) * ((float(k) + 0.5) / float(steps))
        if gap(t, map_id[e], p) < 0.0:
            inside += 1
    out[e, i, j] = L * float(inside) / float(steps)


@wp.kernel
def ground_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), p: wp.array2d(dtype=wp.vec3), out: wp.array2d(dtype=wp.vec3)):
    e, i = wp.tid()
    out[e, i] = ground(t, map_id[e], p[e, i])
