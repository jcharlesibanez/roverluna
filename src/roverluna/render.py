"""A physically based camera, ray traced on the GPU.

Light comes from the Sun, sunlight reflected off the ground, and headlamps. The sky is black. Regolith
uses the Lunar-Lambert reflectance (McEwen 1991), which is why the full Moon looks flat, not shaded.
"""

from __future__ import annotations

import mujoco
import numpy as np
import warp as wp

from . import field
from .field import Terrain, cell, ground, hemisphere, march, sun_visible, surface_normal
from .robots import Scene

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
SPHERE, CAPSULE, CYLINDER, BOX = 0, 1, 2, 3
_TYPES = {mujoco.mjtGeom.mjGEOM_SPHERE: SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE: CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER: CYLINDER, mujoco.mjtGeom.mjGEOM_BOX: BOX}


@wp.struct
class Bodies:
    kind: wp.array(dtype=wp.int32)
    size: wp.array(dtype=wp.vec3)
    pos: wp.array(dtype=wp.vec3)
    rot: wp.array(dtype=wp.quat)
    color: wp.array(dtype=wp.vec4)  # rgb and glow
    start: wp.array(dtype=wp.int32)  # geoms of robot r are start[r] to start[r + 1]
    ball: wp.array(dtype=wp.vec4)  # bounding sphere per robot
    lamp_pos: wp.array(dtype=wp.vec3)
    lamp_dir: wp.array(dtype=wp.vec3)
    lamp_cd: wp.array(dtype=wp.float32)
    n: wp.int32


@wp.func
def hit_box(o: wp.vec3, d: wp.vec3, h: wp.vec3) -> wp.vec4:
    tn, tf, ax = float(-1.0e9), float(1.0e9), int(0)
    for i in range(3):
        if wp.abs(d[i]) < 1.0e-9:
            if wp.abs(o[i]) > h[i]:
                return wp.vec4(-1.0, 0.0, 0.0, 0.0)
        else:
            a = (-h[i] - o[i]) / d[i]
            b = (h[i] - o[i]) / d[i]
            lo, hi = wp.min(a, b), wp.max(a, b)
            if lo > tn:
                tn = lo
                ax = i
            tf = wp.min(tf, hi)
    if tn > tf or tn < 1.0e-4:
        return wp.vec4(-1.0, 0.0, 0.0, 0.0)
    n = wp.vec3(0.0, 0.0, 0.0)
    n[ax] = -wp.sign(d[ax])
    return wp.vec4(tn, n[0], n[1], n[2])


@wp.func
def hit_round(o: wp.vec3, d: wp.vec3, r: float, h: float, caps: int) -> wp.vec4:
    """Cylinder (caps = 0) or capsule (caps = 1) along z with half length h."""
    miss = wp.vec4(-1.0, 0.0, 0.0, 0.0)
    best = float(1.0e9)
    n = wp.vec3(0.0, 0.0, 0.0)
    a = d[0] * d[0] + d[1] * d[1]
    if a > 1.0e-9:
        b = o[0] * d[0] + o[1] * d[1]
        c = o[0] * o[0] + o[1] * o[1] - r * r
        q = b * b - a * c
        if q > 0.0:
            t = (-b - wp.sqrt(q)) / a
            z = o[2] + t * d[2]
            if t > 1.0e-4 and wp.abs(z) <= h:
                best = t
                n = wp.vec3((o[0] + t * d[0]) / r, (o[1] + t * d[1]) / r, 0.0)
    for k in range(2):
        s = 2.0 * float(k) - 1.0
        if caps == 1:
            oc = o - wp.vec3(0.0, 0.0, s * h)
            b = wp.dot(oc, d)
            q = b * b - wp.dot(oc, oc) + r * r
            if q > 0.0:
                t = -b - wp.sqrt(q)
                if t > 1.0e-4 and t < best:
                    best = t
                    n = (oc + d * t) / r
        elif wp.abs(d[2]) > 1.0e-9:
            t = (s * h - o[2]) / d[2]
            x, y = o[0] + t * d[0], o[1] + t * d[1]
            if t > 1.0e-4 and t < best and x * x + y * y < r * r:
                best = t
                n = wp.vec3(0.0, 0.0, s)
    if best > 1.0e8:
        return miss
    return wp.vec4(best, n[0], n[1], n[2])


@wp.func
def hit_robots(b: Bodies, o: wp.vec3, d: wp.vec3, tmax: float, any_hit: int) -> wp.vec2:
    """Nearest robot part along a ray, as (distance, geom index), or -1."""
    best = float(tmax)
    who = int(-1)
    for r in range(b.n):
        s = b.ball[r]
        oc = o - wp.vec3(s[0], s[1], s[2])
        p = wp.dot(oc, d)
        c = wp.dot(oc, oc) - s[3] * s[3]
        if c > 0.0 and (p > 0.0 or p * p < c):
            continue
        for g in range(b.start[r], b.start[r + 1]):
            q = b.rot[g]
            lo = wp.quat_rotate_inv(q, o - b.pos[g])
            ld = wp.quat_rotate_inv(q, d)
            sz = b.size[g]
            k = b.kind[g]
            if k == int(BOX):
                h = hit_box(lo, ld, sz)
            else:
                h = hit_round(lo, ld, sz[0], sz[1], int(k == int(CAPSULE)))
            if h[0] > 0.0 and h[0] < best:
                best = h[0]
                who = g
                if any_hit == 1:
                    return wp.vec2(best, float(g))
    return wp.vec2(best, float(who))


@wp.func
def geom_normal(b: Bodies, g: int, o: wp.vec3, d: wp.vec3) -> wp.vec3:
    q = b.rot[g]
    lo, ld = wp.quat_rotate_inv(q, o - b.pos[g]), wp.quat_rotate_inv(q, d)
    if b.kind[g] == int(BOX):
        h = hit_box(lo, ld, b.size[g])
    else:
        h = hit_round(lo, ld, b.size[g][0], b.size[g][1], int(b.kind[g] == int(CAPSULE)))
    return wp.quat_rotate(q, wp.vec3(h[1], h[2], h[3]))


@wp.func
def reflect_regolith(mu0: float, mu: float, cos_phase: float) -> float:
    """Lunar-Lambert brightness relative to a white Lambert surface."""
    phase = wp.degrees(wp.acos(wp.clamp(cos_phase, -1.0, 1.0)))
    L = wp.clamp(1.0 - 0.019 * phase + 0.000242 * phase * phase - 0.00000146 * phase * phase * phase, 0.0, 1.0)
    surge = 1.0 + 0.5 * wp.exp(-phase / 6.0)
    return surge * (2.0 * L * mu0 / wp.max(mu0 + mu, 1.0e-3) + (1.0 - L) * mu0)


@wp.func
def shade(t: Terrain, b: Bodies, m: int, p: wp.vec3, n: wp.vec3, view: wp.vec3, regolith: int, sun: wp.vec3, flux: float, rng: wp.uint32, soft: int) -> float:
    """Light leaving p toward the camera for a surface of albedo 1, from the Sun and the lamps."""
    out = float(0.0)
    q = p + n * 0.012
    mu = wp.max(wp.dot(n, view), 0.0)
    c = wp.dot(n, sun)
    if c > 0.0:
        vis = sun_visible(t, m, q, sun, soft)
        if vis > 0.0 and hit_robots(b, q, sun, 60.0, 1)[1] >= 0.0:
            vis = 0.0
        if regolith == 1:
            out += flux * vis * reflect_regolith(c, mu, wp.dot(view, sun)) / 3.14159
        else:
            out += flux * vis * c / 3.14159
    for i in range(b.n):
        if b.lamp_cd[i] <= 0.0:
            continue
        v = b.lamp_pos[i] - q
        r = wp.length(v)
        if r > 45.0 or r < 0.02:
            continue
        l = v / r
        cone = wp.dot(-l, b.lamp_dir[i])
        cl = wp.dot(n, l)
        if cl <= 0.0 or cone < 0.55:
            continue
        beam = wp.smoothstep(0.55, 0.92, cone)
        if march(t, m, q, l, r - 0.03) > 0.0 or hit_robots(b, q, l, r - 0.03, 1)[1] >= 0.0:
            continue
        g = cl
        if regolith == 1:
            g = reflect_regolith(cl, mu, wp.dot(view, l))
        out += b.lamp_cd[i] * beam * g / (r * r * 3.14159)
    return out


@wp.func
def enter(t: Terrain, o: wp.vec3, d: wp.vec3) -> float:
    """How far along a ray the map begins, so that a camera can look at it from outside."""
    size = float(t.n) * t.res
    near = float(0.0)
    for i in range(2):
        if wp.abs(d[i]) > 1.0e-6:
            if o[i] < 0.0 and d[i] > 0.0:
                near = wp.max(near, (1.0e-3 - o[i]) / d[i])
            if o[i] > size and d[i] < 0.0:
                near = wp.max(near, (size - 1.0e-3 - o[i]) / d[i])
    return near


@wp.kernel
def camera_kernel(t: Terrain, b: Bodies, m: int, eye: wp.vec3, right: wp.vec3, up: wp.vec3, fwd: wp.vec3, w: int, h: int, tanf: float,
                  sun: wp.vec3, flux: float, albedo: float, surface_rgb: wp.vec3, rock_rgb: wp.vec3, sky_rgb: wp.vec3,
                  sky_ambient: float, haze_density: float, regolith_brdf: int, spp: int, seed: int,
                  out: wp.array2d(dtype=wp.vec3), depth: wp.array2d(dtype=wp.float32),
                  tint: wp.array2d(dtype=wp.vec3), bounce: wp.array2d(dtype=wp.float32)):
    """Direct light goes to `out`. Reflected light is noisy, so it goes to `bounce`, to be smoothed and multiplied by `tint`."""
    y, x = wp.tid()
    rng = wp.rand_init(seed, y * w + x)
    total = wp.vec3(0.0, 0.0, 0.0)
    tints = wp.vec3(0.0, 0.0, 0.0)
    soft = float(0.0)
    has_sky = (sky_rgb[0] + sky_rgb[1] + sky_rgb[2]) > 0.0
    sky_scale = flux * 0.045 * wp.max(sun[2] + 0.15, 0.05)
    for _s in range(spp):
        u = (2.0 * (float(x) + wp.randf(rng)) / float(w) - 1.0) * tanf * float(w) / float(h)
        v = (1.0 - 2.0 * (float(y) + wp.randf(rng)) / float(h)) * tanf
        d = wp.normalize(fwd + right * u + up * v)
        near = enter(t, eye, d)
        th = march(t, m, eye + d * near, d, 260.0)
        if th >= 0.0:
            th += near
        tm = th
        if tm < 0.0:
            tm = 1.0e6
        hr = hit_robots(b, eye, d, tm, 0)
        if _s == 0:
            depth[y, x] = wp.min(hr[0], 1.0e6)
        color = wp.vec3(0.0, 0.0, 0.0)
        reg = int(0)
        hit_d = float(0.0)
        if hr[1] >= 0.0:
            g = int(hr[1])
            hit_d = hr[0]
            p = eye + d * hit_d
            n = geom_normal(b, g, eye, d)
            col = b.color[g]
            if col[3] > 0.0:
                total += wp.vec3(col[0], col[1], col[2]) * col[3]
                continue
            color = wp.vec3(col[0], col[1], col[2])
        elif th > 0.0:
            reg = regolith_brdf
            hit_d = th
            p = eye + d * th
            n = surface_normal(t, m, p)
            # Grains and small stones that the height map cannot hold.
            st = wp.rand_init(17)
            f1 = wp.noise(st, p * 9.0)
            f2 = wp.noise(st, p * 31.0)
            fade = wp.exp(-th / 14.0)
            bump = wp.vec3(wp.noise(st, p * 22.0 + wp.vec3(9.0, 0.0, 0.0)), wp.noise(st, p * 22.0 + wp.vec3(0.0, 7.0, 0.0)), 0.0)
            n = wp.normalize(n + bump * (0.28 * fade))
            tone = albedo * (1.0 + 0.16 * f1 + 0.22 * f2 * fade)
            rock = ground(t, m, p)[2]
            if t.sheer[m] != 0 and wp.abs(n[2]) < 0.35 and cell(t, m, p[0], p[1])[3] >= 1.5:
                # The wall of a pit shows the lava flows that it cuts through.
                rock = 1.0
                tone *= 1.0 + 0.5 * wp.noise(st, wp.vec3(p[0] * 0.12, p[1] * 0.12, p[2] * 1.3)) + 0.3 * wp.noise(st, wp.vec3(p[0] * 0.5, p[1] * 0.5, p[2] * 5.0))
            if rock > 0.5:
                color = wp.vec3(tone * rock_rgb[0], tone * rock_rgb[1], tone * rock_rgb[2])
            else:
                color = wp.vec3(tone * surface_rgb[0], tone * surface_rgb[1], tone * surface_rgb[2])
        else:
            if has_sky:
                grad = 1.0 - 0.35 * wp.clamp(d[2], 0.0, 1.0)
                total += sky_rgb * (sky_scale * grad)
            continue
        light = shade(t, b, m, p, n, -d, reg, sun, flux, rng, 2)
        # One bounce of reflected light.
        bd = hemisphere(n, wp.randf(rng), wp.randf(rng))
        bh = march(t, m, p + n * 0.012, bd, 50.0)
        if bh > 0.0:
            bp = p + n * 0.012 + bd * bh
            bn = surface_normal(t, m, bp)
            soft += albedo * shade(t, b, m, bp, bn, -bd, 0, sun, flux, rng, 1)
        sample = color * light
        if (sky_ambient > 0.0 or haze_density > 0.0) and ground(t, m, p)[1] > 1.0e5:
            if sky_ambient > 0.0:
                up_f = wp.clamp(0.5 * (1.0 + n[2]), 0.0, 1.0)
                sample += wp.cw_mul(color, sky_rgb) * (sky_ambient * up_f)
            if haze_density > 0.0 and has_sky:
                fog = 1.0 - wp.exp(-haze_density * hit_d)
                haze_col = sky_rgb * (sky_scale * 0.9)
                sample = sample * (1.0 - fog) + haze_col * fog
        total += sample
        tints += color
    out[y, x] = total / float(spp)
    tint[y, x] = tints / float(spp)
    bounce[y, x] = soft / float(spp)


@wp.kernel
def smooth_kernel(src: wp.array2d(dtype=wp.float32), depth: wp.array2d(dtype=wp.float32), step: int, dst: wp.array2d(dtype=wp.float32)):
    """One pass of an edge-aware blur (a-trous wavelet) that does not mix near and far surfaces."""
    y, x = wp.tid()
    h, w = src.shape[0], src.shape[1]
    d0 = depth[y, x]
    total, weight = float(0.0), float(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            v = wp.clamp(y + j * step, 0, h - 1)
            u = wp.clamp(x + i * step, 0, w - 1)
            k = wp.exp(-0.5 * float(i * i + j * j)) * wp.exp(-wp.abs(depth[v, u] - d0) / (0.04 * d0 * float(step) + 1.0e-3))
            # Weighting down very bright samples removes sparkles.
            k = k / (1.0 + src[v, u])
            total += k * src[v, u]
            weight += k
    dst[y, x] = total / wp.max(weight, 1.0e-9)


@wp.kernel
def compose_kernel(out: wp.array2d(dtype=wp.vec3), tint: wp.array2d(dtype=wp.vec3), bounce: wp.array2d(dtype=wp.float32)):
    y, x = wp.tid()
    out[y, x] = out[y, x] + tint[y, x] * bounce[y, x]


@wp.kernel
def tone_kernel(src: wp.array2d(dtype=wp.vec3), exposure: float, dst: wp.array3d(dtype=wp.uint8)):
    """Filmic tone curve and gamma."""
    y, x = wp.tid()
    for c in range(3):
        v = src[y, x][c] * exposure
        v = wp.clamp(v * (2.51 * v + 0.03) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0)
        dst[y, x, c] = wp.uint8(255.0 * wp.pow(v, 1.0 / 2.2))


class _Actors:
    """The parts of one scene that do not change from frame to frame."""

    def __init__(self, scene: Scene, paint=None):
        m = scene.model
        self.scene, self.data = scene, mujoco.MjData(m)
        root = m.body_rootid[m.geom_bodyid]
        robot = np.array([int(np.nonzero(scene.body == r)[0][0]) for r in root])
        self.order = np.argsort(robot, kind="stable")
        self.robot = robot[self.order]
        self.count = np.bincount(robot, minlength=len(scene.names))
        self.radius = np.array([1.9 if s.kind == "rover" else 0.5 for s in scene.specs])
        self.kind = np.array([_TYPES[mujoco.mjtGeom(k)] for k in m.geom_type[self.order]], np.int32)
        mats = m.geom_matid[self.order]
        self.color = np.concatenate([m.mat_rgba[mats, :3] ** 2.0 * 0.85, np.zeros((len(mats), 1))], 1).astype(np.float32)
        if paint is not None:
            body = np.array(["body" in m.mat(int(k)).name for k in mats])
            self.color[body, :3] = (np.asarray(paint) / 255.0) ** 2.0 * 0.85
        self.glow = np.array([m.mat(int(k)).emission[0] > 0 for k in mats])

    def pose(self, qpos, lamps):
        """Arrays for Bodies at these joint positions, with one row for each part or each robot."""
        sc, m, d, o = self.scene, self.scene.model, self.data, self.order
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        q = np.zeros((len(o), 4))
        for i, g in enumerate(o):
            mujoco.mju_mat2Quat(q[i], d.geom_xmat[g])
        col, lamps = self.color.copy(), np.asarray(lamps, bool)
        col[self.glow & lamps[self.robot], 3] = 400.0
        R = d.xmat[sc.body].reshape(-1, 3, 3)
        small = np.array([s.kind == "roverling" for s in sc.specs])
        front = np.where(small[:, None], [0.24, 0, 0.05], [0.84, 0, 0.12])
        at = d.xpos[sc.body]
        return dict(kind=self.kind, size=m.geom_size[o], pos=d.geom_xpos[o], rot=q[:, [1, 2, 3, 0]], color=col, count=self.count,
                    ball=np.concatenate([at, self.radius[:, None]], 1), lamp_pos=at + np.einsum("rij,rj->ri", R, front),
                    lamp_dir=R @ np.array([0.97, 0, -0.2]), lamp_cd=np.where(small, 450.0, 2500.0) * lamps)


class Renderer:
    """Pictures of one world with the robots of one scene, of a list of scenes, or of none (an empty list)."""

    def __init__(self, scene, world, device=None, terrain=None, paint=None, body=None):
        from .bodies import resolve_body

        self.world = world
        self.body = resolve_body(body if body is not None else getattr(world, "body_id", "moon"))
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.terrain = terrain or field.upload([world], self.device)
        self.many = isinstance(scene, (list, tuple))
        scenes = list(scene) if self.many else [scene]
        self.actors = [_Actors(s, p) for s, p in zip(scenes, paint or [None] * len(scenes))]
        self.frame, self.size, self.exposure = 0, None, None

    def _bodies(self, qpos, lamps, torch):
        parts = [a.pose(q, l) for a, q, l in zip(self.actors, qpos, lamps)]
        if torch is not None:
            # A lamp held at the camera: a robot with no parts.
            eye, ahead, candela = torch
            none = lambda k: np.zeros((0, k))
            parts.append(dict(kind=np.zeros(0), size=none(3), pos=none(3), rot=none(4), color=none(4), count=np.zeros(1, int), ball=np.array([[*eye, 0.0]]),
                              lamp_pos=np.array([eye]), lamp_dir=np.array([ahead]), lamp_cd=np.array([candela])))
        b = Bodies()
        types = dict(kind=wp.int32, size=wp.vec3, pos=wp.vec3, rot=wp.quat, color=wp.vec4, ball=wp.vec4, lamp_pos=wp.vec3, lamp_dir=wp.vec3, lamp_cd=wp.float32)
        for name, t in types.items():
            v = np.concatenate([p[name] for p in parts]).astype(np.int32 if t is wp.int32 else np.float32)
            setattr(b, name, wp.array(v, dtype=t, device=self.device))
        count = np.concatenate([p["count"] for p in parts])
        b.start, b.n = wp.array(np.concatenate([[0], np.cumsum(count)]).astype(np.int32), dtype=wp.int32, device=self.device), len(count)
        return b

    def __call__(self, qpos, eye, target, sun, lamps=None, size=(960, 540), fov=55.0, spp=4, flux=None, up=(0, 0, 1), cut=True, torch=0.0):
        """Render an (h, w, 3) uint8 image. Exposure adapts like an eye: at once after a cut, gradually otherwise.

        With a list of scenes, qpos and lamps are lists too. torch is the strength in candela of a lamp at the camera.
        """
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        f = target - eye
        f /= max(np.linalg.norm(f), 1e-9)
        r = np.cross(f, np.asarray(up, float))
        r /= max(np.linalg.norm(r), 1e-9)
        u = np.cross(r, f)
        w, h = size
        self.frame += 1
        if not self.many:
            qpos, lamps = [qpos], None if lamps is None else [lamps]
        lamps = [np.zeros(len(a.count)) for a in self.actors] if lamps is None else lamps
        if not self.actors and not torch:
            torch = 1e-6  # there must be something to draw, even if it cannot be seen
        flux_v = float(self.body.solar_flux_w_m2) if flux is None else float(flux)
        atm, app = self.body.atmosphere, self.body.appearance
        sun_h = max(float(sun[2]), 0.0)
        sun_z = max(float(sun[2]), 0.08)
        if atm.optical_depth > 0.0:
            trans = float(np.exp(-atm.optical_depth / sun_z))
            direct_flux = flux_v * trans
            sky_amb = flux_v * sun_h * (1.0 - trans) * atm.sky_diffuse_fraction * float(np.exp(-0.35 * atm.optical_depth)) / 3.14159
        else:
            direct_flux = flux_v
            sky_amb = 0.0
        with wp.ScopedDevice(self.device):
            if self.size != size:
                Z = lambda t: wp.zeros((h, w), dtype=t)
                self.size, self.buf = size, (Z(wp.vec3), Z(wp.float32), Z(wp.vec3), Z(wp.float32), Z(wp.float32), wp.zeros((h, w, 3), dtype=wp.uint8))
            out, depth, tint, bounce, spare, img = self.buf
            wp.launch(camera_kernel, (h, w), [
                self.terrain, self._bodies(qpos, lamps, (eye, f, torch) if torch else None), 0, wp.vec3(*eye), wp.vec3(*r), wp.vec3(*u), wp.vec3(*f), w, h,
                float(np.tan(np.radians(fov) / 2)), wp.vec3(*map(float, sun)), float(direct_flux), float(self.body.thermal.albedo),
                wp.vec3(*app.surface_rgb), wp.vec3(*app.rock_rgb), wp.vec3(*app.sky_rgb), float(sky_amb), float(app.haze_density),
                1 if app.regolith_brdf else 0, spp, self.frame,
            ], [out, depth, tint, bounce])
            for step in (1, 2, 4, 8):
                wp.launch(smooth_kernel, (h, w), [bounce, depth, step], [spare])
                bounce, spare = spare, bounce
            wp.launch(compose_kernel, (h, w), [out, tint, bounce])
            lum = out[::8, ::8].numpy().mean(-1)
            want = np.log(0.5 / max(np.percentile(lum, 90), 0.02))
            self.exposure = want if cut or self.exposure is None else self.exposure * 0.92 + want * 0.08
            wp.launch(tone_kernel, (h, w), [out, float(np.exp(self.exposure))], [img])
            return img.numpy()
