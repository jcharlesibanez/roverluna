"""Batched robot physics: MuJoCo Warp for the joints, and our own wheel-soil contact.

Wheel-soil model. Each wheel rim is split into segments. A segment that is below the ground feels
  * pressure from sinkage:     sigma = (kc / b + kphi) * z^n          (Bekker)
  * shear from slip:           tau = (c + sigma tan(phi)) (1 - exp(-j / K))   (Janosi-Hanamoto)
Summing segments gives the Wong-Reece integrals, so sinkage, slip, rolling resistance and
obstacle climbing all come from one calculation. j is a two-axis shear displacement that builds up
with slip and is carried away as the wheel rolls onto fresh soil, which also lets a parked robot hold
on a slope. Spinning wheels dig themselves in (slip-sinkage), which is how robots get stuck.
"""

from __future__ import annotations

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import field
from .bodies import resolve_body
from .field import Terrain, floor_normal, ground, pit_wall
from .robots import Scene
from .terrain import World

NSEG = 13
SEG = float(np.radians(150.0) / (NSEG - 1))
ROCK_STIFFEN = 3.0
# Apollo-era average soil: kc (N/m^2), kphi (N/m^3), cohesion (Pa), friction (deg), shear modulus (m), dig rate.
SOIL = dict(kc=1400.0, kphi=820000.0, c=170.0, phi=33.0, K=0.018, dig=0.06)


wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def scrape(n: wp.vec3, z: float, v: wp.vec3, k: float, d: float) -> wp.vec3:
    """Force on a point z metres into something solid, as a damped spring along n with friction across it."""
    vn = wp.dot(v, n)
    fn = wp.clamp(k * z - d * vn, 0.0, 3.0 * k * z)
    vt = v - n * vn
    return n * fn - vt * (0.6 * fn / wp.max(wp.length(vt), 0.05))


@wp.kernel
def wheel_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), body: wp.array(dtype=wp.int32), geom: wp.array(dtype=wp.vec3),
                 share: wp.array(dtype=wp.float32), root: wp.array(dtype=wp.int32), soil: wp.array2d(dtype=wp.float32), dt: float, rock_stiffen: float,
                 xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), com: wp.array2d(dtype=wp.vec3),
                 cvel: wp.array2d(dtype=wp.spatial_vector), xipos: wp.array2d(dtype=wp.vec3),
                 shear: wp.array2d(dtype=wp.vec2), dig: wp.array2d(dtype=wp.float32),
                 xfrc: wp.array2d(dtype=wp.spatial_vector), tele: wp.array2d(dtype=wp.vec3)):
    e, w = wp.tid()
    b = body[w]
    r, width, mshare = geom[w][0], geom[w][1], geom[w][2]
    m = map_id[e]
    q = xquat[e, b]
    # mujoco quaternions are (w, x, y, z)
    rot = wp.quat(q[1], q[2], q[3], q[0])
    axis = wp.quat_rotate(rot, wp.vec3(0.0, 1.0, 0.0))
    c = xpos[e, b]
    fwd = wp.normalize(wp.cross(axis, wp.vec3(0.0, 0.0, 1.0)))
    down = wp.normalize(wp.cross(axis, fwd))
    vel = cvel[e, b]
    om = wp.spatial_top(vel)
    vc = wp.spatial_bottom(vel) + wp.cross(om, c - com[e, root[w]])
    v_fwd = wp.dot(vc, fwd)
    spin = wp.dot(om, axis)
    v_low = vc + wp.cross(om, down * r)
    slip = wp.vec2(wp.dot(v_low, fwd), wp.dot(v_low, axis))

    kc, kphi, coh, tanphi, K, digrate = soil[e, 0], soil[e, 1], soil[e, 2], soil[e, 3], soil[e, 4], soil[e, 5]
    area = 0.5 * width * r * float(SEG)
    j = shear[e, w]
    jl = wp.length(j)
    mob = 1.0 - wp.exp(-jl / K)
    jd = wp.vec2(0.0, 0.0)
    if jl > 1.0e-6:
        jd = j / jl
    rolling = wp.abs(v_fwd) / (wp.abs(v_fwd) + 0.03)
    F = wp.vec3(0.0, 0.0, 0.0)
    T = wp.vec3(0.0, 0.0, 0.0)
    zmax, load, on_rock = float(0.0), float(0.0), float(0.0)
    for k in range(int(NSEG)):
        a = (float(k) - 0.5 * float(NSEG - 1)) * float(SEG)
        sa = wp.sin(a)
        rad = down * wp.cos(a) + fwd * sa
        tan = fwd * wp.cos(a) - down * sa
        for side in range(2):
            P = c + rad * r + axis * (width * (float(side) - 0.5) * 0.7)
            wall = pit_wall(t, m, P)
            if wall[3] > 0.0:
                n = wp.vec3(wall[0], wall[1], 0.0)
                push = scrape(n, wp.min(wall[3], 0.15), vc + wp.cross(om, P - c), 60.0 * share[w], 1.5 * share[w])
                F += push
                T += wp.cross(P - xipos[e, b], push)
                continue
            g = ground(t, m, P + wp.vec3(0.0, 0.0, 0.5 * r))
            rock = wp.clamp(g[2], 0.0, 1.0)
            rut = dig[e, w] * wp.max(0.0, 1.0 - 4.0 * sa * sa) * (1.0 - rock)
            z = g[0] - rut - P[2]
            if z <= 0.0:
                continue
            nrm = floor_normal(t, m, P + wp.vec3(0.0, 0.0, 0.5 * r))
            z = wp.min(z * nrm[2], 0.5 * r)
            stiff = (kc / width + kphi) * (1.0 + rock_stiffen * rock)
            sig = stiff * z
            # Soil does not spring back, so the trailing side of a rolling wheel is unloaded.
            if sa * v_fwd < 0.0:
                sig = sig * (1.0 - 0.75 * rolling * (1.0 - rock))
            vp = vc + wp.cross(om, P - c)
            vin = wp.dot(vp, rad)
            damp = 0.9 * wp.sqrt(stiff * area * mshare) * vin
            fn = wp.clamp(sig * area + damp, 0.0, 3.0 * sig * area + 2.0)
            cap = (coh * area * (1.0 - rock) + fn * (tanphi * (1.0 - rock) + 0.75 * rock))
            ft = jd * (-cap * mob) - slip * (0.35 * cap / 0.05)
            fl = wp.length(ft)
            if fl > cap:
                ft = ft * (cap / fl)
            f = rad * (-fn) + tan * ft[0] + axis * ft[1]
            F += f
            T += wp.cross(P - xipos[e, b], f)
            zmax = wp.max(zmax, z)
            load += fn
            on_rock = wp.max(on_rock, rock)
    if load > 0.0:
        patch = wp.max(2.0 * wp.sqrt(2.0 * r * zmax), 0.25 * r)
        j = (j + slip * dt) / (1.0 + wp.abs(spin) * r * dt / patch)
        jl = wp.length(j)
        if jl > 4.0 * K:
            j = j * (4.0 * K / jl)
        shear[e, w] = j
        d = dig[e, w] + digrate * wp.abs(slip[0]) * dt * (1.0 - on_rock)
        dig[e, w] = wp.min(d / (1.0 + 2.0 * wp.abs(v_fwd) * dt / patch), 0.7 * r)
    else:
        shear[e, w] = wp.vec2(0.0, 0.0)
        dig[e, w] = wp.max(dig[e, w] - 0.05 * dt, 0.0)
    xfrc[e, b] = wp.spatial_vector(F, T)
    ratio = slip[0] / wp.max(wp.max(wp.abs(spin) * r, wp.abs(v_fwd)), 0.02)
    tele[e, w] = wp.vec3(load, -ratio, zmax + dig[e, w])


@wp.kernel
def hull_kernel(t: Terrain, map_id: wp.array(dtype=wp.int32), body: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.int32),
                points: wp.array(dtype=wp.vec3), mass: wp.array(dtype=wp.float32), radius: wp.array(dtype=wp.float32), nrob: int,
                active: wp.array2d(dtype=wp.float32),
                xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), com: wp.array2d(dtype=wp.vec3),
                cvel: wp.array2d(dtype=wp.spatial_vector), xipos: wp.array2d(dtype=wp.vec3),
                xfrc: wp.array2d(dtype=wp.spatial_vector), bump: wp.array2d(dtype=wp.float32)):
    """Chassis against ground, roof and other robots, as damped springs with friction."""
    e, i = wp.tid()
    b = body[i]
    q = xquat[e, b]
    rot = wp.quat(q[1], q[2], q[3], q[0])
    vel = cvel[e, b]
    om = wp.spatial_top(vel)
    F = wp.vec3(0.0, 0.0, 0.0)
    T = wp.vec3(0.0, 0.0, 0.0)
    k = mass[i] * 700.0
    d = mass[i] * 18.0
    for p in range(start[i], start[i + 1]):
        P = xpos[e, b] + wp.quat_rotate(rot, points[p])
        wall = pit_wall(t, map_id[e], P)
        if wall[3] > 0.0:
            f = scrape(wp.vec3(wall[0], wall[1], 0.0), wp.min(wall[3], 0.15), wp.spatial_bottom(vel) + wp.cross(om, P - com[e, b]), k, d)
            F += f
            T += wp.cross(P - xipos[e, b], f)
            continue
        g = ground(t, map_id[e], wp.vec3(P[0], P[1], wp.max(P[2], xpos[e, b][2])))
        low, high = g[0] - P[2], P[2] - g[1]
        if low <= 0.0 and high <= 0.0:
            continue
        n = wp.vec3(0.0, 0.0, -1.0)
        z = high
        if low > 0.0:
            n = floor_normal(t, map_id[e], wp.vec3(P[0], P[1], wp.max(P[2], xpos[e, b][2])))
            z = low * n[2]
        z = wp.min(z, 0.15)
        f = scrape(n, z, wp.spatial_bottom(vel) + wp.cross(om, P - com[e, b]), k, d)
        F += f
        T += wp.cross(P - xipos[e, b], f)
    bump[e, i] = wp.max(bump[e, i], wp.length(F))
    for o in range(nrob):
        if o == i or active[e, i] == 0.0 or active[e, o] == 0.0:
            continue
        sep = xpos[e, b] - xpos[e, body[o]]
        sep = wp.vec3(sep[0], sep[1], 0.0)
        dist = wp.length(sep)
        over = radius[i] + radius[o] - dist
        if over > 0.0 and dist > 0.01:
            F += sep * (wp.min(mass[i], mass[o]) * 200.0 * wp.min(over, 0.2) / dist)
    xfrc[e, b] = wp.spatial_vector(F, T)


@wp.kernel
def motor_kernel(dof: wp.array(dtype=wp.int32), act: wp.array(dtype=wp.int32), rob: wp.array(dtype=wp.int32), eff: wp.array(dtype=wp.vec2),
                 force: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32), dt: float, energy: wp.array2d(dtype=wp.float32)):
    """Electrical energy: shaft power over gear efficiency, plus copper loss. No regeneration."""
    e, w = wp.tid()
    tq = force[e, act[w]]
    wp.atomic_add(energy, e, rob[w], dt * (wp.max(tq * qvel[e, dof[w]], 0.0) / eff[w][0] + eff[w][1] * tq * tq))


class Sim:
    """`nenv` copies of a scene, each on one of the given maps, stepped together on the GPU."""

    def __init__(self, scene: Scene, worlds: list[World], nenv: int, control_dt=0.2, device=None, seed=0, body=None):
        if nenv < 1 or not worlds:
            raise ValueError("need at least one environment and one world")
        self.scene, self.worlds, self.nenv, self.seed = scene, worlds, nenv, seed
        self.body = resolve_body(body)
        self.gravity = abs(float(scene.model.opt.gravity[2]))
        self.rock_stiffen = float(self.body.soil.rock_stiffen)
        self.nrob = len(scene.names)
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.tdev = torch.device(self.device)
        self.dt = float(scene.model.opt.timestep)
        self.substeps = max(1, round(control_dt / self.dt))
        self.control_dt = self.substeps * self.dt
        dev = self.device
        with wp.ScopedDevice(dev):
            self.terrain = field.upload(worlds, dev)
            self.m = mjw.put_model(scene.model)
            self.d = mjw.make_data(scene.model, nworld=nenv, nconmax=1, njmax=24 + 14 * self.nrob)
            specs = scene.specs
            wb = np.concatenate(scene.wheels)
            self.nwheel = len(wb)
            self.wheel_robot = np.concatenate([[i] * len(w) for i, w in enumerate(scene.wheels)])
            I = lambda a: wp.array(np.asarray(a, np.int32), dtype=wp.int32)
            V = lambda a, t: wp.array(np.asarray(a, np.float32), dtype=t)
            self.w_body = I(wb)
            self.w_geom = V([[specs[i].wheel_radius, specs[i].wheel_width, scene.model.body_mass[b]] for i, b in zip(self.wheel_robot, wb)], wp.vec3)
            self.w_share = V([scene.model.body_subtreemass[scene.body[i]] / specs[i].n_wheels for i in self.wheel_robot], wp.float32)
            self.w_root = I(scene.model.body_rootid[wb])
            self.w_rob = I(self.wheel_robot)
            m_dof = list(np.concatenate(scene.wheel_dof))
            m_act = list(np.concatenate(scene.wheel_act))
            m_rob = list(self.wheel_robot)
            m_eff = [[specs[i].gear_eff, specs[i].copper_loss] for i in self.wheel_robot]
            for i, sa in enumerate(scene.steer_act):
                for a in sa:
                    m_dof.append(int(scene.model.jnt_dofadr[scene.model.actuator_trnid[a, 0]]))
                    m_act.append(int(a))
                    m_rob.append(i)
                    m_eff.append([0.65, 0.02])
            if scene.bay_act is not None:
                for a in scene.bay_act:
                    m_dof.append(int(scene.model.jnt_dofadr[scene.model.actuator_trnid[a, 0]]))
                    m_act.append(int(a))
                    m_rob.append(0)
                    m_eff.append([0.65, 0.002])
            self.nmotor = len(m_act)
            self.m_dof, self.m_act, self.m_rob = I(m_dof), I(m_act), I(m_rob)
            self.m_eff = V(m_eff, wp.vec2)
            self.h_body = I(scene.body)
            self.h_start = I(np.cumsum([0] + [len(s.hull) for s in specs]))
            self.h_pts = V(np.concatenate([np.array(s.hull, float) for s in specs]), wp.vec3)
            self.masses = np.array([scene.model.body_subtreemass[b] for b in scene.body], np.float32)
            self.h_mass, self.h_rad = V(self.masses, wp.float32), V([s.radius for s in specs], wp.float32)
            z = lambda *s, t=wp.float32: wp.zeros(s, dtype=t)
            self._map = z(nenv, t=wp.int32)
            self._soil, self._shear, self._dig = z(nenv, 6), z(nenv, self.nwheel, t=wp.vec2), z(nenv, self.nwheel)
            self._tele, self._bump, self._energy = z(nenv, self.nwheel, t=wp.vec3), z(nenv, self.nrob), z(nenv, self.nrob)
            self._active = wp.ones((nenv, self.nrob), dtype=wp.float32)
        tt = wp.to_torch
        self.map_id, self.soil, self.shear, self.dig = tt(self._map), tt(self._soil), tt(self._shear), tt(self._dig)
        self.wheel_state, self.bump, self.motor_energy, self.active = tt(self._tele), tt(self._bump), tt(self._energy), tt(self._active)
        self.qpos, self.qvel, self.ctrl = tt(self.d.qpos), tt(self.d.qvel), tt(self.d.ctrl)
        self.act_force = tt(self.d.actuator_force)
        self.warm, self.eq_active = tt(self.d.qacc_warmstart), tt(self.d.eq_active)
        self.xpos, self.xquat = tt(self.d.xpos), tt(self.d.xquat)
        self.qpos0 = torch.tensor(scene.model.qpos0, dtype=torch.float32, device=self.tdev)
        self.cells = tt(self.terrain.cells)
        self.set_soil()
        self.qa = torch.tensor(scene.qpos_adr, device=self.tdev)
        self.va = torch.tensor(scene.qvel_adr, device=self.tdev)
        self.cmd = torch.zeros(nenv, self.nrob, 2, device=self.tdev)
        self._graph = None
        self._light_seed = seed
        self._prep_drive()

    # -- setup -----------------------------------------------------------------

    def set_soil(self, envs=None, spread=0.0, rng: torch.Generator | None = None):
        """Set soil for some environments. spread > 0 randomizes it for training."""
        idx = slice(None) if envs is None else envs
        n = self.nenv if envs is None else len(envs)
        u = lambda: 1 + spread * (2 * torch.rand(n, device=self.tdev, generator=rng) - 1)
        s = self.body.soil.as_physics_dict()
        self.soil[idx] = torch.stack([s["kc"] * u(), s["kphi"] * u(), s["c"] * u(), torch.tan(torch.deg2rad(s["phi"] * (1 + 0.35 * (u() - 1)))),
                                      s["K"] * u(), s["dig"] * u()], 1)

    def heights(self, map_id, x, y, under=False):
        """Bilinear ground height for torch points: open pits and, if `under`, tube floors use the floor layer."""
        n, res = self.terrain.n, self.terrain.res
        gx, gy = (x / res).clamp(0, n - 1.001), (y / res).clamp(0, n - 1.001)
        ix, iy = gx.long(), gy.long()
        fx, fy = (gx - ix)[..., None], (gy - iy)[..., None]
        c = self.cells
        v = (c[map_id, iy, ix] * (1 - fx) + c[map_id, iy, ix + 1] * fx) * (1 - fy) + (c[map_id, iy + 1, ix] * (1 - fx) + c[map_id, iy + 1, ix + 1] * fx) * fy
        code = c[map_id, iy, ix][..., 3]
        inner = (code >= 1.5) | ((v[..., 2] - v[..., 1] > 0.5) & (torch.as_tensor(under, device=x.device)))
        return torch.where(inner, v[..., 1], v[..., 0])

    def reset(self, envs, map_id, pose, under=None):
        """Put robot 0 of each environment at pose (x, y, yaw), resting on the ground.

        Extra roverlings in rover scenes start stowed. `under` starts inside a tube where there is one.
        """
        envs = torch.as_tensor(envs, device=self.tdev)
        map_id = torch.as_tensor(map_id, device=self.tdev)
        pose = torch.as_tensor(pose, device=self.tdev, dtype=torch.float32)
        under = torch.ones(len(envs), dtype=torch.bool, device=self.tdev) if under is None else torch.as_tensor(under, device=self.tdev)
        self.map_id[envs] = map_id.int()
        q = self.qpos0.repeat(len(envs), 1)
        s = self.scene.specs[0]
        x, y, yaw = pose.unbind(1)
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        hb, ht = s.wheelbase / 2, s.track / 2
        hs = [self.heights(map_id, x + cs * a - sn * b, y + sn * a + cs * b, under) for a, b in ((hb, ht), (hb, -ht), (-hb, ht), (-hb, -ht))]
        # Near the side of a tube the roof is too low to count as open, and a wheel there would get the height of the surface
        # above. No wheel can be a metre from the ground under the chassis, so such a wheel stands level with it.
        mid = self.heights(map_id, x, y, under)
        fl, fr, rl, rr = (torch.where(under & ((h - mid).abs() > 1.0), mid, h) for h in hs)
        pitch = torch.atan2((rl + rr - fl - fr) / 2, torch.full_like(x, 2 * hb))
        roll = torch.atan2((fl + rl - fr - rr) / 2, torch.full_like(x, 2 * ht))
        quat = quat_mul(quat_mul(axis_quat(2, yaw), axis_quat(1, pitch)), axis_quat(0, roll))
        base = torch.stack([x, y, (fl + fr + rl + rr) / 4 + s.ride_height + 0.03], 1)
        root0 = self.qpos0[self.qa[0] : self.qa[0] + 3]
        for i in range(self.nrob):
            a = int(self.qa[i])
            off = (self.qpos0[a : a + 3] - root0).expand(len(envs), 3)
            q[:, a : a + 3] = base + quat_rotate(quat, off)
            q[:, a + 3 : a + 7] = quat
        self.qpos[envs] = q
        for t in (self.qvel, self.warm, self.ctrl, self.shear, self.dig, self.bump, self.motor_energy, self.cmd):
            t[envs] = 0
        if self.scene.welds is not None:
            self.eq_active[envs] = True
            self.active[envs] = 0.0
            self.active[envs, 0] = 1.0

    # -- driving ---------------------------------------------------------------

    def _prep_drive(self):
        self._drv = []
        for i, s in enumerate(self.scene.specs):
            sides = torch.tensor([1.0] * (s.n_wheels // 2) + [-1.0] * (s.n_wheels // 2), device=self.tdev)
            xs = torch.tensor([1.0, 0.0, -1.0] * 2 if s.n_wheels == 6 else [1.0, -1.0] * 2, device=self.tdev) * s.wheelbase / 2
            wa = torch.tensor(self.scene.wheel_act[i], device=self.tdev)
            sa = torch.tensor(self.scene.steer_act[i], device=self.tdev)
            self._drv.append((s, sides, xs, wa, sa))

    def _apply_cmd(self):
        for i, (s, side, xs, wa, sa) in enumerate(self._drv):
            v = self.cmd[:, i, 0:1].clamp(-s.max_speed, s.max_speed)
            w = self.cmd[:, i, 1:2].clamp(-s.max_yaw_rate, s.max_yaw_rate)
            if s.n_steer == 0:
                self.ctrl[:, wa] = (v - w * side * s.track / 2 * 1.45) / s.wheel_radius
            else:
                vx, vy = v - w * side * s.track / 2, w * xs
                ang = torch.atan2(vy, vx)
                flip = ang.abs() > np.pi / 2
                ang = torch.where(flip, ang - torch.sign(ang) * np.pi, ang)
                moving = (v.abs() + w.abs()) > 1e-3
                self.ctrl[:, wa] = torch.where(flip, -1.0, 1.0) * torch.hypot(vx, vy) / s.wheel_radius
                corner = torch.tensor([0, 2, 3, 5], device=self.tdev)
                self.ctrl[:, sa] = torch.where(moving, ang[:, corner], self.ctrl[:, sa])

    def _substep(self):
        m, d = self.m, self.d
        mjw.step1(m, d)
        wp.launch(wheel_kernel, (self.nenv, self.nwheel), [self.terrain, self._map, self.w_body, self.w_geom, self.w_share, self.w_root, self._soil, self.dt, self.rock_stiffen,
                  d.xpos, d.xquat, d.subtree_com, d.cvel, d.xipos, self._shear, self._dig], [d.xfrc_applied, self._tele])
        wp.launch(hull_kernel, (self.nenv, self.nrob), [self.terrain, self._map, self.h_body, self.h_start, self.h_pts, self.h_mass, self.h_rad, self.nrob,
                  self._active, d.xpos, d.xquat, d.subtree_com, d.cvel, d.xipos], [d.xfrc_applied, self._bump])
        mjw.step2(m, d)
        wp.launch(motor_kernel, (self.nenv, self.nmotor), [self.m_dof, self.m_act, self.m_rob, self.m_eff, d.actuator_force, d.qvel, self.dt], [self._energy])

    def step(self, cmd=None):
        """Advance one control period. cmd is (nenv, nrob, 2): forward speed and yaw rate."""
        if cmd is not None:
            self.cmd[:] = cmd
        self._apply_cmd()
        self.bump.zero_()
        self.motor_energy.zero_()
        with wp.ScopedDevice(self.device):
            if self._graph is None and self.device.startswith("cuda"):
                with wp.ScopedCapture() as cap:
                    for _ in range(self.substeps):
                        self._substep()
                self._graph = cap.graph
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                for _ in range(self.substeps):
                    self._substep()

    # -- reading state ---------------------------------------------------------

    def pose(self):
        """Positions (nenv, nrob, 3) and quaternions (w, x, y, z)."""
        k = torch.arange(7, device=self.tdev)
        p = self.qpos[:, self.qa[:, None] + k]
        return p[..., :3], p[..., 3:]

    def velocity(self):
        """World linear velocity and body-frame angular velocity."""
        k = torch.arange(6, device=self.tdev)
        v = self.qvel[:, self.va[:, None] + k]
        return v[..., :3], v[..., 3:]

    # -- light, lidar, radio ---------------------------------------------------

    def light(self, pos, nrm, sun, flux, bounce_rays=8, occlude=False, owner=None):
        """Direct and reflected sunlight (W/m^2) on plates at pos (nenv, k, 3) facing nrm."""
        shape = tuple(pos.shape[:2])
        self._light_seed += 1
        if occlude and self.nrob > 1:
            p, _ = self.pose()
            rad = torch.tensor([s.radius * 0.85 for s in self.scene.specs], device=self.tdev)
            mask = self.active.clone()
            mask[:, 0] = 1.0  # carrier body is always present
            bodies = torch.cat([p, (rad.expand(self.nenv, -1) * mask)[..., None]], -1).contiguous()
            nrob = self.nrob
            if owner is None:
                own = torch.full((shape[1],), -1, dtype=torch.int32, device=self.tdev)
            else:
                own = torch.as_tensor(owner, dtype=torch.int32, device=self.tdev).contiguous()
        else:
            bodies = torch.zeros(self.nenv, 1, 4, dtype=torch.float32, device=self.tdev)
            nrob = 0
            own = torch.full((shape[1],), -1, dtype=torch.int32, device=self.tdev)
        with wp.ScopedDevice(self.device):
            a, b = wp.zeros(shape), wp.zeros(shape)
            wp.launch(field.light_kernel, shape, [self.terrain, self._map, w3(pos), w3(nrm), w3(sun), wp.from_torch(flux.contiguous()),
                      bounce_rays, self._light_seed, wp.from_torch(bodies, dtype=wp.vec4), nrob, wp.from_torch(own, dtype=wp.int32),
                      float(self.body.thermal.albedo)], [a, b])
        return wp.to_torch(a), wp.to_torch(b)

    def lidar(self, origin, quat, dirs, max_range):
        """Ranges (nenv, nrob, nrays) for sensor origins and (w, x, y, z) orientations."""
        shape = (self.nenv, origin.shape[1], dirs.shape[0])
        p, _ = self.pose()
        rad = torch.tensor([s.radius * 0.8 for s in self.scene.specs], device=self.tdev)
        bodies = torch.cat([p, rad.expand(self.nenv, -1)[..., None] * self.active[..., None]], -1).contiguous()
        with wp.ScopedDevice(self.device):
            out = wp.zeros(shape)
            q = quat[..., [1, 2, 3, 0]].contiguous()
            wp.launch(field.lidar_kernel, shape, [self.terrain, self._map, w3(origin), wp.from_torch(q, dtype=wp.quat), w3(dirs), float(max_range),
                      wp.from_torch(bodies, dtype=wp.vec4), origin.shape[1]], [out])
        return wp.to_torch(out)

    def rock_between(self, antennas):
        n = antennas.shape[1]
        with wp.ScopedDevice(self.device):
            out = wp.zeros((self.nenv, n, n))
            wp.launch(field.los_kernel, (self.nenv, n, n), [self.terrain, self._map, w3(antennas)], [out])
        return wp.to_torch(out)

    def ground(self, pts):
        """Floor height, roof height and rock flag seen from points (nenv, k, 3)."""
        with wp.ScopedDevice(self.device):
            out = wp.zeros(tuple(pts.shape[:2]), dtype=wp.vec3)
            wp.launch(field.ground_kernel, out.shape, [self.terrain, self._map, w3(pts)], [out])
        return wp.to_torch(out)


def w3(t):
    return wp.from_torch(t.float().contiguous(), dtype=wp.vec3)


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def axis_quat(axis, angle):
    q = torch.zeros(*angle.shape, 4, device=angle.device)
    q[..., 0] = torch.cos(angle / 2)
    q[..., 1 + axis] = torch.sin(angle / 2)
    return q


def quat_rotate(q, v):
    """Rotate v from body to world. q is (w, x, y, z)."""
    u, w = q[..., 1:], q[..., :1]
    t = 2 * torch.linalg.cross(u.expand(*torch.broadcast_shapes(u.shape, v.shape)), v.expand(*torch.broadcast_shapes(u.shape, v.shape)))
    return v + w * t + torch.linalg.cross(u.expand_as(t), t)


def quat_rotate_inv(q, v):
    return quat_rotate(torch.cat([q[..., :1], -q[..., 1:]], -1), v)


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
