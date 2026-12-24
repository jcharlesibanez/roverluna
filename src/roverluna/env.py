"""The training environment: many roverlings in parallel, each with a goal on its own map."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from . import field
from .physics import Sim, quat_rotate, w3
from .power import PowerSystem
from .robots import build_scene
from .safety import SafetyShield
from .sensors import MAX_V, MAX_W, N_FEATURES, Onboard, features
from .sun import direction
from .terrain import make_world

COVER_RES, COVER_N, CROP = 0.4, 128, 16
N_EXPLORE = CROP * CROP
ROVERLING_WEIGHT = 8.33 * 1.62  # N


def make_maps(kinds, count, seed, dmin=0.0, dmax=1.0, n=512):
    """`count` maps, cycling through kinds, with difficulty rising along the list."""
    out, diff = [], []
    for i in range(count):
        d = dmin + (dmax - dmin) * (i // len(kinds)) / max((count - 1) // len(kinds), 1)
        out.append(make_world(kinds[i % len(kinds)], seed + i, d, n))
        diff.append(d)
    return out, np.array(diff, np.float32)


@wp.kernel
def _pair_clear(t: field.Terrain, m: int, p: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    d = p[j] - p[i]
    L = wp.length(d)
    if L < 2.0 or L > 16.0:
        return
    if field.march(t, m, p[i], d / L, L) < 0.0:
        out[i, j] = 1


class RoverlingEnv:
    """Vectorized goal-reaching ("nav") or map-covering ("explore") for one roverling per world.

    Observations and actions are torch tensors on the GPU. Actions are in [-1, 1]:
    forward speed and turn rate.
    """

    def __init__(self, worlds, difficulty, nenv, task="nav", seed=0, noise=1.0, randomize=0.3, episode_s=60.0, auto_reset=True, shielded=0.0):
        if task not in ("nav", "explore"):
            raise ValueError(f"unknown task {task!r}: use nav or explore")
        self.task, self.nenv, self.randomize, self.auto_reset = task, nenv, randomize, auto_reset
        self.sim = Sim(build_scene(False, 1), worlds, nenv, seed=seed)
        dev = self.device = self.sim.tdev
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.power = PowerSystem(self.sim, bounce_rays=2)
        self.onboard = Onboard(self.sim, noise, self.gen)
        self.difficulty = torch.tensor(difficulty, device=dev)
        self.level = 1.0
        self.max_steps = int(episode_s / self.sim.control_dt)
        self.size = worlds[0].size
        self.under = torch.tensor([w.centerline is not None for w in worlds], device=dev)
        self.n_obs, self.n_act = N_FEATURES + (N_EXPLORE if task == "explore" else 0), 2
        self._build_goals(worlds)
        z = lambda *s, **k: torch.zeros(nenv, *s, device=dev, **k)
        # The first `shielded` share of roverlings trains with the safety layer in the loop, so the policy
        # learns how the layer behaves and does not fight it.
        self.shield = SafetyShield((nenv,), self.onboard.dirs, self.onboard.mount[0], self.sim.control_dt, dev)
        self.has_shield = torch.arange(nenv, device=dev) < shielded * nenv
        self.steps, self.goal_idx, self.goals_hit = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.long)
        self.last_action, self.pending, self.cmd = z(2), z(2), z(2)
        self.goal, self.prev_dist, self.stuck_anchor, self.stuck_t = z(3), z(), z(2), z()
        self.delay, self.gain = z(dtype=torch.bool), z(2)
        self.cover = z(COVER_N, COVER_N, dtype=torch.bool)
        self.cover_count = z()
        self.reset()

    def _build_goals(self, worlds):
        """For each safe point, up to 24 others with a clear line of sight 2 to 16 m away."""
        dev, k = self.device, 24
        self.points = torch.tensor(np.stack([w.goals for w in worlds]), device=dev)
        M, G, _ = self.points.shape
        self.partners = torch.zeros(M, G, k, dtype=torch.long, device=dev)
        self.usable = torch.zeros(M, G, dtype=torch.bool, device=dev)
        for m in range(M):
            p = self.points[m] + torch.tensor([0, 0, 0.45], device=dev)
            with wp.ScopedDevice(self.sim.device):
                out = wp.zeros((G, G), dtype=wp.int32)
                wp.launch(_pair_clear, (G, G), [self.sim.terrain, m, w3(p)], [out])
            ok = wp.to_torch(out) > 0
            ok = ok & ok.T
            score = torch.rand(ok.shape, device=dev, generator=self.gen) + ok.float() * 10
            top = score.topk(k, 1)
            good = top.values > 5
            first = top.indices[:, :1]
            self.partners[m] = torch.where(good, top.indices, first)
            self.usable[m] = good[:, 0]
            if not self.usable[m].any():
                raise ValueError(f"map {worlds[m].name} has no pair of points in view of each other")

    # -- episodes --------------------------------------------------------------

    def _rand(self, *s):
        return torch.rand(*s, device=self.device, generator=self.gen)

    def reset(self, envs=None):
        envs = torch.arange(self.nenv, device=self.device) if envs is None else envs
        k = len(envs)
        allowed = (self.difficulty <= self.level + 1e-6).float()
        maps = torch.multinomial(allowed, k, replacement=True, generator=self.gen)
        start = torch.multinomial(self.usable[maps].float(), 1, generator=self.gen)[:, 0]
        self.start_reset(envs, maps, start)
        return self.observe() if k == self.nenv else None

    def start_reset(self, envs, maps, start, goal=None):
        k = len(envs)
        p = self.points[maps, start]
        pose = torch.cat([p[:, :2], (self._rand(k, 1) * 2 - 1) * np.pi], 1)
        self.sim.reset(envs, maps, pose, self.under[maps])
        self.sim.set_soil(envs, self.randomize, self.gen)
        az, el = self._rand(k) * 360, 1.0 + self._rand(k) ** 2 * 50
        self.power.sun[envs] = torch.tensor(direction(az.cpu().numpy(), el.cpu().numpy()).T, dtype=torch.float32, device=self.device)
        self.power.reset(envs, 0.15 + 0.85 * self._rand(k))
        self.onboard.reset(envs)
        self.shield.reset(envs)
        for t in (self.steps, self.goals_hit, self.last_action, self.pending, self.cmd, self.stuck_t):
            t[envs] = 0
        self.stuck_anchor[envs] = pose[:, :2]
        self.delay[envs] = self._rand(k) < 0.5
        self.gain[envs] = 1 + 0.5 * self.randomize * (self._rand(k, 2) - 0.5)
        self.goal_idx[envs] = start
        self._next_goal(envs, goal)
        if self.task == "explore":
            self.cover[envs] = False
            self.cover_count[envs] = 0

    def _next_goal(self, envs, goal=None):
        m, here = self.sim.map_id[envs].long(), self.goal_idx[envs]
        j = self.partners[m, here, torch.randint(24, (len(envs),), device=self.device, generator=self.gen)] if goal is None else goal
        self.goal_idx[envs] = j
        self.goal[envs] = self.points[m, j]
        self.onboard.relocalize(envs)
        self.prev_dist[envs] = (self.sim.pose()[0][envs, 0, :2] - self.goal[envs, :2]).norm(dim=1)

    def observe(self):
        self.frame = self.onboard.read(self.power).map(lambda t: t[:, 0])
        goal = self.goal[:, :2]
        if self.task == "explore":
            goal = self.frame.position[:, :2] + torch.stack([torch.cos(self.frame.yaw), torch.sin(self.frame.yaw)], 1) * 4
        f = features(self.frame, goal, self.last_action, self.onboard.dirs, self.onboard.mount[0])
        if self.task == "explore":
            f = torch.cat([f, self._crop()], 1)
        return torch.nan_to_num(f, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-5, 5)

    # -- coverage for the explore task -------------------------------------------

    def _update_cover(self):
        """Mark ground cells seen by the lidar within 5 m. Returns the newly seen area in m^2."""
        f, s = self.frame, self.sim
        pos, quat = s.pose()
        o = pos[:, 0] + quat_rotate(quat[:, 0], self.onboard.mount[0].expand(self.nenv, 3))
        d = quat_rotate(quat[:, :1].expand(-1, len(self.onboard.dirs), -1), self.onboard.dirs[None].expand(self.nenv, -1, -1))
        p = o[:, None] + d * f.ranges[..., None]
        ok = (f.ranges < 5.0) & (p[..., 2] < o[:, None, 2] + 0.1)
        c = (p[..., :2] / COVER_RES).long().clamp(0, COVER_N - 1)
        flat = self.cover.view(self.nenv, -1)
        seen = torch.zeros(self.nenv, COVER_N * COVER_N, device=self.device)
        seen.scatter_add_(1, c[..., 1] * COVER_N + c[..., 0], ok.float())
        flat |= seen > 0
        total = flat.sum(1).float()
        new = total - self.cover_count
        self.cover_count = total
        return new * COVER_RES**2

    def _crop(self):
        """Heading-up picture of what has been seen, 0.8 m per pixel, from odometry."""
        g = (torch.arange(CROP, device=self.device) - CROP / 2 + 0.5) * 0.8
        X, Y = torch.meshgrid(g, g, indexing="xy")
        pos, yaw = self.frame.position, self.frame.yaw
        c, s = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
        x = pos[:, 0, None, None] + c * X - s * Y
        y = pos[:, 1, None, None] + s * X + c * Y
        ix, iy = (x / COVER_RES).long().clamp(0, COVER_N - 1), (y / COVER_RES).long().clamp(0, COVER_N - 1)
        seen = self.cover[torch.arange(self.nenv, device=self.device)[:, None, None], iy, ix]
        # A geofence: ground beyond the mission area counts as done, so there is no reason to go there.
        fence = (x < 2.5) | (y < 2.5) | (x > self.size - 2.5) | (y > self.size - 2.5)
        return (seen | fence).float().flatten(1)

    # -- stepping --------------------------------------------------------------

    def step(self, action):
        action = torch.nan_to_num(action).clamp(-1, 1)
        want = torch.where(self.delay[:, None], self.pending, action) * self.gain
        self.pending = action
        cmd = want * torch.tensor([MAX_V, MAX_W], device=self.device)
        if self.has_shield.any():
            safe, _ = self.shield(cmd, self.frame)
            cmd = torch.where(self.has_shield[:, None], safe, cmd)
        return self.drive(cmd, action)

    def drive(self, cmd, action=None):
        """Apply a speed command (m/s, rad/s) with acceleration limits, then score the step."""
        s = self.sim
        action = action if action is not None else cmd / torch.tensor([MAX_V, MAX_W], device=self.device)
        lim = torch.tensor([0.25, 0.8], device=self.device)
        self.cmd += (cmd - self.cmd).clamp(-lim, lim)
        s.step(self.cmd[:, None])
        self.power.step(lamp_on=(self.power.light < 5.0))
        self.steps += 1

        pos, quat = s.pose()
        pos, quat = pos[:, 0], quat[:, 0]
        up_z = quat_rotate(quat, torch.tensor([0.0, 0, 1], device=self.device).expand(self.nenv, 3))[:, 2]
        tilt = torch.acos(up_z.clamp(-1, 1))
        dist = (pos[:, :2] - self.goal[:, :2]).norm(dim=1)
        moved = (pos[:, :2] - self.stuck_anchor).norm(dim=1) > 0.4
        self.stuck_anchor = torch.where(moved[:, None], pos[:, :2], self.stuck_anchor)
        self.stuck_t = torch.where(moved, 0.0, self.stuck_t + s.control_dt)

        broken = ~torch.isfinite(s.qpos).all(1) | ~torch.isfinite(s.qvel).all(1)
        out = (pos[:, :2] < 1.5).any(1) | (pos[:, :2] > self.size - 1.5).any(1)
        tipped, stuck = tilt > 0.96, self.stuck_t > 15.0
        dead = self.power.dead[:, 0]
        reached = (dist < 0.6) & (self.task == "nav")
        hard_bump = s.bump[:, 0] > 2.5 * ROVERLING_WEIGHT

        r = -0.01 - 0.03 * (action - self.last_action).square().sum(1) - 0.0008 * (s.motor_energy[:, 0] / s.control_dt).clamp(max=60)
        r -= 1.5 * (tilt - 0.38).clamp(0, 0.6) + 0.12 * hard_bump + 0.04 * (s.bump[:, 0] > 1.0)
        r -= 0.02 * (cmd[:, 0] < -0.02)
        if self.task == "nav":
            r += 1.6 * (self.prev_dist - dist).clamp(-0.3, 0.3) + 4.0 * reached
            self.prev_dist = dist
        self.last_action = action
        terminated = tipped | out | stuck | broken | dead
        r -= 12.0 * tipped + 4.0 * out + 5.0 * stuck + 2.0 * dead
        self.goals_hit += reached
        truncated = self.steps >= self.max_steps
        done = terminated | truncated
        info = dict(reached=reached, tipped=tipped & ~broken, out=out, stuck=stuck & ~tipped, dead=dead, broken=broken, dist=dist, tilt=tilt,
                    terminated=terminated, truncated=truncated & ~terminated, goals=self.goals_hit.clone(), steps=self.steps.clone())
        hit = torch.nonzero(reached & ~done)[:, 0]
        if len(hit):
            self._next_goal(hit)
        obs = self.observe()
        if self.task == "explore":
            info["new_area"] = self._update_cover()
            r += 0.12 * info["new_area"].clamp(max=12)
            info["area"] = self.cover_count * COVER_RES**2
        idx = torch.nonzero(done)[:, 0]
        if len(idx) and self.auto_reset:
            info["final_obs"] = obs
            self.reset(idx)
            obs = self.observe()
        return obs, torch.nan_to_num(r), done, info


class GymRoverling(gym.Env):
    """One roverling behind the standard Gymnasium API, for use with other RL libraries."""

    metadata = {"render_modes": []}

    def __init__(self, kind="surface", seed=0, difficulty=0.4, task="nav", n_maps=4):
        maps, diff = make_maps([kind], n_maps, seed, difficulty, difficulty)
        self.env = RoverlingEnv(maps, diff, 1, task, seed, auto_reset=False)
        self.observation_space = gym.spaces.Box(-5, 5, (self.env.n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.env.gen.manual_seed(seed)
        return self.env.reset()[0].cpu().numpy(), {}

    def step(self, action):
        o, r, _, info = self.env.step(torch.as_tensor(np.asarray(action), dtype=torch.float32, device=self.env.device)[None])
        return (o[0].cpu().numpy(), float(r[0]), bool(info["terminated"][0]), bool(info["truncated"][0]),
                {k: v[0].item() for k, v in info.items()})
