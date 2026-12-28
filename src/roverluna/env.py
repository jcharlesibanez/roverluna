"""The training environment: many roverlings in parallel, each with a goal on its own map."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from . import field
from .mapping import BIG, RES, TwoLevelMap, adaptive_lookahead, extract_local_sketch, terrain_caution_alpha, travel_cost
from .physics import Sim, quat_rotate, w3, yaw_of
from .power import PowerSystem
from .practice import ROUTE, footing, practice_cases, stands
from .robots import build_scene
from .safety import SafetyShield
from .sensors import MAX_V, MAX_W, N_FEATURES, N_FRONTIER_FEATURES, Onboard, features, frontier_features, onboard_slip
from .sun import direction
from .terrain import DATA, RES as TERRAIN_RES, make_world

FRONTIER_KINDS = ("cave-course", "cave", "deep-cave", "hub-cave", "lola-cave", "cave-course")
NAV_CAVE_KINDS = ("cave-course", "cave", "deep-cave", "hub-cave", "lola-cave", "surface")


def available_terrain(kind, size):
    if kind == "hub-cave" and size < 96:
        return "deep-cave"
    if kind == "lola-cave" and not (DATA / "lola" / "Site01.tif").exists():
        return "deep-cave"
    return kind


COVER_RES, COVER_N, CROP = 0.4, 128, 16
N_EXPLORE = CROP * CROP
ROVERLING_WEIGHT = 8.33 * 1.62  # N
ORDINARY, MINED, PRACTICE = 0, 1, 2  # where the episodes of a roverling start
TIP_WEIGHT = 6.0  # how much more often a mined tip-over is practised than any other mined case. Few cases are tip-overs


def make_maps(kinds, count, seed, dmin=0.0, dmax=1.0, n=512, body=None):
    """`count` maps, cycling through kinds, with difficulty rising along the list."""
    out, diff = [], []
    for i in range(count):
        d = dmin + (dmax - dmin) * (i // len(kinds)) / max((count - 1) // len(kinds), 1)
        kind = available_terrain(kinds[i % len(kinds)], n * TERRAIN_RES)
        out.append(make_world(kind, seed + i, d, n, body=body))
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
    """Train one roverling per world on mapped frontier sorties or legacy navigation and exploration.

    Observations and actions are torch tensors on the GPU. Actions are in [-1, 1]:
    forward speed and turn rate.
    """

    def __init__(self, worlds, difficulty, nenv, task="nav", seed=0, noise=1.0, randomize=0.3, episode_s=60.0, auto_reset=True,
                 shielded=None, waypoint_mix=0.0, shield_penalty=None, energy_stress=False, hard_bank=None, hard_share=0.35, practice_share=0.0, tip_penalty=None, body=None):
        if task not in ("nav", "explore", "frontier"):
            raise ValueError(f"unknown task {task!r}: use nav, explore or frontier")
        from .bodies import resolve_body

        if shielded is None:
            shielded = float(task == "frontier")
        if shield_penalty is None:
            shield_penalty = 0.08 if task == "frontier" else 0.
        self.tip_penalty = float(tip_penalty if tip_penalty is not None else 14.0 if task == "frontier" else 12.0)
        self.body = resolve_body(body if body is not None else getattr(worlds[0], "body_id", "moon"))
        self.task, self.nenv, self.randomize, self.auto_reset = task, nenv, randomize, auto_reset
        self.waypoint_mix, self.shield_penalty, self.energy_stress = float(waypoint_mix), float(shield_penalty), bool(energy_stress)
        if practice_share and task != "nav":
            raise ValueError("Only task='nav' has practice starts")
        self.sim = Sim(build_scene(False, 1, gravity=self.body.gravity_m_s2), worlds, nenv, seed=seed, body=self.body)
        self.roverling_weight = float(self.sim.masses[0]) * self.body.gravity_m_s2
        dev = self.device = self.sim.tdev
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.power = PowerSystem(self.sim, bounce_rays=2, body=self.body)
        self.onboard = Onboard(self.sim, noise, self.gen)
        self.difficulty = torch.tensor(difficulty, device=dev)
        self.level = 1.0
        self.max_steps = int(episode_s / self.sim.control_dt)
        self.size = worlds[0].size
        self.under = torch.tensor([w.centerline is not None for w in worlds], device=dev)
        self.n_obs, self.n_act = N_FEATURES + (N_EXPLORE if task == "explore" else 0), 2
        self._build_goals(worlds)
        self._load_cases(worlds, hard_bank or [], hard_share, practice_share, seed)
        z = lambda *s, **k: torch.zeros(nenv, *s, device=dev, **k)
        # The first `shielded` share of roverlings trains with the safety layer in the loop, so the policy
        # learns how the layer behaves and does not fight it.
        self.shield = SafetyShield((nenv,), self.onboard.dirs, self.onboard.mount[0], self.sim.control_dt, dev, gravity=self.body.gravity_m_s2)
        self.has_shield = torch.arange(nenv, device=dev) < shielded * nenv
        self.steps, self.goal_idx, self.goals_hit = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.long)
        self.last_action, self.pending, self.cmd = z(2), z(2), z(2)
        self.prev_raw_action = z(2)  # what the driver last asked for, before any speed ceiling
        # A mission slows its drivers down on rough ground and before narrow openings. Navigation practises that at random.
        self.nav_ceiling, self.nav_ceiling_steps = torch.ones(nenv, device=dev), z(dtype=torch.long)
        self.goal, self.prev_dist, self.stuck_anchor, self.stuck_t = z(3), z(), z(2), z()
        self.delay, self.gain = z(dtype=torch.bool), z(2)
        self.carrot_mode = z(dtype=torch.bool)
        self.leg_anchor, self.prev_heading = z(2), z(2)
        self.last_shield = z(dtype=torch.bool)  # the shield stepped in for safety, and not only to limit the acceleration
        self.last_shield_gap = z()
        self.route, self.route_len, self.leg = z(ROUTE, 2), z(dtype=torch.long), z(dtype=torch.long)
        if task == "frontier":
            from .mission import LEVEL_SPLIT, orbital_map, way_in

            self.n_obs = N_FRONTIER_FEATURES
            self.map = TwoLevelMap(nenv, self.size, dev)
            self.orbital = torch.tensor(np.stack([orbital_map(w, self.map.n) for w in worlds]), device=dev) - LEVEL_SPLIT
            self.ramps = torch.tensor(np.stack([way_in(w) for w in worlds]), dtype=torch.float32, device=dev)
            self.mode_exploring, self.replan = z(dtype=torch.bool), z(dtype=torch.bool)
            self.no_expand_s, self.caution_vmax, self.slip = z(), z(), z()
            self.alpha_ema, self.prev_alpha = z(), z()  # caution now, and one step ago
            self.lit_threshold = max(3.0, 0.08 * self.body.solar_flux_w_m2)
            self.known_floor_cells, self.way, self.rally = z(2), z(2), z(2)
            self.rally_level, self.target_level = z(dtype=torch.long), z(dtype=torch.long)
            self.target = self.goal[:, :2]
            self.rows = torch.arange(nenv, device=dev)
            self.V = self.portals = None
            self.span = torch.ones(nenv, device=dev)
        self.cover = z(COVER_N, COVER_N, dtype=torch.bool)
        self.cover_count = z()
        self.reset()

    def _load_cases(self, worlds, mined, mined_share, practice_share, seed):
        """Starts in difficult places, each with a route of goals: mined from failed missions, and practice on every map.

        Fixed shares of the roverlings do nothing else, because these episodes are short. Were they drawn afresh at every
        reset, they would get far less time than their share.
        """
        dev, rng = self.device, np.random.default_rng([seed, 5])
        mined = [dict(c, kind=c.get("reason", "")) for c in mined] if mined_share > 0 else []
        practice = [dict(c, map_idx=m) for m, w in enumerate(worlds) for c in practice_cases(w, seed + m)] if practice_share > 0 else []
        cases = mined + practice
        order = torch.as_tensor(rng.permutation(self.nenv), device=dev)
        self.role = torch.full((self.nenv,), ORDINARY, device=dev)
        n_mined, n_practice = round(self.nenv * mined_share * bool(mined)), round(self.nenv * practice_share * bool(practice))
        self.role[order[:n_mined]] = MINED
        self.role[order[n_mined : n_mined + n_practice]] = PRACTICE
        self.has_cases = False
        if not cases:
            return
        maps = np.array([int(c["map_idx"]) for c in cases])
        poses = np.repeat(np.array([[c["x"], c["y"], c["yaw"]] for c in cases], np.float32)[:, None], 8, 1)
        goals, count, ground = np.zeros((len(cases), ROUTE, 2), np.float32), [], {m: footing(worlds[m]) for m in set(maps[: len(mined)])}
        for i, c in enumerate(cases):
            route = (c.get("route") or [(c["goal_x"], c["goal_y"])])[:ROUTE]
            goals[i] = route[-1]
            goals[i, : len(route)] = route
            count.append(len(route))
            if i < len(mined):  # shift these few around a little, but never against a wall or over an edge
                for j in range(1, 8):
                    moved = poses[i, 0] + (rng.random(3) - 0.5) * np.array([0.7, 0.7, 0.5])
                    if stands(ground[maps[i]], worlds[maps[i]].res, moved[:2]):
                        poses[i, j] = moved
        put = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t, device=dev)
        maps, poses, under = put(maps, torch.long), put(poses), put([bool(c.get("under", False)) for c in cases], torch.bool)
        poses, keep = self._steady_starts(maps, poses, under)
        is_mined = (torch.arange(len(cases), device=dev) < len(mined))[keep]
        tips = put([TIP_WEIGHT if c["kind"] == "tipped" else 1.0 for c in cases])[keep]
        self._case_map, self._case_pose, self._case_under = maps[keep], poses[keep], under[keep]
        self._case_goal, self._case_len = put(goals)[keep], put(count, torch.long)[keep]
        per_map = torch.bincount(self._case_map[~is_mined], minlength=len(worlds)).clamp(min=1)[self._case_map]
        self._case_weight = {MINED: tips * is_mined, PRACTICE: ~is_mined / per_map}  # every map is practised on equally often
        self.has_cases = bool(keep.any())

    def _steady_starts(self, maps, poses, under):
        """Try every start (C, J, 3) in the simulator for two seconds with the wheels stopped.

        Returns the poses, with those that fall over or slide away replaced by one of the same case that does not, and which
        cases have one. Nobody can learn from a start that is lost before it can do anything.
        """
        C, J = poses.shape[:2]
        fresh = torch.ones(C, J, dtype=torch.bool, device=self.device)
        fresh[:, 1:] = (poses[:, 1:] != poses[:, :1]).any(2)
        good, todo = torch.zeros_like(fresh), fresh.nonzero()
        still = torch.zeros(self.nenv, 1, 2, device=self.device)
        up = torch.tensor([0.0, 0, 1], device=self.device).expand(self.nenv, 3)
        for part in todo.split(self.nenv):
            i, j = part.unbind(1)
            n = len(part)
            self.sim.reset(torch.arange(n, device=self.device), maps[i], poses[i, j], under[i])
            steady = torch.ones(n, dtype=torch.bool, device=self.device)
            for _ in range(round(2.0 / self.sim.control_dt)):
                self.sim.step(still)
                pos, quat = self.sim.pose()
                steady &= quat_rotate(quat[:, 0], up)[:n, 2] > np.cos(0.96)
            good[i, j] = steady & ((pos[:n, 0, :2] - poses[i, j, :2]).norm(dim=1) < 0.4)
        first = poses[torch.arange(C, device=self.device), good.float().argmax(1)]
        return torch.where(good[..., None], poses, first[:, None]), good.any(1)

    def _draw_cases(self, envs, allowed):
        """A case for every one of `envs` that has to practise one, or -1. Practice keeps to maps that are not too hard yet."""
        case = torch.full((len(envs),), -1, dtype=torch.long, device=self.device)
        for role, weight in self._case_weight.items():
            who = torch.nonzero(self.role[envs] == role)[:, 0]
            if role == PRACTICE:
                weight = weight * allowed[self._case_map]
            if len(who) and weight.any():
                case[who] = torch.multinomial(weight, len(who), replacement=True, generator=self.gen)
        return case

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
        case = None
        if self.has_cases:
            case = self._draw_cases(envs, allowed)
            maps = torch.where(case >= 0, self._case_map[case], maps)
        self.start_reset(envs, maps, start, case=case)
        return self.observe() if k == self.nenv else None

    def _sample_nav_ceiling(self, envs):
        """A new speed ceiling, as a share of full speed, and how many steps it holds: 5 to 13 seconds."""
        k = len(envs)
        capped = self._rand(k) < 0.55
        self.nav_ceiling[envs] = torch.where(capped, 0.35 + 0.55 * self._rand(k), 1.0)
        self.nav_ceiling_steps[envs] = torch.randint(25, 66, (k,), device=self.device, generator=self.gen)

    def start_reset(self, envs, maps, start, goal=None, case=None):
        """Start at safe points, or in the difficult places of `case` where that is not -1."""
        k = len(envs)
        p = self.points[maps, start]
        pose, under, goal_override = torch.cat([p[:, :2], (self._rand(k, 1) * 2 - 1) * np.pi], 1), self.under[maps], None
        if case is not None:
            on_case = case >= 0
            nudge = torch.randint(self._case_pose.shape[1], (k,), device=self.device, generator=self.gen)
            pose = torch.where(on_case[:, None], self._case_pose[case, nudge], pose)
            under = torch.where(on_case, self._case_under[case], under)
            goal_override = torch.where(on_case[:, None], self._case_goal[case, 0], torch.nan)
        if self.task == "frontier":
            # Start at a junction/passage or a random point on the entrance ramp.
            ramp = self.under[maps] & (self._rand(k) < 0.35)
            if goal_override is not None:
                ramp &= ~torch.isfinite(goal_override[:, 0])
            step = torch.randint(1, 8, (k,), device=self.device, generator=self.gen)
            pose[ramp, :2] = self.ramps[maps[ramp], step[ramp]]
            self.map.reset(envs)
            self.map.set_split(envs, self.orbital[maps])
            self.no_expand_s[envs], self.known_floor_cells[envs] = 0, 0
            self.alpha_ema[envs] = self.prev_alpha[envs] = self.slip[envs] = 0
            self.mode_exploring[envs] = self._rand(k) < 0.75
            self.replan[envs] = True
        self.sim.reset(envs, maps, pose, under)
        self.sim.set_soil(envs, self.randomize, self.gen)
        az, el = self._rand(k) * 360, 1.0 + self._rand(k) ** 2 * 50
        self.power.sun[envs] = torch.tensor(direction(az.cpu().numpy(), el.cpu().numpy()).T, dtype=torch.float32, device=self.device)
        if self.energy_stress:
            soc = 0.12 + 0.78 * self._rand(k)
            temp = 225.0 + 90.0 * self._rand(k)
            self.power.reset(envs, soc, temp)
        else:
            self.power.reset(envs, 0.15 + 0.85 * self._rand(k))
        self.onboard.reset(envs)
        self.shield.reset(envs)
        for t in (self.steps, self.goals_hit, self.last_action, self.prev_raw_action, self.pending, self.cmd, self.stuck_t, self.prev_heading, self.last_shield_gap):
            t[envs] = 0
        self.last_shield[envs] = False
        self.stuck_anchor[envs] = pose[:, :2]
        self.leg_anchor[envs] = pose[:, :2]
        self.delay[envs] = self._rand(k) < 0.5
        self.gain[envs] = 1 + 0.5 * self.randomize * (self._rand(k, 2) - 0.5)
        self.carrot_mode[envs] = (self._rand(k) < self.waypoint_mix) if self.waypoint_mix > 0 else False
        self.goal_idx[envs] = start
        if self.task == "nav":
            self._sample_nav_ceiling(envs)
        if self.task == "frontier":
            self._reset_trail(envs, maps, pose, under, start, goal_override)
            return
        self.route_len[envs] = self.leg[envs] = 0
        self._next_goal(envs, goal)
        if case is not None:
            self.route[envs], self.route_len[envs] = self._case_goal[case], torch.where(on_case, self._case_len[case], 0)
            self.goal[envs, :2] = torch.where(on_case[:, None], goal_override, self.goal[envs, :2])
            self.prev_dist[envs] = (self.sim.pose()[0][envs, 0, :2] - self.goal[envs, :2]).norm(dim=1)
        if self.task == "explore":
            self.cover[envs] = False
            self.cover_count[envs] = 0

    def _reset_trail(self, envs, maps, pose, under, start, goal_override):
        """Seed a short prior odometry track for return practice, never a world mask."""
        xy = pose[:, :2]
        g = self.map.cell(xy)
        self.rally[envs] = xy
        self.rally_level[envs] = (self.onboard.est[envs, 0, 2] - 0.17 < self.map.split[envs, g[:, 1], g[:, 0]]).long()
        replay = ~self.mode_exploring[envs]
        if goal_override is not None:
            replay |= torch.isfinite(goal_override[:, 0])
        if not replay.any():
            return
        idx, mid = envs[replay], maps[replay]
        origin = xy[replay]
        partner = self.partners[mid, start[replay], 0]
        prior = self.points[mid, partner, :2]
        ramps = self.ramps[mid]
        on_ramp = ((origin[:, None] - ramps).norm(dim=2) < 0.1).any(1)
        prior = torch.where(on_ramp[:, None], ramps[:, 0], prior)
        if goal_override is not None:
            override = goal_override[replay, :2]
            prior = torch.where(torch.isfinite(override), override, prior)
        # Interpolate only between the spawn and a visible prior waypoint,
        # capping the trail at four metres and stopping on discontinuities.
        delta = prior - origin
        end = delta * (4 / delta.norm(dim=1, keepdim=True).clamp(min=4))
        track = origin[:, None] + end[:, None] * torch.linspace(0, 1, 33, device=self.device)[None, :, None]
        x, y = track.unbind(2)
        z = self.sim.heights(mid[:, None], x, y, under[replay, None])
        ok = (z.diff(dim=1, prepend=z[:, :1]).abs() < 0.18).long().cumprod(1).bool()
        ix, iy = self.map.cell(track).unbind(-1)
        lv = (z < self.map.split[idx[:, None], iy, ix]).long()
        key = ((2 * idx[:, None] + lv)[ok], iy[ok], ix[ok])
        grid = self.map.grid
        grid.lo[key] = grid.hi[key] = z[ok]
        grid.been[key] = True
        last = ok.sum(1) - 1
        rows = torch.arange(len(idx), device=self.device)
        self.rally[idx] = track[rows, last]
        self.rally_level[idx] = lv[rows, last]
        self.mode_exploring[idx] = False

    def _next_goal(self, envs, goal=None, relocalize=True):
        m, here = self.sim.map_id[envs].long(), self.goal_idx[envs]
        j = self.partners[m, here, torch.randint(24, (len(envs),), device=self.device, generator=self.gen)] if goal is None else goal
        self.goal_idx[envs] = j
        self.goal[envs] = self.points[m, j]
        routed = self.route_len[envs] > 0
        self.leg[envs] += routed
        self.goal[envs, :2] = torch.where(routed[:, None], self.route[envs, self.leg[envs].clamp(max=ROUTE - 1)], self.goal[envs, :2])
        if relocalize:
            self.onboard.relocalize(envs)
        self.prev_dist[envs] = (self.sim.pose()[0][envs, 0, :2] - self.goal[envs, :2]).norm(dim=1)

    def observe(self, read=True):
        if read:
            self.frame = self.onboard.read(self.power).map(lambda t: t[:, 0])
        if self.task == "frontier":
            return self._frontier_observation()
        goal = self.goal[:, :2]
        if self.task == "nav" and self.carrot_mode.any():
            # Track a moving 2.2 m lookahead carrot, matching Mission's Dijkstra lookahead.
            delta = goal - self.frame.position[:, :2]
            dist = delta.norm(dim=1, keepdim=True).clamp(min=1e-4)
            carrot = self.frame.position[:, :2] + delta * (dist.clamp(max=2.2) / dist)
            goal = torch.where(self.carrot_mode[:, None], carrot, goal)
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
        return seen.float().flatten(1)

    def _scan(self):
        f = self.frame
        self.map.update(f, self.onboard.dirs, self.onboard.mount[0], ~self.power.dead[:, 0])
        self.now = self.steps * self.sim.control_dt
        self.survey = self.map.survey(now_s=self.now)
        cost, _, near, _ = self.survey
        return (near & (cost < 40)).flatten(1).sum(1).view(self.nenv, 2).float()

    def _geodesic(self):
        pos = self.frame.position
        x, y = self.map.cell(pos[:, :2]).unbind(1)
        return self.distance_field[self.map.index(self.map.level(pos)), y, x]

    def _plan_frontier(self, refresh):
        pos = self.frame.position
        cost, h, near, _ = self.survey
        self.portals = self.map.portals(self.now, survey=self.survey)
        xy, lv, found = self.map.choose(pos, self.rows, depth_w=22., now_s=self.now,
                                         portals=self.portals, survey=self.survey)
        # A relocated scout may explore again. Do not move a different
        # environment's goal merely because one batch member reached its own.
        self.mode_exploring &= ~refresh | found
        goal = torch.where(self.mode_exploring[:, None], xy, self.rally)
        self.target[refresh] = goal[refresh]
        self.target_level[refresh] = torch.where(self.mode_exploring, lv, self.rally_level)[refresh]
        x, y = self.map.cell(self.target).unbind(1)
        seeds = torch.zeros_like(near)
        k = self.map.index(self.target_level)
        seeds[k, y, x] = True
        self.span = self.portals.span[k, y, x].clamp(1., 4.)
        self.V = travel_cost(cost, seeds, heights=h)
        unit = torch.where(near & (cost < BIG / 2), 1., BIG)
        self.distance_field = travel_cost(unit, seeds, heights=h) * RES
        self.replan.zero_()
        self.prev_dist = self._geodesic()

    def _frontier_observation(self, scanned=False):
        if not scanned:
            self.known_floor_cells = self._scan()
        if self.V is None or self.replan.any():
            self._plan_frontier(self.replan)
        f = self.frame
        pos, level = f.position, self.map.level(f.position)
        cost, h, _, _ = self.survey
        scale, probing, _ = self.map.portal_caution(pos[:, :2], level, self.target, self.target_level, self.now,
                                                   self.portals, self.mode_exploring)
        path = self.map.descend(self.V, h, pos, 10)
        self.alpha_ema, ceiling = terrain_caution_alpha(f, scale, cost, path, self.prev_alpha, self.slip)
        self.caution_vmax = ceiling * MAX_V
        self.way = adaptive_lookahead(path, cost[self.map.index(level)], probing=probing)
        sketch = extract_local_sketch(self.map, pos, f.yaw, level, exploring_mode=self.mode_exploring,
                                      now_s=self.now, survey=self.survey)
        return frontier_features(f, self.way, self.last_action, self.onboard.dirs, self.onboard.mount[0],
                                 sketch, self.mode_exploring, self.alpha_ema)

    def _footing_cost(self, cmd, tilt, slip):
        """A wheel leaves the ground before the tilt is alarming, so charge for bouncing, for leaning sideways, for turning on
        a slope and for slipping, all but the tilt as the onboard sensors measure them."""
        bounce, roll = self.frame.gyro[:, :2].norm(dim=1), self.frame.gravity[:, 1].abs()
        cost = 0.35 * (bounce - 0.25).clamp(0, 1.5) ** 2 + 0.85 * (roll - 0.22).clamp(0, 0.5)
        return cost + 0.45 * cmd[:, 1].abs() / MAX_W * ((tilt - 0.20) / 0.30).clamp(0, 1) + 0.18 * (slip - 0.25).clamp(0, 1)

    def _frontier_step(self, action, cmd, elec_w, e_coeff, tilt, hard_bump, reversal):
        before, self.prev_alpha = self.frame.position[:, :2], self.alpha_ema
        self.frame = self.onboard.read(self.power).map(lambda t: t[:, 0])
        pos = self.frame.position
        # The map remembers slip and shield stops exactly as it does on a mission.
        self.slip = onboard_slip(self.frame, before, self.sim.control_dt)
        self.map.mark_experience(pos, ~self.power.dead[:, 0], torch.maximum(self.slip, 0.7 * (self.shield.hindered & self.has_shield).float()),
                                 (self.frame.light > self.lit_threshold).float())
        exploring = self.mode_exploring.clone()
        count = self._scan()
        delta = (count - self.known_floor_cells).clamp(min=0) * RES**2
        self.known_floor_cells = torch.maximum(count, self.known_floor_cells)
        area = delta[:, 0] * 0.5 + delta[:, 1] * 1.25
        self.no_expand_s = torch.where(exploring & (area < 0.125), self.no_expand_s + self.sim.control_dt, 0.)
        dist = self._geodesic()
        progress = self.prev_dist - dist
        self.prev_dist = dist
        close = ((self.target - pos[:, :2]).norm(dim=1) < 0.6) & (self.map.level(pos) == self.target_level)
        reached = ~exploring & close
        r = -0.008 - 0.03 * (action - self.prev_raw_action).square().sum(1) - e_coeff * elec_w
        r -= 1.8 * (tilt - 0.35).clamp(0, 0.6) + 0.15 * hard_bump + 0.05 * (self.sim.bump[:, 0] > 1.)
        r -= self._footing_cost(cmd, tilt, self.slip)
        requested = action[:, 0].abs() * MAX_V
        r -= 0.12 * (requested - self.caution_vmax).clamp(min=0.) * (self.alpha_ema > 0.3)
        r -= self.shield_penalty * self.last_shield.float() + 0.15 * self.last_shield_gap + 0.08 * reversal.float()
        expansion = 1.1 * (area * 3 / self.span).clamp(max=2.5)
        approach = 0.35 * progress.clamp(-0.25, 0.25)
        stagnation = 0.04 * (self.no_expand_s / 8).clamp(0, 1)
        relocation = 1.6 * progress.clamp(-0.3, 0.3) + 3.5 * reached
        r += torch.where(exploring, expansion + approach - stagnation, relocation)
        stalled = exploring & (self.no_expand_s >= 10.)
        if stalled.any():
            idx = stalled.nonzero().flatten()
            self.map.mark_taboo(idx, self.target_level[idx], self.target[idx], self.now[idx])
            self.no_expand_s[idx] = 0
            self.survey = self.map.survey(now_s=self.now)
        self.mode_exploring = (exploring & ~stalled) | reached
        x, y = self.map.cell(self.target).unbind(1)
        blocked = self.survey[0][self.map.index(self.target_level), y, x] >= 40
        self.replan |= (self.steps % 10 == 0) | close | stalled | blocked
        info = dict(new_area=area * exploring, exploring=exploring, stalled=stalled, stagnation_penalty=stagnation)
        return r, reached, dist, info

    # -- stepping --------------------------------------------------------------

    def step(self, action):
        action = torch.nan_to_num(action).clamp(-1, 1)
        want = torch.where(self.delay[:, None], self.pending, action) * self.gain
        self.pending = action
        cmd = want * torch.tensor([MAX_V, MAX_W], device=self.device)
        # What the driver is told it last did: its own command under the ceiling and before the shield, as in a mission. The
        # random delay and gain of the motors stay out of it, because no mission reports those either.
        applied = action.clone()
        if self.task == "nav":
            self.nav_ceiling_steps -= 1
            expired = torch.nonzero(self.nav_ceiling_steps <= 0)[:, 0]
            if len(expired):
                self._sample_nav_ceiling(expired)
        if self.task != "explore":
            # Only the speed is capped, never the turn rate, so the same steering turns tighter under a low ceiling.
            vmax = self.caution_vmax if self.task == "frontier" else self.nav_ceiling * MAX_V
            cmd[:, 0] = cmd[:, 0].clamp(-vmax, vmax)
            applied[:, 0] = applied[:, 0].clamp(-vmax / MAX_V, vmax / MAX_V)
        if self.has_shield.any():
            safe, _ = self.shield(cmd, self.frame)
            # Its limit on acceleration also changes commands, but that is no fault of the driver. Charging for it would make
            # slowing down expensive, as every return to full speed takes over a second.
            self.last_shield = self.has_shield & self.shield.hindered
            self.last_shield_gap = torch.where(self.last_shield, (cmd - safe).square().sum(1), 0.0)
            cmd = torch.where(self.has_shield[:, None], safe, cmd)
        else:
            self.last_shield.zero_()
            self.last_shield_gap.zero_()
        return self.drive(cmd, action, applied)

    def drive(self, cmd, action=None, applied=None):
        """Apply a speed command (m/s, rad/s) with acceleration limits, then score the step.

        `action` is what the driver asked for, and `applied` what it is told it did.
        """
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

        # Track short motion legs to penalize unproductive reversals (oscillation).
        leg = pos[:, :2] - self.leg_anchor
        leg_len = leg.norm(dim=1)
        new_leg = leg_len > 0.35
        leg_dir = leg / leg_len.clamp(min=1e-4)[:, None]
        has_prev = self.prev_heading.norm(dim=1) > 0.5
        reversal = new_leg & has_prev & ((leg_dir * self.prev_heading).sum(1) < -0.7)
        self.leg_anchor = torch.where(new_leg[:, None], pos[:, :2], self.leg_anchor)
        self.prev_heading = torch.where(new_leg[:, None], leg_dir, self.prev_heading)

        broken = ~torch.isfinite(s.qpos).all(1) | ~torch.isfinite(s.qvel).all(1)
        out = (pos[:, :2] < 0).any(1) | (pos[:, :2] >= self.size).any(1)
        tipped, stuck = tilt > 0.96, self.stuck_t > 15.0
        dead = self.power.dead[:, 0]
        reached = (dist < 0.6) & (self.task == "nav")
        hard_bump = s.bump[:, 0] > 2.5 * self.roverling_weight

        elec_w = (s.motor_energy[:, 0] / s.control_dt + self.power.internal_loss_w[:, 0]).clamp(max=60)
        e_coeff = 0.0020 if self.energy_stress else 0.0008
        extra, fresh = {}, False  # fresh: the sensors were already read after this step
        if self.task == "frontier":
            r, reached, dist, extra = self._frontier_step(action, cmd, elec_w, e_coeff, tilt, hard_bump, reversal)
        else:
            r = -0.01 - 0.03 * (action - self.prev_raw_action).square().sum(1) - e_coeff * elec_w
            r -= 1.5 * (tilt - 0.38).clamp(0, 0.6) + 0.12 * hard_bump + 0.04 * (s.bump[:, 0] > 1.0)
            r -= 0.02 * (cmd[:, 0] < -0.02)
            if self.shield_penalty > 0:
                r -= self.shield_penalty * self.last_shield.float() + 0.15 * self.last_shield_gap
                r -= 0.08 * (reversal & ~reached).float()
                # Mission-like training also learns to keep all four wheels down.
                before = self.frame.position[:, :2]
                self.frame, fresh = self.onboard.read(self.power).map(lambda t: t[:, 0]), True
                r -= self._footing_cost(cmd, tilt, onboard_slip(self.frame, before, s.control_dt))
            if self.task == "nav":
                r += 1.6 * (self.prev_dist - dist).clamp(-0.3, 0.3) + 4.0 * reached
                self.prev_dist = dist
        # A ceiling that changes is not the driver's doing, so jerkiness is judged on what it asked for.
        self.prev_raw_action = action
        self.last_action = action if applied is None else applied
        terminated = tipped | out | stuck | broken | dead
        r -= self.tip_penalty * tipped + 4.0 * out + 5.0 * stuck + 2.0 * dead
        self.goals_hit += reached
        # A route from a difficult start leads nowhere further. The ordinary goals are far away or behind rock, so end here, and
        # let the value of driving straight on stand in for what would have come next.
        finished = reached & (self.route_len > 0) & (self.leg + 1 >= self.route_len) & (self.task == "nav")
        if finished.any():
            on = self.frame.position[:, :2] + 4.0 * torch.stack([torch.cos(self.frame.yaw), torch.sin(self.frame.yaw)], 1)
            self.goal[:, :2] = torch.where(finished[:, None], on, self.goal[:, :2])
        truncated = (self.steps >= self.max_steps) | finished
        done = terminated | truncated
        info = dict(reached=reached, tipped=tipped & ~broken, out=out, stuck=stuck & ~tipped, dead=dead, broken=broken, dist=dist, tilt=tilt,
                    shield_touched=self.last_shield.clone(),
                    terminated=terminated, truncated=truncated & ~terminated, goals=self.goals_hit.clone(), steps=self.steps.clone())
        info.update(extra)
        hit = torch.nonzero(reached & ~done & (self.task == "nav"))[:, 0]
        if len(hit):
            # In moving-carrot mode, keep accumulated odometry drift across chained waypoints.
            no_reloc = hit[self.carrot_mode[hit]]
            do_reloc = hit[~self.carrot_mode[hit]]
            if len(do_reloc):
                self._next_goal(do_reloc, relocalize=True)
                if fresh:
                    self.frame.position[do_reloc] = self.onboard.est[do_reloc, 0]
                    self.frame.yaw[do_reloc] = yaw_of(quat[do_reloc])
            if len(no_reloc):
                self._next_goal(no_reloc, relocalize=False)
                self.prev_heading[no_reloc] = 0.0
        if self.task == "frontier":
            obs = self._frontier_observation(scanned=True)
            # No portal after a return ends this episode, with no repeat arrival bonus.
            exhausted = reached & ~self.mode_exploring
            info["terminated"] |= exhausted
            info["truncated"] &= ~exhausted
            done |= exhausted
        else:
            obs = self.observe(read=not fresh)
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

    def __init__(self, kind="surface", seed=0, difficulty=0.4, task="nav", n_maps=4, body=None):
        maps, diff = make_maps([kind], n_maps, seed, difficulty, difficulty, body=body)
        self.env = RoverlingEnv(maps, diff, 1, task, seed, auto_reset=False, body=body)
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
