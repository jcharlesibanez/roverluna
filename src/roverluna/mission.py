"""A full mission: the rover drives out, lowers its roverlings, and they explore, alone or as a team."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from .coordinator import assignments
from .coverage import Coverage, Delivery
from .design import Design
from .mapping import RES, TwoLevelMap, lookahead, pursue, travel_cost
from .network import network
from .physics import Sim, quat_rotate, yaw_of
from .power import PowerSystem
from .robots import build_scene
from .safety import SafetyShield, must_return
from .sensors import MAX_V, MAX_W, Onboard, features, goal_vector
from .sites import mission_world  # noqa: F401
from .terrain import World

DRIVE_OUT, LOWER, RELEASE, EXPLORE = 0, 1, 2, 3
LEVEL_SPLIT = 1.7  # m below the land around it where the map's lower level begins
RADIO_RANGE, RADIO_ROCK = 60.0, 1.5  # m of open path, m of rock the signal survives
CHARGE_RADIUS, CHARGE_W = 3.2, 60.0


def way_in(world, points=8):
    """Places along the ramp, from its top to where the roof begins, as (points, 2). NaN if there is no cave."""
    if world.centerline is None:
        return np.full((points, 2), np.nan)
    c = world.centerline
    i = np.minimum((c[:, :2] / world.res).astype(int), len(world.S) - 1)
    roofed = (world.hole < 0.5) & (world.C - world.F > 0.5)
    end = int(np.argmax(roofed[i[:, 1], i[:, 0]]))
    return c[np.linspace(0, end, points).round().astype(int), :2]


def orbital_map(world: World, n):
    """Heights as an orbiter would know them, without anything smaller than several metres, for n x n map cells."""
    step = 5
    z = gaussian_filter(world.ground[::step, ::step], 5.0 / (step * world.res))
    g = (np.arange(n) + 0.5) * RES / (step * world.res)
    return map_coordinates(z, np.meshgrid(g, g, indexing="ij"), order=1, mode="nearest").astype(np.float32)


@dataclass
class Record:
    """What a mission leaves behind, for scoring and rendering."""

    rows: list = field(default_factory=list)  # one snapshot per control step
    maps: list = field(default_factory=list)  # who saw what, every tenth step


class Mission:
    """Runs `nenv` copies of a mission at once, one per world, each with its own rover and roverlings."""

    def __init__(self, worlds, starts, policy, n_roverlings=4, coordinate=True, sun=None, soc=1.0, seed=0, record=False, drive_out=3.0, depth_w=None,
                 design=None, deadline_s=float("inf")):
        self.design = design or Design(strategy="shared" if coordinate else "independent")
        self.deadline_s = deadline_s
        coordinate = self.design.strategy != "independent"
        n_roverlings = self.design.roverlings or n_roverlings
        self.K, self.M, self.coordinate, self.policy = n_roverlings, len(worlds), coordinate, policy
        self.world = worlds[0]
        self.sim = Sim(build_scene(True, n_roverlings, scout=self.design.scout()), worlds, self.M, seed=seed)
        dev = self.dev = self.sim.tdev
        self.starts = torch.tensor(np.stack(starts), device=dev)
        idx = torch.arange(self.M, device=dev)
        self.sim.reset(idx, idx, self.starts, under=torch.zeros(self.M, dtype=torch.bool, device=dev))
        self.power = PowerSystem(self.sim, 4)
        self.power.reset(idx, soc)
        self.power.wh[:, 0] = self.power.capacity[0]
        if sun is not None:
            self.power.sun[:] = torch.as_tensor(np.asarray(sun), device=dev, dtype=torch.float32)
        gen = torch.Generator(dev).manual_seed(seed)
        self.onboard = Onboard(self.sim, self.design.noise, gen, self.design.drift, self.design.lidar_m)
        self.onboard.reset(idx)
        B = self.M * n_roverlings
        self.map = TwoLevelMap(B, worlds[0].size, dev)
        self.shield = SafetyShield((B,), self.onboard.dirs, self.onboard.mount[1], self.sim.control_dt, dev)
        self.phase = torch.zeros(self.M, dtype=torch.long, device=dev)
        self.phase_t = torch.zeros(self.M, device=dev)
        self.park = self.starts[:, :2] + drive_out * torch.stack([torch.cos(self.starts[:, 2]), torch.sin(self.starts[:, 2])], 1)
        self.bays = torch.tensor(self.sim.scene.bay_act, device=dev)
        self.welds = torch.tensor(self.sim.scene.welds, device=dev)
        z = lambda *s, **k: torch.zeros(B, *s, device=dev, **k)
        self.target, self.way, self.last_action = z(2), z(2), z(2)
        self.has_target, self.homing, self.tipped, self.charging = (z(dtype=torch.bool) for _ in range(4))
        self.idle_t, self.best = z(), torch.full((B,), 1e9, device=dev)
        self.groups = torch.arange(B, device=dev)
        self.links = torch.zeros(self.M, n_roverlings + 1, n_roverlings + 1, dtype=torch.bool, device=dev)
        self.launch_t = torch.arange(n_roverlings, device=dev).repeat(self.M) * 5.0
        self.explore_t = torch.zeros(self.M, device=dev)
        self.land = torch.tensor(np.stack([orbital_map(w, self.map.n) for w in worlds]), device=dev)
        # Caves come first, unless told otherwise.
        self.depth_w = (12.0 if worlds[0].centerline is not None else 0.0) if depth_w is None else depth_w
        self.coverage = Coverage(worlds, starts, self.map.n, dev)
        # The team is told where the way into the cave runs, as it would be from orbital photos. Nothing else about the map.
        doors = [way_in(w) for w in worlds]
        self.hint = torch.tensor(np.array(doors, np.float32), device=dev).repeat_interleave(n_roverlings, 0)
        self.target_level = torch.zeros(B, dtype=torch.long, device=dev)
        self.finished = torch.zeros(B, dtype=torch.bool, device=dev)
        self.recall = False
        self.V = self.explored = None
        self.t = 0
        self.record = Record() if record else None
        self.delivery = Delivery(self.coverage)
        self.with_rover, self.disabled, self.refuel, self.relay, self.courier, self.deadline_return = (
            z(dtype=torch.bool) for _ in range(6))
        self.outage, self.radio_loss = z(), z()
        self.radio_tick = -1
        self.frame = None
        self.sweeps = z()

    # -- radio -----------------------------------------------------------------

    @property
    def lost(self):
        return self.disabled | self.tipped | self.power.dead[:, 1:].flatten()

    def _radio(self, route=None):
        """Exchange maps and archive only observations that reached a live carrier."""
        link, groups, connected = network([self], RADIO_ROCK) if route is None else route
        self.links = link
        self.with_rover = connected[:, 1:].flatten()
        self.delivery.collect(self.map, self.with_rover)
        self.radio_tick = self.t
        n = self.K + 1 if route is None else link.size(-1)
        if not self.coordinate:
            self.groups = torch.arange(self.M * self.K, device=self.dev)
            return
        self.groups = (torch.arange(self.M, device=self.dev)[:, None] * n + groups[:, 1:]).reshape(-1)
        g = self.groups.tolist()
        for a in range(len(g)):
            for b in range(a + 1, min(len(g), (a // self.K + 1) * self.K)):
                if g[a] == g[b]:
                    self.map.merge(a, b)

    # -- decisions, every 2 s ----------------------------------------------------

    def _decide(self, frame):
        pos = frame.position[:, :2]
        base_xyz = self.sim.pose()[0][:, 0].repeat_interleave(self.K, 0)
        base = base_xyz[:, :2]
        d_home = (pos - base).norm(dim=1)
        cap = float(self.sim.scene.specs[1].battery_wh)
        low = must_return(frame.soc, d_home, cap, speed=min(self.design.max_speed, 0.2),
                          drive_w=18.0 + self.design.hotel_w)
        self.refuel = low | (self.refuel & (frame.soc <= 0.85))
        self.homing, sectors = assignments(self, pos, base, self.refuel)
        # A scout beneath the carrier in a tube cannot dock through the roof.
        self.at_base_level = (frame.position[:, 2] - base_xyz[:, 2]).abs() < 1.5
        self.charging = self.homing & (d_home < CHARGE_RADIUS) & self.at_base_level
        # A roverling that is out of action must not keep the others away from the place it was heading for.
        lost = self.lost | self.homing | self.relay
        groups = torch.where(lost, -1 - torch.arange(len(lost), device=self.dev), self.groups)
        target, level, found = self.map.choose(frame.position, groups, self.depth_w, self.hint, sectors=sectors)
        # Keep a target until it is explored or reached, so roverlings do not dither.
        cell = self.map.cell(self.target)
        cost, h, near, unknown = self.map.survey()
        near_unknown = torch.nn.functional.max_pool2d(unknown[:, None].float(), 5, 1, 2)[:, 0]
        at = self.map.index(self.target_level)
        still = near_unknown[at, cell[:, 1], cell[:, 0]] > 0
        d = (pos - self.target).norm(dim=1)
        hopeless = self.idle_t > 16.0
        for b in torch.nonzero(hopeless & self.has_target)[:, 0].tolist():
            y, x = int(cell[b, 1]), int(cell[b, 0])
            self.map.grid.bad[at[b], max(y - 4, 0) : y + 5, max(x - 4, 0) : x + 5] = 1.0
        keep = self.has_target & still & (d > 1.0) & ~hopeless & found
        self.target = torch.where(keep[:, None], self.target, target)
        self.target_level = torch.where(keep, self.target_level, level)
        self.has_target = (keep | found) & ~lost
        fresh = ~keep
        self.idle_t = torch.where(fresh, 0.0, self.idle_t)
        self.best = torch.where(fresh, 1e9, self.best)
        done = ~self.has_target & ~lost & (self.explore_t.repeat_interleave(self.K) > self.launch_t + 10)
        self.finished = done
        goal = torch.where((self.homing | done)[:, None], base, self.target)
        cell = self.map.cell(goal)
        n = cost.shape[-1]
        yy, xx = torch.meshgrid(torch.arange(n, device=self.dev), torch.arange(n, device=self.dev), indexing="ij")
        ring = torch.where((self.homing | done), CHARGE_RADIUS - 0.7, 0.4)[:, None, None]
        disc = torch.hypot((xx - cell[:, 0, None, None]) * RES, (yy - cell[:, 1, None, None]) * RES) < ring
        seeds = torch.zeros_like(near)
        seeds[self.map.index(torch.where(self.homing | done, 0, self.target_level))] = disc
        self.V, self.h = travel_cost(self.map.optimistic(cost, near), seeds, None, h), h
        self.goal = goal

    def _rover_cmd(self, pose, yaw):
        """Drive to the parking spot, then stay put with the wheels locked."""
        d = self.park - pose[:, 0, :2]
        c, s = torch.cos(yaw[:, 0]), torch.sin(yaw[:, 0])
        g = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        cmd = pursue(g, 0.25) * torch.tensor([1.0, 0.2], device=self.dev)
        go = (self.phase == DRIVE_OUT)[:, None]
        return torch.where(go, cmd, 0.0), g[:, 0]

    @torch.no_grad()
    def step(self):
        s, K, M = self.sim, self.K, self.M
        dt = s.control_dt
        pose, quat = s.pose()
        yaw = yaw_of(quat)
        frame = self.frame = self.onboard.read(self.power)
        cmd = torch.zeros(M, K + 1, 2, device=self.dev)
        cmd[:, 0], ahead = self._rover_cmd(pose, yaw)

        # Deployment sequence.
        self.phase_t += dt
        nxt = ((self.phase == DRIVE_OUT) & ((ahead < 0.15) | (self.phase_t > 40))) | ((self.phase == LOWER) & (self.phase_t > 12)) | ((self.phase == RELEASE) & (self.phase_t > 4))
        rel = nxt & (self.phase == LOWER)
        if rel.any():
            e = torch.nonzero(rel)[:, 0]
            s.eq_active[e[:, None], self.welds] = False
            c = self.map.cell(pose[e, 0, :2])
            # The orbital map gives the shape of the land, and the ground under the rover gives its height.
            datum = pose[e, 0, 2] - 0.9 - self.land[e, c[:, 1], c[:, 0]]
            mine = (e[:, None] * K + torch.arange(K, device=self.dev)).flatten()
            self.map.set_split(mine, (self.land[e] + (datum - LEVEL_SPLIT)[:, None, None]).repeat_interleave(K, 0))
            self.onboard.reset(e)  # roverlings localize against the rover as they are released
        drop = torch.where(self.phase == LOWER, -0.90 * (self.phase_t / 11).clamp(0, 1), torch.where(self.phase >= RELEASE, -0.90 * (1 - (self.phase_t / 4).clamp(0, 1)), 0.0))
        drop = torch.where(self.phase == EXPLORE, 0.0, drop)
        s.ctrl[:, self.bays] = drop[:, None]
        self.phase = self.phase + nxt.long()
        self.phase_t = torch.where(nxt, 0.0, self.phase_t)
        exploring = self.phase == EXPLORE
        self.explore_t += dt * exploring

        f = frame.map(lambda t: t[:, 1:].flatten(0, 1))
        on = exploring.repeat_interleave(K) & ~self.lost
        # Roverlings leave one at a time so they do not collide beside the rover.
        away = on & (self.explore_t.repeat_interleave(K) > self.launch_t)
        if exploring.any():
            self.map.update(f, self.onboard.dirs, self.onboard.mount[1], on)
            if self.t % 10 == 0 or self.V is None:
                if self.radio_tick != self.t:
                    self._radio()
                self._decide(f)
            offline = on & ~self.with_rover
            self.radio_loss += offline * dt
            self.outage = torch.where(offline, self.outage + dt, 0.0)
            start = self.map.cell(f.position[:, :2])
            self.way = lookahead(self.map.descend(self.V, self.h, f.position, 10), 2.2)
            self.idle_t += dt * away * ~(self.homing | self.relay)
            prog = self.V[self.map.index(self.map.level(f.position)), start[:, 1], start[:, 0]]
            better = prog < self.best - 1.0
            self.best, self.idle_t = torch.where(better, prog, self.best), torch.where(better, 0.0, self.idle_t)
            x = features(f, self.way, self.last_action, self.onboard.dirs, self.onboard.mount[1])
            if self.policy is None:
                c = pursue(goal_vector(f, self.way), self.design.max_speed)
            else:
                c = self.policy(torch.nan_to_num(x).clamp(-5, 5)) * torch.tensor([MAX_V, MAX_W], device=self.dev)
            self.last_action = c / torch.tensor([MAX_V, MAX_W], device=self.dev)
            c, touched = self.shield(c, f)
            self.sweeps += touched & away
            at_goal = (self.homing | self.finished) & self.at_base_level & ((f.position[:, :2] - self.goal).norm(dim=1) < CHARGE_RADIUS - 0.4)
            c = torch.where((away & ~self.relay & ~at_goal & (f.soc > 0.01))[:, None], c, 0.0)
            cmd[:, 1:] = c.view(M, K, 2)
        s.active[:, 1:] = exploring[:, None].float() * (self.explore_t[:, None] > self.launch_t.view(M, K) + 12)
        # Roverlings only push against the rover once they are clear of it.
        s.step(cmd)
        self.charging &= ~self.lost & ~self.power.dead[:, 0].repeat_interleave(K)
        self.power.charge_w[:, 1:] = self.charging.view(M, K) * CHARGE_W
        self.power.charge_w[:, 0] = -self.charging.view(M, K).sum(1) * CHARGE_W * 1.25
        self.power.step(lamp_on=(self.power.light < 5.0) & (torch.arange(K + 1, device=self.dev) > 0) & exploring[:, None])
        up = quat_rotate(s.pose()[1], torch.tensor([0.0, 0, 1], device=self.dev))[..., 2]
        self.tipped |= (up[:, 1:].reshape(-1) < 0.5) & exploring.repeat_interleave(K)
        self.t += 1
        if self.record is not None:
            self._log()

    def team_area(self):
        """Ground area seen by at least one roverling of each mission (m^2). A tube and the surface above it both count."""
        return self.map.known.view(self.M, self.K, -1).any(1).sum(1).float() * RES * RES

    def _status(self):
        """What each robot of the first mission is doing, in plain words."""
        phase, K = int(self.phase[0]), self.K
        away = (self.explore_t[0] > self.launch_t[:K]).tolist()
        flags = [v[:K].tolist() for v in (self.tipped, self.homing, self.charging, self.finished)] + [self._under_roof()]
        dead = self.power.dead[0].tolist()
        out = [["Driving out", "Unloading", "Unloading", "Parked"][phase]]
        for s, (tipped, homing, charging, done, deep) in enumerate(zip(*flags)):
            if phase < EXPLORE:
                out.append("On the rover" if phase < RELEASE else "Ready")
            elif self.disabled[s]:
                out.append("Disabled")
            elif tipped:
                out.append("Tipped over")
            elif dead[s + 1]:
                out.append("Out of power")
            elif charging:
                out.append("Charging")
            elif self.deadline_return[s] or self.recall:
                out.append("Returning")
            elif self.courier[s]:
                out.append("Delivering data")
            elif self.relay[s]:
                out.append("Relaying")
            elif homing:
                out.append("Going to charge")
            elif not away[s]:
                out.append("Ready")
            elif done:
                out.append("Finished")
            else:
                out.append("In the cave" if deep else "Exploring")
        return out

    def _under_roof(self):
        w, p = self.world, self.sim.pose()[0][0, 1:].cpu().numpy()
        i = np.clip((p[:, :2] / w.res).astype(int), 0, w.S.shape[0] - 1)
        x, y = i[:, 0], i[:, 1]
        return ((w.hole[y, x] < 0.5) & (p[:, 2] < w.C[y, x]) & (w.C[y, x] - w.F[y, x] > 0.5)).tolist()

    def snapshot(self):
        """Everything a viewer needs about the first mission, as plain numbers."""
        if self.t % 5 == 1 or self.explored is None:
            self.explored = [float(x[0]) for x in self.coverage(self.map)]
        p, q = self.sim.pose()
        n = lambda v: v[0].cpu().numpy().copy()
        return dict(qpos=n(self.sim.qpos), t=self.t * self.sim.control_dt, phase=int(self.phase[0]), pos=n(p), yaw=n(yaw_of(q)), soc=n(self.power.soc),
                    solar=n(self.power.solar_w), light=n(self.power.light), links=n(self.links), area=float(self.team_area()[0]),
                    explored=self.explored, status=self._status())

    def seen_by(self):
        """Map of who saw each cell first-hand: 0 for nobody, else the roverling's number."""
        k = self.map.mine[: self.K]
        return torch.where(k.any(0), k.float().argmax(0) + 1, 0).cpu().numpy().astype(np.uint8)

    def _log(self):
        r = self.record
        r.rows.append(self.snapshot())
        if (self.t - 1) % 10 == 0:
            r.maps.append(self.seen_by())

    def summary(self):
        K = self.K
        share = lambda v: [None if x != x else round(100 * float(x), 1) for x in v]
        every, _, cave = self.coverage(self.map)
        delivery = Delivery.scores([self.delivery])
        return dict(recovered_percent=share(delivery["recovered_pct"] / 100),
                    recovered_cave_percent=share(delivery["recovered_cave_pct"] / 100),
                    verified_percent=share(delivery["verified_pct"] / 100),
                    explored_percent=share(every), cave_percent=share(cave), area_m2=[round(float(a), 1) for a in self.team_area()], tipped=int(self.tipped.sum()),
                    dead=int(self.power.dead[:, 1:].sum()), roverlings=self.M * K,
                    out_of_contact_s=round(float(self.radio_loss.mean()), 1), shield_share=round(float(self.sweeps.mean()) / max(self.t, 1), 3))


def run(mission: Mission, seconds, recall_s=0.0, progress=None):
    """Run for a mission time. In the last `recall_s` seconds the roverlings drive back to the rover."""
    # Decimal minute inputs can land one floating-point unit below an exact step.
    steps = int(np.nextafter(seconds / mission.sim.control_dt, np.inf))
    mission.deadline_s = seconds
    for k in range(steps):
        mission.recall = recall_s > 0 and k >= steps - int(recall_s / mission.sim.control_dt)
        mission.step()
        if progress and k % 100 == 99:
            progress(k * mission.sim.control_dt, mission)
    if isinstance(mission, Mission) and steps:
        mission._radio()
    return mission.summary()
