"""A full mission: the rover drives out, lowers its roverlings, and they explore, alone or as a team."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

from .bodies import resolve_body
from .coordinator import assignments
from .coverage import Coverage, Delivery
from .design import Design
from .directives import DirectiveController, MissionDirectives, PolicyKnobs
from .mapping import RES, ExplorerConfig, TwoLevelMap, adaptive_lookahead, lookahead, pursue, travel_cost
from .network import network
from .observations import FieldNotes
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
                 design=None, deadline_s=float("inf"), explorer=None, cave_only=None, focus_mask=None, directives=None, body=None):
        self.design = design or Design(strategy="shared" if coordinate else "independent")
        self.body = resolve_body(body if body is not None else getattr(worlds[0], "body_id", "moon"))
        self.explorer = explorer or ExplorerConfig()
        self.deadline_s = deadline_s
        coordinate = self.design.strategy != "independent"
        n_roverlings = self.design.roverlings or n_roverlings
        self.K, self.M, self.coordinate, self.policy = n_roverlings, len(worlds), coordinate, policy
        has_cave = worlds[0].centerline is not None
        if directives is not None:
            self.directives = directives
            self.cave_only = (directives.knobs.scope == "cave_only") and has_cave
        else:
            self.cave_only = ("deep-cave" in worlds[0].name if cave_only is None else bool(cave_only)) and has_cave
            self.directives = MissionDirectives(knobs=PolicyKnobs(scope="cave_only" if self.cave_only else "all"))
        if self.policy is not None and hasattr(self.policy, "reset_state"):
            self.policy.reset_state()
        self.world = worlds[0]
        self.sim = Sim(build_scene(True, n_roverlings, scout=self.design.scout(), gravity=self.body.gravity_m_s2), worlds, self.M, seed=seed, body=self.body)
        dev = self.dev = self.sim.tdev
        self.starts = torch.tensor(np.stack(starts), device=dev)
        idx = torch.arange(self.M, device=dev)
        self.sim.reset(idx, idx, self.starts, under=torch.zeros(self.M, dtype=torch.bool, device=dev))
        self.power = PowerSystem(self.sim, 4, body=self.body)
        self.power.reset(idx, soc)
        self.power.wh[:, 0] = self.power.capacity[0]
        if sun is not None:
            self.power.sun[:] = torch.as_tensor(np.asarray(sun), device=dev, dtype=torch.float32)
        gen = torch.Generator(dev).manual_seed(seed)
        self.onboard = Onboard(self.sim, self.design.noise, gen, self.design.drift, self.design.lidar_m)
        self.onboard.reset(idx)
        B = self.M * n_roverlings
        self.map = TwoLevelMap(B, worlds[0].size, dev)
        self.shield = SafetyShield((B,), self.onboard.dirs, self.onboard.mount[1], self.sim.control_dt, dev, gravity=self.body.gravity_m_s2)
        self.radio_rock = float(self.body.terrain.rf_rock_penetration_m)
        self.lit_threshold = max(3.0, 0.08 * self.body.solar_flux_w_m2)
        self.lamp_threshold = min(5.0, max(0.5, 0.25 * self.body.solar_flux_w_m2))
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
        self.depth_w = (self.explorer.depth_w if worlds[0].centerline is not None else 0.0) if depth_w is None else depth_w
        self.coverage = Coverage(worlds, starts, self.map.n, dev)
        # The team is told where the way into the cave runs, as it would be from orbital photos. Nothing else about the map.
        doors = [way_in(w) for w in worlds]
        self.hint = torch.tensor(np.array(doors, np.float32), device=dev).repeat_interleave(n_roverlings, 0)
        self.target_level = torch.zeros(B, dtype=torch.long, device=dev)
        self.finished = torch.zeros(B, dtype=torch.bool, device=dev)
        self.recall = False
        self.V = self.h = self.cost = self.explored = None
        self.t = 0
        self.notes = FieldNotes()
        self.record = Record() if record else None
        self.delivery = Delivery(self.coverage)
        self.with_rover, self.disabled, self.refuel, self.relay, self.courier, self.deadline_return = (
            z(dtype=torch.bool) for _ in range(6))
        self.outage, self.radio_loss = z(), z()
        self.radio_tick = -1
        self.frame = None
        self.sweeps = z()
        self.load_ema = torch.full((B,), 18.0 + self.design.hotel_w, device=dev)
        self.home_dist_m = z()
        self.pin_t = z()
        self.pin_anchor = z(2)
        self.obj_hold = z(dtype=torch.bool)
        self.own_swath = torch.zeros(B, 2, self.map.n, self.map.n, dtype=torch.bool, device=dev)
        self.peer_claims = [{} for _ in range(B)]  # b -> {peer_b: (swath_mask, timestamp_s)}
        self.directive_ctrl = DirectiveController(self.directives, self.M, n_roverlings, self.map.n, self.hint, has_cave, dev)
        if focus_mask is not None:
            fm = torch.as_tensor(focus_mask, dtype=torch.float32, device=dev)
            self.directive_ctrl.focus_mask = fm.repeat_interleave(n_roverlings, 0) if fm.shape[0] == self.M else fm
        self._apply_directive_knobs()

    def _apply_directive_knobs(self):
        knobs = self.directives.knobs
        self.cave_only = (knobs.scope == "cave_only") and (self.world.centerline is not None)
        self.shield.terrain_risk = knobs.risk == "cautious"
        self.speed_scale = 0.75 if knobs.risk == "cautious" else 1.0

    def set_directives(self, directives: MissionDirectives):
        """Hot-swap mission directives (zones, pins/roles, triggers, knobs) live mid-mission."""
        self.directives = directives
        self.directive_ctrl.apply(directives)
        self._apply_directive_knobs()

    @property
    def focus_mask(self):
        return self.directive_ctrl.focus_mask

    @focus_mask.setter
    def focus_mask(self, value):
        self.directive_ctrl.focus_mask = value

    # -- radio -----------------------------------------------------------------

    @property
    def lost(self):
        return self.disabled | self.tipped | self.power.dead[:, 1:].flatten()

    def _radio(self, route=None):
        """Exchange maps and archive only observations that reached a live carrier."""
        link, groups, connected = network([self], self.radio_rock) if route is None else route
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
        now_s = self.t * self.sim.control_dt
        self.directive_ctrl.process_triggers(self.notes.events, frame, now_s)
        knobs = self.directives.knobs
        ko_mask = self.directive_ctrl.keepout_mask
        ko_any = ko_mask if ko_mask.any() else None

        ex = self.explorer
        sun_bias = (ex.sun_w * (frame.soc < knobs.prefer_sun_below_soc).float()).repeat_interleave(2)
        cost, h, near, unknown = self.map.survey(slip_w=ex.slip_w, sun_w=sun_bias, keepout_mask=ko_any)
        # True Dijkstra mapped path distance back to the mothership (handles winding single-opening caves).
        d_grid = self.map.path_distance_to(cost, h, near, base, goal_level=0, radius_m=CHARGE_RADIUS - 0.7)
        sc_cell = self.map.cell(pos)
        sc_lv = self.map.level(frame.position)
        d_path = d_grid[self.map.index(sc_lv), sc_cell[:, 1], sc_cell[:, 0]]
        fallback = d_home * torch.where(sc_lv == 1, 1.8, 1.3)
        self.home_dist_m = torch.maximum(d_home, torch.where(d_path < 5000.0, d_path, fallback))

        cap = float(self.sim.scene.specs[1].battery_wh)
        cold = self.power.cold_factor[:, 1:].flatten()
        low = must_return(frame.soc, self.home_dist_m, cap, speed=min(self.design.max_speed, knobs.return_speed),
                          drive_w=self.load_ema, reserve=knobs.reserve_soc, cold=cold, route_factor=1.18)
        self.refuel = low | (self.refuel & (frame.soc <= 0.85))
        self.homing, sectors = assignments(self, pos, base, self.refuel)
        # A scout beneath the carrier in a tube cannot dock through the roof, and full scouts do not draw charge.
        self.at_base_level = (frame.position[:, 2] - base_xyz[:, 2]).abs() < 1.5
        need_charge = self.power.soc[:, 1:].flatten() < 0.995
        self.charging = self.homing & (d_home < CHARGE_RADIUS) & self.at_base_level & need_charge

        # Evaluate explicit directive objectives (inspect pins, transects, relay anchors) for available scouts.
        obj_override, obj_xy, obj_lv, obj_hold, obj_relay = self.directive_ctrl.step_objectives(
            pos, sc_lv, ~(self.lost | self.homing | self.relay), dt=10 * self.sim.control_dt,
        )
        self.obj_hold = obj_hold
        self.relay = self.relay | obj_relay

        # A roverling that is out of action or executing an explicit pin/relay does not claim exploration frontiers.
        lost = self.lost | self.homing | self.relay
        frontier_busy = lost | obj_override
        groups = torch.where(frontier_busy, -1 - torch.arange(len(lost), device=self.dev), self.groups)

        # Share active branch swaths over radio and retain decayed beliefs (75 s TTL) across cave radio dropouts.
        claim_ttl = 75.0
        B, n = self.M * self.K, self.map.n
        g_list = self.groups.tolist()
        lost_list = frontier_busy.tolist()
        external_claims = torch.zeros(B, 2, n, n, dtype=torch.bool, device=self.dev)
        all_peer_claims = torch.zeros(B, 2, n, n, dtype=torch.bool, device=self.dev)
        for b in range(B):
            mem = self.peer_claims[b]
            for peer in list(mem.keys()):
                if now_s - mem[peer][1] > claim_ttl:
                    del mem[peer]
            m_start = (b // self.K) * self.K
            for peer in range(m_start, m_start + self.K):
                if peer == b:
                    continue
                if g_list[b] == g_list[peer]:
                    if lost_list[peer] or not self.own_swath[peer].any():
                        mem.pop(peer, None)
                    else:
                        mem[peer] = (self.own_swath[peer].clone(), now_s)
                if peer in mem:
                    all_peer_claims[b] |= mem[peer][0]
                    if g_list[b] != g_list[peer]:
                        external_claims[b] |= mem[peer][0]

        target, level, found, swaths = self.map.choose(
            frame.position, groups, self.depth_w, self.hint, spread=ex.spread, gain_w=ex.gain_w,
            spread_w=ex.spread_w, sectors=sectors, slip_w=ex.slip_w, sun_w=ex.sun_w,
            sector_w=ex.sector_w, soc=frame.soc, external_claims=external_claims, return_swaths=True,
            focus_mask=self.focus_mask, keepout_mask=ko_any, sun_soc_threshold=knobs.prefer_sun_below_soc,
        )
        # Keep a target until it is explored, claimed by a teammate, or reached, so roverlings do not dither.
        cell = self.map.cell(self.target)
        unclaimed = (unknown.view(B, 2, n, n) & ~all_peer_claims)
        if self.focus_mask is not None:
            unclaimed = unclaimed & (self.focus_mask > 0)
        unclaimed = unclaimed.view(2 * B, n, n)
        near_unknown = torch.nn.functional.max_pool2d(unclaimed[:, None].float(), 5, 1, 2)[:, 0]
        at = self.map.index(self.target_level)
        still = near_unknown[at, cell[:, 1], cell[:, 0]] > 0
        d = (pos - self.target).norm(dim=1)
        hopeless = self.idle_t > 16.0
        for b in torch.nonzero(hopeless & self.has_target & ~obj_override)[:, 0].tolist():
            y, x = int(cell[b, 1]), int(cell[b, 0])
            self.map.grid.bad[at[b], max(y - 4, 0) : y + 5, max(x - 4, 0) : x + 5] = 1.0
        keep = self.has_target & still & (d > 1.0) & ~hopeless & found & ~obj_override
        self.target = torch.where(obj_override[:, None], obj_xy, torch.where(keep[:, None], self.target, target))
        self.target_level = torch.where(obj_override, obj_lv, torch.where(keep, self.target_level, level))
        self.has_target = (keep | found | obj_override) & ~lost
        self.own_swath = torch.where(keep[:, None, None, None], self.own_swath, swaths)
        self.own_swath[frontier_busy] = False
        fresh = ~keep
        self.idle_t = torch.where(fresh, 0.0, self.idle_t)
        self.best = torch.where(fresh, 1e9, self.best)
        done = ~self.has_target & ~lost & (self.explore_t.repeat_interleave(self.K) > self.launch_t + 10)
        self.finished = done
        goal = torch.where((self.homing | done)[:, None], base, self.target)
        cell = self.map.cell(goal)
        yy, xx = torch.meshgrid(torch.arange(n, device=self.dev), torch.arange(n, device=self.dev), indexing="ij")
        ring = torch.where((self.homing | done), CHARGE_RADIUS - 0.7, 0.4)[:, None, None]
        disc = torch.hypot((xx - cell[:, 0, None, None]) * RES, (yy - cell[:, 1, None, None]) * RES) < ring
        seeds = torch.zeros_like(near)
        seeds[self.map.index(torch.where(self.homing | done, 0, self.target_level))] = disc
        self.V, self.h, self.cost = travel_cost(self.map.optimistic(cost, near), seeds, None, h), h, cost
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
        touched = torch.zeros_like(away)
        if exploring.any():
            if self.M == 1 and self.t % round(1 / dt) == 0:
                self.notes.observe(self, f, away & ~(self.finished | self.charging | self.relay))
            self.map.update(f, self.onboard.dirs, self.onboard.mount[1], on)
            if self.t % 10 == 0 or self.V is None:
                if self.radio_tick != self.t:
                    self._radio()
                self._decide(f)
            offline = on & ~self.with_rover
            self.radio_loss += offline * dt
            self.outage = torch.where(offline, self.outage + dt, 0.0)
            start = self.map.cell(f.position[:, :2])
            path = self.map.descend(self.V, self.h, f.position, 10)
            cur_cost = self.cost[self.map.index(self.map.level(f.position))] if self.cost is not None else None
            self.way = adaptive_lookahead(path, cur_cost, self.explorer.lookahead_min, self.explorer.lookahead_max)
            self.idle_t += dt * away * ~(self.homing | self.relay)
            prog = self.V[self.map.index(self.map.level(f.position)), start[:, 1], start[:, 0]]
            better = prog < self.best - 1.0
            self.best, self.idle_t = torch.where(better, prog, self.best), torch.where(better, 0.0, self.idle_t)
            x = features(f, self.way, self.last_action, self.onboard.dirs, self.onboard.mount[1])
            if self.policy is None:
                c = pursue(goal_vector(f, self.way), self.design.max_speed * self.speed_scale)
            else:
                if hasattr(self.policy, "reset_state") and self.lost.any():
                    self.policy.reset_state(self.lost)
                c = self.policy(torch.nan_to_num(x).clamp(-5, 5)) * torch.tensor([MAX_V * self.speed_scale, MAX_W], device=self.dev)
            self.last_action = c / torch.tensor([MAX_V, MAX_W], device=self.dev)
            c, touched = self.shield(c, f)
            self.sweeps += touched & away
            at_goal = (self.homing | self.finished) & self.at_base_level & ((f.position[:, :2] - self.goal).norm(dim=1) < CHARGE_RADIUS - 0.4)
            driving = away & ~self.relay & ~self.obj_hold & ~at_goal & (f.soc > 0.01)
            # Detect when a driving scout (including while homing up a cave ramp) is pinned against an obstacle;
            # mark the cell ahead as bad so Dijkstra routes around the boulder instead of pushing into it indefinitely.
            moved_pin = (f.position[:, :2] - self.pin_anchor).norm(dim=1) > 0.35
            self.pin_anchor = torch.where(moved_pin[:, None] | ~driving[:, None], f.position[:, :2], self.pin_anchor)
            self.pin_t = torch.where(moved_pin | ~driving, 0.0, self.pin_t + dt)
            pinned = (self.pin_t > 6.0) & driving
            if pinned.any():
                lv_p = self.map.index(self.map.level(f.position))
                for b in torch.nonzero(pinned)[:, 0].tolist():
                    dvec = self.way[b] - f.position[b, :2]
                    dlen = float(dvec.norm())
                    ahead = f.position[b, :2] + (dvec / max(dlen, 1e-3)) * min(dlen, 0.75)
                    bc = self.map.cell(ahead[None])[0]
                    bx, by = int(bc[0]), int(bc[1])
                    self.map.grid.bad[lv_p[b], max(by - 2, 0) : by + 3, max(bx - 2, 0) : bx + 3] += 1.5
                    self.pin_t[b] = 0.0
            c = torch.where(driving[:, None], c, 0.0)
            cmd[:, 1:] = c.view(M, K, 2)
        s.active[:, 1:] = exploring[:, None].float() * (self.explore_t[:, None] > self.launch_t.view(M, K) + 12)
        # Roverlings only push against the rover once they are clear of it.
        s.step(cmd)
        if exploring.any():
            # Record observed slip/shield friction and sunlit ground for team-shared routing.
            w_offset = s.scene.specs[0].n_wheels
            scout_slip = s.wheel_state[:, w_offset:, 1].abs().view(M, K, -1).mean(-1).flatten()
            fric = torch.maximum((scout_slip - 0.35).clamp(0.0, 1.0), 0.7 * touched.float())
            lit_now = (f.light > self.lit_threshold).float()
            self.map.mark_experience(f.position, away & ~self.charging, fric, lit_now)
        scout_soc = self.power.soc[:, 1:]
        scout_temp = self.power.temp[:, 1:]
        self.charging &= ~self.lost & ~self.power.dead[:, 0].repeat_interleave(K) & (scout_soc.flatten() < 0.995)
        chg_mask = self.charging.view(M, K)
        # CC-CV charging taper above 80% SoC, and warm-first lockout below 273 K (prevents lithium plating).
        taper = ((1.0 - scout_soc) / 0.20).clamp(0.05, 1.0)
        warm = scout_temp >= 273.0
        max_chg = torch.minimum(torch.full_like(scout_soc, CHARGE_W), 0.75 * self.power.capacity[1:])
        delivered = chg_mask.float() * torch.where(warm, max_chg * taper, self.power.heater[1:].expand_as(scout_soc))
        self.power.charge_w[:, 1:] = torch.where(warm, delivered, 0.0)
        self.power.charge_w[:, 0] = -delivered.sum(1) * 1.25
        charge_heat = torch.zeros_like(self.power.wh)
        charge_heat[:, 1:] = torch.where(warm, 0.05 * delivered, delivered)
        charge_heat[:, 0] = 0.20 * delivered.sum(1)
        stowed = torch.zeros(M, K + 1, dtype=torch.bool, device=self.dev)
        stowed[:, 1:] = ~exploring[:, None]
        radio_tx = torch.zeros(M, K + 1, dtype=torch.bool, device=self.dev)
        radio_tx[:, 0] = exploring & self.links[:, 0, 1:].any(1)
        radio_tx[:, 1:] = (away & (self.with_rover | self.relay)).view(M, K)
        self.power.step(
            lamp_on=(self.power.light < self.lamp_threshold) & (torch.arange(K + 1, device=self.dev) > 0) & exploring[:, None],
            radio_tx=radio_tx, stowed=stowed, charge_heat_w=charge_heat,
        )
        obs_load = self.power.load_w[:, 1:].flatten().clamp(5.0, 60.0)
        self.load_ema = torch.where(away & ~self.charging, 0.95 * self.load_ema + 0.05 * obs_load, self.load_ema)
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
                    explored=self.explored, status=self._status(), observations=self.notes.recent(self.t * self.sim.control_dt),
                    body=self.body.name, body_id=self.body.id)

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
        return dict(body=self.body.summary(), observations=self.notes.events, directives=self.directive_ctrl.status(),
                    recovered_percent=share(delivery["recovered_pct"] / 100),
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
