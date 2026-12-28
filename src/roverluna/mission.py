"""A full mission: the rover drives out, lowers its roverlings, and they explore, alone or as a team."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .bodies import resolve_body
from .coordinator import CaveCoordinator, assignments, elect_leaders
from .coverage import MissionObserver
from .design import Design
from .directives import DirectiveController, MissionDirectives, PolicyKnobs
from .mapping import BIG, RES, ExplorerConfig, TwoLevelMap, adaptive_lookahead, extract_local_sketch, pursue, terrain_caution_alpha, travel_cost
from .localize import Localizer
from .network import network
from .observations import FieldNotes
from .physics import Sim, quat_rotate, yaw_of
from .power import PowerSystem
from .robots import build_scene
from .safety import SafetyShield, must_return
from .sensors import MAX_V, MAX_W, Onboard, SensorFrame, alpha_from_features, features, frontier_features, goal_vector, onboard_slip
from .sites import mission_world  # noqa: F401
from .terrain import World

DRIVE_OUT, LOWER, RELEASE, EXPLORE = 0, 1, 2, 3
LEVEL_SPLIT = 1.7  # m below the land around it where the map's lower level begins
RADIO_RANGE, RADIO_ROCK = 60.0, 1.5  # m of open path, m of rock the signal survives
CHARGE_RADIUS, CHARGE_W = 3.2, 60.0
RIM_MARGIN = 2.5  # m that wheels stay back from the rim of a sheer pit. Odometry can be a metre out.


def way_in(world, points=8):
    """Places from the top of the ramp to where the roof begins, as (points, 2). NaN if there is no cave.

    Where the way in is a sheer pit, they lead over its rim and across its floor to the mouth of the tube.
    """
    if world.centerline is None:
        return np.full((points, 2), np.nan)
    c = world.centerline
    i = np.minimum((c[:, :2] / world.res).astype(int), len(world.S) - 1)
    roofed = (world.hole < 0.5) & (world.C - world.F > 0.5)
    end = int(np.argmax(roofed[i[:, 1], i[:, 0]]))
    return c[np.linspace(0, end, points).round().astype(int), :2]


def pit_rim(world: World, n):
    """The n x n map cells in a sheer pit or too close to its rim, which an orbiter would show. None if there is no such pit."""
    if world.landing is None:
        return None
    i = np.minimum(((np.arange(n) + 0.5) * RES / world.res).astype(int), len(world.S) - 1)
    return (distance_transform_edt(world.hole < 0.5) * world.res < RIM_MARGIN)[np.ix_(i, i)]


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
                 design=None, deadline_s=float("inf"), explorer=None, cave_only=None, focus_mask=None, directives=None, body=None, observe=True, localize=True):
        """With localize, scouts correct their odometry by matching lidar scans. Without it, they trust it as it drifts."""
        self.design = design or Design(strategy="shared" if coordinate else "independent")
        self.body = resolve_body(body if body is not None else getattr(worlds[0], "body_id", "moon"))
        self.explorer = explorer or ExplorerConfig.published()
        self.deadline_s = deadline_s
        coordinate = self.design.strategy != "independent"
        n_roverlings = self.design.roverlings or n_roverlings
        if not 1 <= n_roverlings <= 4:
            raise ValueError("One mothership carries 1 to 4 roverlings")
        self.K, self.M, self.coordinate, self.policy = n_roverlings, len(worlds), coordinate, policy
        has_cave = worlds[0].centerline is not None
        # Wheels cannot get into a sheer pit, so by default its team surveys the ground around it.
        sheer = any(w.landing is not None for w in worlds)
        if directives is not None:
            self.directives = directives
            self.cave_only = (directives.knobs.scope == "cave_only") and has_cave
        else:
            self.cave_only = (not sheer if cave_only is None else bool(cave_only)) and has_cave
            self.directives = MissionDirectives(knobs=PolicyKnobs(scope="cave_only" if self.cave_only else "all"))
        if self.policy is not None and hasattr(self.policy, "reset_state"):
            self.policy.reset_state()
        self.policy_state = None
        self.brake = self.tip_risk = None  # what a driver with a brake does with it, and how likely it thinks a fall is. For people watching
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
        self.localizer = Localizer(B, self.onboard.dirs, self.onboard.mount[1], dev, self.sim.control_dt) if localize else None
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
        self.observer = MissionObserver(worlds, starts, self.map.n, dev) if observe else None
        self.received = TwoLevelMap(self.M, worlds[0].size, dev)
        # The team is told where the way into the cave runs, as it would be from orbital photos. Nothing else about the map.
        doors = [way_in(w) for w in worlds]
        self.hint = torch.tensor(np.array(doors, np.float32), device=dev).repeat_interleave(n_roverlings, 0)
        self.target_level = torch.zeros(B, dtype=torch.long, device=dev)
        self.ingress = torch.zeros(B, dtype=torch.bool, device=dev)
        self.ramp_score = None
        if has_cave:
            axis = (torch.arange(self.map.n, device=dev) + 0.5) * RES
            dx = axis[None, None, :] - self.hint[:, 0, 0, None, None]
            dy = axis[None, :, None] - self.hint[:, 0, 1, None, None]
            ramp = self.hint[:, -1] - self.hint[:, 0]
            direction = ramp / ramp.norm(dim=1, keepdim=True).clamp(min=0.1)
            ux, uy = direction[:, 0, None, None], direction[:, 1, None, None]
            along, across = dx * ux + dy * uy, (dy * ux - dx * uy).abs()
            self.ramp_score = along - 1.8 * across
        self.finished = torch.zeros(B, dtype=torch.bool, device=dev)
        self.recall = False
        self.V = self.h = self.cost = self.explored = None
        self.t = 0
        self.notes = FieldNotes()
        self.record = Record() if record else None
        self.trace = None  # a dict here collects what each step worked with, for blackbox.py. It never changes a decision.
        self.coordinator = CaveCoordinator(B)
        self.aims = self.coordinator.aims
        self.leader_of = torch.full((B,), -1, device=dev, dtype=torch.long)
        self.is_leader, self.done_exploring, self.backtracking_rally, self.mode_exploring = (z(dtype=torch.bool) for _ in range(4))
        self.at_base_level, self.at_berth, self.driving, self.probing = (z(dtype=torch.bool) for _ in range(4))
        self.rally_xy, self.rally_level = z(2), z(dtype=torch.long)
        self.known_floor_cells, self.no_expand_s, self.exploring_active_s, self.stagnant_s = z(), z(), z(), z()
        self.unuploaded_m2, self.block_s = z(), z()
        self.alpha_ema, self.slip, self.prev_xy = z(), z(), None  # caution for the driver, and onboard wheel slip
        self.alpha_s, self.rough_s, self.cruise_s = z(), z(), z()  # how long the network and the cruise controller drove
        self.portals = self.partition_mask = None
        self.open_frontiers = 0
        self.last_decision = -1
        self.decision_due = False
        self.last_lost = z(dtype=torch.bool)
        self.prev_recall = False
        angles = self.starts[:, 2:3] + torch.pi * torch.tensor([0.65, -0.65, 0.85, -0.85], device=dev)[:self.K]
        self.berths = (self.park[:, None] + 2.0 * torch.stack((angles.cos(), angles.sin()), 2)).flatten(0, 1)
        self.parking = self.berths.clone()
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
        off_limits = None
        if sheer:
            off_limits = torch.zeros(B, 2, self.map.n, self.map.n, dtype=torch.bool, device=dev)
            for e, w in enumerate(worlds):
                if w.landing is not None:
                    off_limits[e * n_roverlings : (e + 1) * n_roverlings, 0] = torch.as_tensor(pit_rim(w, self.map.n), device=dev)
        self.directive_ctrl = DirectiveController(self.directives, self.M, n_roverlings, self.map.n, self.hint, has_cave, dev, off_limits)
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
        self.ingress.zero_()
        self._apply_directive_knobs()
        self.decision_due = True

    @property
    def focus_mask(self):
        return self.directive_ctrl.focus_mask

    @focus_mask.setter
    def focus_mask(self, value):
        self.directive_ctrl.focus_mask = value

    def _focus(self):
        """Where frontiers count now. In a cave-only mission the ground around the ramp stops counting for scouts that know
        the mouth of the cave, or they would drive around the rim of the pit instead of going in."""
        focus = self.focus_mask
        if focus is None or not self.cave_only or self.directives.zones or self.directive_ctrl.dynamic_zones:
            return focus
        c = self.map.cell(self.hint[:, -1])
        seen = torch.stack([self.map.known[b, :, max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3].any() for b, (x, y) in enumerate(c.tolist())])
        self.ingress = ~seen
        focus = focus.clone()
        focus[seen, 0] = 0.0
        return focus

    # -- radio -----------------------------------------------------------------

    @property
    def coverage(self):
        return self.observer.coverage

    @property
    def delivery(self):
        return self.observer.delivery

    @property
    def final_return(self):
        return self.done_exploring | self.deadline_return | self.recall

    @property
    def lost(self):
        return self.disabled | self.tipped | self.power.dead[:, 1:].flatten()

    def _radio(self, route=None):
        """Exchange maps and archive only observations that reached a live carrier."""
        link, groups, connected = network([self], self.radio_rock) if route is None else route
        self.links = link
        self.with_rover = connected[:, 1:].flatten()
        self.received.receive(self.map, self.with_rover)
        if self.observer is not None:
            self.delivery.collect(self.map, self.with_rover)
        self.unuploaded_m2[self.with_rover] = 0
        self.radio_tick = self.t
        n = self.K + 1 if route is None else link.size(-1)
        if not self.coordinate:
            self.groups = torch.arange(self.M * self.K, device=self.dev)
            self._send_notes()
            return
        self.groups = (torch.arange(self.M, device=self.dev)[:, None] * n + groups[:, 1:]).reshape(-1)
        if self.localizer is not None:
            self.localizer.share(self.groups)
        self._send_notes()
        g = self.groups.tolist()
        # Gather then broadcast. Pairwise swaps alone leave the first
        # participant missing updates from the last in groups larger than two.
        for group in set(g):
            members = [i for i, value in enumerate(g) if value == group]
            for b in members[1:] + members[1:-1]:
                self.map.merge(members[0], b)

    def _send_notes(self):
        if self.notes.events:
            self.notes.exchange(self.t * self.sim.control_dt, self.groups.tolist(), self.with_rover.tolist())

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
        decision_dt = (self.t - self.last_decision) * self.sim.control_dt if self.last_decision >= 0 else 0.
        self.last_decision = self.t
        self.prev_recall = self.recall
        self.last_lost = self.lost.clone()
        self.decision_due = False

        ex = self.explorer
        sun_bias = (ex.sun_w * (frame.soc < knobs.prefer_sun_below_soc).float()).repeat_interleave(2)
        survey = self.map.survey(slip_w=ex.slip_w, sun_w=sun_bias, keepout_mask=ko_any, now_s=now_s)
        cost, h, near, _ = survey
        # True Dijkstra mapped path distance back to the mothership (handles winding single-opening caves).
        d_grid = self.map.path_distance_to(cost, h, near, base, goal_level=0, radius_m=CHARGE_RADIUS - 0.7)
        sc_cell = self.map.cell(pos)
        sc_lv = self.map.level(frame.position)
        d_path = d_grid[self.map.index(sc_lv), sc_cell[:, 1], sc_cell[:, 0]]
        fallback = d_home * torch.where(sc_lv == 1, 1.8, 1.3)
        self.home_dist_m = torch.maximum(d_home, torch.where(d_path < BIG * RES, d_path, fallback))

        cap = float(self.sim.scene.specs[1].battery_wh)
        cold = self.power.cold_factor[:, 1:].flatten()
        low = must_return(frame.soc, self.home_dist_m, cap, speed=min(self.design.max_speed, knobs.return_speed),
                          drive_w=self.load_ema, reserve=knobs.reserve_soc, cold=cold, route_factor=1.18)
        self.refuel = low | (self.refuel & (frame.soc <= 0.85))
        self.done_exploring |= (frame.soc <= 0.03) & ~self.lost
        self.homing, sectors = assignments(self, pos, base, self.refuel | self.finished)
        self.leader_of = elect_leaders(self)
        self.is_leader = self.leader_of == torch.arange(1, self.K + 1, device=self.dev).repeat(self.M)
        # A returning scout that reaches its junction is available for
        # reassignment immediately after this radio exchange.
        reunion = self.backtracking_rally & ((pos - self.rally_xy).norm(dim=1) < 0.9) & (sc_lv == self.rally_level)
        for b in reunion.nonzero().flatten().tolist():
            self.aims[b].anchor_xy, self.aims[b].siblings = None, ()
        self.backtracking_rally &= ~reunion

        # Evaluate explicit directive objectives (inspect pins, transects, relay anchors) for available scouts.
        obj_override, obj_xy, obj_lv, obj_hold, obj_relay = self.directive_ctrl.step_objectives(
            pos, sc_lv, ~(self.lost | self.homing | self.relay), dt=decision_dt,
        )
        self.obj_hold = obj_hold
        self.relay = self.relay | obj_relay

        # A roverling that is out of action or executing an explicit pin/relay does not claim exploration frontiers.
        lost = self.lost | self.homing | self.relay
        frontier_busy = lost | obj_override | self.backtracking_rally
        groups = torch.where(frontier_busy, -1 - torch.arange(len(lost), device=self.dev), self.groups)

        # Share active branch swaths over radio and retain decayed beliefs (75 s TTL) across cave radio dropouts.
        claim_ttl = 75.0
        B, n = self.M * self.K, self.map.n
        g_list = self.groups.tolist()
        lost_list = frontier_busy.tolist()
        focus = self._focus()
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

        self.portals = self.map.portals(now_s, focus, ko_any, survey)
        origin = torch.zeros_like(near)
        origin[self.map.index(sc_lv), sc_cell[:, 1], sc_cell[:, 0]] = True
        distances = travel_cost(cost, origin, heights=h)
        self.reachable_portals = self.portals.peaks & (distances < BIG / 2)
        self.open_frontiers = int(self.reachable_portals[:2*self.K].view(self.K, 2, n, n).any(0).sum())
        # A single shared entrance is transit, even when opposing rim edges
        # look like separate tunnels. Follow the known ramp until the brow
        # is observed, then allow the leader to split the cave branches.
        planning_groups = torch.where(self.ingress, -1, groups)
        self.partition_mask = self.coordinator.partition(self, frame.position, planning_groups, survey, self.portals, distances, now_s)
        if self.ingress.any():
            reachable = self.reachable_portals.view(B, 2, n, n)
            score = self.ramp_score[:, None].expand_as(reachable).masked_fill(~reachable, -BIG)
            best = score.flatten(1).amax(1)
            self.partition_mask[self.ingress] = (score >= best[:, None, None, None] - 1.2)[self.ingress]
        target, level, found, swaths = self.map.choose(
            frame.position, groups, self.depth_w, self.hint, spread=ex.spread, gain_w=ex.gain_w,
            spread_w=ex.spread_w, sectors=sectors, slip_w=ex.slip_w, sun_w=ex.sun_w,
            sector_w=ex.sector_w, soc=frame.soc, external_claims=external_claims, return_swaths=True,
            focus_mask=focus, keepout_mask=ko_any, sun_soc_threshold=knobs.prefer_sun_below_soc,
            now_s=now_s, survey=survey, portals=self.portals, partition_mask=self.partition_mask, distances=distances,
        )
        # Keep a target until it is explored, claimed by a teammate, or reached, so roverlings do not dither.
        cell = self.map.cell(self.target)
        at = self.map.index(self.target_level)
        valid = (self.portals.boundary & self.partition_mask.view_as(near) & ~all_peer_claims.view_as(near))
        still = valid[at, cell[:, 1], cell[:, 0]]
        d = (pos - self.target).norm(dim=1)
        keep = self.has_target & still & (d > 1.0) & (self.idle_t < 12) & found & ~obj_override
        if self.trace is not None:
            self.trace.update(near=near, why=self._why(keep, at, cell, near, all_peer_claims, d, found, obj_override, now_s))
        self.coordinator.regroup(self, pos, sc_lv, ~(lost | obj_override), found)
        self.backtracking_rally &= ~(self.homing | self.lost | obj_override)
        self.target = torch.where(obj_override[:, None], obj_xy, torch.where(keep[:, None], self.target, target))
        self.target_level = torch.where(obj_override, obj_lv, torch.where(keep, self.target_level, level))
        self.has_target = (keep | found | obj_override) & ~lost
        self.own_swath = torch.where(keep[:, None, None, None], self.own_swath, swaths)
        self.own_swath[frontier_busy] = False
        fresh = ~keep
        self.idle_t = torch.where(fresh, 0.0, self.idle_t)
        self.best = torch.where(fresh, 1e9, self.best)
        self.target = torch.where(self.backtracking_rally[:, None], self.rally_xy, self.target)
        self.target_level = torch.where(self.backtracking_rally, self.rally_level, self.target_level)
        self.has_target |= self.backtracking_rally
        launched = self.explore_t.repeat_interleave(self.K) > self.launch_t + 10
        self.done_exploring |= ~self.has_target & ~lost & launched & ~frontier_busy
        self.homing |= self.done_exploring
        self.frontier_target = self.has_target & ~(obj_override | self.backtracking_rally)
        # Project the nominal berth onto mapped, drivable surface near the carrier.
        axis = (torch.arange(n, device=self.dev) + 0.5) * RES
        def radius(xy):
            return torch.hypot(axis[None, None] - xy[:, 0, None, None], axis[None, :, None] - xy[:, 1, None, None])
        if self.homing.any():
            r = radius(base)
            valid = near[::2] & (cost[::2] < 40) & (distances[::2] < BIG / 2)
            valid &= (r < CHARGE_RADIUS - 0.5) & (r > 1.5)
            score, k = radius(self.berths).masked_fill(~valid, BIG).flatten(1).min(1)
            self.parking = torch.where((score < BIG)[:, None], torch.stack((axis[k % n], axis[k // n]), 1), self.berths)
        self.goal = torch.where(self.homing[:, None], self.parking, self.target)
        ring = torch.where(self.homing, 0.55, 0.4)[:, None, None]
        seeds = torch.zeros_like(near)
        seeds[self.map.index(torch.where(self.homing, 0, self.target_level))] = radius(self.goal) < ring
        # Home and rendezvous routes follow observed ground. Only explicit
        # waypoints in unsurveyed territory may use optimistic transit.
        routes = torch.where(obj_override.repeat_interleave(2)[:, None, None], self.map.optimistic(cost, near), cost)
        self.V, self.h, self.cost = travel_cost(routes, seeds & (routes < BIG), heights=h), h, cost

    def _why(self, keep, at, cell, near, claims, d, found, ordered, now_s):
        """Why each scout's target is replaced now, as an index into blackbox.WHY. Only for people watching."""
        k = at, cell[:, 1], cell[:, 0]
        why = torch.full_like(at, 9)
        # The last reason that holds wins, so the most telling one comes last.
        for code, holds in ((6, self.idle_t >= 12), (5, d <= 1.0), (4, claims.view_as(near)[k]), (3, ~self.partition_mask.view_as(near)[k]),
                            (2, ~self.portals.boundary[k]), (7, self.map.grid.active_taboo(now_s)[k] > 0), (8, ~found), (1, ~self.has_target), (10, ordered), (0, keep)):
            why = torch.where(holds, code, why)
        return why

    def _dock(self, frame):
        base = self.sim.pose()[0][:, 0].repeat_interleave(self.K, 0)
        self.at_base_level = (frame.position[:, 2] - base[:, 2]).abs() < 1.5
        distance = (frame.position[:, :2] - base[:, :2]).norm(dim=1)
        surface = self.at_base_level & (self.map.level(frame.position) == 0)
        self.at_berth = surface & (distance < CHARGE_RADIUS - 0.3)
        # Wheel commands can be zero while a neighbouring arrival nudges
        # a parked scout out of range. Require a new berth and sync in that case.
        displaced = self.finished & ~self.at_berth & ~self.lost
        self.done_exploring |= displaced
        self.finished &= self.at_berth & ~self.lost
        arrived = self.final_return & self.at_berth & ~self.lost & ~self.finished
        if arrived.any():
            if self.radio_tick != self.t:
                self._radio()
            self.finished |= arrived & self.with_rover
        self.driving &= ~self.finished
        self.charging = self.homing & surface & (distance < CHARGE_RADIUS) & (frame.soc < 0.995)

    def _explore(self, f, on, away, dt):
        now = self.t * dt
        level = self.map.level(f.position)
        xy = f.position[:, :2]
        # Count observed passable floor, never a fraction of a true world.
        survey = self.map.survey(now_s=now)
        count = (survey[2] & (survey[0] < 40)).view(len(on), -1).sum(1)
        expanded = (count - self.known_floor_cells) >= 2
        self.unuploaded_m2 += (count - self.known_floor_cells).clamp(min=0) * RES**2 * expanded * ~self.with_rover
        self.known_floor_cells = torch.where(expanded, count, self.known_floor_cells)
        self.no_expand_s = torch.where(self.mode_exploring & ~expanded, self.no_expand_s + dt, 0.)
        self.exploring_active_s += self.mode_exploring * dt
        self.stagnant_s += self.mode_exploring * (self.no_expand_s > 4) * dt
        stalled = self.mode_exploring & (self.no_expand_s >= 12)
        if stalled.any():
            idx = stalled.nonzero().flatten()
            self.map.mark_taboo(idx, self.target_level[idx], self.target[idx], now)
            self.no_expand_s[idx] = 0
        near = (xy - self.target).norm(dim=1) < 0.9
        arrived = away & self.has_target & near & (self.target_level == level) & ~self.obj_hold
        event = self.decision_due or self.prev_recall != self.recall or (stalled | arrived).any()
        route = None
        if self.radio_tick != self.t and self.coordinate:
            route = network([self], self.radio_rock)
            event = event or not torch.equal(route[0], self.links)
        if self.t % 10 == 0 or self.V is None or event or not torch.equal(self.lost, self.last_lost):
            if self.radio_tick != self.t:
                self._radio(route)
            self._decide(f)
        self._dock(f)
        self.mode_exploring = away & self.frontier_target & ~(self.homing | self.finished | self.relay | self.obj_hold)
        self.no_expand_s[~self.mode_exploring] = 0
        scale, self.probing, _ = self.map.portal_caution(xy, level, self.goal, self.target_level, now,
                                                         self.portals, self.mode_exploring)
        path = self.map.descend(self.V, self.h, f.position, 10)
        self.alpha_ema, ceiling = terrain_caution_alpha(f, scale, self.cost, path, self.alpha_ema, self.slip)
        self.alpha_ema = self.alpha_ema * (away & ~self.finished)
        self.way = adaptive_lookahead(path, self.cost[self.map.index(level)], self.explorer.lookahead_min,
                                      self.explorer.lookahead_max, self.probing)
        self.driving = away & ~self.relay & ~self.obj_hold & ~self.finished & ~(self.homing & self.at_berth) & (f.soc > 0.01)
        if self.trace is not None:
            self.trace.update(path=path, ceiling=ceiling, floor=count)
        return ceiling, survey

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
            if self.localizer is not None:
                self.localizer.reset(mine, pose[e, 1:].flatten(0, 1), yaw[e, 1:].flatten())
        drop = torch.where(self.phase == LOWER, -0.90 * (self.phase_t / 11).clamp(0, 1), torch.where(self.phase >= RELEASE, -0.90 * (1 - (self.phase_t / 4).clamp(0, 1)), 0.0))
        drop = torch.where(self.phase == EXPLORE, 0.0, drop)
        s.ctrl[:, self.bays] = drop[:, None]
        self.phase = self.phase + nxt.long()
        self.phase_t = torch.where(nxt, 0.0, self.phase_t)
        exploring = self.phase == EXPLORE
        self.explore_t += dt * exploring

        f = odometry = frame.map(lambda t: t[:, 1:].flatten(0, 1))
        on = exploring.repeat_interleave(K) & ~self.lost
        if self.localizer is not None:
            f = self.localizer(f, on & ~self.finished & ~rel.repeat_interleave(K))
            both = lambda whole, part: torch.cat([whole[:, :1], part.unflatten(0, (M, K))], 1)
            self.frame = SensorFrame(**{**frame.__dict__, "position": both(frame.position, f.position), "yaw": both(frame.yaw, f.yaw)})
        if self.trace is not None:
            self.trace.update(frame=f, odometry=odometry, pose=pose[:, 1:].flatten(0, 1).clone(), yaw=yaw[:, 1:].flatten().clone())
        # Roverlings leave one at a time so they do not collide beside the rover.
        away = on & (self.explore_t.repeat_interleave(K) > self.launch_t)
        touched = torch.zeros_like(away)
        self.slip = onboard_slip(f, self.prev_xy, dt)
        self.prev_xy = f.position[:, :2]
        if exploring.any():
            if self.M == 1 and self.t % round(1 / dt) == 0:
                self.notes.observe(self, f, away & ~(self.finished | self.charging | self.relay))
            self.map.update(f, self.onboard.dirs, self.onboard.mount[1], on & ~self.finished)
            ceiling, survey = self._explore(f, on, away, dt)
            offline = on & ~self.with_rover
            self.radio_loss += offline * dt
            self.outage = torch.where(offline, self.outage + dt, 0.0)
            start = self.map.cell(f.position[:, :2])
            self.idle_t += dt * away * ~(self.homing | self.relay)
            prog = self.V[self.map.index(self.map.level(f.position)), start[:, 1], start[:, 0]]
            better = prog < self.best - 1.0
            self.best, self.idle_t = torch.where(better, prog, self.best), torch.where(better, 0.0, self.idle_t)
            if getattr(self.policy, "frontier", False):
                sketch = extract_local_sketch(self.map, f.position, f.yaw, self.map.level(f.position),
                                              self.partition_mask, self.mode_exploring, self.t * dt,
                                              survey=survey, boundary=self.portals.boundary)
                x = frontier_features(f, self.way, self.last_action, self.onboard.dirs, self.onboard.mount[1],
                                      sketch, self.mode_exploring, self.alpha_ema)
                alpha = alpha_from_features(x)
                self.alpha_s += alpha * self.driving * dt
                self.rough_s += (alpha > 0.5) * self.driving * dt
                self.cruise_s += (alpha < 0.1) * self.driving * dt
            elif self.policy is not None:
                x = features(f, self.way, self.last_action, self.onboard.dirs, self.onboard.mount[1])
            if self.policy is None:
                c = pursue(goal_vector(f, self.way), self.design.max_speed * self.speed_scale)
            else:
                x = torch.nan_to_num(x).clamp(-5, 5)  # as in training
                if getattr(self.policy, "recurrent", False):
                    # Keep recurrent memory local even when a study shares the weights.
                    if self.policy_state is None:
                        self.policy_state = self.policy.init_state(len(x), self.dev)
                    action, self.policy_state = self.policy.step(x, self.policy_state)
                    if getattr(self.policy, "brakes", False):
                        self.brake = 1 - self.policy.let_through(self.policy_state)[:, 0]
                        self.tip_risk = self.policy.tip_risk(self.policy_state)
                    self.policy_state[~away | self.finished] = 0
                else:
                    action = self.policy(x)
                c = action * torch.tensor([MAX_V * self.speed_scale, MAX_W], device=self.dev)
            vmax = self.design.max_speed * ceiling * self.speed_scale
            c[:, 0] = c[:, 0].clamp(-vmax, vmax)
            self.last_action = c / torch.tensor([MAX_V, MAX_W], device=self.dev)
            asked = c.clone()
            c, touched = self.shield(c, f)
            self.sweeps += self.shield.hindered & self.driving
            driving = self.driving
            # The queued scouts' wheels are stopped. Do not let a speed
            # ramp build up in the shield while the motor command is held.
            self.shield.reset(~driving)
            self.last_action[~driving] = 0
            close = (f.position[:, :2] - self.target).norm(dim=1) <= 1.2
            self.block_s = torch.where(self.mode_exploring & close & self.shield.blocked, self.block_s + dt, 0.)
            # Detect when a driving scout (including while homing up a cave ramp) is pinned against an obstacle;
            # mark the cell ahead as bad so Dijkstra routes around the boulder instead of pushing into it indefinitely.
            moved_pin = (f.position[:, :2] - self.pin_anchor).norm(dim=1) > 0.35
            self.pin_anchor = torch.where(moved_pin[:, None] | ~driving[:, None], f.position[:, :2], self.pin_anchor)
            self.pin_t = torch.where(moved_pin | ~driving, 0.0, self.pin_t + dt)
            pinned = (self.pin_t > 5.0) & driving
            reject = (pinned | (self.block_s >= 0.6)) & self.mode_exploring
            if reject.any():
                idx = reject.nonzero().flatten()
                self.map.mark_taboo(idx, self.target_level[idx], self.target[idx], self.t * dt, hard=self.block_s[idx] >= 0.6)
                self.no_expand_s[idx], self.block_s[idx] = 0, 0
                self.decision_due = True
            if pinned.any():
                self.decision_due = True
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
            if self.trace is not None:
                self.trace.update(asked=asked, sent=c.clone(), touched=touched)
        s.active[:, 1:] = exploring[:, None].float() * (self.explore_t[:, None] > self.launch_t.view(M, K) + 12)
        # Roverlings only push against the rover once they are clear of it.
        s.step(cmd)
        if exploring.any():
            # Record observed slip/shield friction and sunlit ground for team-shared routing.
            fric = torch.maximum(self.slip, 0.7 * self.shield.hindered.float())
            lit_now = (f.light > self.lit_threshold).float()
            self.map.mark_experience(f.position, self.driving, fric, lit_now)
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
            elif done:
                out.append("Finished")
            elif self.final_return[s]:
                out.append("Returning")
            elif self.backtracking_rally[s]:
                out.append("Regrouping")
            elif charging:
                out.append("Charging")
            elif self.courier[s]:
                out.append("Delivering data")
            elif self.relay[s]:
                out.append("Relaying")
            elif homing:
                out.append("Going to charge")
            elif not away[s]:
                out.append("Ready")
            else:
                out.append("In the cave" if deep else "Exploring")
        return out

    def _under_roof(self):
        w, p = self.world, self.sim.pose()[0][0, 1:].cpu().numpy()
        i = np.clip((p[:, :2] / w.res).astype(int), 0, w.S.shape[0] - 1)
        x, y = i[:, 0], i[:, 1]
        return ((w.hole[y, x] < 0.5) & (p[:, 2] < w.C[y, x]) & (w.C[y, x] - w.F[y, x] > 0.5)).tolist()

    def frontier_telemetry(self):
        points = set()
        for i, aim in enumerate(self.aims[:self.K]):
            if self.backtracking_rally[i]:
                points.add((*self.rally_xy[i].tolist(), int(self.rally_level[i])))
            elif aim.rally_stack and not self.homing[i]:
                points.add(aim.rally_stack[-1])
        return dict(leaders=self.leader_of[:self.K].tolist(), open_frontiers=self.open_frontiers,
                    rallies=sorted(points))

    def frontier_overlay(self):
        """Owner in low bits, active edge in bit 6 and rejected openings in bit 7."""
        seen = self.seen_by()
        if self.portals is None:
            return seen
        limit = 2 * self.K
        active = self.map.grid.active_taboo(self.t * self.sim.control_dt)[:limit] > 0.2
        edge = self.portals.boundary[:limit] & ~active
        def flatten(layer):
            surface, cave = layer.view(self.K, 2, self.map.n, self.map.n).any(0)
            if self.observer is not None:
                surface = surface & ~self.coverage.cave[0]
            return (surface | cave).cpu().numpy()
        seen[flatten(edge)] |= 64
        seen[flatten(active)] |= 128
        return seen

    def snapshot(self):
        """Everything a viewer needs about the first mission, as plain numbers."""
        if self.t % 5 == 1 or self.explored is None:
            self.explored = [float(x[0]) for x in self.coverage(self.map)]
        p, q = self.sim.pose()
        n = lambda v: v[0].cpu().numpy().copy()
        return dict(qpos=n(self.sim.qpos), t=self.t * self.sim.control_dt, phase=int(self.phase[0]), pos=n(p), yaw=n(yaw_of(q)), soc=n(self.power.soc),
                    solar=n(self.power.solar_w), light=n(self.power.light), links=n(self.links), area=float(self.team_area()[0]),
                    **self.frontier_telemetry(), explored=self.explored, status=self._status(), observations=self.notes.recent(self.t * self.sim.control_dt),
                    body=self.body.name, body_id=self.body.id)

    def seen_by(self):
        """Map of who saw each cell first-hand: 0 for nobody, else the roverling's number."""
        k = self.map.mine[: self.K]
        return torch.where(k.any(0), k.float().argmax(0) + 1, 0).cpu().numpy().astype(np.uint8)

    def _log(self):
        r = self.record
        r.rows.append(self.snapshot())
        if (self.t - 1) % 10 == 0:
            r.maps.append(self.frontier_overlay())

    def summary(self):
        K = self.K
        metrics = self.observer.summary(self) if self.observer else {}
        return dict(body=self.body.summary(), observations=self.notes.events, directives=self.directive_ctrl.status(),
                    finished=int(self.finished.sum()), at_surface_berth=int((self.at_berth & ~self.lost).sum()),
                    **metrics, area_m2=[round(float(a), 1) for a in self.team_area()], tipped=int(self.tipped.sum()),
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
