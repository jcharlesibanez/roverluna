"""Radio-component leadership, branch assignments and onboard return decisions."""

from dataclasses import dataclass, field
from itertools import permutations
from math import isfinite

import torch

from .mapping import BIG, RES, travel_cost


@dataclass
class BranchAim:
    anchor_xy: tuple[float, float] | None = None
    anchor_level: int = 0
    partition_radius_m: float = 6.0
    rally_stack: list[tuple[float, float, int]] = field(default_factory=list)
    assigned_by: int = -1
    assigned_at_s: float = 0.
    # Other anchors in the last radio assignment. Preserve this Voronoi
    # boundary through a blackout even after the predicted scan swaths expire.
    siblings: tuple = ()


def elect_leaders(m, homing=None):
    """Return local robot IDs, independently for each radio component and world."""
    k = m.K
    home = m.homing if homing is None else homing
    eligible = ~(m.lost | m.power.brownout[:, 1:].flatten())
    peers = m.groups.view(m.M, k)
    same = peers[:, :, None] == peers[:, None, :]
    pool = same & eligible.view(m.M, 1, k)
    explorers = pool & ~home.view(m.M, 1, k)
    pool = torch.where(explorers.any(2, keepdim=True), explorers, pool)
    soc, cold, temp = (x[:, 1:].flatten() for x in (m.power.soc, m.power.cold_factor, m.power.temp))
    knobs = m.directives.knobs
    speed = min(m.design.max_speed, knobs.return_speed)
    need = m.home_dist_m * 1.18 / speed / 3600 * m.load_ema / cold.clamp(min=0.01) / m.design.battery_wh
    thermal = ((temp - 263) / 20).clamp(0, 1) * ((330 - temp) / 25).clamp(0, 1)
    direct = (m.links[:, 1:, 1:] & same & ~torch.eye(k, device=m.dev, dtype=torch.bool)).sum(2).flatten()
    ids = torch.arange(1, k + 1, device=m.dev).repeat(m.M)
    score = soc * cold - need - knobs.reserve_soc + 0.25 * thermal + 0.10 * direct / k
    score += 0.08 * (m.leader_of == ids) - 0.001 * ids
    winner = score.view(m.M, 1, k).masked_fill(~pool, -torch.inf).argmax(2) + 1
    leader = torch.where(pool.any(2), winner, -1).flatten()
    return torch.where(m.lost, -1, torch.where(m.with_rover, 0, leader))


def assignments(m, pos, base, low):
    """Return decisions use each scout's map, even when the radio is down."""
    elapsed = m.sim.control_dt * m.t
    if isfinite(m.deadline_s):
        knobs = getattr(getattr(m, "directives", None), "knobs", None)
        speed = min(m.design.max_speed, getattr(knobs, "return_speed", 0.2))
        distance = getattr(m, "home_dist_m", (pos - base).norm(dim=1))
        m.deadline_return |= m.deadline_s - elapsed <= 1.25 * distance / speed + 8
    homes = low | m.recall | m.deadline_return | getattr(m, "done_exploring", False)
    m.relay = torch.zeros_like(homes)
    if m.design.strategy != "resilient":
        return homes, None
    if getattr(getattr(m, "world", None), "centerline", None) is None:
        overdue = m.outage >= m.design.outage_s
    else:
        overdue = (m.outage >= max(m.design.outage_s, 90.)) & (m.unuploaded_m2 >= 25)
    m.courier = ~m.with_rover & overdue & ~homes
    homes |= m.courier
    direct = m.links[:, 0, 1:]
    edges = m.links[:, 1:, 1:]
    available = ~(homes | m.lost).view(m.M, m.K)
    bridges = edges & direct[:, :, None] & ~direct[:, None, :] & available[:, None, :]
    needed = bridges & (bridges.sum(1, keepdim=True) == 1)
    m.relay = (needed.any(2) & available).flatten()
    # Preserve the old return shape for external relay studies.
    return homes, (base, torch.zeros_like(pos))


def _anchor(cell):
    level, y, x = cell
    return ((x + 0.5) * RES, (y + 0.5) * RES, level)


def _cell(anchor):
    x, y, level = anchor
    return level, int(y / RES), int(x / RES)


def _distance(cost, h, cell):
    """Geodesic metres on this component's two levels, including ramp links."""
    seed = torch.zeros_like(cost, dtype=torch.bool)
    seed[cell] = True
    return travel_cost(cost, seed, heights=h) * RES


class CaveCoordinator:
    def __init__(self, batch):
        self.aims = [BranchAim() for _ in range(batch)]

    def partition(self, m, pos, groups, survey, portals, distances, now_s):
        """Partition reachable openings, never the shared transit corridor."""
        cost, heights, _, _ = survey
        mask = torch.ones_like(portals.peaks).view(len(groups), 2, m.map.n, m.map.n)
        by_group = {}
        for b, group in enumerate(groups.tolist()):
            if group >= 0:
                by_group.setdefault(group, []).append(b)
        for members in by_group.values():
            b = members[0]
            leader = int(m.leader_of[b])
            if leader < 0:
                continue
            source = b if not leader else b // m.K * m.K + leader - 1
            pair = slice(2 * source, 2 * source + 2)
            unit = torch.where(cost[pair] < BIG / 2, 1., BIG)
            h = heights[pair]
            if len(members) == 1:
                aim = self.aims[b]
                if aim.anchor_xy is not None and aim.siblings:
                    own = _distance(unit, h, _cell((*aim.anchor_xy, aim.anchor_level)))
                    for sibling in aim.siblings:
                        mask[b] &= own <= _distance(unit, h, _cell(sibling))
                continue
            # Distances are per scout. Portals on the merged map may still
            # have different user-specified focus zones or keepouts.
            reachable = torch.stack([portals.peaks[2*i:2*i+2] & (distances[2*i:2*i+2] < BIG / 2)
                                     for i in members])
            candidates = reachable.any(0)
            if not candidates.any():
                continue
            travel = torch.stack([distances[2*i:2*i+2] for i in members]) * RES
            merit = m.explorer.gain_w * portals.gain[pair] - travel.amin(0)
            merit[1] += m.depth_w
            # Radius clustering around the highest utility remaining mouth.
            # Only the best K distinct branches can receive a scout.
            fields, anchors, weights = [], [], []
            remaining = candidates.clone()
            while remaining.any() and len(fields) < len(members):
                value = merit.masked_fill(~remaining, -torch.inf)
                cell = tuple(int(i) for i in torch.unravel_index(value.argmax(), value.shape))
                dist = _distance(unit, h, cell)
                clustered = remaining & (dist <= 1.2 * m.explorer.spread)
                fields.append(dist)
                anchors.append(_anchor(cell))
                weights.append(float(portals.gain[pair][clustered].sum()))
                remaining &= ~clustered
            if len(fields) < 2:
                continue
            owners = torch.stack(fields).argmin(0)
            slots = list(range(len(fields)))
            while len(slots) < len(members):
                slots.append(max(range(len(weights)), key=lambda j: weights[j] / (1 + slots.count(j))))
            # Exact minimum-cost matching, at most 24 permutations.
            distances_to = torch.stack([travel[:, lv, y, x] for lv, y, x in map(_cell, anchors)], 1)
            costs = distances_to.cpu().tolist()
            order = min(permutations(slots), key=lambda p: sum(costs[i][j] for i, j in enumerate(p)))
            # Nearest common floor cell to the group centroid. Never rally in a wall.
            centroid = pos[members, :2].mean(0)
            team_cells = m.map.cell(pos[members, :2])
            levels = m.map.level(pos)[members]
            nearest = (pos[members, :2] - centroid).norm(dim=1).argmin()
            cx, cy = team_cells[nearest].tolist()
            junction = (int(levels[nearest]), cy, cx)
            for i, j in zip(members, order):
                if not (reachable[members.index(i)] & (owners == j)).any():
                    continue
                mask[i] = owners == j
                aim = self.aims[i]
                stack = aim.rally_stack
                if not stack or _distance(unit, h, _cell(stack[-1]))[junction] > 8:
                    stack.append(_anchor(junction))
                    del stack[:-4]
                aim.anchor_xy, aim.anchor_level = anchors[j][:2], anchors[j][2]
                aim.partition_radius_m = 1.2 * m.explorer.spread
                aim.siblings = tuple(a for a in anchors if a != anchors[j])
                aim.assigned_by, aim.assigned_at_s = leader, now_s
        return mask

    def regroup(self, m, pos, level, available, found):
        """A sealed branch unwinds one junction at a time until contact or home."""
        for b in available.nonzero().flatten().tolist():
            aim = self.aims[b]
            if m.backtracking_rally[b]:
                continue
            if not found[b] and aim.rally_stack:
                x, y, lv = aim.rally_stack.pop()
                m.rally_xy[b] = torch.tensor([x, y], device=m.dev)
                m.rally_level[b] = lv
                m.backtracking_rally[b] = True
