"""Maps built from lidar, route planning on them, and choosing where to explore next.

All of it is batched torch: B independent maps, updated and planned on together. Each map belongs to
one roverling and holds only what that roverling has seen or been sent by radio.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
import warp as wp

from .sensors import MAX_RANGE, SensorFrame, level_points

RES = 0.25  # m per map cell
MAP_RANGE = 7.0  # m: beyond this, returns are too sparse to map
BIG = 1e4
HEADROOM = 0.8  # m: rock higher than this above the ground is an overhang to drive under, not a wall
LINK = 0.6  # m: cells on different map levels join where their heights are this close
wp.set_module_options({"enable_backward": False})


@dataclass(frozen=True)
class ExplorerConfig:
    """Tunable parameters for multi-scout frontier planning and path tracking."""

    gain_w: float = 14.0
    spread: float = 5.0
    spread_w: float = 30.0
    depth_w: float = 12.0
    slip_w: float = 18.0
    sun_w: float = 4.0
    lookahead_min: float = 1.3
    lookahead_max: float = 2.6
    sector_w: float = 12.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        valid = {k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class LidarMap:
    def __init__(self, batch, size_m, device):
        # Multiple of 8 so the grid pools evenly.
        self.n = int(-(-size_m / RES // 8) * 8)
        self.B, self.dev = batch, device
        self.lo = torch.full((batch, self.n, self.n), BIG, device=device)  # lowest and highest ground return
        self.hi = torch.full((batch, self.n, self.n), -BIG, device=device)
        self.been = torch.zeros(batch, self.n, self.n, dtype=torch.bool, device=device)
        self.scan_observer = None
        self.mine = torch.zeros(batch, self.n * self.n, dtype=torch.bool, device=device)  # seen first-hand, not by radio
        self.bad = torch.zeros(batch, self.n, self.n, device=device)  # places where the roverling got stuck
        self.friction = torch.zeros(batch, self.n, self.n, device=device)  # observed slip / shield-override friction [0, 1]
        self.lit = torch.zeros(batch, self.n, self.n, device=device)  # observed sunlit ground [0, 1]
        self.roofed = None  # optional (B,) mask of maps that may have rock overhead
        self.split = None  # optional (B // 2, n, n) heights: even maps keep only ground above them, odd maps ground below

    def reset(self, idx):
        self.lo[idx], self.hi[idx], self.been[idx], self.bad[idx], self.mine[idx] = BIG, -BIG, False, 0.0, False
        self.friction[idx], self.lit[idx] = 0.0, 0.0

    def cell(self, xy):
        return (xy / RES).long().clamp(0, self.n - 1)

    def update(self, frame: SensorFrame, dirs, sensor, active=None):
        """Add one scan per map, placed with the roverling's own odometry."""
        p = level_points(frame, dirs, sensor)
        c, s = torch.cos(frame.yaw)[:, None], torch.sin(frame.yaw)[:, None]
        pos = frame.position
        x = pos[:, 0:1] + c * p[..., 0] - s * p[..., 1]
        y = pos[:, 1:2] + s * p[..., 0] + c * p[..., 1]
        z = pos[:, 2:3] + p[..., 2]
        # Skip the roof, long returns, and anything outside the map.
        ok = (frame.ranges < MAP_RANGE) & (p[..., 2] < 0.9) & (frame.ranges > 0.15)
        ok &= (x > 0) & (y > 0) & (x < self.n * RES) & (y < self.n * RES)
        if active is not None:
            ok &= active[:, None]
        k = self.cell(y) * self.n + self.cell(x)
        if self.split is not None:
            row = torch.arange(self.B, device=self.dev)[:, None]
            ok &= (z < self.split.flatten(1)[row // 2, k]) == (row % 2 == 1)
        if self.scan_observer is not None:
            self.scan_observer(k, z, ok)
        self.lo.view(self.B, -1).scatter_reduce_(1, k, torch.where(ok, z, BIG), "amin")
        self._clear_overhangs()
        low = ok & (z < self.lo.view(self.B, -1).gather(1, k) + HEADROOM)
        self.hi.view(self.B, -1).scatter_reduce_(1, k, torch.where(low, z, -BIG), "amax")
        self.mine |= torch.zeros_like(self.mine, dtype=torch.float32).scatter_add_(1, k, ok.float()) > 0
        g = self.cell(pos[:, :2])
        on = torch.ones(self.B, dtype=torch.bool, device=self.dev) if active is None else active
        if self.split is not None:
            row = torch.arange(self.B, device=self.dev)
            on = on & ((pos[:, 2] - 0.17 < self.split[row // 2, g[:, 1], g[:, 0]]) == (row % 2 == 1))
        b = torch.nonzero(on)[:, 0]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                iy, ix = (g[b, 1] + dy).clamp(0, self.n - 1), (g[b, 0] + dx).clamp(0, self.n - 1)
                self.been[b, iy, ix] = True
                ground = pos[b, 2] - 0.17
                new = self.lo[b, iy, ix] > BIG / 2
                self.lo[b, iy, ix] = torch.where(new, ground, self.lo[b, iy, ix])
                self.hi[b, iy, ix] = torch.where(new, ground, self.hi[b, iy, ix])

    def _clear_overhangs(self, k=slice(None)):
        """Forget high returns in cells where ground has since been seen well below them."""
        lo, hi = self.lo[k], self.hi[k]
        self.hi[k] = torch.where((hi > lo + HEADROOM) | (hi < lo) & (lo < BIG / 2), lo, hi)

    def merge(self, i, j):
        """Roverlings i and j swap maps over the radio."""
        lo = torch.minimum(self.lo[i], self.lo[j])
        # The highest return that is still within reach of the ground both have seen.
        hi = torch.maximum(*(torch.where(self.hi[k] < lo + HEADROOM, self.hi[k], -BIG) for k in (i, j)))
        been, bad = self.been[i] | self.been[j], torch.maximum(self.bad[i], self.bad[j])
        friction = torch.maximum(self.friction[i], self.friction[j])
        lit = torch.maximum(self.lit[i], self.lit[j])
        for k in (i, j):
            self.lo[k], self.hi[k], self.been[k], self.bad[k] = lo, hi, been, bad
            self.friction[k], self.lit[k] = friction, lit
            self._clear_overhangs(k)

    def mark_experience(self, idx, xy, friction_val, lit_val):
        """Record live wheel slip / shield friction and sunlight at the scout's current cell."""
        if len(idx) == 0:
            return
        g = self.cell(xy)
        fval = friction_val.clamp(0.0, 1.0)
        lval = lit_val.clamp(0.0, 1.0)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                iy, ix = (g[:, 1] + dy).clamp(0, self.n - 1), (g[:, 0] + dx).clamp(0, self.n - 1)
                w = 1.0 if (dx == 0 and dy == 0) else 0.5
                self.friction[idx, iy, ix] = torch.maximum(self.friction[idx, iy, ix], w * fval)
                self.lit[idx, iy, ix] = torch.maximum(self.lit[idx, iy, ix], w * lval)

    @property
    def known(self):
        return self.lo < BIG / 2

    def area(self):
        return self.known.flatten(1).sum(1).float() * RES * RES

    def cost(self, slip_w=18.0, sun_w=0.0):
        """Travel cost per cell: low on smooth ground, BIG where the roverling must not go."""
        known = self.known
        if self.roofed is not None:
            # Rock seen well above the ground beside it, with nothing seen beneath: perhaps a wall, perhaps the
            # brow of a cave mouth. Leave it unknown, so that a roverling comes close enough to tell.
            base = -F.max_pool2d(-self.lo[:, None], 5, 1, 2)[:, 0]
            known = known & ~((self.lo > base + HEADROOM + 0.2) & self.roofed[:, None, None])
        mid = torch.where(known, (self.lo + self.hi) / 2, 0.0)
        k = known.float()
        # Fill small gaps between lidar rings from the neighbours.
        w = F.avg_pool2d(k[:, None], 3, 1, 1)[:, 0]
        fill = F.avg_pool2d((mid * k)[:, None], 3, 1, 1)[:, 0] / w.clamp(min=1e-6)
        near = w > 0.2
        h = torch.where(known, mid, fill)
        top = torch.where(near, torch.where(known, self.hi, fill), -BIG)
        bot = torch.where(near, torch.where(known, self.lo, fill), BIG)
        hi3 = F.max_pool2d(top[:, None], 3, 1, 1)[:, 0]
        lo3 = -F.max_pool2d(-bot[:, None], 3, 1, 1)[:, 0]
        relief = (hi3 - lo3).clamp(min=0)  # height change over 0.75 m
        inside = (self.hi - self.lo).clamp(min=0) * known
        c = 1 + 6 * (relief / 0.35).clamp(0, 1) ** 2
        wall = near & ((relief > 0.46) | (inside > 0.30)) & ~self.been
        # Keep half a roverling's width from walls, and prefer more.
        fat = F.max_pool2d(wall[:, None].float(), 3, 1, 1)[:, 0] > 0
        soft = F.avg_pool2d(wall[:, None].float(), 7, 1, 3)[:, 0]
        c = c + 12 * soft + 30 * self.bad + slip_w * self.friction
        if isinstance(sun_w, torch.Tensor):
            c = (c - sun_w[:, None, None] * self.lit).clamp(min=0.5)
        elif sun_w:
            c = (c - sun_w * self.lit).clamp(min=0.5)
        c = torch.where(fat & ~self.been, 60.0, c)
        c = torch.where(wall, BIG, c)
        return torch.where(near, c, BIG), h, near


@wp.func
def _lower(b: int, y: int, x: int, cost: wp.array3d(dtype=wp.float32), V: wp.array3d(dtype=wp.float32), changed: wp.array(dtype=wp.int32), h: wp.array3d(dtype=wp.float32), levels: int):
    """Lower each cell to the cheapest neighbour plus its own cost. Safe in place, since values only fall.

    With levels = 2, maps 2k and 2k + 1 are the upper and lower level of one place, joined where their heights meet.
    """
    n = V.shape[1]
    c = cost[b, y, x]
    if c >= float(BIG):
        return
    best = V[b, y, x]
    old = best
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            j, i = y + dy, x + dx
            if j < 0 or i < 0 or j >= n or i >= n:
                continue
            extra = 0.0
            if dx != 0 and dy != 0:
                extra = 0.41
            best = wp.min(best, V[b, j, i] + c + extra)
            if levels == 2:
                o = b + 1 - 2 * (b % 2)
                if wp.abs(h[o, j, i] - h[b, y, x]) < float(LINK):
                    best = wp.min(best, V[o, j, i] + c + extra)
    if best < old - 1.0e-3:
        V[b, y, x] = best
        changed[0] = 1


@wp.kernel
def _relax(cost: wp.array3d(dtype=wp.float32), V: wp.array3d(dtype=wp.float32), changed: wp.array(dtype=wp.int32),
           h: wp.array3d(dtype=wp.float32), levels: int):
    b, y, x = wp.tid()
    _lower(b, y, x, cost, V, changed, h, levels)


@wp.kernel
def _sweep(cost: wp.array3d(dtype=wp.float32), V: wp.array3d(dtype=wp.float32), changed: wp.array(dtype=wp.int32),
           h: wp.array3d(dtype=wp.float32), levels: int, reverse: int):
    # CPU threads visit rows in order. Reverse both axes on alternate sweeps
    # so a route heading northwest can propagate in one pass too.
    b, y, x = wp.tid()
    n = V.shape[1]
    if reverse == 1:
        _lower(b, n - 1 - y, n - 1 - x, cost, V, changed, h, levels)
    else:
        _lower(b, y, x, cost, V, changed, h, levels)


def travel_cost(cost, seeds, iters=None, heights=None):
    """Cost to reach the nearest seed from every cell. seeds is a mask of cells that cost nothing.

    Pass heights for a TwoLevelMap, so that routes can pass between its levels.
    """
    V = torch.where(seeds, 0.0, BIG).contiguous()
    dev = str(V.device)
    C, W = wp.from_torch(cost.contiguous()), wp.from_torch(V)
    H = C if heights is None else wp.from_torch(heights.contiguous())
    flag = wp.zeros(1, dtype=wp.int32, device=dev)
    args = [C, W, flag, H, 1 if heights is None else 2]
    if not V.is_cuda and iters is None:
        for i in range(4 * V.shape[-1]):
            flag.zero_()
            wp.launch(_sweep, V.shape, [*args, i % 2], device=dev)
            if flag.numpy()[0] == 0:
                break
    else:
        for i in range(iters or 4 * V.shape[-1]):
            if i % 24 == 0:
                flag.zero_()
            wp.launch(_relax, V.shape, args, device=dev)
            if i % 24 == 23 and flag.numpy()[0] == 0:
                break
    if V.is_cuda:
        wp.synchronize_device(dev)
    return V.clamp(max=BIG)


def descend(V, start, steps):
    """Follow a travel-cost map downhill. Returns the path as cell indices (B, steps + 1, 2)."""
    B, n, _ = V.shape
    P = F.pad(V[:, None], (1, 1, 1, 1), value=BIG * 2)[:, 0]
    off = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]], device=V.device)
    b = torch.arange(B, device=V.device)[:, None]
    c, out = start.clone(), [start.clone()]
    for _ in range(steps):
        q = c[:, None] + off
        k = P[b, q[..., 1] + 1, q[..., 0] + 1].argmin(1)
        c = q[b[:, 0], k].clamp(0, n - 1)
        out.append(c.clone())
    return torch.stack(out, 1)


def lookahead(path, dist_m):
    """A waypoint `dist_m` along each path, in metres."""
    k = min(int(dist_m / RES), path.shape[1] - 1)
    return (path[:, k].float() + 0.5) * RES


def adaptive_lookahead(path, cost=None, lo=1.3, hi=2.6):
    """Shorten lookahead on sharp turns or high-cost rough ground; lengthen on smooth straight paths."""
    steps = path.shape[1] - 1
    if steps < 2:
        return (path[:, -1].float() + 0.5) * RES
    mid = max(1, steps // 2)
    v1 = (path[:, mid] - path[:, 0]).float()
    v2 = (path[:, steps] - path[:, mid]).float()
    n1, n2 = v1.norm(dim=1).clamp(min=1e-4), v2.norm(dim=1).clamp(min=1e-4)
    # 1.0 when straight, 0.0 when turning 90 deg or sharper
    straight = ((v1 * v2).sum(1) / (n1 * n2)).clamp(0.0, 1.0)
    smooth = torch.ones_like(straight)
    if cost is not None:
        b = torch.arange(path.shape[0], device=path.device)[:, None]
        c_along = cost[b, path[..., 1], path[..., 0]].clamp(max=60.0).mean(dim=1)
        smooth = (1.0 - (c_along - 1.5) / 18.0).clamp(0.0, 1.0)
    dist = lo + (hi - lo) * straight * smooth
    k = (dist / RES).round().long().clamp(1, steps)
    row = torch.arange(path.shape[0], device=path.device)
    return (path[row, k].float() + 0.5) * RES


class Navigator:
    """Classical driver: plan on the lidar map, then steer at a point a short way along the path."""

    def __init__(self, lmap: LidarMap, look=1.0, vmax=0.42):
        self.map, self.look, self.vmax = lmap, look, vmax
        self.V = None

    def plan(self, goal_xy, optimistic=True):
        """Plan to a goal. Unknown ground is assumed passable, at a price."""
        cost, _, near = self.map.cost()
        if optimistic:
            cost = torch.where(near, cost, 3.0)
        cell = self.map.cell(goal_xy)
        seeds = torch.zeros_like(near)
        seeds[torch.arange(len(cell), device=cost.device), cell[:, 1], cell[:, 0]] = True
        self.V = travel_cost(cost, seeds, 160)
        return self.V

    def waypoint(self, frame, goal_xy, look=None):
        start = self.map.cell(frame.position[..., :2])
        path = descend(self.V, start, 24)
        wp = lookahead(path, look or self.look)
        close = (frame.position[..., :2] - goal_xy).norm(dim=-1) < (look or self.look)
        return torch.where(close[:, None], goal_xy, wp)

    def drive(self, frame, goal_xy):
        from .sensors import goal_vector

        g = goal_vector(frame, self.waypoint(frame, goal_xy))
        return pursue(g, self.vmax)


def pursue(g, vmax=0.42):
    """Turn toward a point in the heading frame, and drive when roughly facing it."""
    a = torch.atan2(g[..., 1], g[..., 0])
    v = vmax * (1 - a.abs() / 0.9).clamp(0, 1) * (g.norm(dim=-1) / 0.5).clamp(0.3, 1)
    return torch.stack([v, (1.8 * a).clamp(-1.0, 1.0)], -1)


def frontiers(lmap: LidarMap, bounds=1.5):
    """Reachable-looking cells on the edge of the unknown."""
    cost, _, near = lmap.cost()
    unknown = ~near
    edge = F.max_pool2d(unknown[:, None].float(), 3, 1, 1)[:, 0] > 0
    gain = F.avg_pool2d(unknown[:, None].float(), 9, 1, 4)[:, 0]
    f = edge & near & (cost < 40) & (gain > 0.3)
    m = int(bounds / RES) + 1
    f[:, :m], f[:, -m:], f[:, :, :m], f[:, :, -m:] = False, False, False, False
    return f, gain, cost


def _paint_swath(pts_xy, pts_lv, n, radius_cells, device):
    """Project an expected LiDAR swath mask (2, n, n) around a planned path without penalizing transit cost."""
    swath = torch.zeros(2, n, n, dtype=torch.bool, device=device)
    if len(pts_xy) == 0:
        return swath
    k = 2 * radius_cells + 1
    for lv in (0, 1):
        sel = pts_lv == lv
        if not sel.any():
            continue
        seed = torch.zeros(1, 1, n, n, device=device)
        p = pts_xy[sel]
        seed[0, 0, p[:, 1], p[:, 0]] = 1.0
        swath[lv] = F.max_pool2d(seed, k, 1, radius_cells)[0, 0] > 0.5
    return swath


def _trace_two_level(D_pair, h_pair, start_xy, start_lv, max_steps=80):
    """Descend a single scout's (2, n, n) distance field from target back to the scout."""
    n = D_pair.shape[-1]
    dev = D_pair.device
    off = torch.tensor([[x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)], device=dev)
    c = start_xy.clone()
    lv = int(start_lv)
    xs, lvs = [c], [lv]
    cur_val = float(D_pair[lv, c[1], c[0]])
    for _ in range(max_steps):
        if cur_val <= 1.0:
            break
        q = (c[None] + off).clamp(0, n - 1)
        same = D_pair[lv, q[:, 1], q[:, 0]]
        o = 1 - lv
        joined = (h_pair[o, q[:, 1], q[:, 0]] - h_pair[lv, c[1], c[0]]).abs() < LINK
        other = torch.where(joined, D_pair[o, q[:, 1], q[:, 0]], torch.full_like(same, 2 * BIG))
        cand = torch.cat([same, other], 0)
        best_i = int(cand.argmin())
        best_val = float(cand[best_i])
        if best_val >= cur_val - 1e-3:
            break
        cur_val = best_val
        c = q[best_i % 9]
        if best_i >= 9:
            lv = o
        xs.append(c)
        lvs.append(lv)
    return torch.stack(xs, 0), torch.tensor(lvs, dtype=torch.long, device=dev)


def _share_out(score, pos_xy, groups, spread, spread_w):
    """Each roverling in turn takes its cheapest cell of score (B, levels, n, n), away from cells its group has taken."""
    B, L, n, _ = score.shape
    dev = score.device
    ys, xs = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij")
    target, level, found = torch.zeros(B, 2, device=dev), torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)
    taken = []
    for i in range(B):
        sc = score[i]
        for g, t, lv in taken:
            if g == int(groups[i]):
                d = torch.hypot(xs * RES - t[0], ys * RES - t[1])
                near = spread_w * torch.exp(-((d / spread) ** 2)) * (sc < BIG / 2)
                near[torch.arange(L, device=dev) != lv] = 0.0  # ground above a tube is not close to the tube
                sc = sc + near
        k = int(sc.argmin())
        if float(sc.view(-1)[k]) < BIG / 2:
            lv, k = divmod(k, n * n)
            target[i] = torch.tensor([(k % n + 0.5) * RES, (k // n + 0.5) * RES], device=dev)
            level[i], found[i] = lv, True
            taken.append((int(groups[i]), target[i].clone(), lv))
    return target, level, found


def choose_frontiers(lmap, pos_xy, groups, spread=5.0, gain_w=14.0, spread_w=30.0, depth_w=0.0, datum=None):
    """Pick a frontier for every roverling. Returns target xy, a found flag, and the travel cost from each roverling.

    Roverlings in the same radio group (equal `groups` value) choose in turn, and each avoids the area that
    the ones before it have claimed. A roverling alone in its group simply takes its own best target.
    depth_w > 0 favours ground below `datum`, which leads the team down into a cave.
    """
    f, gain, cost = frontiers(lmap)
    B, n = f.shape[0], f.shape[-1]
    start = lmap.cell(pos_xy)
    seed = torch.zeros_like(f)
    seed[torch.arange(B, device=f.device), start[:, 1], start[:, 0]] = True
    D = travel_cost(cost, seed, 260)
    score = D * RES - gain_w * gain
    if depth_w:
        low = torch.where(lmap.known, lmap.lo, BIG)
        low = -F.max_pool2d(-low[:, None], 3, 1, 1)[:, 0]
        score = score - depth_w * (datum[:, None, None] - low).clamp(0, 6)
    score = torch.where(f & (D < BIG / 2), score, BIG)
    target, _, found = _share_out(score[:, None], pos_xy, groups, spread, spread_w)
    return target, found, D


class TwoLevelMap:
    """A map that can hold the surface and a tube below it at the same spot.

    Ground above the height `split` goes on level 0, ground below it on level 1. The split follows the broad shape of
    the land, and may cut across a ramp or a crater: routes cross between levels wherever the heights on both sides meet.
    Level v of map b is stored in `grid` as map 2 * b + v.
    """

    def __init__(self, batch, size_m, device):
        self.B, self.dev = batch, device
        self.grid = LidarMap(2 * batch, size_m, device)
        self.n = self.grid.n
        self.grid.roofed = torch.arange(2 * batch, device=device) % 2 == 1
        self.split = self.grid.split = torch.full((batch, self.n, self.n), -BIG, device=device)

    def set_split(self, idx, z):
        """z is one height for each map (k,), or a height for every cell (k, n, n)."""
        self.split[idx] = z[:, None, None] if z.dim() == 1 else z

    def update(self, frame, dirs, sensor, active):
        self.grid.update(frame.map(lambda t: t.repeat_interleave(2, 0)), dirs, sensor, active.repeat_interleave(2))

    def mark_experience(self, pos, active, friction_val, lit_val):
        b = torch.nonzero(active)[:, 0]
        if len(b) == 0:
            return
        lv = self.level(pos)
        idx = 2 * b + lv[b]
        self.grid.mark_experience(idx, pos[b, :2], friction_val[b], lit_val[b])

    def merge(self, i, j):
        for v in (0, 1):
            self.grid.merge(2 * i + v, 2 * j + v)

    def cell(self, xy):
        return self.grid.cell(xy)

    def level(self, pos):
        """Which level a robot at pos is standing on."""
        c = self.cell(pos[:, :2])
        return (pos[:, 2] - 0.17 < self.split[torch.arange(self.B, device=self.dev), c[:, 1], c[:, 0]]).long()

    def index(self, level):
        return 2 * torch.arange(self.B, device=self.dev) + level

    @property
    def known(self):
        """(B, 2, n, n)"""
        return self.grid.known.view(self.B, 2, self.n, self.n)

    @property
    def mine(self):
        """Seen first-hand on either level: (B, n, n)."""
        return self.grid.mine.view(self.B, 2, self.n, self.n).any(1)

    def survey(self, slip_w=18.0, sun_w=0.0, keepout_mask=None):
        """(cost to drive, heights for linking levels, near a return, really unexplored), each (2B, n, n)."""
        cost, h, near = self.grid.cost(slip_w=slip_w, sun_w=sun_w)
        if keepout_mask is not None:
            ko = keepout_mask.view(2 * self.B, self.n, self.n)
            cost = torch.where(ko, torch.full_like(cost, BIG), cost)
        far = torch.tensor([1e6, -1e6], device=self.dev).repeat(self.B)[:, None, None]
        h = torch.where(near, h, far)
        # Past the split, the ground goes on to the other level. That is not an edge of the unknown.
        goes_on = ((h.view(self.B, 2, self.n, self.n).flip(1) - self.split[:, None]).abs() < 0.8).view(h.shape)
        return cost, h, near, ~near & ~goes_on

    def optimistic(self, cost, near):
        """Costs that let a route cross unknown ground: cheaply on the surface, reluctantly through what may be rock."""
        n0, n1 = near.view(self.B, 2, self.n, self.n).unbind(1)
        guess = torch.stack([torch.where(n1, 30.0, 6.0), torch.full_like(n1, 60.0, dtype=torch.float32)], 1).view(cost.shape)
        return torch.where(near, cost, guess)

    def choose(self, pos, groups, depth_w=0.0, hint=None, spread=5.0, gain_w=14.0, spread_w=30.0, sectors=None,
               slip_w=18.0, sun_w=0.0, sector_w=12.0, soc=None, external_claims=None, return_swaths=False, swath_m=4.0,
               focus_mask=None, keepout_mask=None, sun_soc_threshold=0.45):
        """Pick frontiers on both levels using expected-information-gain discounting.

        Instead of blindly penalizing shared corridors (like a cave entrance or main trunk), each committed scout
        discounts its expected LiDAR swath from the residual `unknown` map for teammates. Transit cost `D` stays
        unpenalized, so scouts freely share trunks leading to distinct branches while avoiding dead-end duplication.
        Optional `focus_mask` (B, 2, n, n) weights frontier priority (0 = ignore / keep-out, >0 = focus weight).
        Optional `keepout_mask` (B, 2, n, n) marks hard-avoidance regions as impassable (`BIG`).
        """
        sun_bias = (sun_w * (soc < sun_soc_threshold).float()).repeat_interleave(2) if (soc is not None and sun_w) else 0.0
        cost, h, near, unknown = self.survey(slip_w=slip_w, sun_w=sun_bias, keepout_mask=keepout_mask)
        c, k = self.cell(pos[:, :2]), self.index(self.level(pos))
        seed = torch.zeros_like(near)
        seed[k, c[:, 1], c[:, 0]] = True
        D = travel_cost(cost, seed, None, h)

        # Static spatial terms (transit distance, cave depth pull, entrance hint, angular sectors).
        base_score = D * RES
        if depth_w:
            deep = (self.split[:, None] + 1.7 - h.view(self.B, 2, self.n, self.n)).clamp(0, 6).view(h.shape)
            base_score = base_score - depth_w * deep * near
        if hint is not None:
            g = (torch.arange(self.n, device=self.dev) + 0.5) * RES
            d = torch.full((self.B, self.n, self.n), BIG, device=self.dev)
            for p in torch.nan_to_num(hint, BIG).unbind(1):
                d = torch.minimum(d, torch.hypot(g[None, None] - p[:, 0, None, None], g[None, :, None] - p[:, 1, None, None]))
            base_score = base_score - (25.0 * torch.exp(-((d / 5.0) ** 2))).repeat_interleave(2, 0)
        if sectors is not None:
            base, axis = sectors
            grid = (torch.arange(self.n, device=self.dev) + 0.5) * RES
            dx = grid[None, None, :] - base[:, 0, None, None]
            dy = grid[None, :, None] - base[:, 1, None, None]
            alignment = dx * axis[:, 0, None, None] + dy * axis[:, 1, None, None]
            base_score = base_score - (sector_w * alignment / torch.hypot(dx, dy).clamp(min=1)).repeat_interleave(2, 0)

        m = int(1.5 / RES) + 1
        B, n = self.B, self.n
        cost_v = cost.view(B, 2, n, n)
        near_v = near.view(B, 2, n, n)
        D_v = D.view(B, 2, n, n)
        h_v = h.view(B, 2, n, n)
        base_v = base_score.view(B, 2, n, n)
        raw_unk = unknown.view(B, 2, n, n)
        if focus_mask is not None:
            raw_unk = raw_unk & (focus_mask > 0)
        rem_unk = raw_unk.clone()
        if external_claims is not None:
            rem_unk &= ~external_claims

        target = torch.zeros(B, 2, device=self.dev)
        level = torch.zeros(B, dtype=torch.long, device=self.dev)
        found = torch.zeros(B, dtype=torch.bool, device=self.dev)
        swaths = torch.zeros(B, 2, n, n, dtype=torch.bool, device=self.dev)
        swath_r = max(1, int(round(swath_m / RES)))
        grp_list = groups.tolist()

        for i in range(B):
            # Scouts with negative group IDs are inactive/homing/relaying and do not claim exploration frontiers.
            if grp_list[i] < 0:
                continue
            fw = focus_mask[i] if focus_mask is not None else None
            for unk_src, min_gain in ((rem_unk[i], 0.15), (raw_unk[i], 0.15)):
                u = unk_src[:, None].float()
                edge = F.max_pool2d(u, 3, 1, 1)[:, 0] > 0
                gain = F.avg_pool2d(u, 9, 1, 4)[:, 0]
                f = edge & near_v[i] & (cost_v[i] < 40) & (gain > min_gain)
                if fw is not None:
                    f = f & (fw > 0)
                    gain = gain * fw
                f[:, :m], f[:, -m:], f[:, :, :m], f[:, :, -m:] = False, False, False, False
                sc = torch.where(f & (D_v[i] < BIG / 2), base_v[i] - gain_w * gain, BIG)
                best = int(sc.argmin())
                if float(sc.view(-1)[best]) < BIG / 2:
                    lv, flat_k = divmod(best, n * n)
                    ty, tx = divmod(flat_k, n)
                    target[i] = torch.tensor([(tx + 0.5) * RES, (ty + 0.5) * RES], device=self.dev)
                    level[i], found[i] = lv, True
                    pts_xy, pts_lv = _trace_two_level(D_v[i], h_v[i], torch.tensor([tx, ty], device=self.dev), lv)
                    sw = _paint_swath(pts_xy, pts_lv, n, swath_r, self.dev)
                    swaths[i] = sw
                    # Discount Scout i's expected swath for remaining peers in the same radio group.
                    for j in range(i + 1, B):
                        if grp_list[j] == grp_list[i]:
                            rem_unk[j] &= ~sw
                    break
        if return_swaths:
            return target, level, found, swaths
        return target, level, found

    def path_distance_to(self, cost, h, near, goal_xy, goal_level=0, radius_m=2.5):
        """Shortest mapped path distance (in metres) from every cell to a disc around goal_xy."""
        n = self.n
        cell = self.cell(goal_xy)
        yy, xx = torch.meshgrid(torch.arange(n, device=self.dev), torch.arange(n, device=self.dev), indexing="ij")
        disc = torch.hypot((xx - cell[:, 0, None, None]) * RES, (yy - cell[:, 1, None, None]) * RES) < radius_m
        seeds = torch.zeros_like(near)
        lv = torch.full((self.B,), int(goal_level), dtype=torch.long, device=self.dev)
        seeds[self.index(lv)] = disc
        # Unit cost on passable known ground; keep walls strictly impassable (BIG) and block unknown rock shortcuts.
        passable = near & (cost < BIG / 2)
        wall = near & (cost >= BIG / 2)
        n0, n1 = near.view(self.B, 2, n, n).unbind(1)
        unk_cost = torch.stack([torch.where(n1, 60.0, 20.0), torch.full_like(n1, 60.0, dtype=torch.float32)], 1).view(cost.shape)
        unit = torch.where(passable, 1.0, torch.where(wall, BIG, unk_cost))
        return travel_cost(unit, seeds, None, h) * RES

    def descend(self, V, h, pos, steps):
        """Follow a travel-cost map downhill from pos, changing level where the ground does. (B, steps + 1, 2) cells."""
        off = torch.tensor([[x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)], device=self.dev)
        c, k = self.cell(pos[:, :2]), self.index(self.level(pos))
        row, out = torch.arange(self.B, device=self.dev), [c]
        for _ in range(steps):
            q = (c[:, None] + off).clamp(0, self.n - 1)
            kk = k[:, None].expand(-1, 9)
            same = V[kk, q[..., 1], q[..., 0]]
            o = kk + 1 - 2 * (kk % 2)
            joined = (h[o, q[..., 1], q[..., 0]] - h[k, c[:, 1], c[:, 0]][:, None]).abs() < LINK
            other = torch.where(joined, V[o, q[..., 1], q[..., 0]], 2 * BIG)
            i = torch.cat([same, other], 1).argmin(1)
            c, k = q[row, i % 9], torch.where(i >= 9, o[:, 0], k)
            out.append(c)
        return torch.stack(out, 1)
