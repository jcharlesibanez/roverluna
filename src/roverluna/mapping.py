"""Maps built from lidar, route planning on them, and choosing where to explore next.

All of it is batched torch: B independent maps, updated and planned on together. Each map belongs to
one roverling and holds only what that roverling has seen or been sent by radio.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import warp as wp

from .sensors import N_AZ, SKETCH_N, SKETCH_RES, SensorFrame, level_points, proprio_instability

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
    depth_w: float = 22.0
    slip_w: float = 18.0
    sun_w: float = 4.0
    lookahead_min: float = 1.3
    lookahead_max: float = 2.6
    sector_w: float = 12.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def published(cls):
        """Load the explorer settings promoted with the installed driver, if present."""
        path = Path(__file__).resolve().parents[2] / "policies" / "explorer.json"
        return cls.from_dict(json.loads(path.read_text())) if path.is_file() else cls()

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
        self.taboo = torch.zeros_like(self.lo)
        self.taboo_until = torch.zeros_like(self.lo)
        self.taboo_strikes = torch.zeros_like(self.lo, dtype=torch.int16)
        self.ray_void = torch.zeros_like(self.lo)
        self.roofed = None  # optional (B,) mask of maps that may have rock overhead
        self.split = None  # optional (B // 2, n, n) heights: even maps keep only ground above them, odd maps ground below

    def reset(self, idx):
        self.lo[idx], self.hi[idx], self.been[idx], self.bad[idx], self.mine[idx] = BIG, -BIG, False, 0.0, False
        self.friction[idx], self.lit[idx] = 0.0, 0.0

        for layer in (self.taboo, self.taboo_until, self.taboo_strikes, self.ray_void):
            layer[idx] = 0

    def mark_taboo(self, b_idx, xy_m, now_s, hard=False, radius_m=1.0):
        """Suppress a failed threshold. Soft strikes back off 30, 60, 120 ... seconds."""
        rows = torch.as_tensor(b_idx, device=self.dev).long().reshape(-1)
        xy = torch.as_tensor(xy_m, device=self.dev).reshape(-1, 2)
        r = int(radius_m / RES)
        a = torch.arange(-r, r + 1, device=self.dev)
        dy, dx = torch.meshgrid(a, a, indexing="ij")
        sel = (dx.square() + dy.square()) * RES**2 <= radius_m**2
        x, y = self.cell(xy).unbind(1)
        y, x = y[:, None] + dy[sel], x[:, None] + dx[sel]
        valid = (x >= 0) & (y >= 0) & (x < self.n) & (y < self.n)
        k = (rows[:, None].expand_as(x)[valid], y[valid], x[valid])
        count = self.taboo_strikes[k].clamp(max=32766) + 1
        self.taboo_strikes[k] = count
        def expand(v):
            return torch.as_tensor(v, device=self.dev).reshape(-1, 1).expand_as(x)[valid]
        permanent = expand(hard).bool() | (self.taboo_until[k] >= 1e8)
        self.taboo[k] = torch.where(permanent, 1., (0.5 + 0.25 * count.float()).clamp(max=1))
        expiry = expand(now_s) + 30 * torch.exp2((count.float() - 1).clamp(max=20))
        self.taboo_until[k] = torch.where(permanent, 1e9, torch.maximum(self.taboo_until[k], expiry))

    def active_taboo(self, now_s):
        if isinstance(now_s, torch.Tensor) and now_s.ndim:
            now_s = now_s.reshape(-1).repeat_interleave(self.B // now_s.numel())[:, None, None]
        return self.taboo * (self.taboo_until > now_s)

    def frontier_mask(self, now_s=0., keepout_mask=None, focus_mask=None):
        cost, _, near = self.cost(now_s=now_s)
        return _boundary(self, cost, near, ~near, now_s, focus_mask, keepout_mask)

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
        # Trace only the two near-horizontal rings. A ray crossing a cell is evidence
        # of continuation, never a ground measurement or permission to drive.
        rings = slice(-3 * N_AZ, -N_AZ)
        dist = frame.ranges[:, rings]
        t = torch.arange(RES, MAP_RANGE + RES, RES, device=self.dev) / dist[..., None].clamp(min=RES)
        rx = pos[:, None, 0:1] + (x[:, rings] - pos[:, 0:1])[..., None] * t
        ry = pos[:, None, 1:2] + (y[:, rings] - pos[:, 1:2])[..., None] * t
        clear = (on[:, None] & (dist >= MAP_RANGE))[..., None] & (rx >= 0) & (ry >= 0)
        clear &= (rx < self.n * RES) & (ry < self.n * RES)
        cells = self.cell(ry) * self.n + self.cell(rx)
        self.ray_void.flatten(1).scatter_reduce_(1, cells.flatten(1), clear.float().flatten(1), "amax")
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

        for layer in (self.taboo, self.taboo_until, self.taboo_strikes, self.ray_void):
            layer[i] = layer[j] = torch.maximum(layer[i], layer[j])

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

    def cost(self, slip_w=18.0, sun_w=0.0, now_s=0.0):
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
        c = torch.where(self.been & (self.friction < 0.25), (0.75 * c).clamp(min=0.5), c)
        c = c + 45.0 * self.active_taboo(now_s)
        c = torch.where(wall | (self.taboo_until >= 1e8), BIG, c)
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


def adaptive_lookahead(path, cost=None, lo=1.3, hi=2.6, probing=None):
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
    if probing is not None:
        dist = torch.where(probing, 0.95 + 0.4 * straight * smooth, dist)
    k = (dist / RES).round().long().clamp(1, steps)
    row = torch.arange(path.shape[0], device=path.device)
    return (path[row, k].float() + 0.5) * RES


class Navigator:
    """Classical driver: plan on the lidar map, then steer at a point a short way along the path."""

    def __init__(self, lmap: LidarMap, look=1.0, vmax=0.42):
        self.map, self.look, self.vmax = lmap, look, vmax
        self.V = None

    def plan(self, goal_xy, optimistic=True, now_s=0.):
        """Plan to a goal. Unknown ground is assumed passable, at a price."""
        cost, _, near = self.map.cost(now_s=now_s)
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
    v = vmax * (1 - a.abs() / 0.9).clamp(0, 1) * (g.norm(dim=-1) / 0.5).clamp(0.3, 1.0)
    return torch.stack([v, (1.8 * a).clamp(-1.0, 1.0)], -1)


def _boundary(grid, cost, near, unknown, now_s, focus=None, keepout=None):
    edge = F.max_pool2d(unknown.float(), 3, 1, 1) > 0
    mask = near & edge & (cost < 40) & (grid.active_taboo(now_s) == 0)
    if focus is not None:
        mask &= focus.reshape_as(mask) > 0
    if keepout is not None:
        mask &= ~keepout.reshape_as(mask)
    # Array safety only. No inferred rock or forbidden zone at a world boundary.
    mask[:, :2] = mask[:, -2:] = mask[:, :, :2] = mask[:, :, -2:] = False
    return mask


@dataclass
class Portals:
    boundary: torch.Tensor
    peaks: torch.Tensor
    gain: torch.Tensor
    span: torch.Tensor


def _portals(grid, cost, near, unknown, now_s, focus=None, keepout=None):
    """Measure contiguous cross-sections normal to the local unknown gradient.
    Work only on edge pixels. A wall terminates a span even if more floor lies behind it.
    """
    edge = _boundary(grid, cost, near, unknown, now_s, focus, keepout)
    b, y, x = edge.nonzero(as_tuple=True)
    dev, n = cost.device, grid.n
    offsets = torch.tensor([(i, j) for i in range(-1, 2) for j in range(-1, 2) if i or j], device=dev)
    ns = unknown[b[:, None], y[:, None] + offsets[:, 1], x[:, None] + offsets[:, 0]]
    grad = (ns[..., None] * offsets).sum(1).float()
    # For isolated gaps with cancelling normals use the first unknown neighbour.
    grad = torch.where((grad == 0).all(1, keepdim=True), offsets[ns.float().argmax(1)], grad)
    normal = grad / grad.abs().amax(1, keepdim=True).clamp(min=1)
    tangent = torch.stack([-normal[:, 1], normal[:, 0]], 1)
    step = torch.arange(1, 9, device=dev)
    origin = torch.stack((x, y), 1)
    def sample(layer, direction):
        q = origin[:, None] + (direction[:, None] * step[None, :, None]).round().long()
        i, j = q.clamp(0, n - 1).unbind(-1)
        return layer[b[:, None], j, i]
    def run(layer, direction):
        return sample(layer, direction).float().cumprod(1).sum(1)
    # Include the soft clearance buffer in physical width, but require a
    # passable centre. The buffer already accounts for the vehicle half-width.
    floor = near & (cost < BIG / 2) & (grid.active_taboo(now_s) == 0)
    left, right = run(floor, tangent), run(floor, -tangent)
    width = RES * (1 + left + right) * tangent.norm(dim=1)
    depth = run(unknown, normal) / len(step)
    void = torch.maximum(grid.ray_void[b, y, x], sample(grid.ray_void, normal).amax(1))
    gain = torch.zeros_like(cost)
    span = torch.zeros_like(cost)
    span[b, y, x] = width
    gain[b, y, x] = 0.55 * width.clamp(max=2.5) / 2.5 + 0.45 * (0.65 * depth + 0.35 * void)
    edge &= span >= 0.75
    # Break flat plateaux deterministically, favouring the centre of a mouth.
    rank = torch.zeros_like(cost)
    rank[b, y, x] = gain[b, y, x] + 0.002 * torch.minimum(left, right) + ((x * 31 + y * 17) % 101) * 1e-6
    rank *= edge
    peaks = edge & (rank == F.max_pool2d(rank, 5, 1, 2))
    return Portals(edge, peaks, gain, span)


def frontiers(lmap: LidarMap, now_s=0.):
    cost, _, near = lmap.cost(now_s=now_s)
    portals = _portals(lmap, cost, near, ~near, now_s)
    return portals.peaks, portals.gain, cost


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


@wp.kernel
def _trace_route(distance: wp.array3d(dtype=wp.float32), height: wp.array3d(dtype=wp.float32),
                 x0: int, y0: int, level: int, path: wp.array2d(dtype=wp.int32)):
    """Keep the short serial traceback on device, avoiding a host wait at every cell."""
    x, y, lv = int(x0), int(y0), int(level)
    for t in range(path.shape[0]):
        path[t, 0] = x
        path[t, 1] = y
        path[t, 2] = lv
        best = distance[lv, y, x]
        nx, ny, nl = x, y, lv
        if best > 1.0:
            for l in range(2):
                for j in range(-1, 2):
                    for i in range(-1, 2):
                        xx, yy = x + i, y + j
                        if xx < 0 or yy < 0 or xx >= distance.shape[2] or yy >= distance.shape[1]:
                            continue
                        if l != lv and wp.abs(height[l, yy, xx] - height[lv, y, x]) >= float(LINK):
                            continue
                        if distance[l, yy, xx] < best:
                            best = distance[l, yy, xx]
                            nx, ny, nl = xx, yy, l
        x, y, lv = nx, ny, nl


def _trace_two_level(D_pair, h_pair, x, y, start_lv, max_steps=80):
    path = torch.empty((max_steps + 1, 3), dtype=torch.int32, device=D_pair.device)
    wp.launch(_trace_route, 1, [wp.from_torch(D_pair), wp.from_torch(h_pair), x, y, start_lv],
              [wp.from_torch(path)], device=str(path.device))
    return path[:, :2].long(), path[:, 2].long()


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


def choose_frontiers(lmap, pos_xy, groups, spread=5.0, gain_w=14.0, spread_w=30.0, depth_w=0.0, datum=None, now_s=0.):
    """Pick a frontier for every roverling. Returns target xy, a found flag, and the travel cost from each roverling.

    Roverlings in the same radio group (equal `groups` value) choose in turn, and each avoids the area that
    the ones before it have claimed. A roverling alone in its group simply takes its own best target.
    depth_w > 0 favours ground below `datum`, which leads the team down into a cave.
    """
    f, gain, cost = frontiers(lmap, now_s)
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

    def receive(self, source, connected):
        """Archive only maps received over live radio. No reverse link to independent scouts."""
        k = source.B // self.B
        for world, senders in enumerate(connected.view(self.B, k).tolist()):
            for i, linked in enumerate(senders):
                if not linked:
                    continue
                a = slice(2 * world, 2 * world + 2)
                start = 2 * (world * k + i)
                b = slice(start, start + 2)
                self.split[world] = source.split[world * k + i]
                g, src = self.grid, source.grid
                lo = torch.minimum(g.lo[a], src.lo[b])
                hi = torch.maximum(torch.where(g.hi[a] < lo + HEADROOM, g.hi[a], -BIG),
                                   torch.where(src.hi[b] < lo + HEADROOM, src.hi[b], -BIG))
                g.lo[a], g.hi[a] = lo, hi
                g._clear_overhangs(a)
                for name in ("been", "bad", "friction", "lit", "taboo", "taboo_until", "taboo_strikes", "ray_void"):
                    layer = getattr(g, name)
                    layer[a] = torch.maximum(layer[a], getattr(src, name)[b])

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

    def reset(self, idx):
        idx = torch.arange(self.B, device=self.dev)[idx]
        self.grid.reset(2 * idx)
        self.grid.reset(2 * idx + 1)

    def mark_taboo(self, b_idx, level, xy_m, now_s, hard=False, radius_m=1.0):
        b = torch.as_tensor(b_idx, device=self.dev)
        self.grid.mark_taboo(2 * b + level, xy_m, now_s, hard, radius_m)

    def frontier_mask(self, now_s=0., keepout_mask=None, focus_mask=None, survey=None):
        cost, _, near, unknown = survey if survey is not None else self.survey(now_s=now_s)
        return _boundary(self.grid, cost, near, unknown, now_s, focus_mask, keepout_mask)

    def portals(self, now_s=0., focus_mask=None, keepout_mask=None, survey=None):
        cost, _, near, unknown = survey if survey is not None else self.survey(now_s=now_s, keepout_mask=keepout_mask)
        return _portals(self.grid, cost, near, unknown, now_s, focus_mask, keepout_mask)

    def portal_caution(self, pos_xy, level, target_xy, target_level, now_s=0., portals=None, exploring=True):
        p = portals if portals is not None else self.portals(now_s)
        x, y = self.cell(target_xy).unbind(1)
        k = self.index(target_level)
        span = p.span[k, y, x]
        dist = (target_xy - pos_xy).norm(dim=1)
        narrow = (span > 0) & (span < 1.5)
        probing = (dist <= 2.2) & exploring & p.boundary[k, y, x] & (~self.grid.been[k, y, x] | narrow)
        # Also slow when traversing a previously mapped constriction, in either mode.
        direction = (target_xy - pos_xy) / dist[:, None].clamp(min=1e-5)
        normal = torch.stack([-direction[:, 1], direction[:, 0]], 1)
        side = torch.tensor([-1., 1.], device=self.dev)
        offset = side[:, None] * torch.arange(1, 7, device=self.dev) * RES
        i, j = self.cell(pos_xy[:, None, None] + normal[:, None, None] * offset[..., None]).unbind(-1)
        rows = self.index(level)[:, None, None]
        wall = (self.grid.hi[rows, j, i] - self.grid.lo[rows, j, i] > 0.30) | (self.grid.taboo_until[rows, j, i] >= 1e8)
        throat = ((~wall).float().cumprod(2).sum((1, 2)) + 1) * RES
        aperture = torch.minimum(throat, torch.where((span > 0) & (dist <= 2.2) & exploring, span, 4.0))
        probing |= throat < 1.5
        norm = (aperture / 2.5).clamp(0, 1)
        return torch.where(probing, 0.50 + 0.15 * norm, 1.0), probing, norm

    def survey(self, slip_w=18.0, sun_w=0.0, keepout_mask=None, now_s=0.0):
        """(cost to drive, heights for linking levels, near a return, really unexplored), each (2B, n, n)."""
        cost, h, near = self.grid.cost(slip_w=slip_w, sun_w=sun_w, now_s=now_s)
        if keepout_mask is not None:
            ko = keepout_mask.view(2 * self.B, self.n, self.n)
            cost = torch.where(ko, torch.full_like(cost, BIG), cost)
        far = torch.tensor([1e6, -1e6], device=self.dev).repeat(self.B)[:, None, None]
        h = torch.where(near, h, far)
        # Past the split, the ground goes on to the other level. That is not an edge of the unknown.
        goes_on = ((h.view(self.B, 2, self.n, self.n).flip(1) - self.split[:, None]).abs() < 0.8).view(h.shape)
        return cost, h, near, ~near & ~goes_on

    def optimistic(self, cost, near, surface=6.0):
        """Costs that let a route cross unknown ground: cheaply on the surface, reluctantly through what may be rock.

        surface is the cost of unknown surface. A high one keeps to known ways, such as the ramp that a teammate found.
        """
        n0, n1 = near.view(self.B, 2, self.n, self.n).unbind(1)
        guess = torch.stack([torch.where(n1, max(30.0, surface), surface), torch.full_like(n1, 60.0, dtype=torch.float32)], 1).view(cost.shape)
        return torch.where(near, cost, guess)

    def choose(self, pos, groups, depth_w=0.0, hint=None, spread=5.0, gain_w=14.0, spread_w=30.0, sectors=None,
               slip_w=18.0, sun_w=0.0, sector_w=12.0, soc=None, external_claims=None, return_swaths=False, swath_m=4.0,
               focus_mask=None, keepout_mask=None, sun_soc_threshold=0.45, now_s=0., survey=None, portals=None,
               partition_mask=None, distances=None):
        """Pick frontiers on both levels using expected-information-gain discounting.

        Instead of blindly penalizing shared corridors (like a cave entrance or main trunk), each committed scout
        discounts its expected LiDAR swath from the residual `unknown` map for teammates. Transit cost `D` stays
        unpenalized, so scouts freely share trunks leading to distinct branches while avoiding dead-end duplication.
        Optional `focus_mask` (B, 2, n, n) weights frontier priority (0 = ignore / keep-out, >0 = focus weight).
        Optional `keepout_mask` (B, 2, n, n) marks hard-avoidance regions as impassable (`BIG`).
        """
        sun_bias = (sun_w * (soc < sun_soc_threshold).float()).repeat_interleave(2) if (soc is not None and sun_w) else 0.0
        if survey is None:
            survey = self.survey(slip_w=slip_w, sun_w=sun_bias, keepout_mask=keepout_mask, now_s=now_s)
        cost, h, near, _ = survey
        if portals is None:
            portals = self.portals(now_s, focus_mask, keepout_mask, survey)
        D = distances
        if D is None:
            c, k = self.cell(pos[:, :2]), self.index(self.level(pos))
            seed = torch.zeros_like(near)
            seed[k, c[:, 1], c[:, 0]] = True
            D = travel_cost(cost, seed, heights=h)

        # Static spatial terms (transit distance, cave depth pull, entrance hint, angular sectors).
        base_score = D * RES
        if depth_w:
            deep = (self.split[:, None] + 1.7 - h.view(self.B, 2, self.n, self.n)).clamp(0, 6).view(h.shape)
            below = self.grid.roofed[:, None, None].float()
            base_score = base_score - depth_w * (deep + below) * near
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

        B, n = self.B, self.n
        eligible = portals.peaks & (D < BIG / 2)
        if partition_mask is not None:
            eligible &= partition_mask.view_as(eligible)
        gain = portals.gain if focus_mask is None else portals.gain * focus_mask.view_as(cost)
        scores = torch.where(eligible, base_score - gain_w * gain, BIG).view(B, 2, n, n)
        # Batched solo selection for training. No per-scout host round trips.
        if not return_swaths and external_claims is None and torch.equal(groups, torch.arange(B, device=self.dev)):
            val, best = scores.flatten(1).min(1)
            xy = torch.stack((best % n, (best // n) % n), 1)
            return (xy.float() + 0.5) * RES, best // (n * n), val < BIG / 2

        swaths = torch.zeros_like(scores, dtype=torch.bool)
        claimed = torch.zeros_like(swaths) if external_claims is None else external_claims.clone()
        target = torch.zeros(B, 2, device=self.dev)
        level = torch.zeros(B, dtype=torch.long, device=self.dev)
        found = torch.zeros(B, dtype=torch.bool, device=self.dev)
        grp_list = groups.tolist()
        for i, group in enumerate(grp_list):
            if group < 0:
                continue
            sc = scores[i]
            available = sc.masked_fill(claimed[i], BIG)
            if available.min() < BIG / 2:
                sc = available
            value, best = sc.flatten().min(0)
            if value >= BIG / 2:
                continue
            lv, flat = divmod(int(best), n * n)
            y, x = divmod(flat, n)
            cell = torch.tensor([x, y], device=self.dev)
            target[i], level[i], found[i] = (cell.float() + 0.5) * RES, lv, True
            pair = slice(2 * i, 2 * i + 2)
            pts, levels = _trace_two_level(D[pair], h[pair], x, y, lv)
            swaths[i] = _paint_swath(pts, levels, n, max(1, round(swath_m / RES)), self.dev)
            for j in range(i + 1, B):
                if grp_list[j] == group:
                    claimed[j] |= swaths[i]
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
        lv = torch.as_tensor(goal_level, device=self.dev).long().expand(self.B)
        seeds[self.index(lv)] = disc
        # Unit cost on passable known ground; keep walls strictly impassable (BIG) and block unknown rock shortcuts.
        passable = near & (cost < BIG / 2)
        unit = torch.where(passable, 1.0, BIG)
        return travel_cost(unit, seeds & passable, None, h) * RES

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
            value, i = torch.cat([same, other], 1).min(1)
            # With no route, every neighbour may be BIG. Stay on the
            # current cell instead of following an arbitrary grid diagonal.
            i = torch.where(value < BIG, i, 4)
            c, k = q[row, i % 9], torch.where(i >= 9, o[:, 0], k)
            out.append(c)
        return torch.stack(out, 1)


def straight_path(grid, a, b, steps=6):
    """Cells on the straight line from a towards b, one map cell apart, for drivers that steer without a route."""
    d = b - a
    dist = d.norm(dim=1, keepdim=True)
    t = torch.arange(steps + 1, device=a.device)[None, :] * RES
    return grid.cell(a[:, None] + (d / dist.clamp(min=1e-3))[:, None] * torch.minimum(t, dist)[..., None])


def terrain_caution_alpha(frame, scale, cost, path, prev_alpha, slip=None):
    """How much care the ground asks for, 0 to 1, and the share of full speed to allow.

    It is the worst of a narrow portal (`scale` from portal_caution), the map 1.5 m along `path`, and the chassis itself.
    It rises at once and fades over about a second, so a scout does not speed up between two rocks. `cost` may hold one
    or two levels per scout. Where the path passes between levels, the easier one is the ground that it drives on.
    """
    B = len(path)
    cells = path[:, : int(1.5 / RES) + 1]
    row = torch.arange(B, device=path.device)[:, None]
    ground = cost.view(B, -1, *cost.shape[-2:]).amin(1)[row, cells[..., 1], cells[..., 0]]
    worst = torch.where(ground < BIG / 2, ground, 0.0).amax(1)
    scale = torch.as_tensor(scale, device=path.device, dtype=cost.dtype).expand(B)
    raw = torch.maximum((2 * (1 - scale)).clamp(0, 1), ((worst - 2.5) / 24).clamp(0, 1))
    raw = torch.maximum(raw, proprio_instability(frame, slip))
    alpha = torch.maximum(raw, 0.80 * prev_alpha)
    return alpha, 1 - (1 - scale.clamp(max=0.65)) * ((alpha - 0.25) / 0.75).clamp(0, 1)


def extract_local_sketch(lmap_or_twomap, pos, yaw, level, partition_mask=None, exploring_mode=True, now_s=0.,
                         *, survey=None, boundary=None):
    """Heading up, left to the left: easy ground, hard ground, and openings to explore, each from 0 to 1.

    Easy ground fades from smooth floor to rubble, and is brightest where a scout has driven without trouble. Hard ground
    does the opposite, up to 1 for walls and for places given up on. Each pixel pools four subcells, so thin edges survive.
    """
    m = lmap_or_twomap
    two = isinstance(m, TwoLevelMap)
    grid = m.grid if two else m
    if survey is None:
        survey = m.survey(now_s=now_s) if two else grid.cost(now_s=now_s)
    cost, h, near = survey[:3]
    if boundary is None:
        unknown = survey[3] if two else ~near
        boundary = _boundary(grid, cost, near, unknown, now_s)
    dev, B = pos.device, len(pos)
    level = torch.as_tensor(level, device=dev).long().expand(B)
    k = (m.index(level) if two else torch.arange(B, device=dev))[:, None, None]
    a = (SKETCH_N - 0.5 - torch.arange(2 * SKETCH_N, device=dev)) * SKETCH_RES / 2
    forward, left = torch.meshgrid(a, a, indexing="ij")
    c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
    x = ((pos[:, 0, None, None] + c * forward - s * left) / RES).floor().long()
    y = ((pos[:, 1, None, None] + s * forward + c * left) / RES).floor().long()
    inside = (x >= 0) & (y >= 0) & (x < grid.n) & (y < grid.n)
    x, y = x.clamp(0, grid.n - 1), y.clamp(0, grid.n - 1)
    now = torch.as_tensor(now_s, device=dev).reshape(-1, 1, 1)
    def channels(rows):
        idx = rows, y, x
        friction = grid.friction[idx]
        rough = torch.where(near[idx], ((cost[idx] - 1.5) / 38).clamp(0, 1), 0.)
        passable = near[idx] & (cost[idx] < 60)
        proven = grid.been[idx] & (friction < 0.25) & (rough < 0.35)
        safe = passable * torch.where(proven, 1., (0.85 - 0.60 * rough).clamp(0.20, 0.85))
        hazard = torch.maximum((near[idx] & ~passable).float(), torch.maximum(0.80 * rough, friction))
        hazard = torch.maximum(hazard, torch.maximum(grid.bad[idx].clamp(0, 1), grid.taboo[idx] * (grid.taboo_until[idx] > now)))
        active = boundary[idx]
        chosen = active if partition_mask is None else active & partition_mask.reshape_as(cost)[idx].bool()
        return torch.stack([safe, hazard, active, chosen], 1)
    channels_here = channels(k)
    if two:
        other = k + 1 - 2 * level[:, None, None]
        # Only join floors of compatible height. At a ramp seam a cell can
        # be missing on this level, so also check neighbouring heights.
        other_h = h[other, y, x]
        linked = (h[k, y, x] - other_h).abs() < LINK
        for dy, dx in ((1, 0), (-1, 0), (0, -1), (0, 1)):
            linked |= (h[k, (y + dy).clamp(0, grid.n - 1), (x + dx).clamp(0, grid.n - 1)] - other_h).abs() < LINK
        channels_here = torch.maximum(channels_here, channels(other) * linked[:, None])
    pixels = F.max_pool2d(channels_here * inside[:, None], 2)
    safe, hazard, active, chosen = pixels.unbind(1)
    safe = safe * (hazard < 0.95)  # a pixel with a wall in it is not easy ground
    front = torch.where(chosen.flatten(1).any(1)[:, None, None], chosen, active)
    explore = torch.as_tensor(exploring_mode, device=dev).reshape(-1, 1, 1)
    return torch.stack((safe, hazard, front * explore), 1).float().clamp(0, 1)
