"""Several rovers on one world. Each has its own color and roverlings, and they share maps wherever radio reaches.

Every rover runs as its own Mission, so the robots of different rovers do not touch or see each other. Parked rovers
are marked on the other teams' maps instead, so that they are driven around.

Torch and the simulator are only imported by Fleet, so worlds can be made and rovers placed without waiting for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from .planning import STEP, masks
from .sites import MIN_CAVE_SIZE, mission_world
from .terrain import RES, World, make_world

SIZES = range(32, 129, 16)  # m. Longer routes than this are beyond the planner's reach.
MAX_ROVERS, MAX_ROVERLINGS = 6, 4
SPACING = 6.0  # m between parked rovers
SUN_AZIMUTH, SUN_ELEVATION = 140.0, 12.0
PALETTE = {
    "Red": (240, 70, 60), "Orange": (250, 155, 50), "Yellow": (240, 215, 70), "Green": (95, 200, 105),
    "Cyan": (70, 205, 215), "Blue": (90, 140, 255), "Violet": (175, 115, 250), "Pink": (245, 125, 185),
}


@dataclass
class Rover:
    x: float
    y: float
    color: str
    roverlings: int = MAX_ROVERLINGS


class Site:
    """A generated world, and the places on it where a rover can park."""

    def __init__(self, size=64, noise=0.4, seed=0, kind="surface", body=None):
        """size is in metres. noise 0 is flat and empty, 1 is broken up by hills, craters and rocks. kind is one of terrain.KINDS."""
        from .bodies import resolve_body

        if size not in SIZES:
            raise ValueError(f"size must be one of {list(SIZES)}, got {size}")
        if "cave" in kind and size < MIN_CAVE_SIZE:
            raise ValueError(f"A lava tube needs a world of at least {MIN_CAVE_SIZE} m.")
        self.body = resolve_body(body)
        self.size, self.noise, self.seed, self.kind = size, noise, seed, kind
        self.door = None  # a parking place beside the way into the cave
        for k in range(50):
            # A small, rough map can come out with nowhere to stand. Take the next one instead.
            try:
                self.world_seed = seed + 1_000_003 * k
                if "cave" in kind:
                    self.world, start = mission_world(kind, self.world_seed, noise, size, body=self.body)
                    self.door = start[:2] + 3.0 * np.array([np.cos(start[2]), np.sin(start[2])])
                else:
                    self.world: World = make_world(kind, self.world_seed, noise, int(round(size / RES)), body=self.body)
            except ValueError:
                continue
            drive, park = masks(self.world)
            names, count = label(drive)
            if count:
                # Only the largest connected stretch of ground, so that no rover is walled in.
                self.park = park & (names == np.bincount(names[drive]).argmax())
                if self.park.sum() * STEP**2 > 40:
                    break
        else:
            raise ValueError("No ground flat enough to park on. Use less noise or a larger size.")
        self.drivable = float(drive[4:-4, 4:-4].mean())  # the border is always out of bounds
        self.relief = float(np.ptp(self.world.ground))
        self.tube = (self.world.hole < 0.5) & (self.world.C - self.world.F > 0.5)
        self.tube_area = float(self.tube.sum()) * RES**2

    def _open(self, rovers):
        """Parking places that keep clear of these rovers, and the distance from each place to the nearest of them."""
        g = np.arange(len(self.park)) * STEP
        away = np.full(self.park.shape, np.inf)
        for r in rovers:
            away = np.minimum(away, np.hypot(g[None] - r.x, g[:, None] - r.y))
        return self.park & (away >= SPACING), away

    def spot(self, rovers):
        """The roomiest free parking place as (x, y), or None if the map is full. The first rover goes beside the cave."""
        if self.door is not None and not rovers:
            return self.nearest(*self.door, rovers)
        free, away = self._open(rovers)
        if not free.any():
            return None
        i = np.arange(len(free))
        edge = np.minimum(i, i[::-1]) * STEP
        room = np.minimum(away, 2 * np.minimum(edge[None], edge[:, None]))
        rough = distance_transform_edt(self.park) * STEP
        y, x = np.unravel_index(np.argmax(np.where(free, room + 0.5 * np.minimum(rough, 4), -np.inf)), free.shape)
        return float(x * STEP), float(y * STEP)

    def nearest(self, x, y, rovers):
        """The free parking place closest to a point, or None if the map is full."""
        free, _ = self._open(rovers)
        if not free.any():
            return None
        ys, xs = np.nonzero(free)
        k = np.argmin(np.hypot(xs * STEP - x, ys * STEP - y))
        return float(xs[k] * STEP), float(ys[k] * STEP)

    def toward(self, rover, dx, dy, others):
        """The next free parking place in a direction, or None."""
        free, _ = self._open(others)
        ys, xs = np.nonzero(free)
        ax, ay = xs * STEP - rover.x, ys * STEP - rover.y
        ahead, aside = ax * dx + ay * dy, np.abs(ax * dy - ay * dx)
        ok = (ahead > 0.9) & (aside <= ahead)
        if not ok.any():
            return None
        k = np.argmin(np.where(ok, np.abs(ahead - 1.0) + 2 * aside, np.inf))
        return float(xs[k] * STEP), float(ys[k] * STEP)


def add_rover(site: Site, rovers: list[Rover]) -> Rover | None:
    """Create a rover in the next unused color, or return None if there is no room for one."""
    spot = site.spot(rovers) if len(rovers) < MAX_ROVERS else None
    if spot is None:
        return None
    used = {r.color for r in rovers}
    rovers.append(Rover(*spot, next(c for c in PALETTE if c not in used)))
    return rovers[-1]


def next_color(rover: Rover, rovers: list[Rover], step=1) -> str:
    """The next color that no other rover has."""
    names, used = list(PALETTE), {r.color for r in rovers if r is not rover}
    i = names.index(rover.color)
    while names[i := (i + step) % len(names)] in used:
        pass
    return names[i]


class Fleet:
    """All the missions on one world, stepped together."""

    def __init__(self, site: Site, rovers: list[Rover], policy, *, design=None, soc=1.0, sun=None, deadline_s=float("inf"), body=None):
        import torch

        from . import mapping
        from .bodies import resolve_body
        from .mission import Mission
        from .sun import direction

        if not rovers:
            raise ValueError("a fleet needs at least one rover")
        self.site, self.rovers = site, rovers
        self.body = resolve_body(body if body is not None else getattr(site, "body", getattr(site.world, "body_id", "moon")))
        self.res = mapping.RES
        # The team parked nearest to the cave goes in first. The others start on the surface.
        door = site.world.centerline[0, :2] if site.world.centerline is not None else None
        first = int(np.argmin([np.hypot(r.x - door[0], r.y - door[1]) for r in rovers])) if door is not None else None
        if sun is None:
            sun = direction(SUN_AZIMUTH, SUN_ELEVATION)
        self.missions = [
            Mission([site.world], [np.array([r.x, r.y, 0.0], np.float32)], policy, r.roverlings, True, sun, seed=site.seed + i, drive_out=0.0,
                    design=design, soc=soc, deadline_s=deadline_s, depth_w=None if i == first else 0.0, cave_only=i == first, body=self.body)
            for i, r in enumerate(rovers)
        ]
        for i, m in enumerate(self.missions):
            if i != first:
                m.hint[:] = float("nan")
        self.sun, self.renderer, self.heading = sun, None, {}
        self.dt, self.t = self.missions[0].sim.control_dt, 0
        n, dev = self.missions[0].map.n, self.missions[0].dev
        g = (torch.arange(n, device=dev) + 0.5) * self.res
        for m in self.missions:
            for r, other in zip(rovers, self.missions):
                if other is not m:
                    m.map.grid.bad[:, torch.hypot(g[None] - r.x, g[:, None] - r.y) < 2.0] = 1.0
        # Layer 0 is the ground under the open sky, layer 1 is the floor of the tube.
        self.ground = torch.stack([torch.stack([m.coverage.outside[0], m.coverage.cave[0]]) for m in self.missions]).any(0)
        i = np.minimum(((np.arange(n) + 0.5) * self.res / site.world.res).astype(int), len(site.tube) - 1)
        self.roofed = torch.tensor(site.tube[np.ix_(i, i)], device=dev)
        self.owner = torch.zeros(2, n, n, dtype=torch.uint8, device=dev)  # which rover's team saw each cell first
        self.trail = np.zeros((2, n, n), np.uint8)  # which team last drove over each cell

    @property
    def time(self):
        return self.t * self.dt

    def step(self):
        if self.t % 10 == 0:
            self._share()
        for m in self.missions:
            m.step()
        self.t += 1
        if self.t % 5 == 0:
            self._survey()

    def _share(self):
        """Pass maps between teams in radio contact. Inside a team, Mission does this itself."""
        import torch

        from .mapping import BIG, HEADROOM
        from .mission import EXPLORE

        teams = [m for m in self.missions if int(m.phase[0]) == EXPLORE]
        from .mission import RADIO_ROCK
        from .network import network

        if not teams:
            return
        links, group, connected = network(teams, float(self.body.terrain.rf_rock_penetration_m))
        self.links = links
        holders, k = {}, 0
        for m in teams:
            part = slice(k, k + m.K + 1)
            m._radio((links[:, part, part], group[:, part], connected[:, part]))
            if m.coordinate:
                for s in range(m.K):
                    holders.setdefault(int(group[0, k + 1 + s]), []).append((m, s))
            k += m.K + 1
        for members in holders.values():
            if len({id(m) for m, _ in members}) < 2:
                continue
            cut = lambda t, s: t[2 * s : 2 * s + 2]
            # The teams split their maps into two levels at different heights, so join the levels before passing them on.
            lo = torch.cat([cut(m.map.grid.lo, s) for m, s in members]).amin(0)
            hi = torch.cat([cut(m.map.grid.hi, s) for m, s in members])
            hi = torch.where(hi < lo + HEADROOM, hi, -BIG).amax(0)
            been = torch.cat([cut(m.map.grid.been, s) for m, s in members]).any(0)
            memory = {name: torch.stack([cut(getattr(m.map.grid, name), s) for m, s in members]).amax(0)
                      for name in ("taboo", "taboo_until", "taboo_strikes", "ray_void")}
            for m, s in members:
                g, split = m.map.grid, m.map.split[s]
                for v, here in enumerate((lo >= split, lo < split)):
                    b = 2 * s + v
                    here = here & (lo < BIG / 2)
                    g.lo[b] = torch.where(here, torch.minimum(g.lo[b], lo), g.lo[b])
                    g.hi[b] = torch.where(here, torch.maximum(g.hi[b], hi), g.hi[b])
                    g.been[b] |= here & been
                    for name, values in memory.items():
                        layer = getattr(g, name)
                        layer[b] = torch.maximum(layer[b], values[v])
                    g._clear_overhangs(b)

    def _survey(self):
        """Note who has seen and driven over what."""
        import torch

        n = self.trail.shape[-1]
        for i, m in enumerate(self.missions):
            upper, lower = m.map.grid.mine.view(m.K, 2, n, n).any(0)
            seen = torch.stack([upper | lower & ~self.roofed, lower & self.roofed])
            self.owner = torch.where((self.owner == 0) & seen, i + 1, self.owner).to(torch.uint8)
            if int(m.phase[0]) == 3:
                c = np.clip((m.sim.pose()[0][0, 1:, :2].cpu().numpy() / self.res).astype(int), 0, n - 1)
                self.trail[np.array(m._under_roof(), int), c[:, 1], c[:, 0]] = i + 1

    def snapshot(self):
        """Everything a viewer needs, as plain numbers."""
        import torch.nn.functional as F

        from .panel import TROUBLE

        # Lidar rings leave gaps. A cell with two returns among its neighbours counts as seen, as in coverage.py.
        seen = (F.avg_pool2d((self.owner > 0)[None].float(), 3, 1, 1)[0] > 0.2) & self.ground
        got, total = seen.flatten(1).sum(1).tolist(), self.ground.flatten(1).sum(1).tolist()
        explored = sum(got) / max(sum(total), 1)
        cave = got[1] / total[1] if total[1] else None
        owner = self.owner.cpu().numpy()
        area = np.bincount(owner.ravel(), minlength=len(self.missions) + 1)[1:] * self.res**2
        teams = [
            dict(pos=m.sim.pose()[0][0, :, :2].cpu().numpy(), status=m._status(), charge=m.power.soc[0].tolist(), area=float(a), out=int(m.phase[0]) == 3,
                 **m.frontier_telemetry(), overlay=m.frontier_overlay(), observations=m.notes.recent(self.time), latest=m.notes.events[-3:], recorded=len(m.notes.events))
            for m, a in zip(self.missions, area)
        ]
        done = all(s in TROUBLE + ("Finished",) for t in teams for s in t["status"][1:])
        return dict(t=self.time, explored=explored, cave=cave, owner=owner, trail=self.trail.copy(), teams=teams, done=done)

    def picture(self, team, robot, size, turn=0.5, tilt=0.35, dist=1.0, spp=3):
        """A 3D view behind one robot, as (h, w, 3) uint8. robot 0 is the rover. turn, tilt and dist move the camera."""
        from .film import boom, lamps_on
        from .physics import yaw_of
        from .render import Renderer

        if self.renderer is None:
            self.renderer = Renderer([m.sim.scene for m in self.missions], self.site.world, terrain=self.missions[0].sim.terrain,
                                     paint=[PALETTE[r.color] for r in self.rovers], body=self.body)
        qpos = [m.sim.qpos[0].cpu().numpy() for m in self.missions]
        lamps = [lamps_on(dict(light=m.power.light[0].tolist(), phase=int(m.phase[0]))) for m in self.missions]
        pose, quat = self.missions[team].sim.pose()
        at, yaw = pose[0, robot].cpu().numpy(), float(yaw_of(quat)[0, robot])
        # Follow turns gently. A new robot is a cut.
        cut = (team, robot) not in self.heading
        if cut:
            self.heading = {(team, robot): yaw}
        self.heading[team, robot] += 0.15 * float(np.angle(np.exp(1j * (yaw - self.heading[team, robot]))))
        a = self.heading[team, robot] + np.pi + turn
        reach = (2.4 if robot else 6.0) * dist
        eye, share = boom(self.site.world, at + [0, 0, 0.3 if robot else 0.7], reach * np.array([np.cos(a) * np.cos(tilt), np.sin(a) * np.cos(tilt), np.sin(tilt)]))
        if share * reach < 0.35:
            eye = at + np.array([-0.3 * np.cos(yaw), -0.3 * np.sin(yaw), 0.35])
        return self.renderer(qpos, eye, at + [0, 0, 0.1], self.sun, lamps, size, 60.0, spp, cut=cut)
