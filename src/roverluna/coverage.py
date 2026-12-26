"""How much of a world has been explored, as a share of the ground a roverling could drive to.

This uses the simulator's true terrain, so it is for scoring and for people watching. The robots never see it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .mapping import RES, TwoLevelMap
from .sites import reachable

SAME_LAYER = 1.0  # m: a lidar return this close to a layer's height counts as seeing that layer


class Coverage:
    """Scores the maps of one or more worlds against the ground that can be reached in each."""

    def __init__(self, worlds, starts, n_cells, device):
        c = (np.arange(n_cells) + 0.5) * RES
        out = []
        for w, s in zip(worlds, starts):
            i = (c / w.res).astype(int)
            ok = i < w.S.shape[0]
            i = np.minimum(i, w.S.shape[0] - 1)
            pick = lambda z: z[np.ix_(i, i)]
            o, t = reachable(w, s)
            keep = ok[:, None] & ok[None]
            out.append((pick(o) & keep, pick(t) & keep, pick(np.where(w.hole > 0.5, w.F, w.S)), pick(w.F)))
        self.outside, self.cave, self.z_out, self.z_cave = (torch.as_tensor(np.stack(v), device=device) for v in zip(*out))
        self.has_cave = self.cave.flatten(1).any(1)

    def __call__(self, lmap: TwoLevelMap):
        """Share seen by each team, as (all, outside, cave) with values 0 to 1. Cave is NaN where there is none."""
        shape = (len(self.outside), -1, lmap.n, lmap.n)
        lo, hi = lmap.grid.lo.view(shape), lmap.grid.hi.view(shape)

        def seen(z, ground):
            hit = ((hi > z[:, None] - SAME_LAYER) & (lo < z[:, None] + SAME_LAYER)).any(1)
            # Lidar rings leave gaps. A cell with two returns among its neighbours counts as seen.
            return (F.avg_pool2d(hit[:, None].float(), 3, 1, 1)[:, 0] > 0.2) & ground

        n = lambda m: m.flatten(1).sum(1).float()
        a, b, ta, tb = n(seen(self.z_out, self.outside)), n(seen(self.z_cave, self.cave)), n(self.outside), n(self.cave)
        return (a + b) / (ta + tb), a / ta, b / tb


class Delivery:
    """Scoring only. Archive ground hits at radio exchanges, never feed truth to a robot.

    Dimensions are mission, terrain layer (outside/cave), row, column. Keep each
    receipt even when a later map revision or a lost robot removes the evidence.
    """

    def __init__(self, coverage):
        self.ground = torch.stack((coverage.outside, coverage.cave), 1)
        self.z = torch.stack((coverage.z_out, coverage.z_cave), 1)
        self.observed = torch.zeros_like(self.ground)
        self.received = torch.zeros_like(self.ground)
        self.verified = torch.zeros_like(self.ground)

    def collect(self, lmap, connected):
        m, _, n, _ = self.ground.shape
        can_send = connected.reshape(m, -1, 1, 1, 1)
        lo, hi = (v.view(m, -1, 2, n, n) for v in (lmap.grid.lo, lmap.grid.hi))
        for layer, z in enumerate(self.z.unbind(1)):
            z = z[:, None, None]
            hit = (hi > z - SAME_LAYER) & (lo < z + SAME_LAYER)
            self.observed[:, layer] |= hit.any((1, 2))
            self.received[:, layer] |= (hit & can_send).any((1, 2))
            # No interpolation for verification. Require a mapped floor within 10 cm.
            self.verified[:, layer] |= ((abs(lo - z) <= 0.10) & can_send & hit).any((1, 2))

    @staticmethod
    def union(archives):
        """Deduplicate by cell and layer before filling small gaps in the lidar rings."""
        merged = lambda key: torch.stack([getattr(a, key) for a in archives]).any(0)
        ground = merged("ground")
        smooth = lambda v: (F.avg_pool2d(v.float(), 3, 1, 1) > 0.2) & ground
        observed, recovered = (smooth(merged(key)) for key in ("observed", "received"))
        verified = merged("verified") & recovered
        return ground, observed, recovered, verified

    @staticmethod
    def scores(archives, science=None):
        ground, observed, recovered, verified = Delivery.union(archives)
        count = lambda a: a.flatten(1).sum(1)
        total = count(ground)
        scores = dict(observed_pct=100 * count(observed) / total, recovered_pct=100 * count(recovered) / total,
                    recovered_cave_pct=100 * count(recovered[:, 1]) / count(ground[:, 1]),
                    verified_pct=100 * count(verified) / total, recovered_m2=count(recovered) * RES**2)
        if science:
            grid = (torch.arange(ground.shape[-1], device=ground.device) + 0.5) * RES
            mask = torch.hypot(grid[:, None] - science["y_m"], grid[None, :] - science["x_m"]) <= science["radius_m"]
            layer = int(science["layer"] == "cave")
            scores["science_pct"] = 100 * count(verified[:, layer] & mask) / count(ground[:, layer] & mask)
        return scores


class MissionObserver:
    """Optional truth-based telemetry, isolated from decisions and learning."""

    def __init__(self, worlds, starts, n, device):
        self.coverage = Coverage(worlds, starts, n, device)
        self.delivery = Delivery(self.coverage)

    def summary(self, mission):
        def share(v):
            return [None if x != x else round(100 * float(x), 1) for x in v]
        every, _, cave = self.coverage(mission.map)
        delivery = Delivery.scores([self.delivery])
        return dict(recovered_percent=share(delivery["recovered_pct"] / 100),
                    recovered_cave_percent=share(delivery["recovered_cave_pct"] / 100),
                    verified_percent=share(delivery["verified_pct"] / 100),
                    explored_percent=share(every), cave_percent=share(cave))
