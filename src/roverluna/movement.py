"""Offline scoring only. Neither driver nor planner sees ground truth."""

import numpy as np
import torch

from .coverage import SAME_LAYER
from .mapping import RES


class Discoveries:
    """Subscribe to raw, pre-radio scans for one team. No gap filling or duplicate credit."""

    def __init__(self, mission):
        self.z = mission.delivery.z[0].flatten(1)
        self.valid = mission.delivery.ground[0].flatten(1)
        self.total = int(self.valid.sum())
        self.credit = torch.zeros(mission.K, device=mission.dev)
        self.seen = torch.zeros_like(self.valid)
        mission.map.grid.scan_observer = self.scan

    def scan(self, cells, height, valid):
        k = cells.view(len(self.credit), 2, -1)
        z = self.z.expand(len(k), -1, -1).gather(2, k)
        hit = valid.view_as(k) & ((height.view_as(k) - z).abs() < SAME_LAYER)
        votes = torch.zeros_like(self.valid.expand(len(k), -1, -1), dtype=torch.float32)
        votes.scatter_add_(2, k, hit.float())
        self.award(votes > 0)

    def award(self, hits):
        new = hits & self.valid & ~self.seen
        self.credit += (new / new.sum(0).clamp_min(1)).sum((1, 2))
        self.seen |= new.any(0)


def reversals(xy):
    """Direction comes from motion, independent of heading or motor commands."""
    anchor = xy[0]
    last = None
    count = 0
    for point in xy[1:]:
        delta = point - anchor
        length = np.linalg.norm(delta)
        if length < 0.25:
            continue
        direction = delta / length
        if last is not None and last @ direction <= np.cos(np.deg2rad(150)):
            count += 1
        anchor, last = point, direction
    return count


def classify(xy, yaw, gain):
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    if np.linalg.norm(xy[-1] - xy[0]) >= 0.5:
        return None
    rotation = abs(np.unwrap(yaw)[-1] - yaw[0])
    if distance < 0.5:
        return "spin" if rotation >= np.deg2rad(300) else "immobile"
    if gain >= 0.5 or distance < 3:
        return None
    if rotation >= np.deg2rad(300):
        return "circle"
    if reversals(xy) >= 3:
        return "oscillation"
    # Require an intermediate return, after leaving the starting area.
    radius = np.linalg.norm(xy - xy[0], axis=1)
    far = np.flatnonzero(radius >= 0.75)
    if len(far) and (radius[far[0] : far[-1]] < 0.25).any():
        return "loop"
    return None


def ratio(a, b):
    return float(a / b) if b else None


def behavior(track, dt):
    """Return one label per time step, including the start of each detected event."""
    xy, yaw, credit = track[:, :2], track[:, 2], track[:, 3]
    active = track[:, 4].astype(bool)
    window, stride = round(30 / dt), round(1 / dt)
    labels = np.full(len(track), "", dtype="<U12")
    for end in range(window, len(track), stride):
        start = end - window
        if not active[start : end + 1].all():
            continue
        kind = classify(xy[start : end + 1], yaw[start : end + 1], (credit[end] - credit[start]) * RES**2)
        if kind:
            labels[start + 1 : end + 1] = kind
    return labels


def score(track, dt, total, lost, tipped):
    """Rows contain x, y, yaw, cumulative cell credit, active flag and motor joules."""
    xy, credit = track[:, :2], track[:, 3]
    active = track[:, 4].astype(bool)
    moving = active[1:] & active[:-1]
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)[moving].sum()
    window = round(30 / dt)
    labels = behavior(track, dt)
    bad = labels != ""
    starts = np.flatnonzero(np.diff(np.r_[False, bad].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[bad, False].astype(int)) == -1)
    recovered = 0
    for end in ends:
        for i in range(end + 1, min(len(track), end + window + 1)):
            if not active[i] or bad[i]:
                break
            if np.linalg.norm(xy[i] - xy[end]) >= 1 and credit[i] > credit[end]:
                recovered += 1
                break
    # A stationary explorer remains unavailable until it moves 40 cm again.
    anchor = None
    stuck = False
    for i in range(len(track)):
        if not active[i]:
            anchor = None
        elif anchor is None or np.linalg.norm(xy[i] - xy[anchor]) > 0.4:
            anchor = i
            stuck = False
        elif (i - anchor) * dt >= 15:
            stuck = True
    area = float(credit[-1] * RES**2)
    energy = float(track[:, 5].sum() / 3600)
    return {
        "contribution_pct": ratio(100 * credit[-1], total),
        "area_m2": area,
        "mobile": bool(active.any() and not lost and not stuck),
        "tipped": bool(tipped),
        "distance_m": float(distance),
        "motor_wh": energy,
        "active_s": float(active.sum() * dt),
        "unproductive_s": float(bad.sum() * dt),
        "unproductive_pct": ratio(100 * bad.sum(), active.sum()),
        "m2_per_m": ratio(area, distance),
        "wh_per_m2": ratio(energy, area),
        "incidents": len(starts),
        "recoveries": recovered,
        "recovery_pct": ratio(100 * recovered, len(starts)),
        "behavior_s": {
            k: float((labels == k).sum() * dt) for k in ("circle", "oscillation", "loop", "spin", "immobile")
        },
    }
