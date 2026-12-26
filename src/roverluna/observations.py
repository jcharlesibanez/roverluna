"""Local terrain descriptions from a scout's own levelled scans and odometry."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .sensors import MAX_RANGE, N_AZ, level_points

BUBBLE_SECONDS = 12


def openings(mask):
    """Count gaps at least three beams wide, joining sectors across the azimuth seam."""
    clear = mask & np.roll(mask, 1) & np.roll(mask, -1)
    return int((clear & ~np.roll(clear, 1)).sum())


def describe(points, ranges, lower):
    """Return a short description and its supporting geometry, or abstain on too few hits."""
    p = points.reshape(-1, N_AZ, 3)
    hit = (ranges.reshape(-1, N_AZ) < MAX_RANGE - 0.1) & np.isfinite(p).all(-1)
    r = np.hypot(p[..., 0], p[..., 1])
    z = p[..., 2]
    # Being below the orbital surface alone could mean an open ramp. Also require
    # elevated returns around the scout and opposing near-horizontal wall hits.
    high = hit[-1] & (z[-1] > 0.55)
    if lower and high.sum() >= 14:
        wall = np.where(hit[-2] & (z[-2] > -0.1), r[-2], np.inf)
        spans = wall[: N_AZ // 2] + wall[N_AZ // 2 :]
        bounded = spans[np.isfinite(spans)]
        if len(bounded) >= 4:
            width = float(np.percentile(bounded, 20))
            exits = openings(wall > max(5.0, width))
            geometry = {"span_m": round(width, 2), "openings": exits, "high_returns": int(high.sum())}
            if exits >= 3:
                return "Possible junction", geometry
            if width < 4.5:
                return "Narrow passage", geometry
            if width >= 8.5:
                return "Wide chamber", geometry
            return "Cave passage", geometry

    # Estimate the ground plane from nearby downward beams. Reject isolated rock
    # returns on the second fit, keeping their residuals as a roughness measure.
    ground = hit & (r >= 0.35) & (r <= 3.5) & (z < 0.50) & (z > -1.0)
    if ground.sum() < 24 or ground.any(axis=0).sum() < 12:
        return None
    x, y, h = p[ground].T
    design = np.column_stack((x, y, np.ones(len(h))))
    fit = np.linalg.lstsq(design, h, rcond=None)[0]
    keep = np.abs(h - design @ fit) < 0.12
    if keep.sum() < 16:
        return None
    fit = np.linalg.lstsq(design[keep], h[keep], rcond=None)[0]
    slope = float(np.degrees(np.arctan(np.linalg.norm(fit[:2]))))
    residual = h - design @ fit
    relief = float(np.percentile(np.abs(residual), 85))
    geometry = {"slope_deg": round(slope, 1), "roughness_m": round(relief, 3), "hits": len(h)}
    # A raised rim in most directions is consistent with a bowl, even on a hillside.
    plane = fit[0] * p[..., 0] + fit[1] * p[..., 1] + fit[2]
    rim = ground & (r >= 1.2) & (z - plane > 0.13)
    if not lower and rim.any(axis=0).sum() >= 20:
        return "Possible crater", geometry
    if relief >= 0.08:
        return "Rough ground", geometry
    if slope >= 8:
        return ("Steep slope" if slope >= 15 else "Hillside"), geometry
    if slope <= 3 and relief < 0.035:
        return "Level ground", geometry
    return None


def write(label, measured, offset=None):
    """The finding as a sentence. offset is the scout's (x, y, z) from the rover in metres, as far as it knows."""
    g = measured
    ways = g.get("openings", 0)
    text = {
        "Possible junction": f"The way splits here, with {ways} openings.",
        "Narrow passage": f"The cave narrows to {g.get('span_m', 0):.1f} m.",
        "Cave passage": f"In a cave passage about {g.get('span_m', 0):.0f} m wide.",
        "Wide chamber": f"Found a chamber at least {g.get('span_m', 0):.0f} m across.",
        "Possible crater": "This looks like a crater, with a raised rim around me.",
        "Rough ground": f"Rough ground, with bumps of about {100 * g.get('roughness_m', 0):.0f} cm.",
        "Steep slope": f"Steep slope of {g.get('slope_deg', 0):.0f} degrees. Taking care.",
        "Hillside": f"On a hillside of {g.get('slope_deg', 0):.0f} degrees.",
        "Level ground": "Level ground, good for driving.",
    }.get(label, label + ".")
    if offset is None:
        return text
    down = -float(offset[2])
    where = f" {np.hypot(*offset[:2]):.0f} m from the rover"
    return text + where + (f", {down:.0f} m below it." if down >= 1.5 else ".")


def inbox(events, time_s, count=4):
    """The latest messages at a time, oldest first, as (event, whether the rover has it)."""
    known = [e for e in events if e["time_s"] <= time_s][-count:]
    return [(e, e.get("received_s") is not None and e["received_s"] <= time_s) for e in known]


class FieldNotes:
    """What the scouts of one team wrote down, and which of it has reached the rover.

    A scout keeps its messages until it has a radio path to the rover. Scouts that hear each other swap copies, so one
    can carry another's message out of a cave. What only a lost scout holds is never received.
    """

    def __init__(self):
        self.events = []
        self.holders = []  # for each event, the scouts that have a copy
        self.previous = {}
        self.last = {}

    def exchange(self, time_s, groups, connected):
        """Pass messages on. groups: which scouts hear each other, connected: which have a path to the rover. One of each per scout."""
        for event, held in zip(self.events, self.holders):
            if event["received_s"] is not None:
                continue
            near = {groups[s - 1] for s in held}
            held |= {s for s, g in enumerate(groups, 1) if g in near}
            sender = next((s for s in sorted(held, key=lambda s: s != event["scout"]) if connected[s - 1]), None)
            if sender:
                event.update(received_s=round(time_s, 2), sent_by=sender)

    def sample(self, time_s, scout, position, finding, base=None):
        label = finding[0] if finding else None
        previous = self.previous.get(scout)
        self.previous[scout] = (label, time_s)
        if not label or not previous or previous[0] != label or time_s - previous[1] > 1.5:
            return
        if time_s - self.last.get(scout, -100) < BUBBLE_SECONDS:
            return
        # Record each kind of feature only once in the vicinity, even for different scouts.
        if any(e["label"] == label and np.linalg.norm(position - e["position_m"]) < 8 for e in self.events):
            return
        self.last[scout] = time_s
        self.events.append(
            {
                "time_s": round(time_s, 2),
                "scout": scout,
                "position_m": np.round(position.astype(float), 2).tolist(),
                "label": label,
                "measurements": finding[1],
                "text": write(label, finding[1], None if base is None else position - base),
                "received_s": None,
            }
        )
        self.holders.append({scout})

    def observe(self, mission, frame, active):
        points = level_points(frame, mission.onboard.dirs, mission.onboard.mount[1]).cpu().numpy()
        positions = frame.position.cpu().numpy()
        ranges = frame.ranges.cpu().numpy()
        lower = mission.map.level(frame.position).tolist()
        base = mission.sim.pose()[0][0, 0].cpu().numpy()
        for i, ready in enumerate(active.tolist()):
            if ready and np.isfinite(positions[i]).all():
                finding = describe(points[i], ranges[i], lower[i])
                self.sample(mission.t * mission.sim.control_dt, i + 1, positions[i], finding, base)

    def recent(self, time_s):
        return [e for e in reversed(self.events[-len(self.last) :]) if 0 <= time_s - e["time_s"] < BUBBLE_SECONDS]


class Journal:
    """Append new observations, and later that the rover received them, at once, so leaving a live survey retains the log."""

    def __init__(self, world, directory="runs/observations"):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = Path(directory) / f"{stamp}.jsonl"
        self.world = world
        self.counts, self.waiting = {}, []
        self.error = None

    def update(self, missions):
        if self.error:
            return
        try:
            for team, mission in enumerate(missions, 1):
                notes = mission.notes.events
                fresh = notes[self.counts.get(team, 0) :]
                if fresh:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as stream:
                        for event in fresh:
                            stream.write(
                                json.dumps({"world": self.world, "team": team, **event}, allow_nan=False) + "\n"
                            )
                    self.counts[team] = len(notes)
                    self.waiting += [(team, i) for i in range(len(notes) - len(fresh), len(notes)) if "received_s" in notes[i]]
                self._receipts(team, notes)
        except OSError as error:
            self.error = str(error)

    def _receipts(self, team, notes):
        done = [i for t, i in self.waiting if t == team and notes[i]["received_s"] is not None]
        if done:
            with self.path.open("a", encoding="utf-8") as stream:
                for i in done:
                    e = notes[i]
                    row = {"world": self.world, "team": team, "receipt": i + 1, "received_s": e["received_s"], "sent_by": e["sent_by"], "text": e["text"]}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.waiting = [(t, i) for t, i in self.waiting if t != team or i not in done]
