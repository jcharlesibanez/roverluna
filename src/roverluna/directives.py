"""Structured mission directives: spatial focus/keep-out zones, pins/roles, semantic triggers, and policy knobs.

Every operator interface (3D map painting, RTS pins, CLI JSON, or a future natural-language front-end)
compiles down to this deterministic, inspectable `MissionDirectives` schema (`roverluna.directives.v1`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .mapping import RES

SCHEMA = "roverluna.directives.v1"
VALID_SCOPES = ("all", "cave_only", "focus_only")
VALID_RISKS = ("cautious", "balanced", "aggressive")
VALID_LAYERS = ("surface", "cave", "any")
VALID_SHAPES = ("circle", "polygon", "corridor")
VALID_ROLES = ("inspect", "relay", "transect")
VALID_TRIGGER_ACTIONS = ("focus_here", "inspect_here")


def _pts2(raw, name):
    pts = tuple((float(p[0]), float(p[1])) for p in raw)
    if any(len(p) != 2 for p in raw):
        raise ValueError(f"{name} points must be [x, y] pairs")
    return pts


@dataclass(frozen=True)
class Zone:
    """Spatial focus (priority boost / inclusion) or keep-out (hard avoidance) region."""

    name: str
    kind: str = "focus"  # "focus" or "keepout"
    shape: str = "circle"  # "circle", "polygon", or "corridor"
    layer: str = "any"  # "surface", "cave", or "any"
    weight: float = 3.0
    center: tuple[float, float] | None = None
    radius: float = 6.0
    points: tuple[tuple[float, float], ...] = ()
    scouts: tuple[int, ...] = ()  # optional 1-based scout IDs; empty applies to whole team

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Zone name must be a non-empty string")
        if self.kind not in ("focus", "keepout"):
            raise ValueError(f"Zone kind must be 'focus' or 'keepout', got {self.kind!r}")
        if self.shape not in VALID_SHAPES:
            raise ValueError(f"Zone shape must be one of {VALID_SHAPES}, got {self.shape!r}")
        if self.layer not in VALID_LAYERS:
            raise ValueError(f"Zone layer must be one of {VALID_LAYERS}, got {self.layer!r}")
        if self.kind == "focus" and self.weight <= 0:
            raise ValueError("Focus zone weight must be > 0")
        if self.shape == "circle":
            if self.center is None or self.radius <= 0:
                raise ValueError("Circle zone requires center=[x, y] and radius > 0")
        elif self.shape == "polygon":
            if len(self.points) < 3:
                raise ValueError("Polygon zone requires at least 3 points")
        elif self.shape == "corridor":
            if len(self.points) < 2 or self.radius <= 0:
                raise ValueError("Corridor zone requires at least 2 points and radius > 0")
        if any(s < 1 for s in self.scouts):
            raise ValueError("Zone scout IDs are 1-based integers >= 1")

    def to_dict(self):
        d = asdict(self)
        if d["center"] is not None:
            d["center"] = list(d["center"])
        d["points"] = [list(p) for p in d["points"]]
        d["scouts"] = list(d["scouts"])
        return d

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        if d.get("center") is not None:
            d["center"] = (float(d["center"][0]), float(d["center"][1]))
        if "points" in d:
            d["points"] = _pts2(d["points"], "Zone.points")
        if "scouts" in d:
            d["scouts"] = tuple(int(s) for s in d["scouts"])
        return cls(**d)


@dataclass(frozen=True)
class Objective:
    """Explicit target pin, transect corridor, or radio-relay anchor."""

    name: str
    role: str = "inspect"  # "inspect", "relay", or "transect"
    layer: str = "surface"  # "surface" or "cave"
    points: tuple[tuple[float, float], ...] = ()
    scout: int | None = None  # 1-based scout ID, or None for automatic assignment
    dwell_s: float = 6.0
    radius_m: float = 1.6

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Objective name must be a non-empty string")
        if self.role not in VALID_ROLES:
            raise ValueError(f"Objective role must be one of {VALID_ROLES}, got {self.role!r}")
        if self.layer not in ("surface", "cave"):
            raise ValueError(f"Objective layer must be 'surface' or 'cave', got {self.layer!r}")
        min_pts = 2 if self.role == "transect" else 1
        if len(self.points) < min_pts:
            raise ValueError(f"Objective role {self.role!r} requires at least {min_pts} point(s)")
        if self.scout is not None and self.scout < 1:
            raise ValueError("Objective scout ID must be >= 1")
        if self.dwell_s < 0 or self.radius_m <= 0:
            raise ValueError("dwell_s must be >= 0 and radius_m > 0")

    def to_dict(self):
        d = asdict(self)
        d["points"] = [list(p) for p in d["points"]]
        return d

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        if "points" in d:
            d["points"] = _pts2(d["points"], "Objective.points")
        if d.get("scout") is not None:
            d["scout"] = int(d["scout"])
        return cls(**d)


@dataclass(frozen=True)
class Trigger:
    """Reactive science/terrain trigger driven by onboard FieldNotes or thermal/light readings."""

    name: str
    when: str  # observation label (e.g. "Possible junction", "Possible crater") or "dark" / "cold"
    action: str = "focus_here"  # "focus_here" or "inspect_here"
    radius_m: float = 8.0
    weight: float = 3.5
    max_fires: int = 3

    def __post_init__(self):
        if not self.name or not self.when:
            raise ValueError("Trigger requires non-empty name and when condition")
        if self.action not in VALID_TRIGGER_ACTIONS:
            raise ValueError(f"Trigger action must be one of {VALID_TRIGGER_ACTIONS}, got {self.action!r}")
        if self.radius_m <= 0 or self.weight <= 0 or self.max_fires < 1:
            raise ValueError("Trigger radius_m > 0, weight > 0, max_fires >= 1 required")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass(frozen=True)
class PolicyKnobs:
    """Mission-level supervisory knobs adjustable before or during a mission."""

    scope: str = "all"  # "all", "cave_only", or "focus_only"
    reserve_soc: float = 0.12
    return_speed: float = 0.20
    risk: str = "balanced"  # "cautious", "balanced", "aggressive"
    prefer_sun_below_soc: float = 0.45

    def __post_init__(self):
        if self.scope not in VALID_SCOPES:
            raise ValueError(f"scope must be one of {VALID_SCOPES}, got {self.scope!r}")
        if self.risk not in VALID_RISKS:
            raise ValueError(f"risk must be one of {VALID_RISKS}, got {self.risk!r}")
        if not (0.02 <= self.reserve_soc <= 0.60):
            raise ValueError("reserve_soc must be in [0.02, 0.60]")
        if not (0.05 <= self.return_speed <= 0.50):
            raise ValueError("return_speed must be in [0.05, 0.50]")
        if not (0.0 <= self.prefer_sun_below_soc <= 1.0):
            raise ValueError("prefer_sun_below_soc must be in [0.0, 1.0]")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass(frozen=True)
class MissionDirectives:
    """Complete structured mission directive set."""

    knobs: PolicyKnobs = field(default_factory=PolicyKnobs)
    zones: tuple[Zone, ...] = ()
    objectives: tuple[Objective, ...] = ()
    triggers: tuple[Trigger, ...] = ()

    def to_dict(self):
        return {
            "schema": SCHEMA,
            "knobs": self.knobs.to_dict(),
            "zones": [z.to_dict() for z in self.zones],
            "objectives": [o.to_dict() for o in self.objectives],
            "triggers": [t.to_dict() for t in self.triggers],
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Directives must be a JSON object")
        schema = data.get("schema", SCHEMA)
        if schema != SCHEMA:
            raise ValueError(f"Unsupported directives schema {schema!r}; expected {SCHEMA!r}")
        allowed = {"schema", "knobs", "zones", "objectives", "triggers"}
        extra = set(data) - allowed
        if extra:
            raise ValueError(f"Unknown directives fields: {sorted(extra)}")
        knobs = PolicyKnobs.from_dict(data["knobs"]) if "knobs" in data else PolicyKnobs()
        zones = tuple(Zone.from_dict(z) for z in data.get("zones", ()))
        objectives = tuple(Objective.from_dict(o) for o in data.get("objectives", ()))
        triggers = tuple(Trigger.from_dict(t) for t in data.get("triggers", ()))
        return cls(knobs=knobs, zones=zones, objectives=objectives, triggers=triggers)


def load_directives(path) -> MissionDirectives:
    return MissionDirectives.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_directives(directives: MissionDirectives, path):
    Path(path).write_text(json.dumps(directives.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- rasterization & runtime


def _rasterize_zone(zone: Zone, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Boolean (n, n) grid mask for a circle, polygon, or corridor polyline."""
    if zone.shape == "circle":
        cx, cy = zone.center
        return (X - cx) ** 2 + (Y - cy) ** 2 <= zone.radius**2
    if zone.shape == "polygon":
        pts = np.asarray(zone.points, dtype=np.float32)
        inside = np.zeros(X.shape, dtype=bool)
        m = len(pts)
        for i in range(m):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % m]
            cond = (y1 > Y) != (y2 > Y)
            x_int = x1 + (Y - y1) * (x2 - x1) / np.where(np.abs(y2 - y1) > 1e-9, y2 - y1, 1e-9)
            inside ^= cond & (X < x_int)
        return inside
    # Corridor: union of distance <= radius to each segment of the polyline.
    pts = np.asarray(zone.points, dtype=np.float32)
    d2 = np.full(X.shape, np.inf, dtype=np.float32)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-9:
            seg_d2 = (X - ax) ** 2 + (Y - ay) ** 2
        else:
            t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0.0, 1.0)
            seg_d2 = (X - (ax + t * dx)) ** 2 + (Y - (ay + t * dy)) ** 2
        d2 = np.minimum(d2, seg_d2)
    return d2 <= zone.radius**2


def compile_zone_masks(zones: list[Zone] | tuple[Zone, ...], knobs: PolicyKnobs, M: int, K: int, n: int,
                       hint: torch.Tensor | None, has_cave: bool, device) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Compile zones and scope knob into per-scout `focus_mask` (B, 2, n, n) and `keepout_mask` (B, 2, n, n)."""
    B = M * K
    keepout = torch.zeros(B, 2, n, n, dtype=torch.bool, device=device)
    has_focus_zones = any(z.kind == "focus" for z in zones)
    needs_focus = has_focus_zones or knobs.scope in ("cave_only", "focus_only")

    g = (np.arange(n, dtype=np.float32) + 0.5) * RES
    X, Y = np.meshgrid(g, g)

    if needs_focus:
        if knobs.scope == "focus_only":
            focus = torch.zeros(B, 2, n, n, dtype=torch.float32, device=device)
        elif knobs.scope == "cave_only" and has_cave:
            focus = torch.zeros(B, 2, n, n, dtype=torch.float32, device=device)
            focus[:, 1] = 1.0
            if hint is not None:
                gt = (torch.arange(n, device=device) + 0.5) * RES
                d = torch.full((B, n, n), 1e4, device=device)
                for p in torch.nan_to_num(hint, 1e4).unbind(1):
                    d = torch.minimum(d, torch.hypot(gt[None, None] - p[:, 0, None, None], gt[None, :, None] - p[:, 1, None, None]))
                focus[:, 0] = (d < 6.0).float()
        else:
            focus = torch.ones(B, 2, n, n, dtype=torch.float32, device=device)
    else:
        focus = None

    for z in zones:
        mask_np = _rasterize_zone(z, X, Y)
        mask_t = torch.from_numpy(mask_np).to(device)
        layers = (0, 1) if z.layer == "any" else ((0,) if z.layer == "surface" else (1,))
        scout_ids = set(z.scouts)
        for b in range(B):
            scout_num = (b % K) + 1
            if scout_ids and scout_num not in scout_ids:
                continue
            for lv in layers:
                if z.kind == "keepout":
                    keepout[b, lv] |= mask_t
                    if focus is not None:
                        focus[b, lv] = torch.where(mask_t, 0.0, focus[b, lv])
                elif focus is not None:
                    focus[b, lv] = torch.where(mask_t, torch.maximum(focus[b, lv], torch.full_like(focus[b, lv], z.weight)), focus[b, lv])

    return focus, keepout


@dataclass
class _ActiveObjective:
    obj: Objective
    waypoint_idx: int = 0
    dwell_t: float = 0.0
    assigned_b: int | None = None
    completed: bool = False


class DirectiveController:
    """Stateful mission-time executor for `MissionDirectives` (zones, pins/transects/relays, reactive triggers)."""

    def __init__(self, directives: MissionDirectives, M: int, K: int, n: int, hint: torch.Tensor | None, has_cave: bool, device, off_limits=None):
        self.off_limits = off_limits  # (M * K, 2, n, n) cells that no directive may open, or None
        self.M, self.K, self.n, self.hint, self.has_cave, self.dev = M, K, n, hint, has_cave, device
        self.directives = directives
        self.dynamic_zones: list[Zone] = []
        self.active_objectives: list[_ActiveObjective] = []
        self.trigger_counts: dict[str, int] = {}
        self.fired_events: list[dict] = []
        self._obs_cursor = 0
        self.focus_mask: torch.Tensor | None = None
        self.keepout_mask: torch.Tensor = torch.zeros(M * K, 2, n, n, dtype=torch.bool, device=device)
        self.apply(directives)

    def apply(self, directives: MissionDirectives):
        """Apply or hot-swap directives mid-mission without resetting maps or scout progress."""
        self.directives = directives
        self.active_objectives = [_ActiveObjective(o) for o in directives.objectives]
        self.trigger_counts = {t.name: 0 for t in directives.triggers}
        self._recompile()

    def _recompile(self):
        all_zones = list(self.directives.zones) + self.dynamic_zones
        self.focus_mask, self.keepout_mask = compile_zone_masks(
            all_zones, self.directives.knobs, self.M, self.K, self.n, self.hint, self.has_cave, self.dev,
        )
        if self.off_limits is not None:
            self.keepout_mask = self.keepout_mask | self.off_limits

    def process_triggers(self, notes_events: list[dict], frame, time_s: float):
        """Evaluate semantic/science triggers against new FieldNotes and onboard readings."""
        if not self.directives.triggers:
            return
        fresh = notes_events[self._obs_cursor :]
        self._obs_cursor = len(notes_events)
        changed = False
        for ev in fresh:
            label = ev["label"]
            pos = ev["position_m"]
            layer = "cave" if pos[2] < -1.5 else "surface"
            for trig in self.directives.triggers:
                if trig.when.lower() != label.lower():
                    continue
                if self.trigger_counts.get(trig.name, 0) >= trig.max_fires:
                    continue
                self.trigger_counts[trig.name] = self.trigger_counts.get(trig.name, 0) + 1
                self.fired_events.append({"time_s": round(time_s, 1), "trigger": trig.name, "when": label, "at": pos[:2], "layer": layer})
                if trig.action == "focus_here":
                    self.dynamic_zones.append(Zone(
                        name=f"trig:{trig.name}:{self.trigger_counts[trig.name]}",
                        kind="focus", shape="circle", layer=layer, weight=trig.weight,
                        center=(float(pos[0]), float(pos[1])), radius=trig.radius_m,
                    ))
                    changed = True
                elif trig.action == "inspect_here":
                    self.active_objectives.append(_ActiveObjective(Objective(
                        name=f"trig:{trig.name}:{self.trigger_counts[trig.name]}",
                        role="inspect", layer=layer, points=((float(pos[0]), float(pos[1])),),
                        dwell_s=6.0, radius_m=min(trig.radius_m, 2.0),
                    )))
        if changed:
            self._recompile()

    def step_objectives(self, pos_xy: torch.Tensor, level: torch.Tensor, available: torch.Tensor, dt: float):
        """Advance inspect/transect/relay objectives and return per-scout overrides.

        Returns `(override_mask, target_xy, target_level, hold_mask, relay_mask)` for all B scouts.
        """
        B = self.M * self.K
        override = torch.zeros(B, dtype=torch.bool, device=self.dev)
        target_xy = torch.zeros(B, 2, device=self.dev)
        target_lv = torch.zeros(B, dtype=torch.long, device=self.dev)
        hold_mask = torch.zeros(B, dtype=torch.bool, device=self.dev)
        relay_mask = torch.zeros(B, dtype=torch.bool, device=self.dev)
        avail = available.clone()

        for act in self.active_objectives:
            if act.completed:
                continue
            obj = act.obj
            pt = obj.points[act.waypoint_idx]
            pt_t = torch.tensor(pt, dtype=torch.float32, device=self.dev)
            want_lv = 1 if obj.layer == "cave" else 0

            # Keep current assignment if still available; otherwise assign explicit scout or nearest free scout.
            b = act.assigned_b
            if b is not None and not bool(avail[b]):
                b = None
            if b is None:
                if obj.scout is not None:
                    cand = obj.scout - 1
                    if 0 <= cand < B and bool(avail[cand]):
                        b = cand
                else:
                    free_idx = torch.nonzero(avail)[:, 0]
                    if len(free_idx):
                        dists = (pos_xy[free_idx] - pt_t[None]).norm(dim=1)
                        b = int(free_idx[int(dists.argmin())])
                act.assigned_b = b
            if b is None:
                continue

            avail[b] = False
            override[b] = True
            target_xy[b] = pt_t
            target_lv[b] = want_lv
            dist = float((pos_xy[b] - pt_t).norm())
            on_level = int(level[b]) == want_lv
            if dist <= obj.radius_m and on_level:
                if obj.role == "relay":
                    hold_mask[b] = True
                    relay_mask[b] = True
                elif obj.role == "inspect":
                    hold_mask[b] = True
                    act.dwell_t += dt
                    if act.dwell_t >= obj.dwell_s:
                        act.completed = True
                        act.assigned_b = None
                elif obj.role == "transect":
                    if act.waypoint_idx + 1 < len(obj.points):
                        act.waypoint_idx += 1
                    else:
                        act.completed = True
                        act.assigned_b = None

        return override, target_xy, target_lv, hold_mask, relay_mask

    def status(self):
        return {
            "scope": self.directives.knobs.scope,
            "risk": self.directives.knobs.risk,
            "reserve_soc": self.directives.knobs.reserve_soc,
            "zones": len(self.directives.zones) + len(self.dynamic_zones),
            "objectives_total": len(self.active_objectives),
            "objectives_completed": sum(1 for a in self.active_objectives if a.completed),
            "triggers_fired": list(self.fired_events),
        }
