"""Inputs shared by the mission runner and design studies. All distances in metres."""

from dataclasses import dataclass, fields, replace
from math import isfinite

from .robots import ROVERLING


def number(value, name, low, high, integer=False):
    if (type(value) not in (int, float) or (integer and type(value) is not int)
            or not low <= value <= high or not isfinite(value)):
        raise ValueError(f"{name} must be {'an integer ' if integer else ''}in [{low}, {high}]")
    return value


def check_keys(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object for {label}")
    extra = data.keys() - set(allowed)
    if extra:
        raise ValueError(f"Unknown {label} fields: {sorted(extra)}")


def parse(cls, data):
    check_keys(data, [f.name for f in fields(cls)], cls.__name__)
    return cls(**data)


DESIGN_LIMITS = (
    ("battery_wh", 0.01, 10000), ("hotel_w", 0, 1000), ("panel_area", 0, 1),
    ("wheel_radius", 0.05, 0.16), ("wheel_width", 0.02, 0.14), ("max_torque", 0.01, 10),
    ("max_speed", 0.01, 0.5), ("payload_kg", 0, 10), ("radio_m", 0, 10000),
    ("noise", 0, 10), ("drift", 0, 1), ("lidar_m", 0.1, 12), ("outage_s", 0, 86400),
    ("recall_s", 0, 86400)
)


@dataclass(frozen=True)
class Design:
    name: str = "Standard"
    roverlings: int | None = None  # None preserves the deployment
    strategy: str = "shared"
    battery_wh: float = ROVERLING.battery_wh
    hotel_w: float = ROVERLING.hotel_w
    panel_area: float = ROVERLING.panel_area
    wheel_radius: float = ROVERLING.wheel_radius
    wheel_width: float = ROVERLING.wheel_width
    max_torque: float = ROVERLING.max_torque
    max_speed: float = ROVERLING.max_speed
    payload_kg: float = 0
    radio_m: float = 60
    noise: float = 1
    drift: float = 0.015
    lidar_m: float = 12
    outage_s: float = 20
    recall_s: float = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 80:
            raise ValueError("Give each design a name of 1–80 characters")
        if self.strategy not in ("independent", "shared", "resilient"):
            raise ValueError("Choose independent, shared or resilient")
        if self.roverlings is not None:
            number(self.roverlings, "roverlings", 1, 4, True)
        for key, low, high in DESIGN_LIMITS:
            number(getattr(self, key), key, low, high)

    def scout(self):
        return replace(ROVERLING, battery_wh=self.battery_wh, hotel_w=self.hotel_w, panel_area=self.panel_area,
                       wheel_radius=self.wheel_radius, wheel_width=self.wheel_width, max_torque=self.max_torque,
                       max_speed=self.max_speed, payload_kg=self.payload_kg)


@dataclass(frozen=True)
class Requirements:
    recovered_pct: float = 10
    cave_pct: float = 0
    verified_pct: float = 0
    reserve_pct: float = 0
    max_losses: int = 0
    return_home: bool = False
    science: dict | None = None

    def __post_init__(self):
        for key in ("recovered_pct", "cave_pct", "verified_pct", "reserve_pct"):
            number(getattr(self, key), key, 0, 100)
        number(self.max_losses, "max_losses", 0, 16, True)
        if self.science is not None:
            obj = self.science
            check_keys(obj, ("x_m", "y_m", "radius_m", "layer", "min_pct"), "science target")
            number(obj.get("x_m"), "x_m", 0, 128)
            number(obj.get("y_m"), "y_m", 0, 128)
            number(obj.get("radius_m"), "radius_m", 0.25, 180)
            number(obj.get("min_pct"), "min_pct", 0, 100)
            if obj.get("layer") not in ("outside", "cave"):
                raise ValueError("Science layer must be outside or cave")
        if type(self.return_home) is not bool:
            raise ValueError("return_home must be a boolean")
