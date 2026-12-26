"""Parameterized celestial body environments: presets (Moon, Mars, Mercury, ...) and custom JSON specs.

All physical constants used by physics, power/thermal, terrain generation, radio propagation,
safety envelopes, and ray-traced rendering flow from a `CelestialBody` instance.
`MOON` matches the historical lunar defaults bit-for-bit.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from math import isfinite
from pathlib import Path

SCHEMA = "roverluna.body.v1"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _num(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not (low <= float(value) <= high):
        raise ValueError(f"{name} must be a finite number in [{low}, {high}], got {value!r}")
    return float(value)


def _rgb(value, name, low=0.0, high=3.0):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element RGB sequence")
    return tuple(_num(c, f"{name}[{i}]", low, high) for i, c in enumerate(value))


def _check_keys(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object for {label}")
    extra = set(data.keys()) - set(allowed)
    if extra:
        raise ValueError(f"Unknown {label} fields: {sorted(extra)}")


@dataclass(frozen=True)
class SoilSpec:
    kc: float = 1400.0             # N/m^2, cohesive modulus (Bekker)
    kphi: float = 820000.0         # N/m^3, frictional modulus (Bekker)
    cohesion_pa: float = 170.0     # Pa, shear cohesion c (Janosi-Hanamoto)
    friction_deg: float = 33.0     # deg, internal friction angle phi
    shear_modulus_m: float = 0.018 # m, shear deformation modulus K
    dig_rate: float = 0.06         # slip-sinkage dig rate
    rock_stiffen: float = 3.0      # stiffness multiplier on solid rock cells

    def __post_init__(self):
        object.__setattr__(self, "kc", _num(self.kc, "soil.kc", 50.0, 50_000.0))
        object.__setattr__(self, "kphi", _num(self.kphi, "soil.kphi", 10_000.0, 10_000_000.0))
        object.__setattr__(self, "cohesion_pa", _num(self.cohesion_pa, "soil.cohesion_pa", 0.0, 10_000.0))
        object.__setattr__(self, "friction_deg", _num(self.friction_deg, "soil.friction_deg", 5.0, 65.0))
        object.__setattr__(self, "shear_modulus_m", _num(self.shear_modulus_m, "soil.shear_modulus_m", 0.002, 0.25))
        object.__setattr__(self, "dig_rate", _num(self.dig_rate, "soil.dig_rate", 0.0, 0.5))
        object.__setattr__(self, "rock_stiffen", _num(self.rock_stiffen, "soil.rock_stiffen", 0.0, 20.0))

    def as_physics_dict(self) -> dict[str, float]:
        return dict(
            kc=self.kc,
            kphi=self.kphi,
            c=self.cohesion_pa,
            phi=self.friction_deg,
            K=self.shear_modulus_m,
            dig=self.dig_rate,
        )


@dataclass(frozen=True)
class AtmosphereSpec:
    pressure_pa: float = 0.0           # 0 = vacuum
    ambient_temp_k: float = 0.0        # K, near-surface gas temp (0 = radiative ground equilibrium)
    convection_w_m2_k: float = 0.0     # W/(m^2*K), convective heat transfer coeff h_conv
    optical_depth: float = 0.0         # zenith solar optical depth tau
    sky_diffuse_fraction: float = 0.0  # share of attenuated sunlight returning as isotropic skylight
    sky_temp_k: float = 3.0            # K, effective IR sky sink temperature

    def __post_init__(self):
        object.__setattr__(self, "pressure_pa", _num(self.pressure_pa, "atmosphere.pressure_pa", 0.0, 1.0e7))
        object.__setattr__(self, "ambient_temp_k", _num(self.ambient_temp_k, "atmosphere.ambient_temp_k", 0.0, 1000.0))
        object.__setattr__(self, "convection_w_m2_k", _num(self.convection_w_m2_k, "atmosphere.convection_w_m2_k", 0.0, 200.0))
        object.__setattr__(self, "optical_depth", _num(self.optical_depth, "atmosphere.optical_depth", 0.0, 10.0))
        object.__setattr__(self, "sky_diffuse_fraction", _num(self.sky_diffuse_fraction, "atmosphere.sky_diffuse_fraction", 0.0, 1.0))
        object.__setattr__(self, "sky_temp_k", _num(self.sky_temp_k, "atmosphere.sky_temp_k", 2.7, 900.0))


@dataclass(frozen=True)
class ThermalSpec:
    albedo: float = 0.12
    emissivity: float = 0.95
    cave_temp_k: float = 250.0         # K, deep subsurface / lava tube ambient temperature
    shadow_temp_k: float = 100.0       # K, night / permanent shadow surface floor
    heat_flow_w_m2: float = 0.018      # W/m^2, interior geothermal flux
    regolith_rho_s: float = 1100.0     # kg/m^3, surface regolith density
    regolith_rho_d: float = 1800.0     # kg/m^3, deep regolith density
    regolith_ks: float = 7.4e-4        # W/(m*K), surface conductivity
    regolith_kd: float = 3.4e-3        # W/(m*K), deep conductivity
    regolith_chi: float = 2.7          # radiative conductivity factor

    def __post_init__(self):
        object.__setattr__(self, "albedo", _num(self.albedo, "thermal.albedo", 0.01, 0.98))
        object.__setattr__(self, "emissivity", _num(self.emissivity, "thermal.emissivity", 0.1, 1.0))
        object.__setattr__(self, "cave_temp_k", _num(self.cave_temp_k, "thermal.cave_temp_k", 20.0, 800.0))
        object.__setattr__(self, "shadow_temp_k", _num(self.shadow_temp_k, "thermal.shadow_temp_k", 20.0, 800.0))
        object.__setattr__(self, "heat_flow_w_m2", _num(self.heat_flow_w_m2, "thermal.heat_flow_w_m2", 0.0, 5.0))
        object.__setattr__(self, "regolith_rho_s", _num(self.regolith_rho_s, "thermal.regolith_rho_s", 100.0, 8000.0))
        object.__setattr__(self, "regolith_rho_d", _num(self.regolith_rho_d, "thermal.regolith_rho_d", 100.0, 8000.0))
        object.__setattr__(self, "regolith_ks", _num(self.regolith_ks, "thermal.regolith_ks", 1e-5, 20.0))
        object.__setattr__(self, "regolith_kd", _num(self.regolith_kd, "thermal.regolith_kd", 1e-5, 20.0))
        object.__setattr__(self, "regolith_chi", _num(self.regolith_chi, "thermal.regolith_chi", 0.0, 20.0))


@dataclass(frozen=True)
class TerrainProfile:
    crater_density_scale: float = 1.0  # multiplier on impact crater density
    rock_density_scale: float = 1.0    # multiplier on surface & cave boulder density
    roughness_scale: float = 1.0       # multiplier on surface FBM roughness
    cave_width_scale: float = 1.0      # multiplier on lava tube width/height
    rf_rock_penetration_m: float = 1.5 # m of rock/ice a radio link survives

    def __post_init__(self):
        object.__setattr__(self, "crater_density_scale", _num(self.crater_density_scale, "terrain.crater_density_scale", 0.0, 5.0))
        object.__setattr__(self, "rock_density_scale", _num(self.rock_density_scale, "terrain.rock_density_scale", 0.0, 5.0))
        object.__setattr__(self, "roughness_scale", _num(self.roughness_scale, "terrain.roughness_scale", 0.1, 4.0))
        object.__setattr__(self, "cave_width_scale", _num(self.cave_width_scale, "terrain.cave_width_scale", 0.5, 2.0))
        object.__setattr__(self, "rf_rock_penetration_m", _num(self.rf_rock_penetration_m, "terrain.rf_rock_penetration_m", 0.1, 50.0))


@dataclass(frozen=True)
class AppearanceSpec:
    surface_rgb: tuple[float, float, float] = (1.02, 0.99, 0.94)
    rock_rgb: tuple[float, float, float] = (1.28, 1.24, 1.18)
    sky_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    haze_density: float = 0.0          # 1/m exponential aerial perspective fog
    regolith_brdf: bool = True         # Lunar-Lambert opposition surge vs Lambertian

    def __post_init__(self):
        object.__setattr__(self, "surface_rgb", _rgb(self.surface_rgb, "appearance.surface_rgb", 0.05, 3.0))
        object.__setattr__(self, "rock_rgb", _rgb(self.rock_rgb, "appearance.rock_rgb", 0.05, 3.0))
        object.__setattr__(self, "sky_rgb", _rgb(self.sky_rgb, "appearance.sky_rgb", 0.0, 3.0))
        object.__setattr__(self, "haze_density", _num(self.haze_density, "appearance.haze_density", 0.0, 0.1))
        if not isinstance(self.regolith_brdf, bool):
            raise ValueError("appearance.regolith_brdf must be a boolean")


@dataclass(frozen=True)
class CelestialBody:
    id: str = "moon"
    name: str = "Moon"
    description: str = "Airless lunar regolith and basaltic lava tubes."
    gravity_m_s2: float = 1.62
    radius_m: float = 1_737_400.0
    solar_flux_w_m2: float = 1361.0
    solar_day_s: float = 29.530589 * 86400.0
    axial_tilt_deg: float = 1.54242
    sun_angular_radius_deg: float = 0.2666
    soil: SoilSpec = field(default_factory=SoilSpec)
    atmosphere: AtmosphereSpec = field(default_factory=AtmosphereSpec)
    thermal: ThermalSpec = field(default_factory=ThermalSpec)
    terrain: TerrainProfile = field(default_factory=TerrainProfile)
    appearance: AppearanceSpec = field(default_factory=AppearanceSpec)

    def __post_init__(self):
        if not isinstance(self.id, str) or not _ID_RE.match(self.id):
            raise ValueError(f"body.id must match ^[a-z0-9][a-z0-9_-]{{0,47}}$, got {self.id!r}")
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 80:
            raise ValueError("body.name must be a non-empty string up to 80 characters")
        if not isinstance(self.description, str) or len(self.description) > 400:
            raise ValueError("body.description must be a string up to 400 characters")
        object.__setattr__(self, "gravity_m_s2", _num(self.gravity_m_s2, "gravity_m_s2", 0.05, 25.0))
        object.__setattr__(self, "radius_m", _num(self.radius_m, "radius_m", 1_000.0, 1.0e8))
        object.__setattr__(self, "solar_flux_w_m2", _num(self.solar_flux_w_m2, "solar_flux_w_m2", 0.0, 25_000.0))
        object.__setattr__(self, "solar_day_s", _num(self.solar_day_s, "solar_day_s", 600.0, 1.0e8))
        object.__setattr__(self, "axial_tilt_deg", _num(self.axial_tilt_deg, "axial_tilt_deg", 0.0, 180.0))
        object.__setattr__(self, "sun_angular_radius_deg", _num(self.sun_angular_radius_deg, "sun_angular_radius_deg", 0.005, 5.0))

    def with_overrides(self, **changes) -> "CelestialBody":
        """Return a validated copy with top-level or nested dict overrides applied."""
        nested = {
            "soil": SoilSpec,
            "atmosphere": AtmosphereSpec,
            "thermal": ThermalSpec,
            "terrain": TerrainProfile,
            "appearance": AppearanceSpec,
        }
        kwargs = {}
        for k, v in changes.items():
            if k in nested and isinstance(v, dict):
                cur = getattr(self, k)
                _check_keys(v, [f.name for f in fields(nested[k])], k)
                kwargs[k] = replace(cur, **v)
            else:
                kwargs[k] = v
        return replace(self, **kwargs)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["appearance"]["surface_rgb"] = list(self.appearance.surface_rgb)
        data["appearance"]["rock_rgb"] = list(self.appearance.rock_rgb)
        data["appearance"]["sky_rgb"] = list(self.appearance.sky_rgb)
        return {"schema": SCHEMA, **data}

    def summary(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "gravity_m_s2": self.gravity_m_s2,
            "solar_flux_w_m2": self.solar_flux_w_m2,
            "pressure_pa": self.atmosphere.pressure_pa,
            "cave_temp_k": self.thermal.cave_temp_k,
            "albedo": self.thermal.albedo,
            "rf_rock_penetration_m": self.terrain.rf_rock_penetration_m,
        }


# --------------------------------------------------------------------------- built-in presets


MOON = CelestialBody(
    id="moon",
    name="Moon",
    description="Airless lunar basaltic regolith with wide lava tubes and harsh sunlit/shadow extremes.",
)

MARS = CelestialBody(
    id="mars",
    name="Mars",
    description="Martian basaltic regolith, thin dusty CO2 atmosphere, moderate gravity, and volcanic lava tubes.",
    gravity_m_s2=3.721,
    radius_m=3_389_500.0,
    solar_flux_w_m2=590.0,
    solar_day_s=88_775.244,
    axial_tilt_deg=25.19,
    sun_angular_radius_deg=0.175,
    soil=SoilSpec(kc=2400.0, kphi=680_000.0, cohesion_pa=300.0, friction_deg=30.0, shear_modulus_m=0.022, dig_rate=0.08, rock_stiffen=3.0),
    atmosphere=AtmosphereSpec(
        pressure_pa=610.0,
        ambient_temp_k=215.0,
        convection_w_m2_k=0.85,
        optical_depth=0.40,
        sky_diffuse_fraction=0.22,
        sky_temp_k=190.0,
    ),
    thermal=ThermalSpec(albedo=0.25, emissivity=0.96, cave_temp_k=215.0, shadow_temp_k=150.0, heat_flow_w_m2=0.025),
    terrain=TerrainProfile(crater_density_scale=0.55, rock_density_scale=1.15, roughness_scale=0.95, cave_width_scale=0.90, rf_rock_penetration_m=1.2),
    appearance=AppearanceSpec(
        surface_rgb=(1.32, 0.78, 0.52),
        rock_rgb=(0.82, 0.62, 0.50),
        sky_rgb=(0.72, 0.46, 0.30),
        haze_density=0.0022,
        regolith_brdf=True,
    ),
)

MERCURY = CelestialBody(
    id="mercury",
    name="Mercury",
    description="Airless dark silicate crust under scorching 9 kW/m2 sunlight where subsurface caves act as thermal refuges.",
    gravity_m_s2=3.70,
    radius_m=2_439_700.0,
    solar_flux_w_m2=9083.0,
    solar_day_s=175.94 * 86400.0,
    axial_tilt_deg=0.034,
    sun_angular_radius_deg=0.69,
    soil=SoilSpec(kc=1550.0, kphi=860_000.0, cohesion_pa=190.0, friction_deg=34.0, shear_modulus_m=0.018, dig_rate=0.055, rock_stiffen=3.2),
    atmosphere=AtmosphereSpec(pressure_pa=0.0, ambient_temp_k=0.0, convection_w_m2_k=0.0, optical_depth=0.0, sky_diffuse_fraction=0.0, sky_temp_k=3.0),
    thermal=ThermalSpec(albedo=0.088, emissivity=0.94, cave_temp_k=340.0, shadow_temp_k=95.0, heat_flow_w_m2=0.02),
    terrain=TerrainProfile(crater_density_scale=1.25, rock_density_scale=1.10, roughness_scale=1.05, cave_width_scale=0.90, rf_rock_penetration_m=1.4),
    appearance=AppearanceSpec(
        surface_rgb=(0.88, 0.85, 0.80),
        rock_rgb=(1.08, 1.05, 1.00),
        sky_rgb=(0.0, 0.0, 0.0),
        haze_density=0.0,
        regolith_brdf=True,
    ),
)

CERES = CelestialBody(
    id="ceres",
    name="Ceres",
    description="Ultra-low-gravity dwarf planet with loose carbonaceous regolith and weak sunlight.",
    gravity_m_s2=0.28,
    radius_m=469_730.0,
    solar_flux_w_m2=178.0,
    solar_day_s=9.074 * 3600.0,
    axial_tilt_deg=4.0,
    sun_angular_radius_deg=0.096,
    soil=SoilSpec(kc=900.0, kphi=450_000.0, cohesion_pa=90.0, friction_deg=29.0, shear_modulus_m=0.024, dig_rate=0.085, rock_stiffen=2.5),
    atmosphere=AtmosphereSpec(pressure_pa=0.0, ambient_temp_k=0.0, convection_w_m2_k=0.0, optical_depth=0.0, sky_diffuse_fraction=0.0, sky_temp_k=3.0),
    thermal=ThermalSpec(albedo=0.09, emissivity=0.95, cave_temp_k=165.0, shadow_temp_k=75.0, heat_flow_w_m2=0.005),
    terrain=TerrainProfile(crater_density_scale=1.10, rock_density_scale=0.90, roughness_scale=1.0, cave_width_scale=1.15, rf_rock_penetration_m=2.0),
    appearance=AppearanceSpec(
        surface_rgb=(0.82, 0.82, 0.84),
        rock_rgb=(1.15, 1.16, 1.20),
        sky_rgb=(0.0, 0.0, 0.0),
        haze_density=0.0,
        regolith_brdf=True,
    ),
)

EUROPA = CelestialBody(
    id="europa",
    name="Europa",
    description="Bright cryogenic water-ice moon with slippery frost, weak sunlight, and RF-transparent ice caves.",
    gravity_m_s2=1.315,
    radius_m=1_560_800.0,
    solar_flux_w_m2=50.3,
    solar_day_s=3.551 * 86400.0,
    axial_tilt_deg=0.1,
    sun_angular_radius_deg=0.051,
    soil=SoilSpec(kc=3200.0, kphi=1_400_000.0, cohesion_pa=80.0, friction_deg=22.0, shear_modulus_m=0.028, dig_rate=0.02, rock_stiffen=2.0),
    atmosphere=AtmosphereSpec(pressure_pa=0.0, ambient_temp_k=0.0, convection_w_m2_k=0.0, optical_depth=0.0, sky_diffuse_fraction=0.0, sky_temp_k=3.0),
    thermal=ThermalSpec(albedo=0.67, emissivity=0.97, cave_temp_k=105.0, shadow_temp_k=60.0, heat_flow_w_m2=0.05),
    terrain=TerrainProfile(crater_density_scale=0.15, rock_density_scale=0.80, roughness_scale=1.25, cave_width_scale=1.0, rf_rock_penetration_m=6.0),
    appearance=AppearanceSpec(
        surface_rgb=(0.92, 0.96, 1.05),
        rock_rgb=(1.05, 0.78, 0.65),
        sky_rgb=(0.0, 0.0, 0.0),
        haze_density=0.0,
        regolith_brdf=False,
    ),
)

TITAN = CelestialBody(
    id="titan",
    name="Titan",
    description="Dense 94 K nitrogen-methane haze with strong convective cooling, dim diffuse light, and organic dunes.",
    gravity_m_s2=1.352,
    radius_m=2_574_730.0,
    solar_flux_w_m2=15.0,
    solar_day_s=15.945 * 86400.0,
    axial_tilt_deg=26.73,
    sun_angular_radius_deg=0.028,
    soil=SoilSpec(kc=1100.0, kphi=540_000.0, cohesion_pa=120.0, friction_deg=28.0, shear_modulus_m=0.025, dig_rate=0.09, rock_stiffen=2.5),
    atmosphere=AtmosphereSpec(
        pressure_pa=146_700.0,
        ambient_temp_k=94.0,
        convection_w_m2_k=16.0,
        optical_depth=2.40,
        sky_diffuse_fraction=0.85,
        sky_temp_k=86.0,
    ),
    thermal=ThermalSpec(albedo=0.22, emissivity=0.95, cave_temp_k=94.0, shadow_temp_k=90.0, heat_flow_w_m2=0.006),
    terrain=TerrainProfile(crater_density_scale=0.10, rock_density_scale=0.65, roughness_scale=0.80, cave_width_scale=1.0, rf_rock_penetration_m=2.5),
    appearance=AppearanceSpec(
        surface_rgb=(1.18, 0.82, 0.42),
        rock_rgb=(0.92, 0.74, 0.54),
        sky_rgb=(0.62, 0.36, 0.14),
        haze_density=0.007,
        regolith_brdf=False,
    ),
)

EARTH = CelestialBody(
    id="earth",
    name="Earth",
    description="Terrestrial volcanic lava-tube analog (1 g, sea-level air cooling, blue sky, basaltic sandy loam).",
    gravity_m_s2=9.80665,
    radius_m=6_371_000.0,
    solar_flux_w_m2=1361.0,
    solar_day_s=86_400.0,
    axial_tilt_deg=23.44,
    sun_angular_radius_deg=0.2666,
    soil=SoilSpec(kc=1800.0, kphi=950_000.0, cohesion_pa=400.0, friction_deg=35.0, shear_modulus_m=0.020, dig_rate=0.05, rock_stiffen=3.5),
    atmosphere=AtmosphereSpec(
        pressure_pa=101_325.0,
        ambient_temp_k=290.0,
        convection_w_m2_k=10.0,
        optical_depth=0.22,
        sky_diffuse_fraction=0.18,
        sky_temp_k=260.0,
    ),
    thermal=ThermalSpec(albedo=0.20, emissivity=0.95, cave_temp_k=285.0, shadow_temp_k=265.0, heat_flow_w_m2=0.065),
    terrain=TerrainProfile(crater_density_scale=0.20, rock_density_scale=1.10, roughness_scale=0.90, cave_width_scale=0.82, rf_rock_penetration_m=1.5),
    appearance=AppearanceSpec(
        surface_rgb=(0.92, 0.84, 0.72),
        rock_rgb=(0.72, 0.72, 0.74),
        sky_rgb=(0.38, 0.60, 0.95),
        haze_density=0.0008,
        regolith_brdf=False,
    ),
)

BODIES: dict[str, CelestialBody] = {
    b.id: b for b in (MOON, MARS, MERCURY, CERES, EUROPA, TITAN, EARTH)
}
PRESET_NAMES: tuple[str, ...] = tuple(BODIES.keys())


# --------------------------------------------------------------------------- serialization & lookup


def custom_bodies_dir() -> Path:
    """Workspace-local directory for user-saved custom celestial body JSON files."""
    return Path.cwd() / "bodies"


def discover_custom_bodies() -> dict[str, Path]:
    """Return {body_id: json_path} for custom bodies in ./bodies/."""
    out: dict[str, Path] = {}
    root = custom_bodies_dir()
    if root.is_dir():
        for p in sorted(root.glob("*.json")):
            out[p.stem.lower()] = p
    return out


def available_body_names() -> list[str]:
    """Built-in preset IDs followed by any discovered custom body IDs."""
    names = list(PRESET_NAMES)
    for k in discover_custom_bodies():
        if k not in names:
            names.append(k)
    return names


def body_from_dict(data: dict) -> CelestialBody:
    """Validate and construct a CelestialBody from a dict, supporting optional 'extends' inheritance."""
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object for celestial body")
    allowed = {f.name for f in fields(CelestialBody)} | {"schema", "extends"}
    _check_keys(data, allowed, "celestial body")
    schema = data.get("schema")
    if schema is not None and schema != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA!r}, got {schema!r}")
    base = resolve_body(data["extends"]) if "extends" in data and data["extends"] is not None else MOON
    overrides = {k: v for k, v in data.items() if k not in ("schema", "extends")}
    return base.with_overrides(**overrides)


def load_body(path: str | Path) -> CelestialBody:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Celestial body file not found: {p}")
    return body_from_dict(json.loads(p.read_text()))


def save_body(body: CelestialBody, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body.to_dict(), indent=2) + "\n")
    return p


def resolve_body(spec: CelestialBody | str | Path | dict | None) -> CelestialBody:
    """Resolve None, a CelestialBody, preset name, saved custom body ID, JSON path, or inline dict."""
    if spec is None:
        return MOON
    if isinstance(spec, CelestialBody):
        return spec
    if isinstance(spec, dict):
        return body_from_dict(spec)
    if isinstance(spec, Path):
        return load_body(spec)
    if isinstance(spec, str):
        key = spec.strip()
        low = key.lower()
        if low in BODIES:
            return BODIES[low]
        p = Path(key)
        if p.exists():
            return load_body(p)
        custom = discover_custom_bodies()
        if low in custom:
            return load_body(custom[low])
        raise ValueError(
            f"Unknown celestial body {spec!r}. Choose one of {', '.join(PRESET_NAMES)} or a path to a {SCHEMA} JSON file."
        )
    raise ValueError(f"Cannot resolve celestial body from {type(spec).__name__}")
