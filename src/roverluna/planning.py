"""Portable lunar surface planner and the handoff to a single physics mission."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .terrain import MOON_R, bumps, load_lola, lola_world, slope_deg, surface_world

ASSETS = Path(__file__).with_name("planner")
SCHEMA = "roverluna.surface.v1"
N = 640
GRID = 128
STEP = 0.5


def lola_pixel(center):
    """Select the nearest 5 m pixel with room for the patch and interpolation."""
    if not isinstance(center, (list, tuple)) or len(center) != 2 or any(type(v) not in (int, float) for v in center):
        raise ValueError("Expected latitude and longitude in degrees")
    lat, lon = center
    if not -90 <= lat < 0 or not -180 <= lon <= 180:
        raise ValueError("Expected south latitude and east longitude in [-180, 180]")
    radius = 2 * MOON_R * np.tan(np.radians(lat + 90) / 2)
    z, x0, y0, pixel = load_lola()
    x = round((radius * np.sin(np.radians(lon)) - x0) / pixel - 0.5)
    y = round((radius * np.cos(np.radians(lon)) - y0) / pixel - 0.5)
    margin = int(np.ceil(GRID * STEP / (2 * pixel))) + 2
    if not (margin <= x < z.shape[1] - margin and margin <= y < z.shape[0] - margin):
        raise ValueError("Requested patch falls outside LOLA Site01")
    return dict(cx=x, cy=y)


def build_site(kind, seed, difficulty, center=None):
    if kind not in ("surface", "lola"):
        raise ValueError("Planner terrain must be surface or lola")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed must be a nonnegative 31-bit integer")
    if type(difficulty) not in (int, float) or not 0 <= difficulty <= 1:
        raise ValueError("Difficulty must be between 0 and 1")
    factory = lola_world if kind == "lola" else surface_world
    if center is not None and kind != "lola":
        raise ValueError("Geographic coordinates require LOLA terrain")
    kwargs = lola_pixel(center) if center is not None else {}
    w = factory(n=N, seed=seed, difficulty=difficulty, **kwargs)
    site = dict(terrain=kind, seed=seed, difficulty=difficulty, name=w.name,
                height_sha256=hashlib.sha256(w.S.astype("<f4").tobytes()).hexdigest())
    if kind == "lola":
        site.update(latitude=w.lat, longitude=w.lon, radius_m=MOON_R, source_resolution_m=5)
    if center is not None:
        site["requested_center"] = list(center)
    return w, site


def masks(w):
    """Sample the surface relief and carrier footprint at 50 cm intervals."""
    z = w.ground
    relief = maximum_filter(z, 9) - minimum_filter(z, 9)
    grade = slope_deg(gaussian_filter(z, 2), w.res)
    # Conservative relative to a point sample, still only a coarse placement screen.
    drive = relief < 0.46
    park = (maximum_filter(grade, 39) < 28) & (gaussian_filter(grade, 10) < 13) & (bumps(z, w.res) < 0.12)
    result = []
    for mask, margin in ((drive, 3), (park & drive, 8)):
        a = mask[::5, ::5].copy()
        a[:margin] = a[-margin:] = False
        a[:, :margin] = a[:, -margin:] = False
        result.append(a)
    return result


def load_placement(path, carrier=1):
    """Validate all coordinates and regenerate the original terrain before GPU use."""
    plan = json.loads(Path(path).read_text())
    w, starts = deployment(plan)
    fleet = plan["carriers"]
    if not 1 <= carrier <= len(fleet):
        raise ValueError("Carrier number is outside the fleet")
    return w, starts[carrier - 1], fleet[carrier - 1]["count"], plan["site"], plan["duration_s"]


def deployment(plan):
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError("Unsupported mission plan")
    site, fleet = plan.get("site"), plan.get("carriers")
    if not isinstance(site, dict) or not isinstance(fleet, list) or not 1 <= len(fleet) <= 4:
        raise ValueError("Expected a site and 1–4 carriers")
    w, regenerated = build_site(site.get("terrain"), site.get("seed"), site.get("difficulty"), site.get("requested_center"))
    if regenerated != site:
        raise ValueError("Site metadata or terrain fingerprint changed. Regenerate the plan.")
    _, park = masks(w)
    starts = []
    for item in fleet:
        if not isinstance(item, dict) or type(item.get("count")) is not int or not 1 <= item["count"] <= 4:
            raise ValueError("Expected 1–4 roverlings per carrier")
        xy = [item.get(k) for k in ("x_m", "y_m")]
        if any(type(v) not in (int, float) or not 0 <= v < w.size or v % STEP for v in xy):
            raise ValueError("Invalid carrier coordinates")
        x, y = (int(v / STEP) for v in xy)
        if not park[y, x] or any(np.hypot(a - xy[0], b - xy[1]) < 6 for a, b, _ in starts):
            raise ValueError("Invalid parking location or overlapping carriers")
        starts.append((*xy, 0.0))
    if plan.get("duration_s") not in (60, 180, 360, 600):
        raise ValueError("Invalid survey duration")
    return w, np.array(starts, np.float32)


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def site_data(kind, seed, difficulty, center=None):
    w, site = build_site(kind, seed, difficulty, center)
    drive, park = masks(w)
    if not park.any():
        raise ValueError("No suitable parking patch. Try a different seed or difficulty.")
    # A low-angle light from the left. Cast shadows along rows and add local relief shading.
    z = w.S
    smooth = gaussian_filter(z, 1.6)
    gy, gx = np.gradient(smooth, w.res)
    line = gaussian_filter(z, 0.7) + np.arange(N) * w.res * 0.25
    shade = np.maximum.accumulate(line, axis=1) - line
    light = np.clip((gx + 0.22) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
    gray = 40 + 174 * light ** 0.55 * np.exp(-shade * 24)
    gray += 160 * (z - gaussian_filter(z, 6)) + np.random.default_rng(seed).normal(0, 6, z.shape)
    # Centimetre display precision on steep sites avoids signed millimetre overflow.
    unit = 1000 if np.abs(z).max() < 32 else 100
    return dict(site=site, unit=unit, heights=encode(np.rint(z * unit).astype("<i2")),
                shade=encode(np.clip(gray, 13, 245).astype("u1")),
                grade=encode(slope_deg(gaussian_filter(z, 2), w.res).astype("u1")),
                drive=encode(drive), park=encode(park))


def write_editor(path, terrain, seed, difficulty, center=None):
    if center is not None and terrain == "surface":
        raise ValueError("--center requires LOLA terrain")
    kinds = ["lola", "surface"] if terrain == "both" else [terrain]
    sites = [site_data(k, seed, difficulty, center if k == "lola" else None) for k in kinds]
    html = (ASSETS / "index.html").read_text()
    for name in ("style.css", "explore.js", "bubbles.js", "view.js", "editor.js"):
        html = html.replace("{{" + name + "}}", (ASSETS / name).read_text())
    Path(path).write_text(html.replace("{{sites}}", json.dumps(sites, allow_nan=False)))
