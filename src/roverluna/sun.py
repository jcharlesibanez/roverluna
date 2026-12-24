"""Where the Sun is in the lunar sky, from date and location (Meeus, chapters 25, 47 and 53)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

SOLAR_CONSTANT = 1361.0  # W/m^2 at 1 AU
SUN_ANGULAR_RADIUS = float(np.radians(0.2666))


def julian_day(t: datetime) -> float:
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp() / 86400.0 + 2440587.5


def subsolar_point(jd):
    """Selenographic longitude and latitude (deg) under the Sun, and Sun distance (AU)."""
    T = (np.asarray(jd, float) - 2451545.0) / 36525.0
    r = np.radians
    Lp = 218.3164477 + 481267.88123421 * T
    D = r(297.8501921 + 445267.1114034 * T)
    M = r(357.5291092 + 35999.0502909 * T)
    Mp = r(134.9633964 + 477198.8675055 * T)
    F = r(93.2720950 + 483202.0175233 * T)
    Om = r(125.04452 - 1934.136261 * T)
    s, c = np.sin, np.cos
    lon = Lp + (6.288774 * s(Mp) + 1.274027 * s(2 * D - Mp) + 0.658314 * s(2 * D) + 0.213618 * s(2 * Mp)
                - 0.185116 * s(M) - 0.114332 * s(2 * F) + 0.058793 * s(2 * D - 2 * Mp) + 0.057066 * s(2 * D - M - Mp)
                + 0.053322 * s(2 * D + Mp) + 0.045758 * s(2 * D - M) - 0.040923 * s(M - Mp) - 0.034720 * s(D)
                - 0.030383 * s(M + Mp))
    lat = (5.128122 * s(F) + 0.280602 * s(Mp + F) + 0.277693 * s(Mp - F) + 0.173237 * s(2 * D - F)
           + 0.055413 * s(2 * D - Mp + F) + 0.046271 * s(2 * D - Mp - F) + 0.032573 * s(2 * D + F))
    dist = 385000.56 - 20905.355 * c(Mp) - 3699.111 * c(2 * D - Mp) - 2955.968 * c(2 * D) - 569.925 * c(2 * Mp)
    C = (1.914602 - 0.004817 * T) * s(M) + 0.019993 * s(2 * M) + 0.000289 * s(3 * M)
    sun_lon = 280.46646 + 36000.76983 * T + C
    e = 0.016708634 - 0.000042037 * T
    R = 1.000001018 * (1 - e * e) / (1 + e * c(M + r(C)))
    ratio = dist / (R * 149597870.7)
    lam = r(sun_lon + 180) + ratio * c(r(lat)) * s(r(sun_lon - lon))
    beta = ratio * r(lat)
    inc = r(1.54242)
    W = lam - Om
    A = np.arctan2(s(W) * c(beta) * c(inc) - s(beta) * s(inc), c(W) * c(beta))
    l0 = (np.degrees(A - F) + 180) % 360 - 180
    b0 = np.degrees(np.arcsin(-s(W) * c(beta) * s(inc) - s(beta) * c(inc)))
    return l0, b0, R


def sun_enu(jd, lat, lon):
    """Unit vector to the Sun in local east, north, up, and the distance in AU."""
    l0, b0, R = subsolar_point(jd)
    la, b0 = np.radians(lat), np.radians(b0)
    H = np.radians(l0 - lon)
    return np.stack([np.cos(b0) * np.sin(H),
                     np.cos(la) * np.sin(b0) - np.sin(la) * np.cos(b0) * np.cos(H),
                     np.sin(la) * np.sin(b0) + np.cos(la) * np.cos(b0) * np.cos(H)], -1), R


def sun_enu_body(jd, lat, lon, body):
    """Analytical Sun ENU unit vector for any celestial body using its solar day and axial tilt."""
    days = np.asarray(jd, float) - 2451545.0
    sec = days * 86400.0
    hour_ang = 2.0 * np.pi * ((sec / body.solar_day_s) % 1.0) + np.radians(lon)
    # Approximate seasonal declination over an Earth-year-scaled orbital period.
    dec = np.radians(body.axial_tilt_deg) * np.sin(2.0 * np.pi * days / 365.25)
    la = np.radians(lat)
    v = np.stack([
        np.cos(dec) * np.sin(hour_ang),
        np.cos(la) * np.sin(dec) - np.sin(la) * np.cos(dec) * np.cos(hour_ang),
        np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(hour_ang),
    ], -1)
    return v, float(body.solar_flux_w_m2)


def sun_in_map(jd, world, body=None):
    """Unit vector to the Sun in the map frame of a World, and sunlight intensity in W/m^2."""
    from .bodies import resolve_body

    b = resolve_body(body if body is not None else getattr(world, "body_id", "moon"))
    if b.id == "moon":
        v, R = sun_enu(jd, world.lat, world.lon)
        flux = SOLAR_CONSTANT / R**2
    else:
        v, flux = sun_enu_body(jd, world.lat, world.lon, b)
    c, s = np.cos(world.grid_rot), np.sin(world.grid_rot)
    out = np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
    return out.astype(np.float32), flux


def direction(azimuth_deg, elevation_deg):
    """Sun vector from a map azimuth (0 = +x, counter-clockwise) and elevation."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], np.float32)
