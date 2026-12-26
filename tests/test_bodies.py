"""Tests for parameterized celestial body environments (presets, custom JSON, physics, thermal, RF, rendering, CLI, TUI)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from roverluna.bodies import (
    BODIES,
    CERES,
    EARTH,
    EUROPA,
    MARS,
    MERCURY,
    MOON,
    PRESET_NAMES,
    SCHEMA,
    TITAN,
    body_from_dict,
    load_body,
    resolve_body,
    save_body,
)
from roverluna.cli import build_parser
from roverluna.env import RoverlingEnv, make_maps
from roverluna.mission import Mission
from roverluna.physics import Sim
from roverluna.power import PowerSystem
from roverluna.render import Renderer
from roverluna.robots import build_scene
from roverluna.safety import MAX_ACCEL, MAX_BRAKE, SafetyShield
from roverluna.schema import describe
from roverluna.sensors import Onboard
from roverluna.sites import mission_world
from roverluna.study import STUDY, Study
from roverluna.sun import direction, julian_day, sun_in_map
from roverluna.terrain import make_world
from roverluna.thermal import equilibrium_temp


def test_presets_and_custom_json_inheritance(tmp_path):
    assert set(PRESET_NAMES) == {"moon", "mars", "mercury", "ceres", "europa", "titan", "earth"}
    for name in PRESET_NAMES:
        b = resolve_body(name)
        assert b.id == name
        assert b.gravity_m_s2 > 0
        # Round-trip JSON serialization preserves exact values.
        p = save_body(b, tmp_path / f"{name}.json")
        reloaded = load_body(p)
        assert reloaded == b

    # Example Mars dust storm file inherits Mars gravity/soil while overriding atmosphere & appearance.
    storm = load_body(Path(__file__).resolve().parents[1] / "examples" / "bodies" / "mars_dust_storm.json")
    assert storm.id == "mars-dust-storm"
    assert storm.gravity_m_s2 == pytest.approx(MARS.gravity_m_s2)
    assert storm.soil == MARS.soil
    assert storm.atmosphere.optical_depth == pytest.approx(2.4)
    assert storm.atmosphere.sky_diffuse_fraction == pytest.approx(0.7)
    assert storm.appearance.haze_density == pytest.approx(0.014)

    # Inline dict with extends + validation errors.
    exo = body_from_dict({"schema": SCHEMA, "extends": "mercury", "id": "exo-1", "gravity_m_s2": 4.2, "thermal": {"cave_temp_k": 295.0}})
    assert exo.solar_flux_w_m2 == pytest.approx(MERCURY.solar_flux_w_m2)
    assert exo.thermal.cave_temp_k == pytest.approx(295.0)
    with pytest.raises(ValueError, match="gravity_m_s2"):
        body_from_dict({"id": "bad", "gravity_m_s2": -1.0})
    with pytest.raises(ValueError, match="Unknown"):
        body_from_dict({"id": "bad", "bogus_field": 123})


def test_moon_bit_for_bit_regression():
    for kind in ("surface", "cave"):
        w_none = make_world(kind, seed=11, difficulty=0.4, n=512)
        w_moon = make_world(kind, seed=11, difficulty=0.4, n=512, body="moon")
        assert w_none.name == w_moon.name
        assert np.array_equal(w_none.S, w_moon.S)
        assert np.array_equal(w_none.F, w_moon.F)
        assert np.array_equal(w_none.C, w_moon.C)
        assert np.array_equal(w_none.hole, w_moon.hole)
        assert np.array_equal(w_none.rock, w_moon.rock)


def test_gravity_wheel_load_and_safety_envelope():
    w = make_world("surface", seed=3, difficulty=0.0, n=256)
    loads = {}
    for body in (CERES, MOON, MARS, EARTH):
        scene = build_scene(False, 1, gravity=body.gravity_m_s2)
        sim = Sim(scene, [w], 1, seed=0, body=body)
        sim.reset([0], [0], [[12.8, 12.8, 0.0]], under=torch.zeros(1, dtype=torch.bool, device=sim.tdev))
        for _ in range(12):
            sim.step(torch.zeros(1, 1, 2, device=sim.tdev))
        loads[body.id] = float(sim.wheel_state[0, :, 0].sum().item())

    # Total normal load across the 4 wheels must track m * g across >30x gravity span.
    assert loads["ceres"] < loads["moon"] < loads["mars"] < loads["earth"]
    assert loads["mars"] / loads["moon"] == pytest.approx(MARS.gravity_m_s2 / MOON.gravity_m_s2, rel=0.15)
    assert loads["earth"] / loads["mars"] == pytest.approx(EARTH.gravity_m_s2 / MARS.gravity_m_s2, rel=0.15)

    # SafetyShield scales accel/brake smoothly on low-g Ceres while keeping Moon exact.
    gen = torch.Generator(sim.tdev).manual_seed(0)
    onboard = Onboard(sim, 0.0, gen)
    s_moon = SafetyShield((1,), onboard.dirs, onboard.mount[0], sim.control_dt, sim.tdev, gravity=MOON.gravity_m_s2)
    s_ceres = SafetyShield((1,), onboard.dirs, onboard.mount[0], sim.control_dt, sim.tdev, gravity=CERES.gravity_m_s2)
    s_mars = SafetyShield((1,), onboard.dirs, onboard.mount[0], sim.control_dt, sim.tdev, gravity=MARS.gravity_m_s2)
    assert s_moon.max_accel == pytest.approx(MAX_ACCEL)
    assert s_moon.max_brake == pytest.approx(MAX_BRAKE)
    assert s_ceres.max_brake < 0.5 * s_moon.max_brake
    assert s_mars.max_brake > s_moon.max_brake


def test_atmosphere_optical_depth_and_convective_cooling():
    w = make_world("surface", seed=2, difficulty=0.0, n=256)
    sun_vec = direction(40.0, 35.0)

    def run_power(body, steps=60):
        scene = build_scene(False, 1, gravity=body.gravity_m_s2)
        sim = Sim(scene, [w], 1, seed=0, body=body)
        sim.reset([0], [0], [[12.8, 12.8, 0.0]], under=torch.zeros(1, dtype=torch.bool, device=sim.tdev))
        pwr = PowerSystem(sim, bounce_rays=2, body=body)
        pwr.reset([0], soc=0.8, temp=285.0)
        pwr.sun[:] = torch.as_tensor(sun_vec, device=sim.tdev)
        for _ in range(steps):
            sim.step(torch.zeros(1, 1, 2, device=sim.tdev))
            pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev))
        return float(pwr.solar_w[0, 0].item()), float(pwr.temp[0, 0].item())

    solar_moon, temp_moon = run_power(MOON)
    solar_mars, _ = run_power(MARS)
    storm = load_body(Path(__file__).resolve().parents[1] / "examples" / "bodies" / "mars_dust_storm.json")
    solar_storm, _ = run_power(storm)
    solar_mercury, temp_mercury = run_power(MERCURY)
    _, temp_titan = run_power(TITAN)

    assert solar_mercury > solar_moon > solar_mars > solar_storm > 0.0
    # Dense 94 K Titan convective atmosphere cools a warm 285 K roverling far faster than vacuum Moon.
    assert temp_titan < temp_moon - 1.5
    # Mercury's 9 kW/m^2 sunlight heats the robot noticeably faster than the Moon (~180 W extra load -> +0.4 K in 12 s).
    assert temp_mercury > temp_moon + 0.3
    # Equilibrium surface temperatures reflect flux and albedo.
    assert equilibrium_temp(MERCURY.solar_flux_w_m2, body=MERCURY) > equilibrium_temp(MOON.solar_flux_w_m2, body=MOON)
    assert equilibrium_temp(MARS.solar_flux_w_m2, body=MARS) < equilibrium_temp(MOON.solar_flux_w_m2, body=MOON)


def test_planetary_ephemeris_and_rf_penetration():
    from datetime import datetime, timezone

    w_mars = make_world("surface", seed=1, difficulty=0.2, n=256, body=MARS)
    v, flux = sun_in_map(julian_day(datetime(2028, 6, 1, 12, 0, tzinfo=timezone.utc)), w_mars, body=MARS)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-4)
    assert flux == pytest.approx(MARS.solar_flux_w_m2)

    # Europa's RF ice penetration (6.0 m) vs Mars iron-rich basalt (1.2 m).
    w_cave, start = mission_world("cave", seed=0, difficulty=0.3, size=64, body=EUROPA)
    m_europa = Mission([w_cave], [start], None, n_roverlings=1, body=EUROPA)
    m_mars = Mission([w_cave], [start], None, n_roverlings=1, body=MARS)
    assert m_europa.radio_rock == pytest.approx(6.0)
    assert m_mars.radio_rock == pytest.approx(1.2)
    assert m_europa.summary()["body"]["id"] == "europa"
    assert m_mars.summary()["body"]["id"] == "mars"


def test_renderer_planetary_sky_and_surface_palette():
    w_moon = make_world("surface", seed=5, difficulty=0.2, n=256, body=MOON)
    w_mars = make_world("surface", seed=5, difficulty=0.2, n=256, body=MARS)
    sun = direction(30.0, 25.0)
    eye = np.array([12.8, 12.8, float(w_moon.S[128, 128]) + 1.5])
    # Pitch camera slightly upward so upper rows see the sky and lower rows see terrain.
    look = eye + np.array([10.0, 0.0, 1.5])

    img_moon = Renderer([], w_moon, body=MOON)([], eye, look, sun, None, size=(96, 64), fov=60.0, spp=2)
    img_mars = Renderer([], w_mars, body=MARS)([], eye, look, sun, None, size=(96, 64), fov=60.0, spp=2)

    # Moon sky (top rows) is black vacuum; Mars sky is warm butterscotch (non-black, R > B).
    assert img_moon[:8].mean() < 1.0
    assert img_mars[:8].mean() > 10.0
    assert img_mars[:8, :, 0].mean() > img_mars[:8, :, 2].mean()
    # Mars ground (bottom rows) has distinctly warmer reddish tint than neutral grey Moon.
    mars_ratio = img_mars[-12:, :, 0].mean() / max(img_mars[-12:, :, 2].mean(), 1.0)
    moon_ratio = img_moon[-12:, :, 0].mean() / max(img_moon[-12:, :, 2].mean(), 1.0)
    assert mars_ratio > moon_ratio + 0.25


def test_env_cli_and_study_schema_support_bodies(tmp_path):
    # RoverlingEnv scales roverling weight to planetary gravity.
    maps, diff = make_maps(["surface"], 2, 10, 0.1, 0.2, n=256, body=MARS)
    env = RoverlingEnv(maps, diff, 2, "nav", seed=0, body=MARS)
    assert env.body.id == "mars"
    assert env.roverling_weight == pytest.approx(float(env.sim.masses[0]) * MARS.gravity_m_s2)

    # CLI body create + list + show.
    parser = build_parser()
    out_file = tmp_path / "custom_mars.json"
    args = parser.parse_args([
        "body", "--action", "create", "--extends", "mars", "--id", "olympus-tube",
        "--gravity", "3.5", "--cave-temp", "210", "--out", str(out_file), "--json",
    ])
    args.fn(args)
    created = load_body(out_file)
    assert created.id == "olympus-tube"
    assert created.gravity_m_s2 == pytest.approx(3.5)
    assert created.thermal.cave_temp_k == pytest.approx(210.0)

    # Study accepts preset string and inline custom body dict, and JSON schema stays valid.
    s1 = Study({"schema": STUDY, "body": "mars", "size": 32, "seconds": 10, "designs": [{"roverlings": 1}]})
    assert s1.body.id == "mars"
    s2 = Study({"schema": STUDY, "body": {"extends": "europa", "id": "icy-tube", "gravity_m_s2": 1.4}, "size": 32, "seconds": 10})
    assert s2.body.id == "icy-tube" and s2.body.gravity_m_s2 == pytest.approx(1.4)
    jsonschema = pytest.importorskip("jsonschema")
    schema = describe()["input_schema"]
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate({"schema": STUDY, "body": "mars", "size": 32, "seconds": 10}, schema)


def test_tui_body_designer_and_world_picker(tmp_path, monkeypatch):
    from roverluna.cli import DEFAULT_POLICY
    from roverluna.tui import BodyScreen, RoverLuna, WorldScreen
    from roverluna.widgets import Choice, Raster, Slider

    monkeypatch.setattr("roverluna.tui.custom_bodies_dir", lambda: tmp_path)
    monkeypatch.setattr("roverluna.bodies.custom_bodies_dir", lambda: tmp_path)

    async def steps():
        app = RoverLuna(DEFAULT_POLICY)
        async with app.run_test(size=(100, 36)) as p:
            await p.pause()
            # Open interactive Celestial Body Designer directly from Home (second item).
            await p.press("down", "enter")
            await p.pause()
            designer = app.screen
            assert isinstance(designer, BodyScreen)
            globe = designer.query_one("#globe", Raster)
            assert globe.pixels is not None and globe.pixels.shape[2] == 3
            moon_globe = globe.pixels.copy()

            # Switch preset to Mars -> sliders & globe preview update immediately.
            await p.press("right")
            await p.pause()
            assert designer.current_body().id == "mars"
            assert designer.current_body().gravity_m_s2 == pytest.approx(3.72, abs=0.02)
            assert (globe.pixels != moon_globe).any()

            # Nudge gravity slider up and save custom JSON.
            designer.query_one("#gravity", Slider).focus()
            await p.press("right")
            await p.pause()
            assert designer.current_body().gravity_m_s2 > 3.72
            await p.press("s")
            await p.pause()
            saved = tmp_path / "custom-mars.json"
            assert saved.exists()
            assert load_body(saved).gravity_m_s2 == pytest.approx(designer.current_body().gravity_m_s2)

            # Press enter to launch WorldScreen using this designed celestial body.
            await p.press("enter")
            await p.pause()
            world = app.screen
            assert isinstance(world, WorldScreen)
            assert world.body.id == "custom-mars"
            assert world.query_one("#body", Choice).value == "custom-mars"

    asyncio.run(steps())
