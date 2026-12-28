"""Command line: roverluna opens the window. The commands are for scripts, agents and CI."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path

import numpy as np

from .terrain import KINDS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = ROOT / "policies" / "nav.pt"


def _policy(path, device="cuda:0"):
    from .ppo import load

    path = Path(path)
    if not path.exists():
        raise SystemExit(f"No policy at {path}. Train one with: roverluna train")
    return load(path, device)


def interface(a):
    if not a.terminal:
        from .app import run

        return run(DEFAULT_POLICY)
    from .tui import run

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("The interface needs a terminal. For other commands see: roverluna --help")
    run(DEFAULT_POLICY)


def drive(a):
    from .bodies import resolve_body
    from .mission import mission_world
    from .sun import direction
    from .viewer import drive as go

    b = resolve_body(a.body)
    w, start = mission_world(a.terrain, a.seed, a.difficulty, a.size, body=b)
    go(w, start, a.rover, direction(a.sun_azimuth, a.sun_elevation), body=b)


def body_cmd(a):
    from .bodies import BODIES, available_body_names, custom_bodies_dir, resolve_body, save_body

    if a.action == "list":
        rows = [resolve_body(name).summary() for name in available_body_names()]
        if a.json:
            print(json.dumps(rows, indent=2))
            return
        print(f"{'ID':<16} {'Name':<18} {'g (m/s2)':>8} {'Flux (W/m2)':>11} {'Atm (Pa)':>10} {'Cave (K)':>8} {'RF (m)':>6}")
        for r in rows:
            print(f"{r['id']:<16} {r['name']:<18} {r['gravity_m_s2']:>8.3f} {r['solar_flux_w_m2']:>11.1f} {r['pressure_pa']:>10.1f} {r['cave_temp_k']:>8.1f} {r['rf_rock_penetration_m']:>6.1f}")
        return
    if a.action == "show":
        b = resolve_body(a.extends)
        print(json.dumps(b.to_dict(), indent=2))
        return
    # action == "create"
    try:
        base = resolve_body(a.extends)
        overrides = {}
        if a.id:
            overrides["id"] = a.id
        if a.name:
            overrides["name"] = a.name
        if a.description:
            overrides["description"] = a.description
        if a.gravity is not None:
            overrides["gravity_m_s2"] = a.gravity
        if a.flux is not None:
            overrides["solar_flux_w_m2"] = a.flux
        atm = {}
        if a.pressure is not None:
            atm["pressure_pa"] = a.pressure
        if a.ambient_temp is not None:
            atm["ambient_temp_k"] = a.ambient_temp
        if a.convection is not None:
            atm["convection_w_m2_k"] = a.convection
        if a.optical_depth is not None:
            atm["optical_depth"] = a.optical_depth
        if a.sky_diffuse is not None:
            atm["sky_diffuse_fraction"] = a.sky_diffuse
        if a.sky_temp is not None:
            atm["sky_temp_k"] = a.sky_temp
        if atm:
            overrides["atmosphere"] = atm
        th = {}
        if a.albedo is not None:
            th["albedo"] = a.albedo
        if a.cave_temp is not None:
            th["cave_temp_k"] = a.cave_temp
        if a.shadow_temp is not None:
            th["shadow_temp_k"] = a.shadow_temp
        if th:
            overrides["thermal"] = th
        soil = {}
        if a.friction is not None:
            soil["friction_deg"] = a.friction
        if soil:
            overrides["soil"] = soil
        terr = {}
        if a.rf_rock is not None:
            terr["rf_rock_penetration_m"] = a.rf_rock
        if terr:
            overrides["terrain"] = terr
        app = {}
        if a.surface_rgb is not None:
            app["surface_rgb"] = tuple(a.surface_rgb)
        if a.sky_rgb is not None:
            app["sky_rgb"] = tuple(a.sky_rgb)
        if a.haze is not None:
            app["haze_density"] = a.haze
        if app:
            overrides["appearance"] = app
        if "id" not in overrides and base.id in BODIES:
            overrides["id"] = f"custom-{base.id}"
        if "name" not in overrides and "id" in overrides:
            overrides["name"] = overrides["id"].replace("-", " ").title()
        created = base.with_overrides(**overrides)
        out_path = Path(a.out) if a.out else custom_bodies_dir() / f"{created.id}.json"
        save_body(created, out_path)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    if a.json:
        print(json.dumps({"saved": str(out_path), "body": created.to_dict()}, indent=2))
    else:
        print(f"Saved {created.name} ({created.id}) to {out_path}")


def train(a):
    from .ppo import train as go

    body = a.body[0] if len(a.body) == 1 else a.body
    go(
        a.out, a.terrain, a.task, a.minutes, a.envs, a.maps, a.seed, a.init,
        start_level=a.level, shielded=a.shielded, recurrent=a.recurrent, imitate_updates=a.imitate_updates,
        waypoint_mix=a.waypoint_mix, shield_penalty=a.shield_penalty, energy_stress=a.energy_stress,
        body=body, world_size=a.world_size, residual=a.residual, max_steps=a.steps, lr=a.lr, batches=a.batches, practice_share=a.practice, tip_penalty=a.tip_penalty,
    )
    print(f"Saved {a.out}/policy.pt")


def improve(a):
    from .improve import run
    run(a)


def bench(a):
    from .hardware.bench import calibrate

    try:
        calibrate(a)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error


def experiment(a):
    from . import experiments, results

    if a.command == "schema":
        from .schema import describe

        return describe()
    root = Path(getattr(a, "root", "runs"))
    if a.command in ("validate", "study"):
        data = json.loads(sys.stdin.read() if a.file == "-" else Path(a.file).read_text())
        budget = experiments.Budget(a.max_trials, a.max_runs, a.max_sim_seconds, a.timeout)
        if a.command == "validate":
            return experiments.validate(data, budget, trial=a.trial, design=a.design)
        # The terminal interface uses SIGTERM to stop the CLI. Cancel the worker too.
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            return asyncio.run(experiments.run(data, root, a.policy, budget, out=a.out, trial=a.trial, design=a.design,
                                               headless=a.headless, sensors=a.sensors, progress=not a.json))
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        finally:
            signal.signal(signal.SIGTERM, previous)
    if a.command == "compare":
        return results.compare(root, a.left, a.right, a.left_design, a.right_design)
    if a.command == "history":
        return results.history(root, a.query, a.limit, a.offset)
    filters = dict(design=a.design, trial=a.trial, limit=a.limit, offset=a.offset)
    if a.command == "events":
        return results.events(root, a.experiment, event_type=a.type, robot=a.robot, **filters)
    return results.results(root, a.experiment, **filters)


def experiment_commands(cmd):
    def command(name, help_text):
        s = cmd(name, experiment, help_text)
        s.set_defaults(command=name)
        s.add_argument("--json", action="store_true", help="emit a single compact JSON response, including on errors")
        if name not in ("schema", "validate"):
            s.add_argument("--root", default="runs", help="parent directory of experiment folders")
        return s

    def selection(s):
        s.add_argument("--trial", type=int, help="select this 1-based trial")
        s.add_argument("--design", help="select this exact design name")

    def pagination(s):
        s.add_argument("--offset", type=int, default=0)
        s.add_argument("--limit", type=int, default=20, help="page size, 1–500")

    command("schema", "Describe study and batch inputs as JSON Schema.")
    for name, description in (("validate", "Check inputs and total budgets without running physics."),
                              ("study", "Compare designs on paired physics missions and replay any trial.")):
        s = command(name, description)
        s.add_argument("file", help="study, batch, exported deployment or results JSON, or - for stdin")
        selection(s)
        s.add_argument("--max-trials", type=int, help="maximum trial sets across all studies")
        s.add_argument("--max-runs", type=int, help="maximum missions, counting each design separately")
        s.add_argument("--max-sim-seconds", type=int, help="maximum total simulated mission seconds")
        s.add_argument("--timeout", type=float, help="wall seconds allowed for the entire simulation worker")
        if name == "study":
            s.add_argument("--policy", default=DEFAULT_POLICY)
            s.add_argument("--out", help="empty output folder for a single study (overrides --root)")
            s.add_argument("--fail-on-miss", action="store_true", help="exit 3 if any mission misses its requirements")
            s.add_argument("--headless", action="store_true", help="skip HTML reports and replay frame storage")
            s.add_argument("--sensors", action="store_true", help="record raw readings and commands as compressed JSON lines")
    s = command("history", "Find studies by experiment ID, batch ID, terrain or design.")
    s.add_argument("--query", default="")
    pagination(s)
    for name, description in (("results", "Read experiment statistics and a page of trial records."),
                              ("events", "Find robot state and connectivity events.")):
        s = command(name, description)
        s.add_argument("--experiment", required=True, help="experiment folder name under --root")
        selection(s)
        pagination(s)
        if name == "events":
            s.add_argument("--type", help="event label, e.g. Offline, or loss_of_contact for connected to offline")
            s.add_argument("--robot", help="exact robot label")
    s = command("compare", "Compare two designs across matching seeds and simulated conditions.")
    s.add_argument("left", help="baseline experiment ID")
    s.add_argument("right", help="alternative experiment ID")
    s.add_argument("--left-design", help="baseline design (default: first recorded)")
    s.add_argument("--right-design", help="alternative design (default: first recorded)")


def benchmark(a):
    from .benchmark import run
    run(a)


def evaluate(a):
    from .evaluate import compare

    rows = compare(_policy(a.policy), a.terrain, a.roverlings, a.maps, a.seconds, body=a.body)
    if a.out:
        from .evaluate import EVAL_SEED
        from .provenance import digest, provenance

        Path(a.out).write_text(json.dumps(rows, indent=1))
        meta = dict(provenance(a.policy), results_sha256=digest(a.out), maps=a.maps, seed=EVAL_SEED, roverlings=a.roverlings,
                    seconds=a.seconds, terrain=a.terrain, body=a.body, difficulty=[0.4, 1.0], simulation_seed=7)
        Path(str(a.out) + ".meta.json").write_text(json.dumps(meta, indent=2))


def _sun(a, world, start, body=None):
    from datetime import datetime

    from .sun import direction, julian_day, sun_in_map

    if a.date:
        v, _ = sun_in_map(julian_day(datetime.fromisoformat(a.date)), world, body=body)
        print(f"Sun at {np.degrees(np.arcsin(v[2])):.2f} degrees elevation")
        return v
    return direction(np.degrees(start[2]) + 140, a.sun_elevation)


def plan(a):
    from .planning import write_editor

    try:
        write_editor(a.out, a.terrain, a.seed, a.difficulty, a.center)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if a.serve:
        from .planner_server import serve

        serve(a.out, DEFAULT_POLICY)
    else:
        print(f"Open {Path(a.out).resolve().as_uri()}")


def mission(a):
    import warp as wp

    from .bodies import resolve_body
    from .mission import Mission, mission_world, run

    try:
        body = resolve_body(a.body)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    if a.plan:
        from .planning import load_placement

        try:
            w, start, a.roverlings, site, duration = load_placement(a.plan, a.carrier)
        except (ValueError, OSError) as error:
            raise SystemExit(str(error)) from error
        a.terrain, a.seed, a.difficulty = site["terrain"], site["seed"], site["difficulty"]
    else:
        duration = 360
        if a.carrier != 1:
            raise SystemExit("--carrier requires --plan")
        w, start = mission_world(a.terrain, a.seed, a.difficulty, a.size, body=body)
    sun = _sun(a, w, start, body=body)

    policy = _policy(a.policy, "cuda:0" if wp.is_cuda_available() else "cpu")
    directives = None
    if a.directives:
        from .directives import load_directives
        try:
            directives = load_directives(a.directives)
        except (ValueError, OSError) as error:
            raise SystemExit(str(error)) from error
    m = Mission([w], [start], policy, a.roverlings, not a.independent, sun, a.charge, a.seed,
                record=bool(a.video), drive_out=0.0 if a.plan else 3.0,
                cave_only=True if a.cave_only else None, directives=directives, body=body)
    samples = []

    def show(_, mission):
        t = mission.t * mission.sim.control_dt
        explored = float(mission.coverage(mission.map)[0][0])
        area = float(mission.team_area()[0])
        charge = mission.power.soc[0].tolist()
        if a.report:
            samples.append(dict(time_s=t, explored_fraction=explored, mapped_m2=area, **mission.frontier_telemetry(),
                                charge_fraction=charge, position_m=mission.sim.pose()[0][0].tolist()))
        print(f"{t:5.0f} s  explored {100 * explored:3.0f}%  mapped {area:6.0f} m2  "
              f"charge {[round(x, 2) for x in charge]}", flush=True)

    seconds = duration if a.minutes is None else a.minutes * 60
    summary = run(m, seconds, a.recall, show)
    if a.report:
        import hashlib

        from .provenance import provenance, terrain_digest

        if m.t % 100 or not samples:
            show(None, m)
        report = dict(
            schema="roverluna.physics.v1", provenance=provenance(a.policy), terrain_sha256=terrain_digest(w), world=w.name, seed=a.seed, device=str(m.dev),
            height_sha256=hashlib.sha256(w.S.astype("<f4").tobytes()).hexdigest(),
            policy_sha256=hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
            carrier=a.carrier, start_xy_yaw=start.tolist(), drive_out_m=0 if a.plan else 3,
            body=body.summary(), terrain=a.terrain,
            difficulty=a.difficulty, sun_vector=np.asarray(sun).tolist(), initial_charge=a.charge,
            coordinated=not a.independent, recall_s=a.recall, duration_s=m.t * m.sim.control_dt, requested_s=seconds,
            samples=samples, summary=summary,
        )
        if a.plan:
            report["site"] = site
        Path(a.report).write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary))
    if a.video:
        from .film import make_film

        make_film(m, w, a.video, sun, speedup=a.speedup, body=body)
        print(f"Saved {a.video}")


def watch(a):
    from .bodies import resolve_body
    from .watch import Show
    from .app import watch as go

    try:
        body = resolve_body(a.body)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    seed = int(np.random.default_rng().integers(1_000_000)) if a.seed is None else a.seed
    print(f"Body: {body.name}, terrain: {a.terrain}, seed {seed}. See it again with: roverluna watch --body {a.body} --terrain {a.terrain} --seed {seed}")
    directives = None
    if a.directives:
        from .directives import load_directives
        try:
            directives = load_directives(a.directives)
        except (ValueError, OSError) as error:
            raise SystemExit(str(error)) from error
    go(lambda: Show(_policy(a.policy), a.terrain, seed, a.difficulty, a.roverlings, not a.independent, a.charge, a.sun_elevation, a.speed, a.size,
            cave_only=True if a.cave_only else None, directives=directives, body=body), DEFAULT_POLICY)


def export(a):
    from .hardware import export_onnx

    print(f"Saved {export_onnx(_policy(a.policy, 'cpu'), a.out)}")


def pilot(a):
    from .hardware import Pilot
    from .hardware.ros2 import Ros2Robot

    p = Pilot(Ros2Robot(a.namespace), a.onnx)
    ok = p.go_to((a.x, a.y), timeout=a.timeout, realtime=True)
    print("Reached the goal." if ok else "Stopped before reaching the goal.")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if getattr(self, "json_errors", False):
            raise ValueError(message)
        super().error(message)


def build_parser():
    """Every command and its options. The interface makes its forms from this, so what is added here appears there too."""
    p = Parser(prog="roverluna", description="Lunar surface and cave training for autonomous roverlings.")
    p.set_defaults(fn=interface)
    p.add_argument("--terminal", action="store_true", help="open the older text interface, for machines without a desktop")
    sub = p.add_subparsers(metavar="command", title="commands", description="Run plain `roverluna` to open the window. These are for scripts.")
    p.commands = sub.choices
    kinds = list(KINDS)

    def cmd(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        return s

    def world(s, terrain="cave", seed=0):
        s.add_argument("--body", default="moon", help="celestial body preset (moon, mars, mercury, ceres, europa, titan, earth) or custom JSON path")
        s.add_argument("--terrain", choices=kinds, default=terrain, help="cave is a lava tube, lola is real NASA south pole terrain")
        s.add_argument("--seed", type=int, default=seed, help="which generated map" + ("" if seed is not None else " (default: a random one)"))
        s.add_argument("--difficulty", type=float, default=0.4, help="0 is gentle, 1 is rough")
        s.add_argument("--size", type=int, default=128, choices=range(32, 129, 16), help="width of the map in metres, at least 48 for a cave")
        s.add_argument("--sun-elevation", type=float, default=12.0, help="degrees above the horizon")

    s = cmd("body", body_cmd, "List, inspect, or create parameterized celestial body definitions.")
    s.add_argument("--action", choices=["list", "show", "create"], default="list", help="list presets, show a body JSON, or create a custom body")
    s.add_argument("--extends", default="moon", help="base preset or JSON file to inspect or extend")
    s.add_argument("--id", help="slug identifier for a new custom body (e.g. mars-storm)")
    s.add_argument("--name", help="display name for a new custom body")
    s.add_argument("--description", help="short description of the environment")
    s.add_argument("--gravity", type=float, help="surface gravity in m/s^2 (0.05 to 25)")
    s.add_argument("--flux", type=float, help="top-of-atmosphere solar irradiance in W/m^2")
    s.add_argument("--pressure", type=float, help="atmospheric surface pressure in Pa (0 = vacuum)")
    s.add_argument("--ambient-temp", type=float, help="near-surface atmospheric temperature in K")
    s.add_argument("--convection", type=float, help="convective heat transfer coefficient in W/(m^2*K)")
    s.add_argument("--optical-depth", type=float, help="zenith atmospheric optical depth tau")
    s.add_argument("--sky-diffuse", type=float, help="share of attenuated sunlight scattered as skylight (0 to 1)")
    s.add_argument("--sky-temp", type=float, help="effective IR sky temperature in K")
    s.add_argument("--albedo", type=float, help="surface albedo (0.01 to 0.98)")
    s.add_argument("--cave-temp", type=float, help="deep cave / lava tube temperature in K")
    s.add_argument("--shadow-temp", type=float, help="night / permanent shadow surface temperature floor in K")
    s.add_argument("--friction", type=float, help="soil internal friction angle in degrees (5 to 65)")
    s.add_argument("--rf-rock", type=float, help="subsurface radio rock/ice penetration in metres")
    s.add_argument("--surface-rgb", type=float, nargs=3, metavar=("R", "G", "B"), help="surface tint multipliers")
    s.add_argument("--sky-rgb", type=float, nargs=3, metavar=("R", "G", "B"), help="sky color RGB (0 0 0 for airless)")
    s.add_argument("--haze", type=float, help="aerial perspective haze density (1/m)")
    s.add_argument("--out", help="output JSON path (default: bodies/<id>.json)")
    s.add_argument("--json", action="store_true", help="emit JSON output")
    s = cmd("drive", drive, "Drive a roverling yourself in a 3D window.")
    world(s)
    s.add_argument("--rover", action="store_true", help="drive the rover, not a roverling")
    s.add_argument("--sun-azimuth", type=float, default=40.0)
    s = cmd("train", train, "Train a roverling policy.")
    s.add_argument("--body", nargs="+", default=["moon"], help="one or more celestial body presets or JSON paths")
    s.add_argument("--task", choices=["nav", "explore", "frontier"], default="frontier")
    s.add_argument("--terrain", nargs="+", choices=kinds, default=None, help="repeat a kind to weight it")
    s.add_argument("--minutes", type=float, default=14)
    s.add_argument("--envs", type=int, default=None)
    s.add_argument("--maps", type=int, default=48)
    s.add_argument("--world-size", type=int, help="training map width in metres (default 96 for the frontier mix)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--init", help="start from this policy")
    s.add_argument("--imitate-updates", type=int, default=0, help="steering transfer from a feedforward --init or pure pursuit without --init")
    s.add_argument("--level", type=float, default=0.25, help="starting difficulty, 0 to 1")
    s.add_argument("--shielded", type=float, default=None, help="share of roverlings that train with the safety layer on")
    s.add_argument("--recurrent", action="store_true", default=None, help="use a recurrent GRU policy for temporal memory")
    s.add_argument("--residual", action="store_true", help="keep the --init navigation policy frozen and train a GRU that corrects it, brakes and foresees tip-overs (needs --task nav)")
    s.add_argument("--steps", type=int, help="stop after this many environment steps, not after --minutes")
    s.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    s.add_argument("--batches", type=int, default=6, help="minibatches per epoch")
    s.add_argument("--waypoint-mix", type=float, default=0.0, help="share of envs using moving lookahead carrots with persistent drift")
    s.add_argument("--shield-penalty", type=float, default=None, help="reward penalty for triggering safety shield overrides")
    s.add_argument("--tip-penalty", type=float, default=None, help="reward lost by tipping over (default 60 with --residual, 14 for frontier, 12 otherwise)")
    s.add_argument("--practice", type=float, default=None, help="share of roverlings that start beside the rover, on ramps and at drops (needs --task nav; default 0.25 with --residual)")
    s.add_argument("--energy-stress", action="store_true", help="randomize cold temperatures and lower SoC with stronger energy shaping")
    s.add_argument("--out", default="runs/nav")
    s = cmd("improve", improve, "Continuously mine failures, fine-tune, tune exploration, and promote better drivers.")
    s.add_argument("--body", default="moon", help="celestial body preset or custom JSON path")
    s.add_argument("--init", default=DEFAULT_POLICY, help="starting champion checkpoint")
    s.add_argument("--out", default="runs/improve", help="output directory for generations, ledger, and champion weights")
    s.add_argument("--generations", type=int, default=5, help="number of improvement generations to run")
    s.add_argument("--minutes-per-gen", type=float, default=8.0, help="PPO fine-tuning minutes per generation")
    s.add_argument("--mine-worlds", type=int, default=6, help="missions run per generation to mine failure cases")
    s.add_argument("--gate-worlds", type=int, default=32, help="held-out paired worlds used for promotion gating, doubled when the result is unclear")
    s.add_argument("--mission-seconds", type=int, default=240, help="duration of each mining and gating mission")
    s.add_argument("--world-size", type=int, default=96, help="mission and training map size in metres")
    s.add_argument("--candidate-init", help="fine-tune this new base policy against the existing champion")
    s.add_argument("--task", choices=["frontier", "nav"], default="frontier", help="what candidates train on")
    s.add_argument("--residual", action="store_true", help="train a GRU correction on top of the frozen navigation driver (needs --task nav)")
    s.add_argument("--steps-per-gen", type=int, help="fine-tuning environment steps per generation, in place of --minutes-per-gen")
    s.add_argument("--workers", type=int, default=1, help="mining and gating missions to run at the same time")
    s.add_argument("--envs", type=int, help="parallel training environments (default 24 for frontier, 2048 for nav)")
    s.add_argument("--maps", type=int, default=48, help="fresh training maps per generation")
    s.add_argument("--terrain", nargs="+", choices=kinds)
    s.add_argument("--feedforward", action="store_true", help="keep a feedforward driver instead of upgrading to recurrent GRU")
    s.add_argument("--skip-explorer", action="store_true", help="skip tuning multi-scout exploration parameters")
    s.add_argument("--explorer-trials", type=int, default=4, help="explorer parameter perturbations tested per generation")
    s.add_argument("--energy-stress", action="store_true", help="enable cold-pack and low-SoC energy stress during fine-tuning")
    s.add_argument("--min-gain", type=float, default=0.25, help="minimum paired composite score gain required to promote, and it must also be more than chance")
    s.add_argument("--publish", action="store_true", help="install nav.pt, nav.onnx and explorer.json under policies/ on promotion")
    s = cmd("benchmark", benchmark, "Compare driving policies on paired exploration missions.")
    s.add_argument("--replay", help="write an interactive HTML replay beside a trial .npz")
    s.add_argument("--drivers", nargs="+", default=["classical", "existing"], choices=["classical", "existing", "ppo", "td3", "mapless-td3", "dqn"])
    s.add_argument("--policy", default=DEFAULT_POLICY)
    s.add_argument("--worlds", type=int, default=30)
    s.add_argument("--seconds", type=int, default=600)
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--updates", type=int, default=1000, help="24 vector steps per training block")
    s.add_argument("--envs", type=int, default=512)
    s.add_argument("--shields", nargs="+", choices=["standard", "risk"], default=["standard", "risk"])
    s.add_argument("--out", default="runs/benchmark")
    s = cmd("evaluate", evaluate, "Score a policy against a classical planner on unseen maps.")
    s.add_argument("--body", default="moon", help="celestial body preset or custom JSON path")
    s.add_argument("--policy", default=DEFAULT_POLICY)
    s.add_argument("--terrain", nargs="+", choices=kinds, default=kinds[:3])
    s.add_argument("--roverlings", type=int, default=256)
    s.add_argument("--maps", type=int, default=12)
    s.add_argument("--seconds", type=float, default=120)
    s.add_argument("--out")
    s = cmd("bench", bench, "Compare a surveyed drive log with simulated motion on a slope.")
    s.add_argument("file", help="CSV at 5 Hz with time_s,v_m_s,w_rad_s,x_m,y_m,yaw_rad")
    s.add_argument("--body", help="celestial body preset or JSON path (supplies default gravity and soil)")
    s.add_argument("--design", help="one design JSON object")
    s.add_argument("--gravity", type=float, default=None, help="gravity in m/s² (default: 9.80665, or --body gravity)")
    s.add_argument("--slope", type=float, default=0.0, help="uphill grade in degrees along +X")
    s.add_argument("--out", default="bench.json", help="new JSON file for errors and tracks")
    experiment_commands(cmd)
    s = cmd("plan", plan, "Build an offline 3D lunar deployment planner.")
    s.add_argument("--terrain", choices=["both", "surface", "lola"], default="both")
    s.add_argument("--seed", type=int, default=17)
    s.add_argument("--difficulty", type=float, default=0.4)
    s.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"), help="LOLA Site01 center, degrees north and east")
    s.add_argument("--out", default="lunar-planner.html")
    s.add_argument("--serve", action="store_true", help="enable local physics evaluation in the browser until stopped")
    s = cmd("mission", mission, "Run the rover and roverlings, optionally saving a video.")
    world(s)
    s.add_argument("--plan", help="Planner JSON overrides terrain, seed, difficulty, roverlings and drive-out")
    s.add_argument("--report", help="write physics inputs, sampled telemetry and final metrics to JSON")
    s.add_argument("--carrier", type=int, default=1, help="1-based carrier from --plan to simulate alone")
    s.add_argument("--policy", default=DEFAULT_POLICY)
    s.add_argument("--roverlings", type=int, default=4, choices=[1, 2, 3, 4])
    s.add_argument("--independent", action="store_true", help="roverlings do not share maps or split up targets")
    s.add_argument("--cave-only", action="store_true", help="focus exploration exclusively inside the cave (default for deep-cave)")
    s.add_argument("--directives", help="JSON file of structured mission directives (zones, objectives, triggers, knobs)")
    s.add_argument("--minutes", type=float, help="override plan duration (default without plan: 6)")
    s.add_argument("--recall", type=float, default=0, metavar="SECONDS", help="drive home for the last part of the mission")
    s.add_argument("--charge", type=float, default=1.0, help="roverling battery at the start, 0 to 1")
    s.add_argument("--date", help="use the real Sun position at this UTC time, e.g. 2027-01-10T12:00")
    s.add_argument("--video", help="save an mp4 here")
    s.add_argument("--speedup", type=float, default=6.0)
    s = cmd("watch", watch, "Watch the rover deploy its roverlings and follow them live.")
    world(s, seed=None)
    s.add_argument("--policy", default=DEFAULT_POLICY)
    s.add_argument("--roverlings", type=int, default=4, choices=[1, 2, 3, 4])
    s.add_argument("--independent", action="store_true", help="roverlings do not share maps or split up targets")
    s.add_argument("--cave-only", action="store_true", help="focus exploration exclusively inside the cave (default for deep-cave)")
    s.add_argument("--directives", help="JSON file of structured mission directives (zones, objectives, triggers, knobs)")
    s.add_argument("--charge", type=float, default=1.0, help="roverling battery at the start, 0 to 1")
    s.add_argument("--speed", type=int, default=4, choices=[1, 2, 4, 6, 8], help="times faster than real time")
    s = cmd("export", export, "Export a policy to ONNX for a robot.")
    s.add_argument("--policy", default=DEFAULT_POLICY)
    s.add_argument("--out", default="policies/nav.onnx")
    s = cmd("pilot", pilot, "Drive a real roverling to a point through ROS 2.")
    s.add_argument("x", type=float)
    s.add_argument("y", type=float)
    s.add_argument("--onnx", default="policies/nav.onnx")
    s.add_argument("--namespace", default="roverling0")
    s.add_argument("--timeout", type=float, default=120)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    command = argv[0] if argv else ""
    sub = parser.commands.get(command)
    if sub is None or sub.get_default("fn") != experiment:
        a = parser.parse_args(argv)
        return a.fn(a)

    from .experiments import error

    machine = parser.json_errors = sub.json_errors = "--json" in argv
    try:
        a = parser.parse_args(argv)
        response = experiment(a)
        if machine or command != "study":
            print(json.dumps(response, allow_nan=False, indent=None if machine else 2))
        if command == "study" and a.fail_on_miss and not response["all_passed"]:
            raise SystemExit(3)
    except (ValueError, OSError, RuntimeError) as exc:
        if not machine:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(error(command, exc)))
        raise SystemExit(124 if isinstance(exc, TimeoutError) else 2 if isinstance(exc, ValueError) else 1) from exc


if __name__ == "__main__":
    main()
