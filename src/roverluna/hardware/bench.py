"""Replay surveyed runs on a constant slope, or test a controller with a simulated plant."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ..design import Design, check_keys, number, parse
from ..physics import yaw_of
from ..provenance import digest, provenance
from ..terrain import RES, World, _flat_layers
from .interface import SimRobot

COLUMNS = ("time_s", "v_m_s", "w_rad_s", "x_m", "y_m", "yaw_rad")


def course(design, slope, gravity, body=None):
    """Launch at the centre of a 64 m plane after a three-second settling period."""
    number(slope, "slope", -30, 30)
    x = (np.arange(640) - 320) * RES
    z = np.tile((x * np.tan(np.radians(slope))).astype("f"), (640, 1))
    start = np.array([[32, 32, 0]], dtype="f")
    w = World(z, *_flat_layers(z), np.zeros_like(z), start, start, "incline")
    robot = SimRobot(w, start, design=design, gravity=gravity, body=body)
    for _ in range(round(3 / robot.period)):
        robot.stop()
    return robot


def measurements(path):
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Expected CSV header {','.join(COLUMNS)}")
        rows = []
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"Missing or extra field at line {reader.line_num}")
            rows.append([float(r[k]) for k in COLUMNS])
    a = np.asarray(rows)
    if len(a) < 2 or not np.isfinite(a).all() or not np.allclose(a[:, 0], np.arange(len(a))*0.2, rtol=0, atol=1e-6):
        raise ValueError("Need finite samples at 0, 0.2, 0.4, ... seconds")
    return a


def pose(robot):
    p, q = robot.sim.pose()
    return np.array([*p[0, 0, :2].tolist(), float(yaw_of(q)[0, 0])])


def residuals(sim, measured):
    """Both tracks use the course axes and metres, with independent starting offsets."""
    diff = (sim - sim[0]) - (measured - measured[0])
    diff[:, 2] = np.arctan2(np.sin(diff[:, 2]), np.cos(diff[:, 2]))
    distance = np.linalg.norm(diff[:, :2], axis=1)
    return dict(position_rmse_m=float(np.mean(distance**2)**0.5), position_p95_m=float(np.percentile(distance, 95)),
                final_error_m=float(distance[-1]), yaw_rmse_rad=float(np.mean(diff[:, 2]**2)**0.5),
                error_xy_yaw=diff.tolist())


def calibrate(args):
    from ..bodies import resolve_body

    data = measurements(args.file)
    design = parse(Design, json.loads(Path(args.design).read_text())) if args.design else Design()
    body = resolve_body(args.body) if getattr(args, "body", None) else None
    gravity = args.gravity if args.gravity is not None else (body.gravity_m_s2 if body is not None else 9.80665)
    robot = course(design, args.slope, gravity, body=body)
    predicted = [pose(robot)]
    for _, v, w, *_ in data[:-1]:
        robot.send(float(v), float(w))
        predicted.append(pose(robot))
        if np.any(np.abs(predicted[-1][:2] - 32) >= 31):
            raise ValueError("Trajectory left the test course")
    result = residuals(np.array(predicted), data[:, 3:])
    result.update(schema="roverluna.bench.v1", design=asdict(design), gravity_m_s2=gravity,
                  body=body.id if body is not None else None,
                  slope_deg=args.slope, provenance=provenance(), log_sha256=digest(args.file),
                  measured=data.tolist(), simulated_xy_yaw=np.asarray(predicted).tolist())
    with Path(args.out).open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False))
    print(f"Position RMSE {result['position_rmse_m']:.4f} m · yaw RMSE {result['yaw_rmse_rad']:.4f} rad")
    print("Saved", args.out)


def controller_loop(robot: SimRobot, reader, writer, steps):
    """Lockstep protocol for an external controller. Only the simulated plant moves."""
    for k in range(steps):
        frame = robot.read()
        sample = dict(step=k, time_s=k * robot.period, period_s=robot.period,
                      sensors={key: v.tolist() for key, v in vars(frame).items()})
        writer.write(json.dumps(sample, allow_nan=False) + "\n")
        writer.flush()
        line = reader.readline()
        if not line:
            return
        command = json.loads(line)
        check_keys(command, ("step", "v_m_s", "w_rad_s"), "controller response")
        number(command.get("step"), "step", k, k, True)
        v = number(command.get("v_m_s"), "v_m_s", -0.5, 0.5)
        w = number(command.get("w_rad_s"), "w_rad_s", -1.2, 1.2)
        robot.send(v, w)
        if np.any(np.abs(pose(robot)[:2] - 32) >= 31):
            raise ValueError("Trajectory left the test course")
