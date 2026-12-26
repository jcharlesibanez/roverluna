"""What a roverling can sense, and the features its policy sees.

Everything here is available on real hardware. Nothing in a SensorFrame is simulator ground truth,
so the same functions run on the robot (see hardware.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .physics import Sim, quat_rotate, quat_rotate_inv, yaw_of

ELEV = np.radians([-52.0, -38, -28, -20, -14, -9, -4, 2, 18])
N_AZ = 32
MAX_RANGE = 12.0
N_BEAMS = len(ELEV) * N_AZ
N_PROPRIO = 17
MAX_V, MAX_W = 0.5, 1.2


def beam_dirs(device=None):
    """Unit vectors (N_BEAMS, 3) in the sensor frame, elevation first, azimuth 0 = straight ahead."""
    az = 2 * np.pi * np.arange(N_AZ) / N_AZ
    e, a = np.meshgrid(ELEV, az, indexing="ij")
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    return torch.tensor(d, dtype=torch.float32, device=device)


@dataclass
class SensorFrame:
    """One reading. Leading dimensions are free: (n,) in training, () on a robot."""

    ranges: torch.Tensor  # (..., N_BEAMS) metres, MAX_RANGE when nothing returns
    gravity: torch.Tensor  # (..., 3) unit vector pointing up, in the body frame
    gyro: torch.Tensor  # (..., 3) rad/s, body frame
    wheel_speed: torch.Tensor  # (..., 2) left and right wheel rim speed, m/s
    motor_load: torch.Tensor  # (..., 2) left and right mean torque / limit
    soc: torch.Tensor  # (...,) battery charge, 0 to 1
    temp: torch.Tensor  # (...,) K
    light: torch.Tensor  # (...,) W/m^2 on the brightest panel
    position: torch.Tensor  # (..., 3) odometry estimate, which drifts
    yaw: torch.Tensor  # (...,) odometry estimate

    def map(self, fn):
        return SensorFrame(**{k: fn(v) for k, v in self.__dict__.items()})


def level_points(frame: SensorFrame, dirs, sensor):
    """Lidar returns relative to the chassis, levelled with the IMU: x ahead, y left, z up."""
    p = dirs * frame.ranges[..., None] + sensor
    up = frame.gravity[..., None, :]
    # Rotation that takes the measured up vector to +z without changing heading.
    x = torch.zeros_like(up)
    x[..., 0] = 1.0
    x = x - (x * up).sum(-1, keepdim=True) * up
    x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    y = torch.linalg.cross(up, x)
    return torch.stack([(p * x).sum(-1), (p * y).sum(-1), (p * up).sum(-1)], -1)


def goal_vector(frame: SensorFrame, goal_xy):
    """Goal in the heading frame, from odometry: distance, forward and left components."""
    d = goal_xy - frame.position[..., :2]
    c, s = torch.cos(frame.yaw), torch.sin(frame.yaw)
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def onboard_slip(frame: SensorFrame, prev_xy=None, dt=0.2, track=0.42):
    """How badly the wheels slip or stall, 0 to 1, from encoders, motor current, gyro and odometry alone.

    Pass the last odometry position to also catch wheels that spin while the roverling does not advance.
    """
    rim = frame.wheel_speed.abs().mean(-1)
    load = frame.motor_load.abs().mean(-1)
    turn = (frame.wheel_speed[..., 1] - frame.wheel_speed[..., 0]) / track
    skid = (((turn - frame.gyro[..., 2]).abs() - 0.18) / 0.75).clamp(0, 1) * ((rim > 0.05) | (load > 0.25))
    stall = ((load - 0.42) / 0.40).clamp(0, 1) * (1 - (rim / 0.10).clamp(0, 1))
    slip = torch.maximum(skid, stall)
    if prev_xy is not None:
        went = (frame.position[..., :2] - prev_xy).norm(dim=-1) / max(dt, 1e-3)
        rolled = frame.wheel_speed.mean(-1).abs()
        slip = torch.maximum(slip, ((rolled - went - 0.08) / 0.25).clamp(0, 1) * (rolled > 0.10))
    return slip.clamp(0, 1)


def proprio_instability(frame: SensorFrame, slip=None):
    """How close the chassis is to losing its footing, 0 to 1: bouncing, leaning, slipping, or turning on a slope.

    In lunar gravity a wheel is off the ground well before the tilt looks alarming, but the gyro shows it at once.
    `gravity` points up in the body frame, so its x part is positive with the nose uphill and negative with it downhill.
    """
    up, gyro = frame.gravity, frame.gyro
    slip = onboard_slip(frame) if slip is None else slip
    tilt = torch.acos(up[..., 2].clamp(-1, 1))
    pitch = torch.maximum(up[..., 0], -1.15 * up[..., 0])
    bounce = ((gyro[..., :2].norm(dim=-1) - 0.15) / 0.55).clamp(0, 1)
    lean = ((1.35 * up[..., 1].abs() + 0.85 * pitch - 0.14) / 0.34).clamp(0, 1)
    turn = (gyro[..., 2].abs() * ((tilt - 0.18) / 0.28).clamp(0, 1) / 0.65).clamp(0, 1)
    return torch.maximum(torch.maximum(bounce, lean), torch.maximum(0.75 * slip, turn)).clamp(0, 1)


def features(frame: SensorFrame, goal_xy, last_action, dirs, sensor):
    """Policy input: two lidar channels (closeness, height) followed by N_PROPRIO numbers."""
    pts = level_points(frame, dirs, sensor)
    close = torch.exp(-frame.ranges / 3.0)
    height = torch.where(frame.ranges < MAX_RANGE * 0.99, pts[..., 2] + 0.17, torch.zeros_like(close)).clamp(-1.5, 1.5)
    g = goal_vector(frame, goal_xy)
    dist = g.norm(dim=-1, keepdim=True)
    prop = torch.cat([
        g / dist.clamp(min=1e-3), torch.log1p(dist) / 2, (dist < 1.5).float() * (1.5 - dist),
        frame.gravity[..., :2] * 3, frame.gyro / 1.2, frame.wheel_speed / MAX_V, frame.motor_load, last_action,
        frame.soc[..., None], torch.log1p(frame.light[..., None]) / 7,
    ], -1)
    return torch.cat([close, height, prop], -1)


N_FEATURES = 2 * N_BEAMS + N_PROPRIO
N_MODE = 2
SKETCH_N, SKETCH_RES, SKETCH_CH = 20, 0.50, 3
N_SKETCH = SKETCH_CH * SKETCH_N**2
N_FRONTIER_FEATURES = N_FEATURES + N_MODE + N_SKETCH


def frontier_features(frame, compass_xy, last_action, dirs, sensor, sketch_3ch, exploring_mode, caution_norm):
    """Common simulator and flight layout. Preserve the legacy feature prefix."""
    base = features(frame, compass_xy, last_action, dirs, sensor)
    def scalar(value):
        return torch.as_tensor(value, device=base.device, dtype=base.dtype).expand(base.shape[:-1])
    mode = torch.stack((2 * scalar(exploring_mode) - 1, scalar(caution_norm).clamp(0, 1)), -1)
    return torch.nan_to_num(torch.cat((base, mode, sketch_3ch.flatten(-3)), -1)).clamp(-5, 5)


def _ramp(value, lo, hi):
    return ((value - lo) / (hi - lo)).clamp(0, 1)


def attention_triggers(x):
    """The five reasons to pay attention, each 0 to 1, for rows of frontier features: rough or close ground in the lidar, rough
    ground on the map ahead, caution from outside, a sharp turn, and a chassis that is bouncing, leaning or slipping."""
    rings = lambda a: a.reshape(-1, len(ELEV), N_AZ)
    close, height = rings(x[:, :N_BEAMS]), rings(x[:, N_BEAMS : 2 * N_BEAMS])
    prop, mode = x[:, 2 * N_BEAMS : N_FEATURES], x[:, N_FEATURES : N_FEATURES + N_MODE]
    sketch = x[:, N_FEATURES + N_MODE :].reshape(-1, SKETCH_CH, SKETCH_N, SKETCH_N)
    at = lambda metres: float(np.exp(-metres / 3.0))  # closeness of a return at this range

    ahead = lambda a: torch.cat((a[..., -3:], a[..., :4]), -1)  # 34 degrees to each side
    c, h = ahead(close), ahead(height)
    # The five steep rings meet level ground within 1.8 m. Steps between them are rocks, and overall rise is a slope.
    near = (c[:, :5] > at(2.2)).to(x.dtype)
    ground = h[:, :5] * near
    step = ((ground[:, 1:] - ground[:, :-1]).abs() * near[:, 1:] * near[:, :-1]).flatten(1).amax(1)
    lidar = torch.maximum(_ramp(step, 0.12, 0.28), _ramp(ground.abs().flatten(1).amax(1), 0.24, 0.55))
    # The next three rings pass over level ground there, so a return within 2.2 m is an obstacle or a wall.
    lidar = torch.maximum(lidar, _ramp(c[:, 5:8].flatten(1).amax(1), at(2.2), at(0.9)))
    left, right = (close[:, 5:8, k : k + 6].flatten(1).amax(1) for k in (5, 22))
    lidar = torch.maximum(lidar, _ramp(torch.minimum(left, right), at(1.5), at(0.85)))

    # Only the strip that the wheels will cross in the next 2 m. Walls to the side are for the lidar to judge.
    mapped = _ramp(sketch[:, 1, 6:10, 9:11].flatten(1).mean(1), 0.20, 0.65)
    caution = mode[:, 1].clamp(0, 1)
    turn = _ramp(torch.atan2(prop[:, 1], prop[:, 0]).abs(), 0.55, 1.50)

    lean = prop[:, 4:6] / 3
    up = torch.cat((lean, (1 - lean.square().sum(1, keepdim=True)).clamp(min=0).sqrt()), 1)
    none = torch.zeros_like(caution)
    chassis = proprio_instability(SensorFrame(none, up, prop[:, 6:9] * MAX_W, prop[:, 9:11] * MAX_V, prop[:, 11:13],
                                              none, none, none, none, none))
    return torch.stack((lidar, mapped, caution, turn, chassis), 1)


def alpha_from_features(x):
    """How much attention the ground needs, from 0 (cruise) to 1 (the network drives), for each row of frontier features.

    It reads only what the policy itself sees, so training, missions and the exported ONNX file agree. The strongest trigger
    sets it, through an eighth-power sum, which is a maximum without corners.
    """
    return attention_triggers(x).pow(8).sum(1).pow(1 / 8).clamp(0, 1)


class Onboard:
    """Simulates the sensors of every robot in a Sim, with noise, dropouts and odometry drift."""

    def __init__(self, sim: Sim, noise=1.0, generator=None, drift=0.015, lidar_m=MAX_RANGE):
        self.drift, self.lidar_m = drift, lidar_m
        self.sim, self.noise, self.gen = sim, noise, generator
        dev, sp = sim.tdev, sim.scene.specs
        self.dirs = beam_dirs(dev)
        self.mount = torch.tensor([s.sensor for s in sp], dtype=torch.float32, device=dev)
        self.torque_lim = torch.tensor([s.max_torque for s in sp], device=dev)
        n, r = sim.nenv, sim.nrob
        self.est = torch.zeros(n, r, 3, device=dev)
        self.last = torch.zeros(n, r, 3, device=dev)
        self.yaw_err = torch.zeros(n, r, device=dev)
        self.scale_err = torch.zeros(n, r, device=dev)
        self.yaw_rate_err = torch.zeros(n, r, device=dev)
        self.gyro_bias = torch.zeros(n, r, 3, device=dev)
        self._sides = [(torch.tensor(sim.scene.wheel_dof[i], device=dev), torch.tensor(sim.scene.wheel_act[i], device=dev), s) for i, s in enumerate(sp)]

    def _randn(self, *shape):
        return torch.randn(*shape, device=self.sim.tdev, generator=self.gen) * self.noise

    def reset(self, envs):
        p, _ = self.sim.pose()
        k, r = len(envs), self.sim.nrob
        self.est[envs], self.last[envs] = p[envs], p[envs]
        self.yaw_err[envs] = 0
        self.scale_err[envs] = self.drift * self._randn(k, r)
        self.yaw_rate_err[envs] = 0.0004 * self._randn(k, r)  # rad per metre and per second
        self.gyro_bias[envs] = 0.005 * self._randn(k, r, 3)

    def relocalize(self, envs, robots=slice(None)):
        """Zero the drift, as when a roverling ranges off the rover."""
        p, _ = self.sim.pose()
        self.est[envs, robots] = p[envs, robots]
        self.yaw_err[envs, robots] = 0

    def read(self, power) -> SensorFrame:
        s = self.sim
        pos, quat = s.pose()
        _, ang = s.velocity()
        n, r = s.nenv, s.nrob
        origin = pos + quat_rotate(quat, self.mount.expand(n, r, 3))
        ranges = s.lidar(origin, quat, self.dirs, MAX_RANGE)
        if self.lidar_m < MAX_RANGE:
            ranges = torch.where(ranges < self.lidar_m, ranges, MAX_RANGE)
        if self.noise:
            hit = ranges < MAX_RANGE
            ranges = torch.where(hit, ranges * (1 + 0.008 * self._randn(*ranges.shape)) + 0.01 * self._randn(*ranges.shape), ranges)
            lost = torch.rand(ranges.shape, device=s.tdev, generator=self.gen) < 0.015 * self.noise
            ranges = torch.where(lost, MAX_RANGE, ranges).clamp(0.02, MAX_RANGE)
        up = torch.zeros(n, r, 3, device=s.tdev)
        up[..., 2] = 1.0
        grav = quat_rotate_inv(quat, up) + 0.006 * self._randn(n, r, 3)
        grav = grav / grav.norm(dim=-1, keepdim=True)

        step = pos - self.last
        self.last = pos.clone()
        dist = step[..., :2].norm(dim=-1)
        self.yaw_err += self.yaw_rate_err * (dist + s.control_dt) + 0.0006 * self._randn(n, r) * (dist > 0.01)
        c, sn = torch.cos(self.yaw_err), torch.sin(self.yaw_err)
        k = 1 + self.scale_err
        self.est += torch.stack([(c * step[..., 0] - sn * step[..., 1]) * k, (sn * step[..., 0] + c * step[..., 1]) * k, step[..., 2] * k], -1)

        ws, load = [], []
        for i, (dof, act, sp) in enumerate(self._sides):
            h = len(dof) // 2
            w = s.qvel[:, dof] * sp.wheel_radius
            t = torch.as_tensor(s.act_force[:, act]) / sp.max_torque
            ws.append(torch.stack([w[:, :h].mean(1), w[:, h:].mean(1)], -1))
            load.append(torch.stack([t[:, :h].mean(1), t[:, h:].mean(1)], -1))
        ws, load = torch.stack(ws, 1), torch.stack(load, 1)
        return SensorFrame(ranges, grav, ang + self.gyro_bias + 0.01 * self._randn(n, r, 3), ws + 0.01 * self._randn(n, r, 2),
                           load + 0.02 * self._randn(n, r, 2), power.soc, power.temp, power.light, self.est.clone(), yaw_of(quat) + self.yaw_err)
