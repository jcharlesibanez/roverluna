"""The on-robot control loop: sensors, policy, safety layer, motors."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..mapping import BIG, RES, LidarMap, Navigator, choose_frontiers, descend, extract_local_sketch, straight_path, terrain_caution_alpha
from ..robots import ROVERLING
from ..safety import SafetyShield
from ..sensors import MAX_V, MAX_W, N_FEATURES, N_FRONTIER_FEATURES, beam_dirs, features, frontier_features, onboard_slip


LIT = 0.08 * 1361  # W/m^2 on the brightest panel that counts as sunlit ground


class _RecurrentONNX(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, features, state):
        action, state = self.policy.step(features, state)
        return (action, state, self.policy.tip_risk(state)) if self.policy.brakes else (action, state)


def export_onnx(policy, path):
    """Write the policy as ONNX, so the robot does not need PyTorch weights or a GPU."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from ..env import N_EXPLORE

    n = N_FRONTIER_FEATURES if getattr(policy, "frontier", False) else N_FEATURES + (N_EXPLORE if policy.explore else 0)
    policy = policy.to("cpu").eval()
    if getattr(policy, "recurrent", False):
        wrapper = _RecurrentONNX(policy).eval()
        h = torch.zeros(1, policy.hidden)
        torch.onnx.export(
            wrapper, (torch.zeros(1, n), h), str(path),
            input_names=["features", "state"], output_names=["action", "next_state"] + ["tip_risk"] * policy.brakes,
            dynamo=True, external_data=False, verbose=False,
        )
    else:
        torch.onnx.export(policy, (torch.zeros(1, n),), str(path), input_names=["features"], output_names=["action"], dynamo=True, external_data=False, verbose=False)
    return path


class Pilot:
    """Drives any RobotInterface to a goal in its own odometry frame.

    If readings stop arriving, the pilot stops the wheels on the next tick and keeps them stopped
    until good readings return.
    """

    def __init__(self, robot, onnx_path, accel=(0.25, 0.8)):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.net = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        self.robot, self.accel = robot, np.array(accel)
        self.dirs, self.mount = beam_dirs(), torch.tensor(ROVERLING.sensor)
        self.shield = SafetyShield((1,), self.dirs, self.mount, robot.period)
        self.last = torch.zeros(1, 2)
        self.cmd = np.zeros(2)
        self.tip_risk = None  # how likely the driver thinks it is to tip over soon, if it says so. Nothing acts on this
        self.missed = 0
        self.frontier = int(self.net.get_inputs()[0].shape[-1]) == N_FRONTIER_FEATURES
        self.map = LidarMap(1, 64., "cpu") if self.frontier else None
        self.offset = torch.zeros(2)
        self.time = 0.
        self.target = None
        self.alpha_ema = torch.zeros(1)
        self.prev_xy = None  # last odometry position, before the local grid moves
        self.ticks = 0
        state_in = next((i for i in self.net.get_inputs() if i.name == "state"), None)
        self.state_shape = tuple(int(d) if isinstance(d, int) else 1 for d in state_in.shape) if state_in is not None else None
        self.state = np.zeros(self.state_shape, dtype=np.float32) if self.state_shape is not None else None

    def reset_state(self):
        self.alpha_ema, self.prev_xy, self.tip_risk = torch.zeros(1), None, None
        if self.state_shape is not None:
            self.state = np.zeros(self.state_shape, dtype=np.float32)

    def _center(self, f):
        """Move the local grid by whole cells. Discard just the exposed strips."""
        xy = f.position[0, :2] - self.offset
        if ((xy < 8) | (xy > 56)).any():
            dx, dy = ((xy - 32) / RES).round().long().tolist()
            self.offset += torch.tensor([dx, dy]) * RES
            g = self.map
            for name in ("lo", "hi", "been", "mine", "bad", "friction", "lit", "taboo", "taboo_until", "taboo_strikes", "ray_void"):
                layer = getattr(g, name).view(1, g.n, g.n)
                fill = {"lo": BIG, "hi": -BIG}.get(name, 0)
                layer.copy_(torch.roll(layer, (-dy, -dx), (1, 2)))
                if dx > 0:
                    layer[:, :, -dx:] = fill
                if dx < 0:
                    layer[:, :, :-dx] = fill
                if dy > 0:
                    layer[:, -dy:] = fill
                if dy < 0:
                    layer[:, :-dy] = fill
            self.target = None
        f.position = f.position.clone()
        f.position[0, :2] -= self.offset
        self.map.update(f, self.dirs, self.mount)
        self.time += self.robot.period
        self.ticks += 1

    def explore_step(self):
        """One autonomous mapped exploration tick, stopping at exhaustion."""
        if not self.frontier:
            raise ValueError("explore_step needs a frontier policy")
        return self.tick(None)

    def tick(self, goal_xy):
        """One control period. Returns the distance to the goal, or None if sensors were missing."""
        frame = self.robot.read()
        if frame is None:
            self.missed += 1
            self.cmd[:] = 0
            self.last[:] = 0
            self.reset_state()
            self.robot.stop()
            return None
        f = frame.map(lambda t: torch.as_tensor(t, dtype=torch.float32)[None])
        exploring = goal_xy is None
        scale = 1.
        if self.frontier:
            slip = onboard_slip(f, self.prev_xy, self.robot.period)
            self.prev_xy = f.position[:, :2].clone()
            self._center(f)
            friction = torch.maximum(slip, 0.7 * self.shield.hindered.float())
            self.map.mark_experience(torch.zeros(1, dtype=torch.long), f.position[:, :2], friction, (f.light > LIT).float())
        if exploring:
            if self.target is None or self.ticks % 10 == 0 or (self.target - f.position[:, :2]).norm() < 0.9:
                self.target, found, _ = choose_frontiers(self.map, f.position[:, :2], torch.zeros(1), now_s=self.time)
                if not found[0]:
                    self.cmd[:] = 0
                    self.target = None
                    self.robot.stop()
                    return 0.
                self.nav = Navigator(self.map)
                self.nav.plan(self.target, optimistic=False, now_s=self.time)
            goal = self.target
            compass = self.nav.waypoint(f, goal, look=1.4)
            if (goal - f.position[:, :2]).norm() < 2.2:
                scale = 0.6
        else:
            goal = torch.as_tensor(goal_xy, dtype=torch.float32)[None] - self.offset
            compass = goal
        if self.frontier:
            sketch = extract_local_sketch(self.map, f.position, f.yaw, 0, exploring_mode=exploring, now_s=self.time)
            path = descend(self.nav.V, self.map.cell(f.position[:, :2]), 6) if exploring else straight_path(self.map, f.position[:, :2], compass)
            self.alpha_ema, ceiling = terrain_caution_alpha(f, scale, self.map.cost(now_s=self.time)[0], path, self.alpha_ema, slip)
            scale = float(ceiling)
            x = frontier_features(f, compass, self.last, self.dirs, self.mount, sketch, exploring, self.alpha_ema)
        else:
            x = torch.nan_to_num(features(f, goal, self.last, self.dirs, self.mount)).clamp(-5, 5)
        if self.state is not None:
            raw, self.state, *more = self.net.run(None, {"features": x.numpy(), "state": self.state})
            self.tip_risk = float(more[0][0]) if more else None
            a = np.clip(raw, -1, 1)
        else:
            a = np.clip(self.net.run(None, {"features": x.numpy()})[0], -1, 1)
        self.last = torch.as_tensor(a, dtype=torch.float32)
        command = self.last * torch.tensor([MAX_V, MAX_W])
        command[:, 0].clamp_(-MAX_V * scale, MAX_V * scale)
        want, _ = self.shield(command, f)
        want = want[0].numpy()
        self.cmd += np.clip(want - self.cmd, -self.accel, self.accel)
        self.robot.send(float(self.cmd[0]), float(self.cmd[1]))
        return float((goal[0] - f.position[0, :2]).norm())

    def go_to(self, goal_xy, tolerance=0.6, timeout=120.0, realtime=False):
        """Drive until within tolerance of the goal. Always stops the wheels before returning."""
        try:
            for _ in range(int(timeout / self.robot.period)):
                t = time.monotonic()
                d = self.tick(goal_xy)
                if d is not None and d < tolerance:
                    return True
                if realtime:
                    time.sleep(max(0.0, self.robot.period - (time.monotonic() - t)))
            return False
        finally:
            self.robot.stop()
