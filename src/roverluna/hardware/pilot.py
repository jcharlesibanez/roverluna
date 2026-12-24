"""The on-robot control loop: sensors, policy, safety layer, motors."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..robots import ROVERLING
from ..safety import SafetyShield
from ..sensors import MAX_V, MAX_W, N_FEATURES, beam_dirs, features


class _RecurrentONNX(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, features, state):
        return self.policy.step(features, state)


def export_onnx(policy, path):
    """Write the policy as ONNX, so the robot does not need PyTorch weights or a GPU."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from ..env import N_EXPLORE

    n = N_FEATURES + (N_EXPLORE if policy.explore else 0)
    policy = policy.to("cpu").eval()
    if getattr(policy, "recurrent", False):
        wrapper = _RecurrentONNX(policy).eval()
        h = torch.zeros(1, policy.hidden)
        torch.onnx.export(
            wrapper, (torch.zeros(1, n), h), str(path),
            input_names=["features", "state"], output_names=["action", "next_state"],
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
        self.missed = 0
        state_in = next((i for i in self.net.get_inputs() if i.name == "state"), None)
        self.state_shape = tuple(int(d) if isinstance(d, int) else 1 for d in state_in.shape) if state_in is not None else None
        self.state = np.zeros(self.state_shape, dtype=np.float32) if self.state_shape is not None else None

    def reset_state(self):
        if self.state_shape is not None:
            self.state = np.zeros(self.state_shape, dtype=np.float32)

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
        goal = torch.as_tensor(goal_xy, dtype=torch.float32)[None]
        x = torch.nan_to_num(features(f, goal, self.last, self.dirs, self.mount)).clamp(-5, 5)
        if self.state is not None:
            raw, self.state = self.net.run(None, {"features": x.numpy(), "state": self.state})
            a = np.clip(raw, -1, 1)
        else:
            a = np.clip(self.net.run(None, {"features": x.numpy()})[0], -1, 1)
        self.last = torch.as_tensor(a, dtype=torch.float32)
        want, _ = self.shield(self.last * torch.tensor([MAX_V, MAX_W]), f)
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
