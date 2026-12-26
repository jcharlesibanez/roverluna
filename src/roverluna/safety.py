"""A safety layer between any driver (learned or classical) and the motors.

It uses only onboard sensors, works on batches, and can always override the driver:
  * slow down before rocks, and stop for walls and drop-offs
  * always speed up gently
  * back out when the wheels turn but the roverling does not move
  * turn toward open ground when it has been holding the roverling still, so it never causes a deadlock

Slowing down early matters more here than on Earth. In lunar gravity, a roverling at 0.5 m/s carries enough
energy to flip itself over a rock, and braking or reversing hard with the nose up makes that worse. So
the layer sheds speed before contact, and changes speed gently once the roverling is pitched up. Hard
acceleration is just as bad: 1.25 m/s^2 is most of lunar gravity, enough to flip a roverling on a slope.
(An earlier rule that slowed tilted roverlings was removed: in tests it caused more tip-overs than it stopped.)
"""

from __future__ import annotations

import torch

from .sensors import MAX_RANGE, N_AZ, SensorFrame, level_points

STEP_LIMIT = 0.20  # m, obstacle height the roverling must not take on
DROP_LIMIT = 0.20  # m, drop that counts as a ledge
LEDGE_SLOPE = 0.45  # downhill grade beyond which missing ground is a ledge
STOP_AT, SLOW_AT = 0.42, 1.0  # m from the chassis centre
HALF_WIDTH = 0.30
ROCK_RISE, ROCK_SPEED = 0.11, 0.32  # m between scan rings, and m/s when touching a rock
MAX_ACCEL, MAX_BRAKE = 0.3, 1.25  # m/s^2


class SafetyShield:
    terrain_risk = False

    def __init__(self, shape, dirs, sensor, dt, device=None, ride_height=0.17, gravity=1.62):
        z = lambda *s: torch.zeros(*shape, *s, device=device)
        self.dirs, self.sensor, self.dt, self.ride = dirs, sensor, dt, ride_height
        g_scale = min(max(float(gravity) / 1.62, 0.25), 2.0)
        self.max_accel = MAX_ACCEL * g_scale
        self.max_brake = MAX_BRAKE * g_scale
        self.stuck_time, self.backoff, self.held, self.escape = z(), z(), z(), z()
        self.anchor = z(2)
        self.speed = z()  # last speed sent
        self.interventions = z()
        self.blocked, self.ledge_detected = z().bool(), z().bool()
        self.turn = torch.ones(*shape, device=device)

    def reset(self, idx):
        for t in (self.stuck_time, self.backoff, self.held, self.escape, self.speed, self.interventions,
                  self.blocked, self.ledge_detected):
            t[idx] = 0
        self.anchor[idx] = 1e6

    def clearance(self, frame: SensorFrame, sign):
        """Distances to the first wall, ledge and rock within the roverling's width, ahead (sign=1) or behind (-1)."""
        p = level_points(frame, self.dirs, self.sensor)
        side = sign[..., None]
        far = torch.full_like(frame.ranges, 99.0)
        x, z = p[..., 0] * side, p[..., 2] + self.ride
        # Rocks: a steep, local rise between neighbouring rings of the scan, whatever the overall slope.
        rings = lambda a: a.reshape(*a.shape[:-1], -1, N_AZ)
        X, Y, Z, R = rings(x), rings(p[..., 1]), rings(z), rings(frame.ranges)
        dz, dr = Z[..., 1:, :] - Z[..., :-1, :], (X[..., 1:, :] - X[..., :-1, :]).abs()
        bump = (dz > ROCK_RISE) & (dz > 0.75 * dr) & (Z[..., :-1, :] < 0.5) & (R[..., 1:, :] < 3.0) & (Y[..., 1:, :].abs() < HALF_WIDTH + 0.03) & (X[..., :-1, :] > 0.1)
        rock = torch.where(bump, X[..., 1:, :], torch.full_like(dz, 99.0)).flatten(-2).amin(-1)
        near = (p[..., 1].abs() < HALF_WIDTH) & (x > 0.12) & (frame.ranges < MAX_RANGE * 0.99)
        # Allow for ground that keeps rising at a drivable slope.
        block = near & (z > STEP_LIMIT + 0.36 * (x - 0.2).clamp(min=0)) & (z < 0.75)

        # A ledge shows up as ground that is missing: a beam that keeps going well below where even a
        # steep downhill would have stopped it. The edge is then somewhere before the point where the
        # beam would have met flat ground, so assume the worst case of one beam spacing.
        o = level_points(frame.map(lambda t: t if t is not frame.ranges else torch.zeros_like(t)), self.dirs, self.sensor)
        d = (p - o) / frame.ranges[..., None].clamp(min=1e-3)
        dx, h = d[..., 0] * side, o[..., 2] + self.ride
        sink = d[..., 2] + LEDGE_SLOPE * dx.clamp(min=0)
        t_low = -(h + DROP_LIMIT + LEDGE_SLOPE * (o[..., 0] * side).clamp(min=0)) / sink.clamp(max=-1e-3)
        t_flat = h / (-d[..., 2]).clamp(min=1e-3)
        x_flat, y_flat = o[..., 0] * side + t_flat * dx, o[..., 1] + t_flat * d[..., 1]
        void = (sink < -0.02) & (frame.ranges > t_low + 0.05) & (y_flat.abs() < HALF_WIDTH) & (x_flat > 0.2)
        # Two beams must agree, because a single one may just be a lost return.
        ledge = torch.where(void, x_flat - 0.30, far).topk(2, dim=-1, largest=False).values[..., 1]
        if self.terrain_risk:
            # Require two nearby beams to agree before slowing over steep or broken ground.
            risk = near & (x < 1.25) & (z.abs() < 0.75) & (z.abs() > 0.07 + 0.28 * x)
            second = torch.where(risk, x, far).topk(2, largest=False).values[..., 1]
            rock = torch.minimum(rock, second)
        return torch.where(block, x, far).amin(-1), ledge, rock

    def __call__(self, cmd, frame: SensorFrame):
        """Return the safe version of cmd (..., 2) and a mask of where it was changed."""
        v, w = cmd[..., 0], cmd[..., 1]
        sign = torch.where(v < 0, -1.0, 1.0)
        wall, ledge, rock = self.clearance(frame, sign)
        up = frame.gravity
        # up_x < 0 means the nose points uphill.
        pitched = (-up[..., 0] * sign) > 0.30
        ledge = torch.where(pitched, 99.0, ledge)  # with the nose up, the beams cannot judge the ground ahead
        self.ledge_detected = (ledge <= STOP_AT) & (v > 0)
        self.blocked = self.ledge_detected | ((wall <= STOP_AT) & (v > 0))
        d = torch.minimum(wall, ledge)
        room = ((d - STOP_AT) / (SLOW_AT - STOP_AT)).clamp(0, 1)
        vmax = torch.where(d < SLOW_AT, 0.08 * (d > STOP_AT) + 0.42 * room, torch.full_like(v, 1.0))
        vmax = torch.minimum(vmax, ROCK_SPEED + 0.5 * (rock - 0.55).clamp(min=0))
        vmax = torch.where(pitched, vmax.clamp(min=0.15), vmax)
        safe_v = sign * torch.minimum(v.abs(), vmax)

        # Odometry says we have not left a small circle although the wheels are being driven.
        trying = frame.wheel_speed.abs().mean(-1) > 0.06
        moved = (frame.position[..., :2] - self.anchor).norm(dim=-1) > 0.15
        self.anchor = torch.where(moved[..., None], frame.position[..., :2], self.anchor)
        self.stuck_time = torch.where(moved, torch.zeros_like(v), self.stuck_time + self.dt * trying)
        start = (self.stuck_time > 5.0) & (self.backoff <= 0)
        self.backoff = torch.where(start, torch.full_like(v, 2.4), (self.backoff - self.dt).clamp(min=0))
        self.turn = torch.where(start, -self.turn, self.turn)
        self.stuck_time = torch.where(start, torch.zeros_like(v), self.stuck_time)
        back_wall, back_ledge, _ = self.clearance(frame, -torch.ones_like(v))
        can_back = torch.minimum(back_wall, back_ledge) > STOP_AT
        backing = self.backoff > 0
        safe_v = torch.where(backing, torch.where(can_back, -0.12, 0.0), safe_v)
        safe_w = torch.where(backing, 0.5 * self.turn, w)

        # Held at a wall or ledge for a while: turn to the side with more room, until the way is clear.
        self.held = torch.where((v.abs() > 0.08) & (safe_v.abs() < 0.03) & ~backing, self.held + self.dt, (self.held - self.dt).clamp(min=0))
        free = frame.ranges.reshape(*frame.ranges.shape[:-1], -1, N_AZ)[..., -5:-1, :].clamp(max=4.0).mean(-2)
        left, right = free[..., 1 : N_AZ // 4 + 1].mean(-1), free[..., -(N_AZ // 4) :].mean(-1)
        begin = (self.held > 1.0) & (self.escape <= 0)
        self.turn = torch.where(begin, torch.where(left >= right, 1.0, -1.0), self.turn)
        self.escape = torch.where(begin, torch.full_like(v, 4.0), (self.escape - self.dt).clamp(min=0))
        self.escape = torch.where((self.escape < 3.0) & (d > 1.2), torch.zeros_like(v), self.escape)
        turning = self.escape > 0
        self.held = torch.where(turning, torch.zeros_like(v), self.held)
        safe_v = torch.where(turning, torch.where(can_back & (self.escape > 3.0), -0.10, 0.0), safe_v)
        safe_w = torch.where(turning, 0.9 * self.turn, safe_w)
        # Gentle speed changes: always when speeding up, and when braking with the nose up.
        up_step, down_step = self.max_accel * self.dt, torch.where(pitched, self.max_accel, self.max_brake) * self.dt
        ahead = self.speed >= 0
        lo = torch.where(ahead, self.speed - down_step, self.speed - up_step)
        hi = torch.where(ahead, self.speed + up_step, self.speed + down_step)
        safe_v = torch.minimum(torch.maximum(safe_v, lo), hi)
        self.speed = safe_v
        changed = turning | ((safe_v - v).abs() > 0.02) | backing
        self.interventions = self.interventions + changed
        return torch.stack([safe_v, safe_w], -1), changed


def must_return(soc, distance_home, capacity_wh, drive_w=24.0, speed=0.2, reserve=0.12, cold=1.0, route_factor=1.3):
    """True when the charge left only just covers the drive home plus a reserve."""
    need = distance_home * route_factor / speed / 3600 * (drive_w / cold) / capacity_wh
    return soc < need + reserve
