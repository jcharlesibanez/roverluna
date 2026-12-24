"""Battery, solar panels, heaters and robot temperature for every robot in a Sim."""

from __future__ import annotations

import torch

from .physics import Sim, quat_rotate
from .thermal import ALBEDO, CAVE_TEMP, EMISSIVITY, SIGMA

HEATER_ON, SPACE = 263.0, 3.0  # K
SHADOW_TEMP = 100.0


class PowerSystem:
    def __init__(self, sim: Sim, bounce_rays=6):
        self.sim, self.bounce = sim, bounce_rays
        sp, dev = sim.scene.specs, sim.tdev
        col = lambda f: torch.tensor([float(f(s)) for s in sp], device=dev)
        self.capacity, self.hotel, self.lidar = col(lambda s: s.battery_wh), col(lambda s: s.hotel_w), col(lambda s: s.lidar_w)
        self.lamp, self.heater, self.eff = col(lambda s: s.lamp_w), col(lambda s: s.heater_w), col(lambda s: s.panel_eff)
        self.heat_cap, self.rad_area = col(lambda s: s.heat_capacity), col(lambda s: s.radiator_area)
        self.hull_area, self.mli = col(lambda s: s.hull_area), col(lambda s: s.mli_conductance)
        self.p_nrm = torch.tensor([[p[0] for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        self.p_pos = torch.tensor([[p[1] for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        self.p_area = torch.tensor([[p[2] * s.panel_area for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        n, r = sim.nenv, sim.nrob
        self.wh = self.capacity.repeat(n, 1)
        self.temp = torch.full((n, r), 285.0, device=dev)
        z = lambda: torch.zeros(n, r, device=dev)
        self.solar_w, self.load_w, self.charge_w, self.light = z(), z(), z(), z()
        self.sun = torch.zeros(n, 3, device=dev)
        self.sun[:, 2] = -1.0
        self.flux = torch.full((n,), 1361.0, device=dev)

    def reset(self, envs, soc=1.0, temp=285.0):
        k = len(envs)
        self.wh[envs] = torch.as_tensor(soc, device=self.wh.device, dtype=torch.float32).reshape(-1, 1).expand(k, self.sim.nrob) * self.capacity
        self.temp[envs] = temp
        self.charge_w[envs] = 0

    @property
    def soc(self):
        return (self.wh / self.capacity).clamp(0, 1)

    @property
    def dead(self):
        return self.wh <= 0.01 * self.capacity

    def step(self, lamp_on=None, dt=None):
        """Advance energy and heat over one control period. Uses the motor energy the Sim recorded."""
        s = self.sim
        dt = dt or s.control_dt
        pos, quat = s.pose()
        n, r, k = s.nenv, s.nrob, self.p_nrm.shape[1]
        q = quat[:, :, None].expand(n, r, k, 4)
        P = pos[:, :, None] + quat_rotate(q, self.p_pos[None].expand(n, r, k, 3))
        N = quat_rotate(q, self.p_nrm[None].expand(n, r, k, 3))
        direct, diffuse = s.light(P.reshape(n, r * k, 3), N.reshape(n, r * k, 3), self.sun, self.flux, self.bounce)
        direct, diffuse = direct.view(n, r, k), diffuse.view(n, r, k)
        eff = self.eff * (1 - 0.0025 * (self.temp - 300)).clamp(0.5, 1.2)
        self.solar_w = ((direct + diffuse) * self.p_area).sum(-1) * eff
        self.light = direct.amax(-1) + diffuse.amax(-1)
        lamp = self.lamp * (torch.ones_like(self.wh) if lamp_on is None else lamp_on.float())
        heat = self.heater * (self.temp < HEATER_ON)
        motor = s.motor_energy / dt
        alive = (~self.dead).float()
        self.load_w = (self.hotel + self.lidar + lamp + heat) * alive + motor
        cold = (1 - 0.008 * (273 - self.temp).clamp(0, 60))  # cold batteries give back less
        net = self.solar_w + self.charge_w - self.load_w / cold
        self.wh = torch.minimum((self.wh + net * dt / 3600).clamp(min=0), self.capacity)

        lit = (direct.amax(-1) > 1.0).float()
        sun_w = self.flux[:, None] * lit
        g = s.ground(pos)
        under_roof = g[..., 1] < 1e5
        t_ground = torch.where(under_roof, CAVE_TEMP, ((1 - ALBEDO) * sun_w * self.sun[:, 2:3].clamp(min=0) / (EMISSIVITY * SIGMA) + SHADOW_TEMP**4) ** 0.25)
        t_sky = torch.where(under_roof, CAVE_TEMP, SPACE)
        q_in = (self.hotel + self.lidar + 0.5 * lamp + heat) * alive + 0.35 * motor + 0.2 * self.hull_area * sun_w + self.mli * (t_ground - self.temp)
        q_out = 0.85 * SIGMA * self.rad_area * (self.temp**4 - t_sky**4)
        self.temp = (self.temp + (q_in - q_out) * dt / self.heat_cap).clamp(40, 450)
