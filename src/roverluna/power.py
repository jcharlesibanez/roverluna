"""Battery, solar panels, heaters and robot temperature for every robot in a Sim."""

from __future__ import annotations

import torch

from .bodies import resolve_body
from .physics import Sim, quat_rotate
from .thermal import ALBEDO, CAVE_TEMP, EMISSIVITY, SIGMA

HEATER_ON, SPACE = 263.0, 3.0  # K
SHADOW_TEMP = 100.0
MPPT_EFF = 0.92
RAD_SKY_VF, RAD_GND_VF = 0.65, 0.35
BROWNOUT_RATIO = 0.72


class PowerSystem:
    def __init__(self, sim: Sim, bounce_rays=6, body=None):
        self.sim, self.bounce = sim, bounce_rays
        self.body = resolve_body(body) if body is not None else sim.body
        sp, dev = sim.scene.specs, sim.tdev
        col = lambda f: torch.tensor([float(f(s)) for s in sp], device=dev)
        self.capacity, self.hotel, self.lidar = col(lambda s: s.battery_wh), col(lambda s: s.hotel_w), col(lambda s: s.lidar_w)
        self.lamp, self.heater, self.eff = col(lambda s: s.lamp_w), col(lambda s: s.heater_w), col(lambda s: s.panel_eff)
        self.v_nom, self.r_int = col(lambda s: s.v_nom), col(lambda s: s.r_int)
        self.charge_eff, self.radio_tx, self.standby = col(lambda s: s.charge_eff), col(lambda s: s.radio_tx_w), col(lambda s: s.standby_w)
        self.heat_cap, self.rad_area = col(lambda s: s.heat_capacity), col(lambda s: s.radiator_area)
        self.hull_area, self.mli = col(lambda s: s.hull_area), col(lambda s: s.mli_conductance)
        self.p_nrm = torch.tensor([[p[0] for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        self.p_pos = torch.tensor([[p[1] for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        self.p_area = torch.tensor([[p[2] * s.panel_area for p in s.panels] for s in sp], dtype=torch.float32, device=dev)
        self.p_owner = torch.arange(len(sp), dtype=torch.int32, device=dev).repeat_interleave(self.p_nrm.shape[1])
        n, r = sim.nenv, sim.nrob
        self.wh = self.capacity.repeat(n, 1)
        self.temp = torch.full((n, r), 285.0, device=dev)
        self.voltage = self.v_nom.repeat(n, 1)
        z = lambda: torch.zeros(n, r, device=dev)
        self.solar_w, self.load_w, self.charge_w, self.light = z(), z(), z(), z()
        self.internal_loss_w = z()
        self.brownout = torch.zeros(n, r, dtype=torch.bool, device=dev)
        self.sun = torch.zeros(n, 3, device=dev)
        self.sun[:, 2] = -1.0
        self.flux = torch.full((n,), float(self.body.solar_flux_w_m2), device=dev)

    def reset(self, envs, soc=1.0, temp=285.0):
        k = len(envs)
        self.wh[envs] = torch.as_tensor(soc, device=self.wh.device, dtype=torch.float32).reshape(-1, 1).expand(k, self.sim.nrob) * self.capacity
        self.temp[envs] = torch.as_tensor(temp, device=self.wh.device, dtype=torch.float32).reshape(-1, 1).expand(k, self.sim.nrob)
        self.charge_w[envs] = 0
        self.voltage[envs] = self.v_nom * (0.86 + 0.22 * self.soc[envs])
        self.internal_loss_w[envs] = 0
        self.brownout[envs] = False

    @property
    def soc(self):
        return (self.wh / self.capacity).clamp(0, 1)

    @property
    def cold_factor(self):
        return 1.0 - 0.008 * (273.0 - self.temp).clamp(0.0, 60.0)

    @property
    def dead(self):
        return self.wh <= 0.01 * self.capacity

    def step(self, lamp_on=None, dt=None, radio_tx=None, stowed=None, charge_heat_w=None):
        """Advance energy and heat over one control period. Uses the motor energy the Sim recorded."""
        s = self.sim
        dt = dt or s.control_dt
        pos, quat = s.pose()
        n, r, k = s.nenv, s.nrob, self.p_nrm.shape[1]
        q = quat[:, :, None].expand(n, r, k, 4)
        P = pos[:, :, None] + quat_rotate(q, self.p_pos[None].expand(n, r, k, 3))
        N = quat_rotate(q, self.p_nrm[None].expand(n, r, k, 3))
        direct, diffuse = s.light(P.reshape(n, r * k, 3), N.reshape(n, r * k, 3), self.sun, self.flux,
                                  self.bounce, occlude=True, owner=self.p_owner)
        direct, diffuse = direct.view(n, r, k), diffuse.view(n, r, k)
        g = s.ground(pos)
        under_roof = g[..., 1] < 1e5
        atm = self.body.atmosphere
        th = self.body.thermal
        trans = torch.ones((n,), device=self.wh.device)
        sky_flux = torch.zeros((n,), device=self.wh.device)
        if atm.optical_depth > 0.0:
            sun_h = self.sun[:, 2].clamp(min=0.0)
            sun_z = self.sun[:, 2].clamp(min=0.08)
            trans = torch.exp(-atm.optical_depth / sun_z)
            direct = direct * trans[:, None, None]
            if atm.sky_diffuse_fraction > 0.0:
                # Conserve horizontal top-of-atmosphere solar flux (flux * sin(el)) with dust/haze absorption.
                sky_flux = self.flux * sun_h * (1.0 - trans) * atm.sky_diffuse_fraction * float(torch.exp(torch.tensor(-0.35 * atm.optical_depth)))
                up_vf = (0.5 * (1.0 + N[..., 2])).clamp(0.0, 1.0)
                diffuse = diffuse + sky_flux[:, None, None] * up_vf * (~under_roof).float()[..., None]
        eff = self.eff * (1 - 0.0025 * (self.temp - 300)).clamp(0.5, 1.2)
        self.solar_w = ((direct + diffuse) * self.p_area).sum(-1) * eff
        self.light = direct.amax(-1) + diffuse.amax(-1)
        lamp = self.lamp * (torch.ones_like(self.wh) if lamp_on is None else lamp_on.float())
        heat = self.heater * (self.temp < HEATER_ON)
        tx = self.radio_tx * (0.0 if radio_tx is None else radio_tx.float())
        motor = s.motor_energy / dt
        alive = (~self.dead).float()
        base = self.hotel + self.lidar + lamp + tx
        if stowed is not None:
            base = torch.where(stowed, self.standby, base)
        self.load_w = (base + heat) * alive + motor

        # Bus power balance: direct solar powers loads without battery cold penalty;
        # internal resistance & cold capacity derating apply to actual battery current.
        solar_bus = MPPT_EFF * self.solar_w
        in_charge = self.charge_w.clamp(min=0.0)
        out_charge = (-self.charge_w).clamp(min=0.0)
        bus_net = solar_bus + in_charge - (self.load_w + out_charge)

        v_oc = self.v_nom * (0.86 + 0.22 * self.soc)
        r_eff = self.r_int * (1.0 + 0.04 * (293.0 - self.temp).clamp(0.0, 80.0))
        current = (-bus_net / v_oc).clamp(-25.0, 45.0)
        p_int = (current * current * r_eff).clamp(max=0.5 * v_oc * v_oc / r_eff.clamp(min=1e-3))
        self.internal_loss_w = p_int
        self.voltage = (v_oc - current * r_eff).clamp(min=0.5 * self.v_nom)
        dis = (-bus_net).clamp(min=0.0)
        chg = bus_net.clamp(min=0.0)
        self.brownout = (self.voltage < BROWNOUT_RATIO * self.v_nom) & (dis > 0.0) & (~self.dead)
        cold = self.cold_factor
        net_batt = (chg * self.charge_eff - torch.where(bus_net > 0, p_int, 0.0)) - (dis + torch.where(bus_net < 0, p_int, 0.0)) / cold
        self.wh = torch.minimum((self.wh + net_batt * dt / 3600.0).clamp(min=0.0), self.capacity)

        lit = (direct.amax(-1) > 1.0).float()
        sun_w = self.flux[:, None] * trans[:, None] * lit
        sky_gnd = sky_flux[:, None] * (~under_roof).float()
        t_ground = torch.where(
            under_roof,
            th.cave_temp_k,
            ((1.0 - th.albedo) * (sun_w * self.sun[:, 2:3].clamp(min=0.0) + sky_gnd) / (th.emissivity * SIGMA) + th.shadow_temp_k**4) ** 0.25,
        )
        t_sky = torch.where(under_roof, th.cave_temp_k, atm.sky_temp_k)
        elec_heat = (base - 0.5 * lamp + heat) * alive if stowed is None else (torch.where(stowed, self.standby, self.hotel + self.lidar + 0.5 * lamp + tx) + heat) * alive
        mppt_heat = (1.0 - MPPT_EFF) * self.solar_w
        chg_heat = 0.0 if charge_heat_w is None else charge_heat_w
        if atm.convection_w_m2_k > 0.0:
            t_atm = torch.where(
                under_roof,
                th.cave_temp_k,
                torch.full_like(t_ground, atm.ambient_temp_k) if atm.ambient_temp_k > 0.0 else t_ground,
            )
            q_conv = atm.convection_w_m2_k * (self.hull_area * 3.0) * (t_atm - self.temp)
        else:
            q_conv = 0.0
        q_in = elec_heat + 0.35 * motor + p_int + mppt_heat + chg_heat + 0.2 * self.hull_area * sun_w + self.mli * (t_ground - self.temp) + q_conv
        f_sky = torch.where(under_roof, 1.0, RAD_SKY_VF)
        f_gnd = torch.where(under_roof, 0.0, RAD_GND_VF)
        q_out = 0.85 * SIGMA * self.rad_area * (f_sky * (self.temp**4 - t_sky**4) + f_gnd * (self.temp**4 - t_ground**4))
        self.temp = (self.temp + (q_in - q_out) * dt / self.heat_cap).clamp(40, 450)
