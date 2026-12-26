"""Battery electrical model, charging physics, thermal back-radiation, and inter-robot shadows."""

import pytest
import torch
from conftest import plane

from roverluna.mission import CHARGE_RADIUS, EXPLORE, Mission, mission_world
from roverluna.physics import Sim
from roverluna.power import PowerSystem
from roverluna.robots import build_scene
from roverluna.sun import direction


def _power_sim(rover=False, n_roverlings=1, sun_el=35.0):
    sim = Sim(build_scene(rover, n_roverlings), [plane()], 1)
    sim.reset(torch.tensor([0]), torch.tensor([0]), torch.tensor([[25.0, 25.0, 0.0]]))
    pwr = PowerSystem(sim, bounce_rays=2)
    pwr.sun[:] = torch.tensor(direction(0.0, sun_el), device=sim.tdev, dtype=torch.float32)
    return sim, pwr


def test_direct_solar_not_penalized_by_cold_battery():
    """When solar bus supply exceeds load, cold battery derating must not drain extra Wh."""
    sim, pwr = _power_sim(sun_el=75.0)
    # Warm vs cold pack in bright sun with small standby draw: both should charge (or stay full),
    # and neither should suffer cold discharge drain.
    pwr.reset(torch.tensor([0]), soc=0.5, temp=285.0)
    pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), dt=10.0, stowed=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev))
    wh_warm = float(pwr.wh[0, 0])

    pwr.reset(torch.tensor([0]), soc=0.5, temp=230.0)
    pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), dt=10.0, stowed=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev))
    wh_cold = float(pwr.wh[0, 0])

    assert wh_warm > 40.0 and wh_cold > 40.0
    # Now test pure dark discharge: cold battery must lose strictly more Wh and sag more in voltage.
    pwr.sun[:] = torch.tensor([0.0, 0.0, -1.0], device=sim.tdev)
    pwr.reset(torch.tensor([0]), soc=0.5, temp=285.0)
    pwr.step(lamp_on=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev), dt=60.0)
    warm_drop, warm_v = 40.0 - float(pwr.wh[0, 0]), float(pwr.voltage[0, 0])

    pwr.reset(torch.tensor([0]), soc=0.5, temp=225.0)
    pwr.step(lamp_on=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev), dt=60.0)
    cold_drop, cold_v = 40.0 - float(pwr.wh[0, 0]), float(pwr.voltage[0, 0])

    assert cold_drop > warm_drop * 1.3
    assert cold_v < warm_v
    assert float(pwr.internal_loss_w[0, 0]) > 0.0


def test_lunar_ir_back_radiation_warms_sunlit_surface_vs_night():
    """Sunlit regolith IR back-radiation should keep a surface robot warmer than a dark-shadow robot."""
    sim, pwr = _power_sim(sun_el=60.0)
    pwr.reset(torch.tensor([0]), soc=0.8, temp=285.0)
    for _ in range(30):
        pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), dt=10.0)
    t_day = float(pwr.temp[0, 0])

    pwr.sun[:] = torch.tensor([0.0, 0.0, -1.0], device=sim.tdev)
    pwr.reset(torch.tensor([0]), soc=0.8, temp=285.0)
    for _ in range(30):
        pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), dt=10.0)
    t_night = float(pwr.temp[0, 0])

    assert t_day > t_night + 1.0


def test_carrier_casts_shadow_on_adjacent_scout():
    """A scout parked on the antisolar side of the carrier should receive less direct sunlight."""
    sim, pwr = _power_sim(rover=True, n_roverlings=1, sun_el=20.0)
    # Place scout on the -X (shadowed) side vs +X (sunlit) side of carrier at (25, 25).
    sim.eq_active[:] = False
    sim.active[:] = 1.0
    qa_scout = int(sim.qa[1])
    pwr.sun[:] = torch.tensor(direction(0.0, 20.0), device=sim.tdev, dtype=torch.float32)  # sun in +X

    sim.qpos[0, qa_scout : qa_scout + 3] = torch.tensor([23.3, 25.0, 0.2], device=sim.tdev)
    sim.step(torch.zeros(1, 2, 2, device=sim.tdev))
    pwr.step(dt=0.2)
    shadow_solar = float(pwr.solar_w[0, 1])

    sim.qpos[0, qa_scout : qa_scout + 3] = torch.tensor([26.8, 25.0, 0.2], device=sim.tdev)
    sim.step(torch.zeros(1, 2, 2, device=sim.tdev))
    pwr.step(dt=0.2)
    lit_solar = float(pwr.solar_w[0, 1])

    assert lit_solar > shadow_solar + 2.0


def test_stowed_standby_and_radio_tx_loads():
    sim, pwr = _power_sim(sun_el=-10.0)
    pwr.reset(torch.tensor([0]), soc=0.8, temp=285.0)
    pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), stowed=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev))
    stowed_w = float(pwr.load_w[0, 0])

    pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), radio_tx=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev))
    idle_w = float(pwr.load_w[0, 0])

    pwr.step(lamp_on=torch.zeros(1, 1, dtype=torch.bool, device=sim.tdev), radio_tx=torch.ones(1, 1, dtype=torch.bool, device=sim.tdev))
    tx_w = float(pwr.load_w[0, 0])

    assert stowed_w < idle_w < tx_w
    assert tx_w - idle_w == pytest.approx(2.0, abs=0.1)


def test_carrier_charging_taper_cold_lockout_and_full_cutoff():
    w, s = mission_world("surface", 5, 0.1)
    m = Mission([w], [s], None, n_roverlings=1, sun=direction(30, 25))
    # Advance through deployment.
    for _ in range(int(35 / m.sim.control_dt)):
        m.step()
    assert int(m.phase[0]) == EXPLORE
    # Recall scout and let it park cleanly inside the charging zone.
    m.recall = True
    for _ in range(int(20 / m.sim.control_dt)):
        m.step()
    assert m.homing.all()
    base = m.sim.pose()[0][0, 0]
    assert float((m.sim.pose()[0][0, 1, :2] - base[:2]).norm()) < CHARGE_RADIUS

    # 1. Full SoC (100%): must NOT draw power from carrier.
    m.power.wh[0, 1] = m.power.capacity[1]
    m.power.temp[0, 1] = 285.0
    for _ in range(12):
        m.step()
    assert float(m.power.charge_w[0, 1]) == 0.0
    assert float(m.power.charge_w[0, 0]) == 0.0

    # 2. Low SoC (30%) vs High SoC (95%): CC-CV taper reduces charge power near full.
    m.power.wh[0, 1] = 0.30 * m.power.capacity[1]
    for _ in range(12):
        m.step()
    chg_low = float(m.power.charge_w[0, 1])

    m.power.wh[0, 1] = 0.95 * m.power.capacity[1]
    for _ in range(12):
        m.step()
    chg_high = float(m.power.charge_w[0, 1])
    assert chg_low > chg_high > 0.0

    # 3. Cold battery (< 273 K): blocks fast charging into battery and warms pack instead.
    m.power.wh[0, 1] = 0.30 * m.power.capacity[1]
    m.power.temp[0, 1] = 255.0
    t_before = float(m.power.temp[0, 1])
    for _ in range(12):
        m.step()
    assert float(m.power.charge_w[0, 1]) == 0.0
    assert float(m.power.charge_w[0, 0]) < 0.0  # carrier supplies heater-assist power
    assert float(m.power.temp[0, 1]) > t_before
