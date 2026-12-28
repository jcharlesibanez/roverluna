"""The whole mission: deployment, teamwork, radio and coming home to charge."""

import numpy as np
import pytest
import torch

from roverluna.coverage import reachable
from roverluna.mission import CHARGE_RADIUS, EXPLORE, Mission, mission_world
from roverluna.sun import direction


def start(coordinate=True, soc=1.0, kind="surface", n=2, **kw):
    w, s = mission_world(kind, 5, 0.1)
    return w, Mission([w], [s], None, n, coordinate, direction(30, 25), soc, **kw)


def go(m, seconds):
    for _ in range(int(seconds / m.sim.control_dt)):
        m.step()


@pytest.fixture(scope="module")
def explored():
    w, m = start(record=True)
    go(m, 75)
    return w, m


def test_rover_deploys_and_roverlings_leave_it(explored):
    _, m = explored
    assert int(m.phase[0]) == EXPLORE
    p = m.sim.pose()[0][0]
    assert not m.tipped.any()
    assert ((p[1:, :2] - p[0, :2]).norm(dim=1) > 3.0).all()


def test_linked_roverlings_hold_the_same_map(explored):
    _, m = explored
    assert m.links[0].all()
    m._radio()
    assert torch.equal(m.map.known[0], m.map.known[1])
    assert float(m.team_area()[0]) > 150


def test_waiting_scout_starts_speed_ramp_at_release():
    _, m = start()
    while m.t < 350 and m.explore_t[0] < m.launch_t[1]:
        m.step()
        if not m.driving[1]:
            assert m.shield.speed[1] == 0 and not m.last_action[1].any()
    while m.t < 350 and not m.driving[1]:
        m.step()
    assert m.driving[1]
    assert abs(m.shield.speed[1]) <= m.shield.max_accel * m.sim.control_dt + 1e-6


def test_film_is_written(explored, tmp_path):
    import imageio.v2 as imageio

    from roverluna.film import make_film

    w, m = explored
    out = make_film(m, w, tmp_path / "a.mp4", direction(30, 25), spp=1, speedup=60, max_frames=6)
    f = imageio.get_reader(out).get_data(3)
    assert f.shape == (720, 1280, 3) and f.std() > 10


def test_independent_roverlings_do_not_share_maps():
    _, m = start(coordinate=False)
    go(m, 50)
    assert m.groups.tolist() == [0, 1]
    assert not torch.equal(m.map.known[0], m.map.known[1])


def test_low_battery_brings_a_roverling_home_to_charge():
    _, m = start()
    go(m, 60)
    m.power.wh[0, 1:] = 0.10 * m.power.capacity[1:]
    before = m.power.soc[0, 1:].clone()
    go(m, 50)
    p = m.sim.pose()[0][0]
    assert m.homing.all()
    assert ((p[1:, :2] - p[0, :2]).norm(dim=1) < CHARGE_RADIUS + 0.3).all()
    assert m.charging.all() and (m.power.charge_w[0, 1:] > 0).all()
    assert (m.power.soc[0, 1:] > before - 0.02).all()


def test_rock_blocks_radio():
    w, m = start(kind="cave")
    c = w.centerline
    deep = c[len(c) * 3 // 4]
    ant = torch.tensor([[[c[0, 0], c[0, 1], c[0, 2] + 1.5], [deep[0], deep[1], deep[2] + 0.5]]], device=m.dev).float()
    assert float(m.sim.rock_between(ant)[0, 0, 1]) > 1.5
    assert float(m.sim.rock_between(ant)[0, 0, 0]) == 0


@pytest.mark.parametrize("kind", ["surface", "lola"])
def test_rover_starts_well_inside_the_map(kind):
    from roverluna.terrain import DATA

    if kind == "lola" and not (DATA / "lola" / "Site01.tif").exists():
        pytest.skip("the NASA map has not been downloaded")
    for seed in range(4):
        w, s = mission_world(kind, seed, 0.5)
        assert 14 < s[0] < w.size - 14 and 14 < s[1] < w.size - 14


def test_share_explored_rises_as_the_team_works(explored):
    w, m = explored
    seen = [r["explored"][0] for r in m.record.rows]
    assert seen[0] == 0 and 0.08 < seen[-1] < 0.9
    assert min(np.diff(seen)) > -0.01
    assert np.isnan(m.record.rows[-1]["explored"][2]), "this world has no cave to explore"


def test_missions_only_use_caves_that_can_be_entered():
    # The first map tried for seed 20 pinches its own ramp shut.
    w, s = mission_world("cave", 20, 0.4)
    out, cave = reachable(w, s)
    assert cave.sum() * w.res**2 > 100
    assert (out & cave).sum() > 0.5 * cave.sum(), "the surface above a tube counts separately"


def test_team_goes_into_the_cave():
    w, s = mission_world("cave", 21, 0.2)
    # The physics is not repeatable to the last bit, and one team in ten or so gets held up on the ramp. So run three.
    m = Mission([w] * 3, [s] * 3, None, 4, True, direction(30, 25))
    go(m, 230)
    everything, outside, cave = m.coverage(m.map)
    assert cave.median() > 0.15, "the tube should be explored, not only the ground above it"
    assert (m.map.level(m.frame.position[:, 1:].flatten(0, 1)) == 1).any()
    if cave[0] > 0.15:  # a viewer only sees the first mission
        assert "In the cave" in m.snapshot()["status"]


def test_the_way_in_runs_from_the_top_of_the_ramp_to_the_roof():
    from roverluna.mission import way_in
    from roverluna.terrain import make_world

    w, _ = mission_world("cave", 4, 0.4)
    p = way_in(w)
    i = (p / w.res).astype(int)
    assert np.allclose(p[0], w.centerline[0, :2]) and np.linalg.norm(p[-1] - p[0]) > 8
    assert (w.hole[i[1:-1, 1], i[1:-1, 0]] > 0.5).all() and w.hole[i[-1, 1], i[-1, 0]] < 0.5
    assert np.isnan(way_in(make_world("surface", 4, 0.4))).all()


def test_final_frontier_requires_surface_and_radio_before_finish():
    _, m = start(kind="cave", n=1)
    m.phase[:] = EXPLORE
    m.explore_t[:] = 50
    m.done_exploring[:] = m.homing[:] = True
    f = m.onboard.read(m.power).map(lambda t: t[:, 1])
    base = m.sim.pose()[0][0, 0]
    m.map.set_split(slice(None), (base[2] - 2).reshape(1))
    f.position[0] = base
    f.position[0, 2] -= 6
    m._dock(f)
    assert not m.finished.any() and m._status()[1] == "Returning"
    m.map.grid.lo[1, 10, 10] = m.map.grid.hi[1, 10, 10] = -5.
    f.position[0] = base
    f.position[0, 0] += 2
    m.radio_tick = m.t
    m.with_rover[:] = False
    m._dock(f)
    assert m.at_berth.all() and not m.finished.any()
    assert not m.received.known[0, 1, 10, 10]
    m.t += 1
    m.driving[:] = True
    m._dock(f)
    assert m.finished.all() and m._status()[1] == "Finished"
    assert m.received.known[0, 1, 10, 10] and not m.driving.any()
    f.position[0, 0] += 1.2
    m._dock(f)
    assert not m.finished.any() and m._status()[1] == "Returning"
