"""Sensors, safety layer, mapping, planning, training environment and the hardware path."""

import numpy as np
import pytest
import torch
from conftest import plane

from roverluna.hardware import Pilot, SimRobot, export_onnx
from roverluna.hardware.interface import cloud_to_beams
from roverluna.hardware.ros2 import build_frame, quat_to_up_yaw
from roverluna.mapping import RES, LidarMap, choose_frontiers, descend, travel_cost
from roverluna.ppo import Policy
from roverluna.safety import SafetyShield, must_return
from roverluna.sensors import MAX_RANGE, N_FEATURES, beam_dirs, features, goal_vector, level_points
from roverluna.robots import ROVERLING


def read(world, start=(25.0, 25.0, 0.0)):
    r = SimRobot(world, start, noise=0.0)
    for _ in range(10):
        r.send(0, 0)
    return r, r.read()


MOUNT = torch.tensor(ROVERLING.sensor)


def shield_out(world, cmd=(0.4, 0.0), **kw):
    r, f = read(world, **kw)
    s = SafetyShield((1,), beam_dirs(), MOUNT, r.period)
    s.speed[:] = cmd[0]  # already moving, so the gentle start does not matter
    for _ in range(3):  # allow time to brake
        s(torch.tensor([cmd]), f.map(lambda t: t[None]))
    return s(torch.tensor([cmd]), f.map(lambda t: t[None]))[0][0]


def test_level_points_are_level_on_a_slope():
    _, f = read(plane(12))
    p = level_points(f, beam_dirs(), MOUNT)
    ok = f.ranges < 5
    slope = torch.tan(torch.deg2rad(torch.tensor(12.0)))
    assert (p[ok][:, 2] - (p[ok][:, 0] * slope - ROVERLING.ride_height)).abs().max() < 0.08


def test_goal_vector_points_the_right_way():
    _, f = read(plane(), (25.0, 25.0, np.pi / 2))
    g = goal_vector(f, torch.tensor([25.0, 30.0]))
    assert g[0] == pytest.approx(5.0, abs=0.1) and abs(float(g[1])) < 0.1


def test_shield_passes_clear_ground_and_stops_at_walls_and_ledges():
    assert float(shield_out(plane())[0]) == pytest.approx(0.4, abs=0.01)
    assert float(shield_out(plane(step_at=25.45, step_h=0.8))[0]) < 0.12
    assert float(shield_out(plane(step_at=25.80, step_h=-1.5))[0]) < 0.30
    assert float(shield_out(plane(step_at=25.55, step_h=-1.5))[0]) < 0.12
    assert float(shield_out(plane(-15))[0]) > 0.3, "a drivable downhill is not a ledge"


def test_shield_keeps_a_roverling_from_driving_off_a_ledge():
    """Closed loop: full speed ahead at a 1.5 m drop, for 20 s."""
    r, _ = read(plane(step_at=28.0, step_h=-1.5))
    s = SafetyShield((1,), beam_dirs(), MOUNT, r.period)
    for _ in range(100):
        cmd = s(torch.tensor([[0.5, 0.0]]), r.read().map(lambda t: t[None]))[0][0]
        r.send(*cmd.tolist())
    p = r.sim.pose()[0][0, 0]
    assert float(p[2]) > 0.1 and float(p[0]) < 28.0


def test_shield_speeds_up_gently():
    r, f = read(plane())
    s = SafetyShield((1,), beam_dirs(), MOUNT, r.period)
    v = [float(s(torch.tensor([[0.5, 0.0]]), f.map(lambda t: t[None]))[0][0, 0]) for _ in range(12)]
    assert max(b - a for a, b in zip([0.0] + v, v)) <= 0.3 * r.period + 1e-4
    assert v[-1] == pytest.approx(0.5, abs=0.01)


def test_shield_lets_the_roverling_turn_beside_a_wall():
    out = shield_out(plane(step_at=25.45, step_h=0.8), (0.0, 0.8))
    assert float(out[1]) == pytest.approx(0.8)


def test_must_return_depends_on_distance():
    soc = torch.tensor([0.2, 0.2])
    assert must_return(soc, torch.tensor([5.0, 900.0]), 80.0).tolist() == [False, True]


def test_planner_goes_round_a_wall():
    n = 40
    cost = torch.ones(1, n, n)
    cost[0, 10:, 20] = 1e4  # wall with an opening at low y
    goal = torch.zeros(1, n, n, dtype=torch.bool)
    goal[0, 30, 30] = True
    path = descend(travel_cost(cost, goal), torch.tensor([[10, 30]]), 80)[0]
    assert path[-1].tolist() == [30, 30]
    crossing = path[(path[:, 0] == 20).nonzero()[0, 0]]
    assert crossing[1] < 10


def _two_roverlings():
    m = LidarMap(2, 24.0, "cpu")
    m.lo[:, 30:66, 30:66] = 0.0
    m.hi[:, 30:66, 30:66] = 0.0
    return m, torch.tensor([[12.0, 12.0], [12.3, 12.0]])


def test_linked_roverlings_split_up_and_lone_roverlings_choose_for_themselves():
    m, pos = _two_roverlings()
    together, ok, _ = choose_frontiers(m, pos, torch.tensor([0, 0]))
    alone, _, _ = choose_frontiers(m, pos, torch.tensor([0, 1]))
    assert ok.all()
    assert (together[0] - together[1]).norm() > 4.0
    assert (alone[0] - alone[1]).norm() < (together[0] - together[1]).norm()


def test_merging_maps_shares_what_each_has_seen():
    m = LidarMap(2, 24.0, "cpu")
    m.lo[0, :10], m.hi[0, :10] = 0.0, 0.0
    m.lo[1, 20:30], m.hi[1, 20:30] = 1.0, 1.0
    m.merge(0, 1)
    assert m.area().tolist() == [20 * m.n * RES**2] * 2


def test_env_runs_and_is_repeatable():
    from roverluna.env import RoverlingEnv, make_maps

    maps, d = make_maps(["surface", "cave"], 2, 0, 0.3, 0.3)
    out = []
    for _ in range(2):
        env = RoverlingEnv(maps, d, 16, seed=3)
        tot = 0
        for k in range(20):
            o, r, done, info = env.step(torch.full((16, 2), 0.3, device=env.device))
            tot = tot + r
        assert o.shape == (16, N_FEATURES) and torch.isfinite(o).all()
        out.append(tot.cpu())
    assert torch.allclose(out[0], out[1], atol=0.05)


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env

    from roverluna.env import GymRoverling

    e = GymRoverling("surface", n_maps=1)
    o, _ = e.reset(seed=1)
    assert e.observation_space.contains(o)
    o, r, term, trunc, _ = e.step(e.action_space.sample())
    assert e.observation_space.contains(o) and isinstance(r, float) and not term


def test_cloud_resampling_recovers_the_beams():
    want = torch.linspace(1.0, 9.0, len(beam_dirs()))
    got = cloud_to_beams((beam_dirs() * want[:, None]).numpy())
    assert np.allclose(got, want.numpy(), atol=1e-3)
    assert (cloud_to_beams(np.zeros((0, 3))) == MAX_RANGE).all()
    assert (cloud_to_beams(np.array([[np.nan, 1, 1]])) == MAX_RANGE).all()


def test_ros_frame_matches_the_simulated_frame():
    """Feed the bridge what a real driver would publish, and compare the policy input."""
    r, f = read(plane(8), (25.0, 25.0, 0.6))
    q = r.sim.pose()[1][0, 0].cpu().numpy()
    up, yaw = quat_to_up_yaw(q[1], q[2], q[3], q[0])
    hit = f.ranges < MAX_RANGE
    cloud = (beam_dirs() * f.ranges[:, None])[hit].numpy()
    w = r.sim.qvel[0, r.sim.scene.wheel_dof[0]].cpu().numpy()
    tq = r.sim.act_force[0, r.sim.scene.wheel_act[0]].cpu().numpy()
    g = build_frame(cloud, up, f.gyro.numpy(), w, tq, float(f.soc), float(f.temp), float(f.light), f.position.numpy(), yaw)
    goal, last = torch.tensor([28.0, 26.0]), torch.zeros(2)
    a, b = features(f, goal, last, beam_dirs(), MOUNT), features(g, goal, last, beam_dirs(), MOUNT)
    assert torch.allclose(a, b, atol=0.03), (a - b).abs().max()


def test_onnx_matches_torch_and_pilot_stops_without_sensors(tmp_path):
    import onnxruntime as ort

    p = Policy().eval()
    path = export_onnx(p, tmp_path / "p.onnx")
    x = torch.randn(1, N_FEATURES)
    y = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"features": x.numpy()})[0]
    assert np.allclose(y, p(x).detach().numpy(), atol=1e-5)

    robot = SimRobot(plane(), (25.0, 25.0, 0.0))
    pilot = Pilot(robot, path)
    pilot.cmd[:] = [0.4, 0.0]
    robot.fail = True
    assert pilot.tick((30.0, 25.0)) is None
    for _ in range(5):
        pilot.tick((30.0, 25.0))
    assert float(robot.sim.velocity()[0].norm()) < 0.02


def _frame(pos, ranges):
    from roverluna.sensors import SensorFrame

    n = len(pos)
    z = lambda *s: torch.zeros(n, *s)
    return SensorFrame(ranges, torch.tensor([[0.0, 0, 1]]).repeat(n, 1), z(3), z(2), z(2), z(), z(), z(), pos, z())


def test_map_keeps_a_tube_apart_from_the_surface_above_it():
    from roverluna.mapping import TwoLevelMap

    m = TwoLevelMap(1, 24.0, "cpu")
    m.set_split(slice(None), torch.tensor([-2.0]))
    dirs, on = beam_dirs(), torch.ones(1, dtype=torch.bool)
    flat = lambda up: torch.where(dirs[:, 2] < -0.1, up / (-dirs[:, 2]).clamp(min=0.1), 12.0).clamp(max=12.0)[None]
    height = 0.17 + float(MOUNT[2])
    m.update(_frame(torch.tensor([[12.0, 12.0, 0.17]]), flat(height)), dirs, MOUNT, on)
    top = m.known[0].flatten(1).sum(1).tolist()
    assert top[0] > 50 and top[1] == 0
    m.update(_frame(torch.tensor([[12.0, 12.0, -5.83]]), flat(height)), dirs, MOUNT, on)
    both = m.known[0].flatten(1).sum(1).tolist()
    assert both[0] == top[0] and both[1] > 50
    cost, h, near, _ = m.survey()
    assert (cost[0][near[0]] < 5).all() and (cost[1][near[1]] < 5).all(), "neither level is a wall to the other"
    seed = torch.zeros_like(near)
    seed[0, 48, 48] = True
    V = travel_cost(cost, seed, 100, h)
    assert V[0, 48, 52] < 100 and V[1, 48, 52] > 1000, "there is no way straight through the rock"


def test_map_joins_levels_along_a_ramp():
    n = 40
    cost = torch.full((2, n, n), 1e4)
    h = torch.stack([torch.full((n, n), 1e6), torch.full((n, n), -1e6)])
    slope = -0.1 * torch.arange(n).float().repeat(n, 1)
    up = slope > -2.0
    cost[0][up], cost[1][~up] = 1.0, 1.0
    h[0][up], h[1][~up] = slope[up], slope[~up]
    seed = torch.zeros(2, n, n, dtype=torch.bool)
    seed[0, 20, 2] = True
    assert travel_cost(cost, seed, 200, h)[1, 20, 37] < 60


def test_overhang_is_not_a_wall():
    m = LidarMap(1, 24.0, "cpu")
    m.lo[:, 30:66, 30:66] = 0.0
    m.hi[:, 30:66, 30:66] = 0.1
    m.hi[:, 30:66, 48] = 2.5  # rock 2.5 m up, over ground that has also been seen
    m._clear_overhangs()
    assert (m.cost()[0][:, 40:56, 40:56] < 10).all()
    m.hi[:, 30:66, 48] = 0.6  # a real wall
    m._clear_overhangs()
    assert m.cost()[0][0, 48, 48] > 1000


def test_frontier_gru_roundtrip_pilot_and_sketch(tmp_path):
    import onnxruntime as ort
    from roverluna.ppo import _init_policy, load, save
    from roverluna.sensors import N_FRONTIER_FEATURES, frontier_features

    legacy = Policy()
    save(legacy, tmp_path / "old.pt")
    pi = _init_policy(tmp_path / "old.pt", "frontier", True, "cpu")
    assert pi.frontier and pi.gru_a.input_size == 371
    assert torch.equal(legacy.enc_a[0].conv.weight, pi.enc_a[0].conv.weight)
    save(pi, tmp_path / "new.pt")
    pi = load(tmp_path / "new.pt")
    _, frame = read(plane())
    f = frame.map(lambda t: t[None])
    args = (f, torch.tensor([[26., 25.]]), torch.zeros(1, 2), beam_dirs(), MOUNT)
    x = frontier_features(*args, torch.rand(1, 3, 20, 20), True, .5)
    assert x.shape == (1, N_FRONTIER_FEATURES) == (1, 1795)
    assert torch.allclose(x[:, :593], features(*args).clamp(-5, 5))
    assert x[0, 593:595].tolist() == [1., .5]
    path = export_onnx(pi, tmp_path / "frontier.onnx")
    net = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    h = pi.init_state(1)
    for _ in range(3):
        a, hn = net.run(None, {"features": x.numpy(), "state": h.detach().numpy()})
        act, h = pi.step(x, h)
        assert np.allclose(act.detach().numpy(), a, atol=1e-5)
        assert np.allclose(h.detach().numpy(), hn, atol=1e-5)
    pilot = Pilot(SimRobot(plane(), (25., 25., 0.)), path)
    assert pilot.tick((29., 25.)) > 3
    assert pilot.map.known.any() and pilot.explore_step() is not None


def test_frontier_env_observations_and_stagnation():
    from roverluna.env import RoverlingEnv, make_maps
    maps, diff = make_maps(["cave"], 1, 29, .3, .3, n=640)
    env = RoverlingEnv(maps, diff, 4, task="frontier", seed=13, auto_reset=False)
    env.mode_exploring[:] = True
    env.no_expand_s[:] = 9.9
    env.known_floor_cells[:] = 1e6
    obs, reward, done, info = env.step(torch.zeros(4, 2, device=env.device))
    assert obs.shape == (4, 1795) and torch.isfinite(reward).all()
    assert (obs[:, 593] == -1).all() and not obs[:, -400:].any()
    assert info["stalled"].all() and info["stagnation_penalty"].max() <= 0.04
    assert env.map.grid.taboo.any() and not env.no_expand_s.any()
    _, _, _, info = env.step(torch.zeros(4, 2, device=env.device))
    assert not info["stagnation_penalty"].any()


def test_forward_only_teacher_uses_the_onboard_compass():
    from roverluna.ppo import _pursuit_teacher
    from roverluna.sensors import MAX_V, MAX_W, N_BEAMS, N_FEATURES

    obs = torch.zeros(3, N_FEATURES)
    obs[:, 2*N_BEAMS:2*N_BEAMS+2] = torch.tensor([[1., 0.], [0., 1.], [0., -1.]])
    obs[:, 2*N_BEAMS+2] = np.log1p(2.) / 2
    cmd = _pursuit_teacher(obs) * torch.tensor([MAX_V, MAX_W])
    assert torch.allclose(cmd, torch.tensor([[.43, 0.], [0., 1.], [0., -1.]]))
