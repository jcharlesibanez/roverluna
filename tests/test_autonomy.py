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


def _reading(up=(0., 0., 1.), gyro=(0., 0., 0.), wheels=(0.3, 0.3), load=(0.1, 0.1), xy=(0., 0.), ranges=None):
    from roverluna.sensors import SensorFrame

    t = lambda v: torch.tensor([v], dtype=torch.float32)
    u = t(up) / t(up).norm()
    ranges = _flat_ranges() if ranges is None else ranges
    return SensorFrame(ranges, u, t(gyro), t(wheels), t(load), t(0.8), t(290.), t(0.), t((*xy, 0.17)), t(0.))


def _flat_ranges():
    down = -beam_dirs()[:, 2]
    height = ROVERLING.ride_height + float(MOUNT[2])
    return torch.where(down > 0.02, height / down.clamp(min=0.02), MAX_RANGE).clamp(max=MAX_RANGE)[None]


def _view(frame, goal=(3., 0.), caution=0., sketch=None):
    from roverluna.sensors import frontier_features

    sketch = torch.zeros(1, 3, 20, 20) if sketch is None else sketch
    return frontier_features(frame, torch.tensor([goal]), torch.zeros(1, 2), beam_dirs(), MOUNT, sketch, True, caution)


def test_slip_and_instability_come_from_onboard_sensors():
    from roverluna.sensors import onboard_slip, proprio_instability

    here = torch.zeros(1, 2)
    calm = _reading(xy=(0.06, 0.))
    assert onboard_slip(calm, here) == 0 and proprio_instability(calm) < 0.15
    assert onboard_slip(_reading(wheels=(-0.3, 0.3)), here) > 0.9, "the wheels turn and the chassis does not"
    assert onboard_slip(_reading(wheels=(0., 0.), load=(0.9, 0.9))) == 1, "a stall"
    assert onboard_slip(_reading(), here) > 0.8, "wheels that spin without getting anywhere"
    assert onboard_slip(_reading()) == 0, "without odometry that cannot be told"
    for shaky in (_reading(gyro=(0.6, 0.3, 0.)), _reading(up=(0., 0.4, 0.9)), _reading(up=(-0.42, 0., 0.9)), _reading(up=(0.45, 0., 0.9)),
                  _reading(up=(0.25, 0.1, 0.95), gyro=(0., 0., 1.1)), _reading(wheels=(-0.3, 0.3))):
        assert proprio_instability(shaky) > 0.65
    down, up = (proprio_instability(_reading(up=(x, 0., 0.95))) for x in (-0.25, 0.25))
    assert down > up > 0
    f = _reading()
    assert onboard_slip(f.map(lambda t: t[0])).shape == ()


def test_attention_gate_cruises_on_sidewalks_and_wakes_for_trouble():
    from roverluna.sensors import N_BEAMS, alpha_from_features

    for goal in ((3., 0.), (2.7, 1.2), (2.7, -1.2)):
        assert alpha_from_features(_view(_reading(), goal)) <= 0.08
    wall = torch.minimum(_flat_ranges(), torch.where(beam_dirs()[:, 0] > 0.7, 1.1 / beam_dirs()[:, 0].clamp(min=0.1), MAX_RANGE))
    walls = torch.minimum(_flat_ranges(), 0.55 / beam_dirs()[:, 1].abs().clamp(min=0.02))
    rough = torch.zeros(1, 3, 20, 20)
    rough[:, 1, 5:10, 8:12] = 0.75
    trouble = dict(rock=_view(_reading(ranges=wall)), portal=_view(_reading(ranges=walls)), rough=_view(_reading(), sketch=rough),
                   caution=_view(_reading(), caution=0.9), turnaround=_view(_reading(), (-3., 0.5)), bounce=_view(_reading(gyro=(0.8, 0., 0.))),
                   side_slope=_view(_reading(up=(0., 0.4, 0.9))), slip=_view(_reading(wheels=(-0.4, 0.4))))
    got = {k: float(alpha_from_features(x)) for k, x in trouble.items()}
    assert all(0.7 <= a <= 1 for a in got.values()), got
    assert _view(_reading()).shape[1] == 1795 and N_BEAMS == 288


def test_blended_policy_cruises_when_easy_and_learns_when_hard():
    from roverluna.mapping import pursue
    from roverluna.sensors import MAX_V, MAX_W, alpha_from_features

    torch.manual_seed(0)
    pi = Policy(frontier=True, recurrent=True)
    torch.nn.init.normal_(pi.actor[-1].weight, std=0.5)
    easy, hard = _view(_reading(), (3., 0.6)), _view(_reading(gyro=(1.2, 0., 0.)), (3., 0.6), 1.)
    assert alpha_from_features(easy) < 0.1 and alpha_from_features(hard) > 0.7
    cmd = pursue(torch.tensor([[3., 0.6]]), MAX_V) / torch.tensor([MAX_V, MAX_W])
    act, h = pi.step(easy, pi.init_state(1))
    assert torch.allclose(act, cmd, atol=0.1) and act[0, 0] > 0.7
    assert h.abs().sum() > 0, "the memory stays warm while cruising"
    grads = []
    for x in (easy, hard):
        pi.zero_grad()
        dist, _ = pi.dist_step(x, pi.init_state(1))
        dist.mean.square().sum().backward()
        grads.append(float(pi.actor[-1].weight.grad.abs().sum()))
    assert grads[1] > 1e-3 and grads[1] > 20 * grads[0]
    hidden = pi.init_state(1)
    raw = torch.tanh(pi.actor(pi.gru_a(pi._embed(hard, pi.enc_a, pi.map_a), hidden)))
    assert torch.allclose(pi.step(hard, hidden)[0], raw, atol=0.02)


def test_blended_onnx_matches_torch_over_easy_and_hard_ground(tmp_path):
    import onnxruntime as ort
    from roverluna.ppo import load, save
    from roverluna.sensors import alpha_from_features

    torch.manual_seed(1)
    pi = Policy(frontier=True, recurrent=True)
    torch.nn.init.normal_(pi.actor[-1].weight, std=0.5)
    save(pi, tmp_path / "p.pt")
    pi = load(tmp_path / "p.pt")
    assert pi.blend
    net = ort.InferenceSession(str(export_onnx(pi, tmp_path / "p.onnx")), providers=["CPUExecutionProvider"])
    h, hn, alphas = pi.init_state(1), np.zeros((1, 256), np.float32), []
    for k in range(32):
        rough = (k // 4) % 2
        frame = _reading(gyro=(1. * rough, 0., 0.2), up=(0.05, 0.35 * rough, 1.), wheels=(0.3, 0.3 + 0.01 * k))
        x = _view(frame, (3., 0.1 * (k % 5)), rough * 0.9, torch.rand(1, 3, 20, 20) * rough)
        alphas.append(float(alpha_from_features(x)))
        with torch.no_grad():
            a, h = pi.step(x, h)
        an, hn = net.run(None, {"features": x.numpy(), "state": hn})
        assert np.abs(a.numpy() - an).max() < 1e-5 and np.abs(h.numpy() - hn).max() < 1e-5
    assert min(alphas) < 0.1 and max(alphas) > 0.8


def test_checkpoints_from_before_the_blend_drive_as_they_did(tmp_path):
    from roverluna.ppo import load, save

    old = Policy(frontier=True, recurrent=True, blend=False)
    save(old, tmp_path / "old.pt")
    ck = torch.load(tmp_path / "old.pt", weights_only=True)
    del ck["blend"]
    torch.save(ck, tmp_path / "old.pt")
    again, x = load(tmp_path / "old.pt"), _view(_reading())
    assert not again.blend
    assert torch.equal(again.step(x, again.init_state(1))[0], old.step(x, old.init_state(1))[0].clamp(-1, 1))


def _shield(frame, cmd, speed=0., ticks=1):
    s = SafetyShield((1,), beam_dirs(), MOUNT, 0.2)
    s.speed[:] = speed
    return [s(torch.tensor([cmd]), frame)[0][0] for _ in range(ticks)]


def _tilted(deg_nose_up=0., deg_left_up=0., **kw):
    """A level-looking scan over a slope: the ground is parallel to the wheels, so the ranges are those of flat ground."""
    a, b = np.radians([deg_nose_up, deg_left_up])
    return _reading(up=(np.sin(a), np.sin(b), np.cos(a) * np.cos(b)), **kw)


def test_simulated_gravity_is_positive_with_the_nose_uphill():
    assert read(plane(15))[1].gravity[0] > 0.2 and read(plane(-15))[1].gravity[0] < -0.2


def test_shield_descends_slowly_and_brakes_gently():
    drops = {deg: 0.4 - float(_shield(_tilted(deg), (0., 0.), 0.4)[0][0]) for deg in (0, -18)}
    assert drops[0] == pytest.approx(0.25, abs=0.01) and 0.05 < drops[-18] < 0.09
    top = [float(_shield(_tilted(-deg), (0.5, 0.), 0.5, 20)[-1][0]) for deg in (0, 14, 17, 20, 23)]
    assert top[0] == pytest.approx(0.5) and all(a > b for a, b in zip(top, top[1:])) and top[-1] >= 0.16


def test_shield_does_not_brake_while_the_nose_falls():
    s = SafetyShield((1,), beam_dirs(), MOUNT, 0.2)
    s.speed[:] = 0.5
    stop = torch.tensor([[0., 0.]])
    falling = _tilted(-25, gyro=(0., 1., 0.))
    held = [float(s(stop, falling)[0][0, 0]) for _ in range(5)]
    assert held == pytest.approx([0.5] * 5)
    assert float(s(stop, falling)[0][0, 0]) < 0.5, "it must be able to stop on a long slope"
    for _ in range(8):
        s(stop, _tilted(-25))
    assert float(s.speed[0]) == pytest.approx(0, abs=0.01)
    # Level ground makes it ready for the next drop, and so does a reset.
    s(stop, _tilted())
    assert s.dive == 0
    s.speed[:] = 0.5
    assert float(s(stop, falling)[0][0, 0]) == pytest.approx(0.5) and s.dive > 0
    s.reset(torch.tensor([0]))
    assert s.dive == 0
    # A nose that comes up, or a steady slope, is no reason to keep going.
    for f in (_tilted(-25, gyro=(0., -1., 0.)), _tilted(-25)):
        assert float(_shield(f, (0., 0.), 0.5)[0][0]) < 0.5
    # Backwards, the tail leads.
    assert float(_shield(_tilted(25, gyro=(0., -1., 0.)), (0., 0.), -0.3)[0][0]) == pytest.approx(-0.3)


def test_shield_survives_a_drop_that_is_too_low_to_be_a_ledge():
    """Closed loop: full speed off a 22 cm edge. Braking on the way down used to flip it."""
    r, _ = read(plane(step_at=26.5, step_h=-0.22))
    s = SafetyShield((1,), beam_dirs(), MOUNT, r.period)
    for _ in range(50):
        r.send(*s(torch.tensor([[0.5, 0.0]]), r.read().map(lambda t: t[None]))[0][0].tolist())
    p = r.sim.pose()[0][0, 0]
    assert float(p[0]) > 27.0 and float(p[2]) < 0.1
    assert float(r.read().gravity[2]) > 0.95, "still on its wheels"


def test_shield_climbs_ramps_but_backs_down_from_walls():
    assert float(_shield(_tilted(20), (0.5, 0.), 0.4, 20)[-1][0]) >= 0.4, "the way home must stay open"
    assert float(_shield(_tilted(24), (0.5, 0.), 0.3, 20)[-1][0]) >= 0.15
    rearing = _shield(_tilted(35), (0.5, 1.2), 0.2, 20)[-1]
    assert float(rearing[0]) < 0 and float(rearing[1]) == 0


def test_shield_turns_slowly_when_leaning_or_bouncing():
    assert float(_shield(_tilted(), (0.3, 1.2))[0][1]) == pytest.approx(1.2)
    for f in (_tilted(deg_left_up=25), _tilted(20, 15), _tilted(gyro=(1., 0., 0.))):
        assert abs(float(_shield(f, (0.3, 1.2))[0][1])) < 0.75
    assert float(_shield(_tilted(deg_left_up=20), (0.5, 0.), 0.2, 20)[-1][0]) < 0.28
    # Gathering speed on level ground is no reason to remember a place as rough.
    s = SafetyShield((1,), beam_dirs(), MOUNT, 0.2)
    assert s(torch.tensor([[0.5, 0.]]), _tilted())[1] and not s.hindered
    s(torch.tensor([[0.5, 0.]]), _tilted(deg_left_up=25))
    assert s.hindered
    # The turn away from a wall is held to the same limit.
    s = SafetyShield((1,), beam_dirs(), MOUNT, 0.2)
    s.escape[:] = 3.5
    assert abs(float(s(torch.tensor([[0.3, 0.]]), _tilted(deg_left_up=28))[0][0, 1])) < 0.6


def test_imitation_teaches_steering_that_outlasts_the_memory():
    from roverluna.env import RoverlingEnv, make_maps
    from roverluna.ppo import _imitate_navigation

    torch.manual_seed(3)
    maps, diff = make_maps(["surface"], 2, 5, 0.1, 0.3, n=320)
    env = RoverlingEnv(maps, diff, 8, task="frontier", seed=2)
    pi = Policy(frontier=True, recurrent=True).to(env.device)
    _imitate_navigation(pi, None, env, 250)
    x = _view(_reading(gyro=(0.7, 0.3, 0.)), caution=1.).to(env.device)
    turns = {}
    with torch.no_grad():
        for bearing in (-1.2, 1.2):
            h = pi.init_state(1, env.device)
            # Settle into driving straight on, then the goal jumps to one side.
            for k in range(40):
                x[:, 576:578] = torch.tensor([1., 0.] if k < 30 else [np.cos(bearing), np.sin(bearing)])
                a, h = pi.step(x, h)
            turns[bearing] = float(torch.tanh(pi.actor(h))[0, 1])
    assert turns[-1.2] < -0.3 and turns[1.2] > 0.3, turns
