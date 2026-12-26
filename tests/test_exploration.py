"""Adaptive exploration: live slip/sunlight memory, team sharing, adaptive lookahead, and route return."""

import torch

from roverluna.mapping import ExplorerConfig, LidarMap, RES, adaptive_lookahead, descend, travel_cost
from roverluna.safety import must_return


def test_friction_memory_merges_and_routes_teammate_around_slip_trap():
    m = LidarMap(2, 24.0, "cpu")
    m.lo[:, 20:76, 20:76] = 0.0
    m.hi[:, 20:76, 20:76] = 0.0
    # Scout 0 experiences severe slip/shield friction along a continuous band x = 12 m, y in [10, 14].
    trap = torch.tensor([[12.0, 10.0 + 0.25 * i] for i in range(17)])
    idx = torch.zeros(len(trap), dtype=torch.long)
    m.mark_experience(idx, trap, torch.ones(len(trap)), torch.zeros(len(trap)))
    assert float(m.friction[0].max()) == 1.0
    assert float(m.friction[1].max()) == 0.0

    # Radio merge shares the friction experience with Scout 1.
    m.merge(0, 1)
    assert torch.equal(m.friction[0], m.friction[1])

    cost, _, _ = m.cost(slip_w=25.0)
    center = m.cell(torch.tensor([[12.0, 12.0]]))[0]
    clear = m.cell(torch.tensor([[12.0, 8.0]]))[0]
    assert float(cost[1, center[1], center[0]]) > float(cost[1, clear[1], clear[0]]) + 20.0

    # Route from (9, 12) to (15, 12) should detour around the high-friction center band.
    goal = torch.zeros(1, m.n, m.n, dtype=torch.bool)
    g = m.cell(torch.tensor([[15.0, 12.0]]))[0]
    goal[0, g[1], g[0]] = True
    V = travel_cost(cost[1:2], goal)
    start = m.cell(torch.tensor([[9.0, 12.0]]))
    path = descend(V, start, 40)[0]
    xs = path[:, 0] == center[0]
    if xs.any():
        cross_y = path[xs][0, 1] * RES
        assert abs(float(cross_y) - 12.0) >= 1.5


def test_sunlight_layer_lowers_cost_when_sun_bias_active():
    m = LidarMap(1, 24.0, "cpu")
    m.lo[:, 20:76, 20:76] = 0.0
    m.hi[:, 20:76, 20:76] = 0.0
    pt = torch.tensor([[12.0, 12.0]])
    m.mark_experience(torch.tensor([0]), pt, torch.tensor([0.0]), torch.tensor([1.0]))
    c_no_sun, _, _ = m.cost(sun_w=0.0)
    c_sun, _, _ = m.cost(sun_w=4.0)
    cell = m.cell(pt)[0]
    assert float(c_sun[0, cell[1], cell[0]]) < float(c_no_sun[0, cell[1], cell[0]])


def test_adaptive_lookahead_shortens_on_corners_and_rough_ground():
    # Batch of 2 paths (11 cells each): straight vs 90-degree turn.
    straight = torch.stack([torch.arange(11), torch.full((11,), 10)], dim=1)
    turn = torch.cat([
        torch.stack([torch.arange(6), torch.full((6,), 10)], dim=1),
        torch.stack([torch.full((5,), 5), torch.arange(11, 16)], dim=1),
    ], dim=0)
    paths = torch.stack([straight, turn], dim=0)
    flat_cost = torch.ones(2, 32, 32)
    wp = adaptive_lookahead(paths, flat_cost, lo=1.2, hi=2.5)
    start_xy = (paths[:, 0].float() + 0.5) * RES
    d_straight = float((wp[0] - start_xy[0]).norm())
    d_turn = float((wp[1] - start_xy[1]).norm())
    assert d_straight > d_turn + 0.5

    # High-cost rough ground should also shorten lookahead on the straight path.
    rough_cost = torch.full((2, 32, 32), 25.0)
    wp_rough = adaptive_lookahead(paths, rough_cost, lo=1.2, hi=2.5)
    assert float((wp_rough[0] - start_xy[0]).norm()) < d_straight - 0.5


def test_explorer_config_roundtrip_and_cold_must_return():
    cfg = ExplorerConfig(gain_w=18.5, slip_w=22.0, sun_w=5.5)
    assert ExplorerConfig.from_dict(cfg.to_dict()) == cfg
    # Cold battery + winding cave route factor triggers return earlier than warm flat surface.
    soc = torch.tensor([0.25, 0.25])
    dist = torch.tensor([200.0, 200.0])
    warm = must_return(soc, dist, 80.0, cold=torch.tensor([1.0, 1.0]), route_factor=torch.tensor([1.3, 1.3]))
    cold_cave = must_return(soc, dist, 80.0, cold=torch.tensor([0.55, 0.55]), route_factor=torch.tensor([1.8, 1.8]))
    assert not warm[0] and cold_cave[0]


def test_deep_cave_has_single_surface_opening_and_no_skylights():
    from scipy.ndimage import label

    from roverluna.mission import mission_world

    w, start = mission_world("deep-cave", seed=4, difficulty=0.4, size=96)
    _, n_openings = label(w.hole > 0.5)
    assert n_openings == 1, f"deep-cave must have exactly 1 surface opening, got {n_openings}"
    tube = (w.hole < 0.5) & (w.C - w.F > 0.8)
    assert tube.sum() * w.res**2 > 450.0, "deep-cave should have a large subterranean passage network"


def test_expected_gain_splits_t_junction_without_penalizing_shared_trunk():
    from roverluna.mapping import TwoLevelMap

    # 32 m map (128x128 cells): two scouts stand at the entrance of a shared trunk (x=16, y=8..18)
    # that forks left (x=8..16, y=18) and right (x=16..24, y=18) into two unexplored chambers.
    m = TwoLevelMap(2, 32.0, "cpu")
    m.set_split(slice(None), torch.tensor([-2.0, -2.0]))
    # Mark floor on level 0 along the trunk and partial arms; leave ends of both arms unknown!
    for b in range(2):
        k = 2 * b
        # Trunk: x in [58..70], y in [28..76]
        m.grid.lo[k, 28:76, 58:70] = 0.0
        m.grid.hi[k, 28:76, 58:70] = 0.0
        # Left arm mapped to x=34, right arm mapped to x=94, both open to unknown beyond!
        m.grid.lo[k, 68:78, 34:94] = 0.0
        m.grid.hi[k, 68:78, 34:94] = 0.0
        # Put walls along trunk sides so only the far ends of left/right arms are open frontiers.
        m.grid.lo[k, 28:68, 56:58] = 0.0
        m.grid.hi[k, 28:68, 56:58] = 1.0
        m.grid.lo[k, 28:68, 70:72] = 0.0
        m.grid.hi[k, 28:68, 70:72] = 1.0
        m.grid.lo[k, 26:28, 56:72] = 0.0
        m.grid.hi[k, 26:28, 56:72] = 1.0
        m.grid.lo[k, 78:80, 34:94] = 0.0
        m.grid.hi[k, 78:80, 34:94] = 1.0
        m.grid.lo[k, 66:68, 34:56] = 0.0
        m.grid.hi[k, 66:68, 34:56] = 1.0
        m.grid.lo[k, 66:68, 72:94] = 0.0
        m.grid.hi[k, 66:68, 72:94] = 1.0

    pos = torch.tensor([[16.0, 9.0, 0.17], [16.0, 8.5, 0.17]])
    target, level, found, swaths = m.choose(pos, torch.tensor([0, 0]), return_swaths=True)
    assert found.all()
    # One scout must take the left branch (x < 12 m) and the other the right branch (x > 20 m)!
    xs = sorted(target[:, 0].tolist())
    assert xs[0] < 12.0 and xs[1] > 20.0, f"scouts failed to split T-junction: {target.tolist()}"


def test_dijkstra_path_distance_exceeds_euclidean_in_winding_u_tunnel():
    from roverluna.mapping import TwoLevelMap

    m = TwoLevelMap(1, 32.0, "cpu")
    m.set_split(slice(None), torch.tensor([-2.0]))
    # U-shaped mapped corridor on level 0: base at (10, 8), scout at (14, 8) (only 4 m Euclidean apart),
    # separated by a wall running up to y = 24 m so the true path around the wall is > 30 m!
    m.grid.lo[0, 24:108, 32:64] = 0.0
    m.grid.hi[0, 24:108, 32:64] = 0.0
    # Dividing wall between x=10 m (col 40) and x=14 m (col 56) from y=6 m (row 24) to y=24 m (row 96).
    m.grid.lo[0, 24:96, 46:50] = 0.0
    m.grid.hi[0, 24:96, 46:50] = 1.0
    cost, h, near, _ = m.survey()
    d_grid = m.path_distance_to(cost, h, near, torch.tensor([[10.0, 8.0]]), goal_level=0, radius_m=1.5)
    c = m.cell(torch.tensor([[14.0, 8.0]]))[0]
    d_winding = float(d_grid[0, c[1], c[0]])
    assert d_winding > 28.0, f"expected winding Dijkstra distance > 28 m, got {d_winding:.1f} m"



def test_narrow_cave_portal_wins_over_surface_and_taboo_expires():
    from roverluna.mapping import TwoLevelMap

    m = TwoLevelMap(2, 20, "cpu")
    m.set_split(slice(None), torch.tensor([-1.7, -1.7]))
    # A broad plateau and a four-cell tunnel meet on a shallow ramp.
    m.grid.lo[0, 30:50, 10:40] = m.grid.hi[0, 30:50, 10:40] = -1.55
    m.grid.lo[1, 38:42, 40:60] = m.grid.hi[1, 38:42, 40:60] = -1.85
    m.merge(0, 1)
    focus = torch.zeros_like(m.known, dtype=torch.float)
    focus[:, 0, 30:50, :12] = 1
    focus[:, 1, 38:42, 59:] = 1
    pos = torch.tensor([[8., 10., -1.38]]).repeat(2, 1)

    def pick(t):
        return m.choose(pos, torch.arange(2), depth_w=22, focus_mask=focus, now_s=t)

    xy, lv, found = pick(0)
    assert found.all() and lv.tolist() == [1, 1]
    m.mark_taboo(0, 1, xy[0], 5)
    m.merge(0, 1)
    assert pick(10)[1].tolist() == [0, 0]
    assert pick(36)[1].tolist() == [1, 1]
    m.mark_taboo(1, 1, xy[1], 36)
    assert m.grid.taboo_until[3].max() == 96
    m.mark_taboo(1, 1, xy[1], 100, hard=True)
    assert pick(10000)[1].tolist() == [1, 0]
    m.reset(torch.tensor([1]))
    assert not m.grid.taboo_strikes[3].any()


def test_heading_up_sketch_moves_with_scout_and_has_no_fence():
    from roverluna.mapping import TwoLevelMap, extract_local_sketch

    m = TwoLevelMap(2, 16, "cpu")
    m.grid.lo[::2, 20:44, :38] = m.grid.hi[::2, 20:44, :38] = 0
    pos = torch.tensor([[7., 8.], [7., 8.]])
    lv = torch.zeros(2, dtype=torch.long)
    x = extract_local_sketch(m, pos, torch.tensor([0., torch.pi]), lv, partition_mask=torch.zeros_like(m.known))
    assert x.shape == (2, 3, 20, 20) and 0 <= x.min() <= x.max() <= 1
    assert x[0, 2, :9, 9:11].any() and x[1, 2, 11:, 9:11].any()
    y = extract_local_sketch(m, pos - torch.tensor([6., 0.]), torch.zeros(2), lv, exploring_mode=False)
    assert not y[:, 2].any() and not y[:, 1].any()


def test_dynamic_leader_and_blackout_hysteresis():
    from types import SimpleNamespace as NS
    from roverluna.coordinator import elect_leaders
    from roverluna.design import Design
    from roverluna.directives import MissionDirectives

    m = NS(M=1, K=3, dev="cpu", design=Design(), directives=MissionDirectives(),
           groups=torch.ones(3, dtype=torch.long), home_dist_m=torch.zeros(3), load_ema=torch.full((3,), 20.),
           with_rover=torch.ones(3, dtype=torch.bool), leader_of=torch.zeros(3, dtype=torch.long),
           lost=torch.zeros(3, dtype=torch.bool), homing=torch.zeros(3, dtype=torch.bool),
           links=torch.eye(4, dtype=torch.bool)[None], power=NS(soc=torch.tensor([[1., .78, .8, .9]]),
           cold_factor=torch.tensor([[1., 1., 1., .6]]), brownout=torch.zeros(1, 4, dtype=torch.bool),
           temp=torch.full((1, 4), 290.)))
    m.links[0, 2, 1:] = m.links[0, 1:, 2] = True
    assert elect_leaders(m).tolist() == [0, 0, 0]
    m.with_rover[:] = False
    m.leader_of = elect_leaders(m)
    assert m.leader_of.tolist() == [2, 2, 2]
    m.power.soc[0, 1] = .86
    assert elect_leaders(m).tolist() == [2, 2, 2]
    m.homing[1] = True
    m.groups[2] = 3
    assert elect_leaders(m).tolist() == [1, 1, 3]
    m.power.brownout[0, 1] = True
    assert elect_leaders(m).tolist() == [2, 2, 3]


def test_two_branch_split_subteams_solo_persistence_and_rally():
    from types import SimpleNamespace as NS
    from roverluna.coordinator import CaveCoordinator
    from roverluna.mapping import TwoLevelMap

    grid = TwoLevelMap(4, 40, "cpu")
    grid.set_split(slice(None), torch.full((4,), -1.))
    m = NS(map=grid, K=4, dev="cpu", depth_w=22., explorer=ExplorerConfig(), leader_of=torch.zeros(4, dtype=torch.long),
           rally_xy=torch.zeros(4, 2), rally_level=torch.zeros(4, dtype=torch.long),
           backtracking_rally=torch.zeros(4, dtype=torch.bool))
    coordinator = CaveCoordinator(4)
    pos = torch.tensor([[20., 8., -1.83]]).repeat(4, 1)
    def floor(y, x):
        grid.grid.lo[1::2, y, x] = grid.grid.hi[1::2, y, x] = -2
    floor(slice(30, 82), slice(78, 82))
    floor(slice(78, 82), slice(30, 130))
    def run(groups, ends, t):
        focus = torch.zeros_like(grid.known)
        for i, x, y in ends:
            focus[i, 1, y-1:y+2, x-1:x+2] = True
        survey = grid.survey()
        portals = grid.portals(focus_mask=focus, survey=survey)
        seeds = torch.zeros_like(survey[2])
        cells = grid.cell(pos[:, :2])
        seeds[torch.arange(1, 8, 2), cells[:, 1], cells[:, 0]] = True
        d = travel_cost(survey[0], seeds, heights=survey[1])
        return coordinator.partition(m, pos, torch.tensor(groups), survey, portals, d, t)
    run([0]*4, [(i, x, 80) for i in range(4) for x in (29, 130)], 0)
    left = [i for i, aim in enumerate(coordinator.aims) if aim.anchor_xy[0] < 20]
    assert len(left) == 2
    ends, groups = [], []
    for i in range(4):
        x = 32 if i in left else 128
        floor(slice(54, 106), slice(x-2, x+2))
        groups.append(1 if i in left else 2)
        pos[i, :2] = torch.tensor([x * RES, 20.])
        ends.extend([(i, x, 53), (i, x, 106)])
    m.leader_of = torch.tensor([groups.index(g) + 1 for g in groups])
    run(groups, ends, 10)
    assert len({a.anchor_xy for a in coordinator.aims}) == 4
    assert all(len(a.rally_stack) == 2 for a in coordinator.aims)
    before = [a.anchor_xy for a in coordinator.aims]
    m.leader_of = torch.arange(1, 5)
    run(range(4), [], 20)
    assert before == [a.anchor_xy for a in coordinator.aims]
    coordinator.regroup(m, pos[:, :2], grid.level(pos), torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool))
    assert m.backtracking_rally.all() and (m.rally_xy - pos[:, :2]).abs().max() < .3
    assert all(len(a.rally_stack) == 1 for a in coordinator.aims)


def test_deadlines_apply_to_independent_and_shared_and_outage_requires_data():
    from types import SimpleNamespace as NS
    from roverluna.coordinator import assignments
    from roverluna.design import Design
    from roverluna.directives import MissionDirectives

    m = NS(K=2, M=1, sim=NS(control_dt=.2), directives=MissionDirectives(),
           recall=False, t=100, deadline_s=100, home_dist_m=torch.tensor([18., 2.]),
           world=NS(centerline=True), with_rover=torch.zeros(2, dtype=torch.bool),
           lost=torch.zeros(2, dtype=torch.bool), links=torch.eye(3, dtype=torch.bool)[None],
           unuploaded_m2=torch.tensor([28., 5.]), outage=torch.tensor([35., 95.]))
    pos = torch.zeros(2, 2)
    for strategy in ("independent", "shared", "resilient"):
        m.design = Design(strategy=strategy)
        m.deadline_return = torch.zeros_like(m.lost)
        home, _ = assignments(m, pos, pos, m.lost)
        assert home.tolist() == [True, False]
    m.deadline_s = float("inf")
    m.deadline_return.zero_()
    assert not assignments(m, pos, pos, m.lost)[0].any()
    m.outage[0] = 91
    assert assignments(m, pos, pos, m.lost)[0].tolist() == [True, False]


def test_receipt_area_uses_only_uploaded_onboard_cells():
    from roverluna.improve import mapped_area
    from roverluna.mapping import TwoLevelMap

    team, archive = TwoLevelMap(2, 16., "cpu"), TwoLevelMap(1, 16., "cpu")
    team.grid.lo[0, 12:32, 12:32] = team.grid.hi[0, 12:32, 12:32] = 0
    team.grid.lo[3, 6:12, 6:12] = team.grid.hi[3, 6:12, 6:12] = -4
    team.mark_taboo(1, 1, torch.tensor([4., 4.]), 0., hard=True)
    archive.receive(team, torch.tensor([True, False]))
    assert mapped_area(archive, 0)[1] == 0 and not archive.grid.taboo.any()
    archive.receive(team, torch.tensor([False, True]))
    assert torch.equal(mapped_area(team, 0), mapped_area(archive, 0))
    assert archive.grid.taboo[1].any()


def test_narrow_aperture_and_breadcrumb_cost():
    from roverluna.mapping import TwoLevelMap

    m = TwoLevelMap(1, 16., "cpu")
    m.grid.lo[0, 30:34, 14:40] = m.grid.hi[0, 30:34, 14:40] = 0.
    m.grid.been[0, 32, 20] = True
    cost, _, _, _ = m.survey()
    assert cost[0, 32, 20] == .75 and cost[0, 32, 21] == 1.
    target = torch.tensor([[10.125, 8.125]])
    lv = torch.zeros(1, dtype=torch.long)
    scale, probing, aperture = m.portal_caution(target-1., lv, target, lv, 0.)
    assert probing.all() and .5 <= scale.item() <= .65 and 0.3 <= aperture.item() <= .6


def test_unreachable_route_has_no_artificial_compass_bearing():
    from roverluna.mapping import BIG, TwoLevelMap

    m = TwoLevelMap(1, 16., "cpu")
    pos = torch.tensor([[8., 9., 0.]])
    cost, h, _, _ = m.survey()
    path = m.descend(torch.full_like(cost, BIG), h, pos, 10)
    assert (path == m.cell(pos[:, :2])[:, None]).all()


def test_sketch_grades_ground_from_smooth_to_rubble():
    from roverluna.mapping import extract_local_sketch

    m = LidarMap(1, 24., "cpu")
    m.lo[:, 20:76, 20:76] = m.hi[:, 20:76, 20:76] = 0.
    near = torch.ones(1, m.n, m.n, dtype=torch.bool)
    pos, seen = torch.tensor([[12., 12., 0.17]]), {}
    for cost in (1.5, 15., 30., 50., 59., 1e4):
        survey = torch.full((1, m.n, m.n), cost), torch.zeros(1, m.n, m.n), near
        x = extract_local_sketch(m, pos, torch.zeros(1), 0, survey=survey)
        seen[cost] = x[0, 0].mean().item(), x[0, 1].mean().item()
    easy, hard = zip(*seen.values())
    assert list(easy) == sorted(easy, reverse=True) and list(hard) == sorted(hard)
    assert easy[0] > 0.8 and hard[0] < 0.01 and easy[-1] == 0 and hard[-1] == 1
    assert hard[3] > 0.7 and easy[3] > 0, "ground that costs 40 to 60 is hard, not invisible"


def test_caution_rises_at_once_and_fades_slowly():
    from roverluna.mapping import terrain_caution_alpha
    from roverluna.sensors import SensorFrame

    z = lambda *s: torch.zeros(2, *s)
    calm = SensorFrame(z(288), torch.tensor([[0., 0., 1.]] * 2), z(3), z(2), z(2), z(), z(), z(), z(3), z())
    cost = torch.ones(4, 32, 32)
    cost[2:, 10, 14] = torch.tensor([26., 1e4])  # one metre along the second scout's path, on its easier level
    path = torch.stack((torch.arange(10, 21), torch.full((11,), 10)), 1).expand(2, -1, -1)
    alpha, ceiling = terrain_caution_alpha(calm, 1., cost, path, z())
    assert alpha[0] == 0 and ceiling[0] == 1 and alpha[1] > 0.9 and ceiling[1] < 0.75
    after, _ = terrain_caution_alpha(calm, 1., torch.ones_like(cost), path, alpha)
    assert torch.allclose(after, 0.8 * alpha)
    portal, slow = terrain_caution_alpha(calm, torch.tensor([0.5, 1.]), torch.ones_like(cost), path, z())
    assert portal.tolist() == [1, 0] and slow.tolist() == [0.5, 1]
