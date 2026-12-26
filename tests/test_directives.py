"""Structured mission directives: schema validation, focus/keep-out masks, pins/roles, triggers, and Mission execution."""

import pytest
import torch

from roverluna.directives import (
    DirectiveController,
    MissionDirectives,
    Objective,
    PolicyKnobs,
    Trigger,
    Zone,
    compile_zone_masks,
    load_directives,
    save_directives,
)
from roverluna.mapping import BIG, RES, TwoLevelMap, descend, travel_cost
from roverluna.mission import Mission, mission_world
from roverluna.sun import direction


def test_directives_json_roundtrip_and_validation(tmp_path):
    d = MissionDirectives(
        knobs=PolicyKnobs(scope="focus_only", reserve_soc=0.22, risk="cautious"),
        zones=(
            Zone(name="Target Crater", kind="focus", shape="circle", layer="surface", weight=4.0, center=(20.0, 20.0), radius=6.0),
            Zone(name="Hazard Box", kind="keepout", shape="polygon", layer="any", points=((10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0))),
            Zone(name="Ridge Line", kind="focus", shape="corridor", layer="surface", weight=2.5, points=((5.0, 5.0), (18.0, 8.0)), radius=2.0, scouts=(1,)),
        ),
        objectives=(
            Objective(name="Inspect Rim", role="inspect", layer="surface", points=((22.0, 20.0),), scout=1, dwell_s=4.0),
            Objective(name="Cave Relay", role="relay", layer="cave", points=((16.0, 14.0),), scout=2),
            Objective(name="North Transect", role="transect", layer="surface", points=((15.0, 15.0), (18.0, 18.0), (21.0, 21.0))),
        ),
        triggers=(
            Trigger(name="Junction Split", when="Possible junction", action="focus_here", radius_m=9.0, weight=4.0, max_fires=2),
        ),
    )
    path = tmp_path / "dir.json"
    save_directives(d, path)
    loaded = load_directives(path)
    assert loaded == d

    # Validation errors on bad schema, unknown keys, or bad geometry.
    with pytest.raises(ValueError):
        MissionDirectives.from_dict({"schema": "wrong.v1"})
    with pytest.raises(ValueError):
        MissionDirectives.from_dict({"schema": "roverluna.directives.v1", "bogus": 1})
    with pytest.raises(ValueError):
        Zone(name="Bad Poly", kind="focus", shape="polygon", points=((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError):
        Objective(name="Bad Transect", role="transect", points=((1.0, 1.0),))


def test_keepout_zone_blocks_routing_and_focus_only_restricts_frontiers():
    m = TwoLevelMap(2, 32.0, "cpu")
    m.set_split(slice(None), torch.tensor([-2.0, -2.0]))
    # Open mapped square on level 0 from 4..28 m.
    m.grid.lo[0::2, 16:112, 16:112] = 0.0
    m.grid.hi[0::2, 16:112, 16:112] = 0.0

    # Keep-out polygon right between (10, 16) and (22, 16); focus circle ONLY around (26, 26) for Scout 1.
    zones = (
        Zone(name="NoGo", kind="keepout", shape="polygon", layer="surface",
             points=((14.0, 11.0), (18.0, 11.0), (18.0, 21.0), (14.0, 21.0))),
        Zone(name="FocusNE", kind="focus", shape="circle", layer="surface", weight=5.0, center=(26.0, 26.0), radius=4.0, scouts=(1,)),
    )
    focus, keepout = compile_zone_masks(zones, PolicyKnobs(scope="focus_only"), M=1, K=2, n=m.n, hint=None, has_cave=False, device="cpu")
    cost, h, near, _ = m.survey(keepout_mask=keepout)

    # Keep-out cells must be strictly impassable (BIG).
    mid = m.cell(torch.tensor([[16.0, 16.0]]))[0]
    assert float(cost[0, mid[1], mid[0]]) >= BIG / 2

    # Dijkstra route from (10, 16) to (22, 16) must detour around the keep-out box (y < 11 or y > 21).
    goal = torch.zeros_like(near)
    gc = m.cell(torch.tensor([[22.0, 16.0]]))[0]
    goal[0, gc[1], gc[0]] = True
    V = travel_cost(cost, goal, None, h)
    path = descend(V[0:1], m.cell(torch.tensor([[10.0, 16.0]])), 80)[0]
    in_box = (path[:, 0] * RES > 14.5) & (path[:, 0] * RES < 17.5) & (path[:, 1] * RES > 11.5) & (path[:, 1] * RES < 20.5)
    assert not in_box.any(), "route entered keep-out zone"

    # Per-scout focus_only: Scout 1 has nonzero focus inside (26, 26) and zero elsewhere; Scout 2 has zero focus.
    c_in = m.cell(torch.tensor([[26.0, 26.0]]))[0]
    c_out = m.cell(torch.tensor([[6.0, 6.0]]))[0]
    assert float(focus[0, 0, c_in[1], c_in[0]]) == 5.0
    assert float(focus[0, 0, c_out[1], c_out[0]]) == 0.0
    assert float(focus[1].max()) == 0.0


def test_objectives_and_reactive_triggers_lifecycle():
    d = MissionDirectives(
        knobs=PolicyKnobs(scope="all"),
        objectives=(
            Objective(name="InspectA", role="inspect", layer="surface", points=((10.0, 10.0),), scout=1, dwell_s=4.0, radius_m=1.5),
            Objective(name="TransectB", role="transect", layer="surface", points=((20.0, 10.0), (24.0, 10.0)), scout=2, radius_m=1.5),
            Objective(name="RelayC", role="relay", layer="cave", points=((15.0, 15.0),), scout=3, radius_m=1.5),
        ),
        triggers=(
            Trigger(name="JunctionFocus", when="Possible junction", action="focus_here", radius_m=8.0, weight=4.0, max_fires=1),
            Trigger(name="CraterPin", when="Possible crater", action="inspect_here", radius_m=2.0, max_fires=1),
        ),
    )
    ctrl = DirectiveController(d, M=1, K=3, n=128, hint=None, has_cave=True, device="cpu")
    avail = torch.ones(3, dtype=torch.bool)

    # Tick 1: Scouts at objective locations -> Inspect dwells, Transect advances waypoint, Relay holds & sets relay_mask.
    pos = torch.tensor([[10.0, 10.0], [20.0, 10.0], [15.0, 15.0]])
    lv = torch.tensor([0, 0, 1])
    ov, tgt, tlv, hold, rel = ctrl.step_objectives(pos, lv, avail, dt=2.0)
    assert ov.tolist() == [True, True, True]
    assert hold.tolist() == [True, False, True]
    assert rel.tolist() == [False, False, True]

    # Tick 2: Inspect finishes after 4 s dwell; Transect reaches final waypoint and completes.
    pos2 = torch.tensor([[10.0, 10.0], [24.0, 10.0], [15.0, 15.0]])
    ctrl.step_objectives(pos2, lv, avail, dt=2.0)
    st = ctrl.status()
    assert st["objectives_completed"] == 2  # InspectA + TransectB completed; RelayC stays active

    # Reactive triggers: junction spawns dynamic focus zone; crater spawns dynamic inspect objective; max_fires=1 enforced.
    events = [
        {"time_s": 50.0, "scout": 1, "position_m": [12.0, 18.0, -4.0], "label": "Possible junction", "measurements": {}},
        {"time_s": 55.0, "scout": 1, "position_m": [14.0, 20.0, -4.0], "label": "Possible junction", "measurements": {}},
        {"time_s": 60.0, "scout": 2, "position_m": [22.0, 22.0, 0.2], "label": "Possible crater", "measurements": {}},
    ]
    ctrl.process_triggers(events, None, time_s=62.0)
    st2 = ctrl.status()
    assert len(st2["triggers_fired"]) == 2  # second junction blocked by max_fires=1
    assert st2["zones"] == 1
    assert st2["objectives_total"] == 4  # original 3 + 1 dynamic crater inspect pin
    assert ctrl.focus_mask is not None and float(ctrl.focus_mask[:, 1].max()) == 4.0


def test_mission_executes_inspect_pin_and_live_directive_swap():
    w, start = mission_world("surface", seed=5, difficulty=0.1, size=64)
    pin = (float(start[0] + 6.0), float(start[1] + 2.0))
    d = MissionDirectives(
        knobs=PolicyKnobs(scope="all", reserve_soc=0.20, risk="cautious"),
        objectives=(Objective(name="InspectAhead", role="inspect", layer="surface", points=(pin,), scout=1, dwell_s=2.0, radius_m=2.0),),
    )
    m = Mission([w], [start], None, n_roverlings=2, sun=direction(30, 25), seed=5, directives=d)
    assert m.shield.terrain_risk is True
    assert m.speed_scale == 0.75
    for _ in range(int(70 / m.sim.control_dt)):
        m.step()
    st = m.summary()["directives"]
    assert st["objectives_completed"] == 1, f"Scout 1 failed to complete inspect pin: {st}"

    # Hot-swap directives mid-mission to balanced + new focus zone.
    d2 = MissionDirectives(
        knobs=PolicyKnobs(scope="focus_only", reserve_soc=0.15, risk="balanced"),
        zones=(Zone(name="EastPatch", kind="focus", shape="circle", layer="surface", weight=3.0, center=(float(start[0] + 12.0), float(start[1])), radius=6.0),),
    )
    m.set_directives(d2)
    assert m.shield.terrain_risk is False
    assert m.speed_scale == 1.0
    assert m.directive_ctrl.status()["scope"] == "focus_only"
    assert m.directive_ctrl.status()["zones"] == 1
