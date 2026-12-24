"""Engineering metrics, communication boundaries, controller loop and study contracts."""

import io
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from roverluna.coordinator import assignments
from roverluna.coverage import Delivery
from roverluna.design import Design
from roverluna.hardware.bench import controller_loop, measurements, residuals
from roverluna.mapping import TwoLevelMap
from roverluna.network import network
from roverluna.report import encode
from roverluna.robots import ROVERLING, build_scene
from roverluna.study import STUDY, Study, compare, read_study, wilson


def archive(m=1):
    z = torch.zeros(m, 8, 8)
    return Delivery(NS(outside=z == 0, cave=z == 0, z_out=z, z_cave=z - 3))


def test_data_counted_only_at_uplink_and_retained():
    a = archive()
    maps = TwoLevelMap(2, 2, "cpu")
    maps.grid.lo[0] = maps.grid.hi[0] = 0.0
    maps.grid.lo[3] = maps.grid.hi[3] = -3.3
    a.collect(maps, torch.tensor([True, False]))
    result = Delivery.scores([a])
    assert result["observed_pct"] == 100
    assert result["recovered_pct"] == result["verified_pct"] == 50
    assert result["recovered_cave_pct"] == 0
    a.collect(maps, torch.tensor([False, True]))
    maps.grid.reset([0, 1, 2, 3])
    a.collect(maps, torch.tensor([False, False]))
    result = Delivery.scores([a, a])
    assert result["recovered_pct"] == result["recovered_cave_pct"] == 100
    assert result["verified_pct"] == 50
    assert result["recovered_m2"] == 8


def test_batched_receipts_do_not_leak():
    a = archive(2)
    maps = TwoLevelMap(4, 2, "cpu")
    maps.grid.lo[:] = maps.grid.hi[:] = 0
    a.collect(maps, torch.tensor([False, False, True, False]))
    assert Delivery.scores([a])["recovered_pct"].tolist() == [0, 50]


def team(xs):
    p = torch.tensor([[[float(x), 0, 0] for x in xs]])
    sim = NS(pose=lambda: (p, None), rock_between=lambda ant: torch.zeros(1, ant.size(1), ant.size(1)), control_dt=0.2)
    z = torch.zeros(len(xs)-1, dtype=torch.bool)
    return NS(sim=sim, design=Design(strategy="resilient", radio_m=5), M=1, K=len(z), dev="cpu",
              power=NS(dead=torch.zeros(1, len(xs), dtype=torch.bool)), lost=z.clone(), deadline_return=z.clone(),
              outage=z.float(), t=100, deadline_s=200, recall=False)


def test_transitive_routes_cross_carrier_boundaries_and_exclude_failed_nodes():
    a, b = team([0, 4]), team([32, 8, 12])
    _, groups, connected = network([a, b], 1.5)
    assert groups.tolist() == [[0, 0, 2, 0, 0]]
    assert connected.all()
    a.lost[0] = True
    _, groups, connected = network([a, b], 1.5)
    assert connected.tolist() == [[True, False, True, False, False]]
    assert groups.tolist() == [[0, 1, 2, 3, 3]]
    b.power.dead[0, 0] = True
    assert not network([b], 1.5)[2].any()


def test_coordinator_relay_outage_deadline_and_reconnection():
    m = team([0, 4, 8])
    m.links, g, connected = network([m], 1.5)
    m.groups, m.with_rover = g[0, 1:], connected[0, 1:]
    pos, base = torch.tensor([[4., 0], [8., 0]]), torch.zeros(2, 2)
    low = torch.zeros(2, dtype=torch.bool)
    home, sectors = assignments(m, pos, base, low)
    assert not home.any() and m.relay.tolist() == [True, False]
    assert not sectors[1].any()
    m.with_rover[1] = False
    m.outage[1] = 22
    assert assignments(m, pos, base, low)[0].tolist() == [False, True]
    m.with_rover[1] = True
    assert not assignments(m, pos, base, low)[0].any()
    m.deadline_s = 23
    assert assignments(m, pos, base, low)[0].all()
    assert not m.relay.any()


def test_physical_specs_are_local_and_applied_to_model():
    d = Design(payload_kg=2, battery_wh=100, wheel_radius=0.12, max_torque=1)
    a, b = build_scene(scout=d.scout()), build_scene()
    assert a.model.body_subtreemass[a.body[0]] == pytest.approx(b.model.body_subtreemass[b.body[0]] + 2)
    assert a.model.actuator_forcerange[0, 1] == 1
    assert a.specs[0].battery_wh == 100 and b.specs[0] == ROVERLING
    assert a.model.geom_size[a.model.body_geomadr[a.wheels[0][0]], 0] == 0.12


@pytest.mark.parametrize("bad", [
    {"trials": True}, {"seed": -1}, {"seconds": 0}, {"difficulty": [1, 0]},
    {"requirements": {"cave_pct": 20}}, {"requirements": {"reserve_pct": float("nan")}},
    {"designs": [{"radio_m": -1}]}, {"designs": [{"roverlings": 0}]}, {"designs": [{}, {}]},
    {"designs": [{"batery_wh": 90}]}, {"failure": {"carrier": 1, "scout": 5, "at_s": 30}},
])
def test_reject_bad_studies(bad):
    with pytest.raises(ValueError):
        read_study(dict(schema=STUDY, **bad))


def test_paired_statistics_and_reproducible_cases():
    study = Study(dict(schema=STUDY, difficulty=[0.1, 0.4], size=32, trials=2))
    assert study.case(2).inputs == study.case(2).inputs != study.case(1).inputs
    def row(i, name, v):
        metrics = dict(observed_pct=v, recovered_pct=v, recovered_cave_pct=None, verified_pct=v,
                       reserve_pct=90, mean_offline_s=0, recovered_m2=20, success=v >= 25, losses=0, loss_causes={},
                       failures=[] if v >= 25 else ["recovered_pct"])
        return dict(design=name, trial=i, metrics=metrics)
    result = compare([row(1, "a", 20), row(2, "a", 40), row(2, "b", 35), row(1, "b", 45)])[1]
    assert (result["wins"], result["setbacks"], result["median_paired_gain_pp"]) == (1, 0, 10)
    assert wilson(1, 2) == pytest.approx([9.453, 90.547], abs=0.001)


def test_safe_embedded_data():
    name = "</script><script>alert(1)</script>"
    assert "<" not in encode(name) and json.loads(encode(name)) == name


def test_bench_alignment_and_wrapped_heading(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text("time_s,v_m_s,w_rad_s,x_m,y_m,yaw_rad\n0,0,0,1,1,0\n0.2,0,0,2,1,0\n")
    measured = measurements(p)[:, 3:]
    result = residuals(np.array([[32, 32, 0], [33, 32, 2*np.pi]]), measured)
    assert result["position_rmse_m"] == 0 and result["yaw_rmse_rad"] < 1e-6
    p.write_text(p.read_text().replace("0.2", "0.3"))
    with pytest.raises(ValueError):
        measurements(p)


def test_controller_rejects_old_command():
    robot = NS(read=lambda: NS(soc=torch.tensor(0.75)), period=0.2)
    log = io.StringIO()
    with pytest.raises(ValueError, match="step"):
        controller_loop(robot, io.StringIO('{"step":1,"v_m_s":0,"w_rad_s":0}\n'), log, 1)
    assert json.loads(log.getvalue())["sensors"]["soc"] == 0.75


def test_science_requires_recovered_accurate_cells_on_the_requested_layer():
    a = archive()
    maps = TwoLevelMap(1, 2, "cpu")
    maps.grid.lo[0] = maps.grid.hi[0] = 0
    maps.grid.lo[1] = maps.grid.hi[1] = -2.7
    a.collect(maps, torch.tensor([True]))
    target = dict(x_m=1, y_m=1, radius_m=0.5, layer="outside", min_pct=20)
    assert Delivery.scores([a], target)["science_pct"] == 100
    assert Delivery.scores([a], dict(target, layer="cave"))["science_pct"] == 0
    with pytest.raises(ValueError, match="Science target"):
        Study(dict(schema=STUDY, requirements=dict(science=dict(target, layer="cave"))))


def test_screening_does_not_recommend_a_failed_design():
    from roverluna.study import leaders

    a = dict(name="a", successes=0, any_loss_pct=0)
    b = dict(name="b", successes=1, any_loss_pct=50)
    assert not leaders([a])
    assert leaders([a, b]) == ["b"]
    assert leaders([dict(a, successes=1), b]) == ["a"]


def test_cpu_sweeps_agree_with_forward_relaxation():
    from roverluna.mapping import travel_cost

    cost = 1 + torch.rand(2, 20, 20, generator=torch.Generator().manual_seed(5))
    seed = torch.zeros_like(cost, dtype=torch.bool)
    seed[0, -1, -1] = True
    height = torch.zeros_like(cost)
    height[1, 1:] = 4.0
    assert torch.allclose(travel_cost(cost, seed, None, height), travel_cost(cost, seed, 100, height), atol=0.002)


def test_study_writes_replay_and_reuses_case(tmp_path):
    import gzip
    from roverluna.cli import main

    path = tmp_path / "case.json"
    path.write_text(json.dumps(dict(schema=STUDY, seconds=1, size=32,
                                    requirements=dict(recovered_pct=0),
                                    designs=[dict(name="Test", roverlings=1)])))
    out = tmp_path / "results"
    main(["study", str(path), "--out", str(out), "--sensors"])
    data = json.loads((out / "results.json").read_text())
    row = data["runs"][0]
    assert row["metrics"]["failures"] == ["deployment incomplete"]
    assert not data["leaders"] and row["replay"] in (out / "index.html").read_text()
    assert "{{data}}" not in (out / row["replay"]).read_text()
    with gzip.open(out / row["sensors"], "rt") as stream:
        samples = [json.loads(line) for line in stream]
    assert len(samples) == 5 and samples[-1]["end_s"] == 1
    assert "ranges" in samples[0]["teams"][0]["readings"]
    rerun = tmp_path / "rerun"
    main(["study", str(out / "results.json"), "--out", str(rerun), "--trial", "1", "--design", "Test"])
    repeat = json.loads((rerun / "results.json").read_text())["runs"][0]
    assert repeat["inputs"] == row["inputs"] and repeat["previous_metrics"] == row["metrics"]
    assert "matches_previous_trace" in repeat
