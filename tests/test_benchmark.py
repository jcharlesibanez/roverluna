import numpy as np
import torch

from roverluna.movement import Discoveries, classify, score


def track():
    data = np.zeros((151, 6))
    data[:, 4] = 1
    return data


def test_rotation_independent():
    t = np.linspace(0, 2 * np.pi, 151)
    circle, reverse = track(), track()
    circle[:, :3] = np.column_stack((np.cos(t), np.sin(t), t))
    reverse[:, 0] = np.sin(2 * t)
    for data, kind in [(circle, "circle"), (reverse, "oscillation")]:
        result = score(data, 0.2, 100, False, False)
        assert result["behavior_s"][kind] == result["unproductive_s"] == 30
        data[-1, 3] = 8
        assert not score(data, 0.2, 100, False, False)["incidents"]


def test_exemptions_and_motion():
    data = track()
    data[:, 0] = np.linspace(0, 5, len(data))
    assert not score(data, 0.2, 100, False, False)["incidents"]
    data[:, 0] = np.sin(np.linspace(0, 4 * np.pi, len(data)))
    data[80, 4] = 0
    assert not score(data, 0.2, 100, False, False)["incidents"]
    data = track()
    assert not score(data, 0.2, 100, False, False)["mobile"]
    data[:, 2] = np.linspace(0, 2 * np.pi, len(data))
    assert classify(data[:, :2], data[:, 2], 0) == "spin"
    result = score(np.vstack([data, data]), 0.2, 100, False, False)
    assert result["incidents"] == 1 and result["unproductive_pct"] <= 100


def test_credit():
    d = Discoveries.__new__(Discoveries)
    d.valid = torch.tensor([[True, True], [True, False]])
    d.seen = torch.zeros_like(d.valid)
    d.credit = torch.zeros(2)
    d.z = torch.tensor([[0.0, 0.0], [-3.0, -3.0]])
    cells = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
    heights = torch.tensor([[0.0, 0.0], [-3.0, -3.0], [0.0, 4.0], [0.0, -3.0]])
    d.scan(cells, heights, torch.ones_like(cells, dtype=torch.bool))
    assert d.credit.tolist() == [2.5, 0.5]
    d.scan(cells, heights.flip(0), torch.ones_like(cells, dtype=torch.bool))
    assert d.credit.sum() == 3


def test_recovery_and_lost():
    data = np.zeros((181, 6))
    data[:, 4] = 1
    data[151:, 0] = np.linspace(0.1, 3, 30)
    data[151:, 3] = 10
    result = score(data, 0.2, 100, False, False)
    assert result["mobile"] and result["recovery_pct"] == 100
    assert not score(data, 0.2, 100, True, True)["mobile"]


def test_competitors():
    from roverluna.competitors import Driver
    from roverluna.sensors import N_FEATURES

    for name in ("td3", "mapless-td3", "dqn"):
        model = Driver(name)
        x = torch.randn(4, N_FEATURES)
        assert model.encode(x).shape == (4, model.inputs)
        action = model(x)
        assert action.shape == (4, 2)
        assert (action.abs() <= 1).all()


def test_reporting(tmp_path):
    import json

    from roverluna.benchmark import aggregate, report

    data = track()
    data[:, 0] = np.linspace(0, 5, len(data))
    data[-1, 3] = 6
    scout = score(data, 0.2, 100, False, False)
    rows = [
        {
            "run": str(i),
            "driver": "ppo",
            "shield": "standard",
            "seed": i,
            "scouts": [scout],
            "metrics": aggregate([scout]),
            "terrain": "surface",
        }
        for i in range(2)
    ]
    report(rows, tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    stats = result["summary"]["ppo / standard"]
    assert stats["coverage_pct"]["mean"] == 6
    assert stats["coverage_pct"]["margin95"] == 0
    assert stats["recovery_pct"]["mean"] is None


def test_replay_includes_detected_behavior(tmp_path):
    from roverluna.benchmark import replay

    data = track()
    data[:, 0] = np.sin(np.linspace(0, 4 * np.pi, len(data)))
    path = tmp_path / "case.npz"
    np.savez(path, track=data[:, None, :], dt=0.2)
    replay(path)
    html = path.with_suffix(".html").read_text()
    assert "oscillation" in html
    assert "FLAGS" not in html


def test_repeated_route_and_single_backtrack():
    t = np.linspace(0, 2 * np.pi, 151)
    xy = np.column_stack((np.sin(t), np.sin(2 * t)))
    assert classify(xy, np.zeros_like(t), 0) == "loop"
    xy[:, 0] = 1 - np.cos(t)
    xy[:, 1] = 0
    assert classify(xy, np.zeros_like(t), 0) is None


def test_stationary_scan_credit_cannot_hide_stall():
    data = track()
    data[:, 3] = np.arange(len(data))
    result = score(data, 0.2, 1000, False, False)
    assert not result["mobile"]
    assert result["behavior_s"]["immobile"] == 30
