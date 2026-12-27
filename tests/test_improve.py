"""Recurrent policy, ONNX stateful Pilot, mission-realistic RoverlingEnv, and continual improvement loop."""

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch
from conftest import plane

from roverluna.env import RoverlingEnv, make_maps
from roverluna.hardware import Pilot, SimRobot, export_onnx
from roverluna.improve import composite_score, improve, promote_gate
from roverluna.ppo import Policy, load, save
from roverluna.sensors import N_FEATURES


def test_recurrent_policy_save_load_and_onnx_pilot(tmp_path):
    pi = Policy(explore=False, hidden=64, recurrent=True).eval()
    ck = tmp_path / "rec.pt"
    save(pi, ck, test=True)
    loaded = load(ck, "cpu")
    assert loaded.recurrent and loaded.hidden == 64

    # PyTorch stateful forward vs explicit step parity across 4 ticks.
    xs = [torch.randn(1, N_FEATURES) for _ in range(4)]
    h = loaded.init_state(1)
    loaded.reset_state()
    for x in xs:
        a_step, h = loaded.step(x, h)
        a_fwd = loaded(x)
        assert torch.allclose(a_step, a_fwd, atol=1e-6)

    # ONNX export and multi-step numerical parity.
    onnx_path = export_onnx(loaded, tmp_path / "rec.onnx")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["features", "state"]
    h_pt = loaded.init_state(1)
    h_np = np.zeros((1, 64), dtype=np.float32)
    for x in xs:
        a_pt, h_pt = loaded.step(x, h_pt)
        a_ox, h_np = sess.run(None, {"features": x.numpy(), "state": h_np})
        assert np.allclose(a_ox, a_pt.detach().numpy(), atol=1e-4)
        assert np.allclose(h_np, h_pt.detach().numpy(), atol=1e-4)

    # Closed-loop Pilot with recurrent ONNX + state reset on sensor dropout.
    robot = SimRobot(plane(), (25.0, 25.0, 0.0))
    pilot = Pilot(robot, onnx_path)
    assert pilot.state is not None and pilot.state.shape == (1, 64)
    d = pilot.tick((30.0, 25.0))
    assert d is not None and np.linalg.norm(pilot.state) > 0
    robot.fail = True
    assert pilot.tick((30.0, 25.0)) is None
    assert np.all(pilot.state == 0.0)


def test_env_mission_realism_and_hard_bank():
    maps, diff = make_maps(["surface"], 2, 0, 0.3, 0.3)
    bank = [{"map_idx": 0, "x": 20.0, "y": 20.0, "yaw": 0.2, "goal_x": 26.0, "goal_y": 21.0, "under": False}]
    env = RoverlingEnv(
        maps, diff, 8, seed=1, shielded=1.0, waypoint_mix=0.5, shield_penalty=0.08,
        energy_stress=True, hard_bank=bank, hard_share=0.5,
    )
    assert (env.power.temp[:, 0] >= 225.0).all() and (env.power.temp[:, 0] <= 315.0).all()
    for _ in range(10):
        obs, r, done, info = env.step(torch.full((8, 2), 0.4, device=env.device))
        assert obs.shape == (8, N_FEATURES) and torch.isfinite(obs).all() and torch.isfinite(r).all()
        assert "shield_touched" in info and info["shield_touched"].shape == (8,)


def test_promote_gate_blocks_safety_regression_and_accepts_clean_gain():
    def row(area, tip=0.0, mob=100.0, shield=0.2, unprod=0.0, wh=0.0003, returned=100.):
        m = {"delivered_cave_m2": area, "expansion_rate_m2_min": 2 * area, "returned_pct": returned,
             "tipped_pct": tip, "mobile_pct": mob,
             "shield_share": shield, "unproductive_pct": unprod, "wh_per_m2": wh}
        m["composite"] = composite_score(m)
        return m

    champ = [row(20.0), row(22.0), row(18.0)]
    better = [row(23.0, shield=0.12), row(25.0, shield=0.12), row(21.0, shield=0.12)]
    unsafe = [row(28.0, tip=25.0, mob=75.0), row(28.0, tip=0.0, mob=100.0), row(28.0, tip=0.0, mob=100.0)]

    ok, summary = promote_gate(better, champ)
    assert ok and summary["mean_gain"] > 3.0
    ok_bad, summary_bad = promote_gate(unsafe, champ)
    assert not ok_bad and any("tipped_pct" in r for r in summary_bad["reasons"])

    bad_return = [row(100., returned=75.) for _ in champ]
    ok, summary = promote_gate(bad_return, champ)
    assert not ok and "returned_pct" in summary["reasons"][0]
    assert composite_score(dict(better[0], coverage_pct=99, cave_pct=100)) == better[0]["composite"]
    with pytest.raises(ValueError, match="identical world seeds"):
        promote_gate([dict(better[0], seed=1)], [dict(champ[0], seed=2)])


def test_staying_out_of_the_cave_or_tipping_over_never_pays():
    def run(cave, surface, returned, tipped=0.0, terrain="hub-cave"):
        return composite_score(dict(terrain=terrain, delivered_cave_m2=cave, delivered_total_m2=cave + surface, returned_pct=returned, tipped_pct=tipped))

    assert run(0, 450, 100) < run(30, 0, 50)
    assert run(0, 450, 100) == 0
    # From 15 m2 of cave on, the ground outside and the way home count in full, and wherever there is no cave to drive into.
    full = 0.02 * 450 + 0.20 * 100
    assert run(15, 450, 100) == pytest.approx(0.12 * 15 + full)
    assert run(0, 450, 100, terrain="surface") == run(0, 450, 100, terrain="skylight-cave") == pytest.approx(full)
    tips = [run(30, 100, 50, t) for t in (0, 25, 50)]
    assert tips[0] > tips[1] > tips[2]


def test_mining_captures_approach_before_cave_failures():
    from roverluna.improve import _extract_hard_cases

    track = torch.zeros(120, 2, 12)
    track[:, :, 0] = torch.arange(120)[:, None] * .08
    track[:, :, 5] = 1  # driving
    track[:, :, 8] = 1  # underground
    track[:50, 0, 6] = track[:50, 0, 11] = 1  # frequent shield intervention while probing
    track[50, 0, 9] = 9  # no growth for nine seconds
    track[90:, 0, 7] = 1  # tipped
    track[60:, 1, 10] = 1  # still climbing at the deadline
    data = np.zeros((120, 2, 6))
    cases = _extract_hard_cases(list(track), data, .2, "hub-cave", 771, .6, 96)
    by_reason = {case["reason"]: case for case in cases}
    assert set(by_reason) == {"narrow_shield", "portal_stall", "tipped", "failed_climb"}
    assert by_reason["tipped"]["x"] == pytest.approx((90 - 25) * .08)
    assert all(c["under"] and c["seed"] == 771 and c["size"] == 96 for c in cases)


def test_improve_smoke_end_to_end(tmp_path):
    initial = tmp_path / "legacy.pt"
    save(Policy(), initial)
    out = tmp_path / "evolve"
    ledger = improve(
        out=out, init=initial,
        generations=1,
        max_steps_per_gen=24 * 16,  # 1 tiny PPO update for fast CI smoke test
        mine_worlds=1,
        gate_worlds=1,
        mission_seconds=35,
        envs=16,
        maps=2,
        kinds=("surface",),
        recurrent=True,
        tune_explorer_trials=1,
        energy_stress=True,
        world_size=48,
    )
    assert len(ledger) == 1
    assert (out / "champion.pt").exists()
    assert (out / "champion.onnx").exists()
    assert (out / "champion_explorer.json").exists()
    assert (out / "progress.md").exists()
    rows = [json.loads(line) for line in (out / "ledger.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    gen = out / "gen-000"
    candidate = load(gen / "train/policy.pt", "cpu")
    assert candidate.recurrent and candidate.frontier
    report = json.loads((gen / "gate.json").read_text())
    measured = report["candidate_rows"]
    assert measured[0]["composite"] == pytest.approx(composite_score(measured[0]))
    assert "coverage_pct" not in measured[0] and "cave_pct" not in measured[0]
    # This short rollout can recall at release. Even a tie must preserve
    # the incumbent, while a genuine win must install the new driver.
    promoted, summary = promote_gate(measured, report["champion_rows"])
    assert rows[0]["promoted"] == promoted and report["summary"] == summary
    expected = gen / "train/policy.pt" if promoted else initial
    assert (out / "champion.pt").read_bytes() == expected.read_bytes()
