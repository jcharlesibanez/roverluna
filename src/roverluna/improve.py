"""Continual self-improvement loop: mine mission failures, fine-tune, tune exploration, and gate promotion."""

from __future__ import annotations

import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from . import ppo
from .hardware import export_onnx
from .env import FRONTIER_KINDS, NAV_CAVE_KINDS, available_terrain
from .mapping import RES, ExplorerConfig
from .mission import EXPLORE, Mission, mission_world, yaw_of
from .movement import behavior, ratio

TRAIN_BASE = 10_000
MINE_BASE = 700_000
GATE_BASE = 990_000  # Disjoint from evaluate.py (970_000) and benchmark.py (980_000)
SCENARIOS = (("cave", 0.55), ("deep-cave", 0.65), ("hub-cave", 0.60), ("lola-cave", 0.65))

EXPLORER_BOUNDS = {
    "gain_w": (6.0, 28.0),
    "spread": (3.0, 9.0),
    "depth_w": (6.0, 24.0),
    "slip_w": (4.0, 40.0),
    "sun_w": (0.0, 12.0),
    "lookahead_min": (0.9, 1.8),
    "lookahead_max": (2.0, 3.4),
}


def composite_score(metrics):
    """Compare paired sorties in physical units using received maps and onboard telemetry."""
    def value(key):
        return float(metrics.get(key) or 0.)
    cave = value("delivered_cave_m2")
    surface = max(0., value("delivered_total_m2") - cave)
    terrain = str(metrics.get("terrain", ""))
    # A team that stays out of a cave it could drive into earns nothing for the ground outside or for being home early.
    # Wheels cannot get into a skylight cave, so there the surface is the mission.
    gate = min(1., cave / 15.) if "cave" in terrain and terrain != "skylight-cave" else 1.
    return (0.12 * cave + 0.02 * gate * surface + 0.35 * value("expansion_rate_m2_min")
            + 0.20 * gate * value("returned_pct") - 0.25 * value("stagnation_pct")
            - 0.40 * value("unproductive_pct") - 15.0 * value("shield_share")
            - 400.0 * value("wh_per_m2") - 0.35 * value("tipped_pct"))


def mapped_area(maps, now_s):
    """Union of onboard passable floor cells per level, counted once per team."""
    cost, _, near, _ = maps.survey(now_s=now_s)
    floor = (near & (cost < 40)).view(maps.B, 2, -1)
    return floor.any(0).sum(1).float() * RES**2


def world_specs(base_seed, count, scenarios=SCENARIOS):
    return [(scenarios[i % len(scenarios)][0], base_seed + i, scenarios[i % len(scenarios)][1]) for i in range(count)]


@torch.no_grad()
def eval_mission(policy, explorer, terrain, seed, difficulty, seconds, mine=False, n_roverlings=4, size=96,
                 body=None, design=None):
    """Run one full multi-scout mission and optionally harvest failure / high-friction hard cases."""
    torch.manual_seed(seed)
    terrain = available_terrain(terrain, size)
    world, start = mission_world(terrain, seed, difficulty, size=size, body=body)
    m = Mission([world], [start], policy, n_roverlings=n_roverlings, seed=seed, explorer=explorer,
                body=body, deadline_s=seconds, observe=False, design=design)
    dt = m.sim.control_dt
    steps = max(1, round(seconds / dt))
    trace, mine_log = [], []
    prev_sweeps = torch.zeros(m.K, device=m.dev)
    local_leader_ticks = probe_ticks = leader_changes = 0
    underground_leader_ticks = local_handoffs = 0
    peak_cave_distance = torch.zeros_like(m.home_dist_m)
    peak_cave_travel = torch.zeros_like(m.home_dist_m)
    previous_pos = previous_leaders = None
    for _ in range(steps):
        m.step()
        frame = m.frame
        pos, yaw = frame.position[0, 1:], frame.yaw[0, 1:]
        trace.append(torch.column_stack((pos[:, :2], yaw, m.known_floor_cells,
                                         m.driving, m.sim.motor_energy[0, 1:])))
        local_leader_ticks += (m.is_leader & m.driving).sum()
        probe_ticks += (m.probing & m.driving).sum()
        if m.V is not None:
            below = (m.map.level(pos) == 1) & m.driving
            underground_leader_ticks += (below & m.is_leader).sum()
            peak_cave_distance = torch.maximum(peak_cave_distance, m.home_dist_m * below)
            if previous_pos is not None:
                peak_cave_travel += (pos[:, :2] - previous_pos).norm(dim=1) * below
                changed = (m.leader_of != previous_leaders) & below & (m.leader_of >= 0)
                leader_changes += changed.sum()
                local_handoffs += (changed & (m.leader_of > 0)).sum()
            previous_pos, previous_leaders = pos[:, :2], m.leader_of
        if mine:
            touched = m.sweeps > prev_sweeps
            prev_sweeps = m.sweeps.clone()
            under = m.map.level(pos)
            mine_log.append(torch.column_stack((pos[:, :2], yaw, m.way, m.driving, touched, m.tipped,
                                                under, m.no_expand_s, m.homing, m.probing)))
        if (m.finished | m.lost).all():
            break
    m._radio()
    data = torch.stack(trace).cpu().numpy().astype(float)
    delivered = mapped_area(m.received, m.t * dt)
    mapped = mapped_area(m.map, m.t * dt)
    area = float(delivered.sum())
    active_ticks = float(data[:, :, 4].sum())
    bad_ticks = sum(np.count_nonzero(behavior(data[:, i], dt) != "") for i in range(m.K))
    # A planner retry clears pin_t. Measure persistent immobility independently
    # over the final 15 seconds, excluding parked, charging and relaying scouts.
    window = round(15 / dt)
    recent = data[-window:]
    stalled = (len(recent) == window) & recent[:, :, 4].all(0)
    stalled &= np.linalg.norm(recent[:, :, :2] - recent[-1:, :, :2], axis=2).max(0) < .4
    mobile = ~m.lost & ~torch.as_tensor(stalled, device=m.dev) & (m.phase[0] == EXPLORE)
    motor_wh = float(data[:, :, 5].sum() / 3600)
    drove = max(float(data[:, :, 4].sum()) * dt, dt)
    share = lambda seconds: float(seconds.sum()) / drove if getattr(policy, "blend", False) else None
    distance = float(np.linalg.norm(np.diff(data[:, :, :2], axis=0), axis=2).sum())
    exploring = float(m.exploring_active_s.sum())
    returned = m.at_berth & ~m.lost & (m.phase[0] == EXPLORE)
    narrows = [e["measurements"]["span_m"] for e in m.notes.events if e["label"] == "Narrow passage"]
    metrics = {
        "terrain": terrain, "seed": int(seed), "difficulty": float(difficulty),
        "delivered_cave_m2": float(delivered[1]), "delivered_total_m2": area,
        "team_mapped_cave_m2": float(mapped[1]),
        "expansion_rate_m2_min": float(mapped[1]) / max(exploring / m.K / 60, 0.25),
        "stagnation_pct": 100 * float(m.stagnant_s.sum()) / max(exploring, 1.),
        "returned_pct": 100 * float(returned.float().mean()),
        "finished_pct": 100 * float(m.finished.float().mean()),
        "mobile_pct": 100 * float(mobile.float().mean()),
        "tipped_pct": 100 * float(m.tipped.float().mean()),
        "unproductive_pct": 100 * bad_ticks / max(active_ticks, 1.),
        "wh_per_m2": float(ratio(motor_wh, area) or 0.),
        "m2_per_m": float(ratio(area, distance) or 0.),
        "shield_share": float(m.sweeps.sum()) / max(active_ticks, 1.),
        "mean_alpha": share(m.alpha_s), "rough_share": share(m.rough_s), "cruise_share": share(m.cruise_s),
        "local_leader_s": float(local_leader_ticks) * dt, "probing_s": float(probe_ticks) * dt,
        "local_leader_below_s": float(underground_leader_ticks) * dt,
        "handoffs_to_local_below": int(local_handoffs), "radio_m": m.design.radio_m,
        "leader_changes_below": int(leader_changes), "max_cave_home_distance_m": float(peak_cave_distance.max()),
        "cave_travel_m": float(peak_cave_travel.sum()),
        "narrow_passages": len(narrows), "narrowest_report_m": min(narrows, default=None),
        "notes_received": sum(note.get("received_s") is not None for note in m.notes.events),
        "notes": len(m.notes.events), "seconds": m.t * dt,
    }
    metrics["composite"] = composite_score(metrics)
    mined = _extract_hard_cases(mine_log, data, dt, terrain, seed, difficulty, world.size) if mine else []
    return metrics, mined


def _eval_job(job):
    checkpoint, explorer, spec, options = job
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return eval_mission(ppo.load(checkpoint, device), explorer, *spec, **options)


def eval_missions(checkpoint, explorer, specs, seconds, workers=1, done=None, **options):
    """Run one mission per world in `specs`, several at a time in separate processes. Results are in the order of `specs`.

    `done(index, metrics)` is called as each mission ends. The processes only live for this call, so that they do not hold
    GPU memory while a policy trains.
    """
    jobs = [(str(checkpoint), explorer, spec, dict(options, seconds=seconds)) for spec in specs]
    results = [None] * len(jobs)

    def finish(i, result):
        results[i] = result
        if done:
            done(i, result[0])

    if min(workers, len(jobs)) <= 1:
        for i, job in enumerate(jobs):
            finish(i, _eval_job(job))
        return results
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(_eval_job, job): i for i, job in enumerate(jobs)}
        for future in as_completed(pending):
            finish(pending[future], future.result())
    return results


def _extract_hard_cases(mine_log, data, dt, terrain, seed, difficulty, size):
    """Harvest spawn poses just before tip-overs, behavioral stalls/oscillations, or dense shield overrides."""
    if not mine_log:
        return []
    log = torch.stack(mine_log).cpu().numpy()  # T, K, logged onboard values
    T, K, _ = log.shape
    cases = []
    back = max(1, round(5.0 / dt))
    win = max(1, round(10.0 / dt))

    def add_case(idx, scout, reason):
        row = log[idx, scout]
        x, y, yaw, gx, gy = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
        if not np.isfinite(row).all():
            return
        if np.hypot(gx - x, gy - y) < 0.6:
            gx, gy = x + 1.5 * np.cos(yaw), y + 1.5 * np.sin(yaw)
        cases.append({
            "terrain": terrain, "seed": int(seed), "difficulty": float(difficulty),
            "x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 3),
            "goal_x": round(gx, 3), "goal_y": round(gy, 3),
            "under": bool(row[8] > 0.5), "reason": reason, "size": size,
        })

    for s in range(K):
        # 1. Tip-over: capture pose ~5 s before flipping.
        tipped_t = np.flatnonzero(log[:, s, 7] > 0.5)
        if len(tipped_t):
            add_case(max(0, int(tipped_t[0]) - back), s, "tipped")

        stalls = np.flatnonzero(log[:, s, 9] > 8.)
        if len(stalls):
            add_case(max(0, int(stalls[0]) - back), s, "portal_stall")
        climbing = np.flatnonzero((log[:, s, 10] > 0) & (log[:, s, 8] > 0) & (log[:, s, 5] > 0))
        if len(climbing) and log[-1, s, 10] and log[-1, s, 5]:
            add_case(max(0, int(climbing[-1]) - back), s, "failed_climb")

        # 2. Movement incidents (oscillation, circling, stall).
        labels = behavior(data[:, s], dt)
        bad = labels != ""
        starts = np.flatnonzero(np.diff(np.r_[False, bad].astype(int)) == 1)
        for st in starts[:2]:
            add_case(max(0, int(st)), s, str(labels[st]))

        # 3. High shield override patch (> 40% over 10 s active window).
        act = log[:, s, 5] > 0.5
        touched = log[:, s, 6]
        if T > win:
            for t in range(0, T - win, win):
                if act[t : t + win].mean() > 0.8 and touched[t : t + win].mean() > 0.40:
                    add_case(t, s, "narrow_shield" if log[t:t+win, s, 11].any() else "shield")
                    break
    return cases


def summarize(rows):
    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "worlds": len(rows),
        "delivered_cave_m2": avg("delivered_cave_m2"),
        "delivered_total_m2": avg("delivered_total_m2"),
        "expansion_rate_m2_min": avg("expansion_rate_m2_min"),
        "returned_pct": avg("returned_pct"),
        "stagnation_pct": avg("stagnation_pct"),
        "mobile_pct": avg("mobile_pct"),
        "tipped_pct": avg("tipped_pct"),
        "unproductive_pct": avg("unproductive_pct"),
        "shield_share": avg("shield_share"),
        "wh_per_m2": avg("wh_per_m2"),
        "mean_alpha": avg("mean_alpha"),
        "rough_share": avg("rough_share"),
        "cruise_share": avg("cruise_share"),
        "composite": avg("composite"),
    }


def promote_gate(cand_rows, champ_rows, min_gain=0.25):
    """Decide whether candidate strictly improves over champion without safety regressions."""
    if not cand_rows or len(cand_rows) != len(champ_rows):
        raise ValueError("Promotion requires paired candidate and champion worlds")
    for candidate, champion in zip(cand_rows, champ_rows):
        if any(candidate.get(key) != champion.get(key) for key in ("terrain", "seed", "difficulty")):
            raise ValueError("Candidate and champion must run identical world seeds")
    cand_s, champ_s = summarize(cand_rows), summarize(champ_rows)
    deltas = np.array([c["composite"] - b["composite"] for c, b in zip(cand_rows, champ_rows)], dtype=float)
    mean_gain = float(deltas.mean()) if len(deltas) else 0.0
    win_rate = float((deltas > 0).mean()) if len(deltas) else 0.0
    safe_tip = (cand_s["tipped_pct"] or 0.0) <= (champ_s["tipped_pct"] or 0.0) + 0.5
    safe_mob = (cand_s["mobile_pct"] or 0.0) >= (champ_s["mobile_pct"] or 0.0) - 1.0

    safe_return = (cand_s["returned_pct"] or 0.) >= (champ_s["returned_pct"] or 0.) - 2.
    # Paired confidence check on larger suites to avoid promoting noise.
    stat_ok = win_rate >= 0.5
    if len(deltas) >= 6:
        from scipy.stats import t as student_t
        se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas))) if np.std(deltas, ddof=1) > 0 else 0.0
        lower90 = mean_gain - float(student_t.ppf(0.95, len(deltas) - 1)) * se
        stat_ok = (lower90 > 0.0) or (win_rate >= 0.6)

    reasons = []
    if not safe_tip:
        reasons.append(f"tipped_pct regressed ({champ_s['tipped_pct']:.1f}% -> {cand_s['tipped_pct']:.1f}%)")
    if not safe_mob:
        reasons.append(f"mobile_pct regressed ({champ_s['mobile_pct']:.1f}% -> {cand_s['mobile_pct']:.1f}%)")
    if not safe_return:
        reasons.append(f"returned_pct regressed ({champ_s['returned_pct']:.1f}% -> {cand_s['returned_pct']:.1f}%)")
    if mean_gain <= min_gain:
        reasons.append(f"composite gain {mean_gain:+.2f} <= threshold {min_gain:.2f}")
    if not stat_ok:
        reasons.append(f"paired consistency too weak (win_rate={win_rate:.2f})")

    promoted = safe_tip and safe_mob and safe_return and (mean_gain > min_gain) and stat_ok
    return promoted, {
        "promoted": promoted,
        "safe_tip": safe_tip, "safe_mob": safe_mob, "safe_return": safe_return,
        "mean_gain": round(mean_gain, 3),
        "win_rate": round(win_rate, 3),
        "reasons": reasons or ["improved composite score with non-regressing safety"],
        "candidate": cand_s,
        "champion": champ_s,
    }


def _perturb_explorer(base: ExplorerConfig, rng: np.random.Generator, scale=0.22):
    d = base.to_dict()
    for k, (lo, hi) in EXPLORER_BOUNDS.items():
        factor = float(np.exp(rng.normal(0.0, scale)))
        if k == "sun_w" and d[k] == 0.0:
            d[k] = float(np.clip(rng.uniform(0.0, 6.0), lo, hi))
        else:
            d[k] = float(np.clip(d[k] * factor, lo, hi))
    if d["lookahead_min"] > d["lookahead_max"] - 0.3:
        d["lookahead_min"] = max(EXPLORER_BOUNDS["lookahead_min"][0], d["lookahead_max"] - 0.4)
    return ExplorerConfig.from_dict(d)


def tune_explorer(checkpoint, base_explorer, specs, seconds, seed=0, trials=4, size=96, body=None, workers=1):
    """Search for improved multi-scout ExplorerConfig parameters on paired mining worlds, `workers` missions at a time."""
    rng = np.random.default_rng(seed)
    eval_specs = specs[: min(len(specs), 3)]
    best_cfg = base_explorer
    def score(config):
        return float(np.mean([m["composite"] for m, _ in eval_missions(checkpoint, config, eval_specs, seconds, workers, size=size, body=body)]))

    best_score = score(best_cfg)
    for _ in range(trials):
        cand = _perturb_explorer(best_cfg, rng)
        cand_score = score(cand)
        if cand_score > best_score + 0.15:
            best_cfg, best_score = cand, cand_score
    return best_cfg, best_score


def _atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def _write_progress(out: Path, ledger: list[dict]):
    lines = [
        "# Continual Self-Improvement Progress",
        "",
        "|Gen|Promoted|Composite Δ|Cave m² delivered|m²/min|Returned %|Stagnant %|Mobile %|Tipped %|Unproductive %|Shield Share|Wh/m²|Mined Cases|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in ledger:
        s = row["gate"]["candidate"]
        def metric(key):
            value = s.get(key)
            return "—" if value is None else f"{value:.1f}"
        lines.append(
            f"|{row['generation']}|{'yes' if row['promoted'] else 'no'}|{row['gate']['mean_gain']:+.2f}"
            f"|{metric('delivered_cave_m2')}|{metric('expansion_rate_m2_min')}|{metric('returned_pct')}|{metric('stagnation_pct')}"
            f"|{s['mobile_pct']:.1f}|{s['tipped_pct']:.1f}"
            f"|{s['unproductive_pct']:.1f}|{s['shield_share']:.3f}|{s['wh_per_m2']:.5f}|{row['mined_cases']}|"
        )
    (out / "progress.md").write_text("\n".join(lines) + "\n")


def improve(
    out="runs/improve",
    init=None,
    generations=5,
    minutes_per_gen=8.0,
    max_steps_per_gen=None,
    mine_worlds=6,
    gate_worlds=9,
    mission_seconds=240,
    envs=None,
    maps=48,
    kinds=None,
    recurrent=True,
    tune_explorer_trials=4,
    energy_stress=False,
    min_gain=0.25,
    publish=False,
    publish_dir=None,
    world_size=96,
    candidate_init=None,
    body=None,
    task="frontier",
    residual=False,
    workers=1,
):
    """Run generational failure mining, fine-tuning, explorer tuning, and gated champion promotion.

    `task` is what candidates train on: "frontier" with a few mapped environments, or "nav" with thousands of fast ones.
    With `residual`, candidates are the frozen navigation driver plus a GRU correction. `workers` missions run at a time.
    """
    from .bodies import resolve_body

    b = resolve_body(body)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if task not in ("nav", "frontier") or (residual and task != "nav"):
        raise ValueError("Improve trains on 'frontier' or 'nav', and a residual policy only on 'nav'")
    nav = task == "nav"
    kinds = kinds or (NAV_CAVE_KINDS if nav else FRONTIER_KINDS)
    envs = envs or (2048 if nav else 24)
    # Large nav batches give a steady gradient, so they can take bigger and more steps than two dozen frontier sorties.
    schedule = dict(lr=1e-4, target_kl=0.008, batches=8, epochs=4) if nav else dict(lr=5e-5, target_kl=0.004, batches=1, epochs=2)

    champ_pt = out / "champion.pt"
    champ_onnx = out / "champion.onnx"
    champ_exp_path = out / "champion_explorer.json"
    bank_path = out / "hard_bank.json"
    ledger_path = out / "ledger.jsonl"

    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()] if ledger_path.exists() else []
    start_gen = (ledger[-1]["generation"] + 1) if ledger else 0
    hard_bank = json.loads(bank_path.read_text()) if bank_path.exists() else []
    champ_explorer = ExplorerConfig.from_dict(json.loads(champ_exp_path.read_text())) if champ_exp_path.exists() else ExplorerConfig.published()

    if not champ_pt.exists():
        if init and Path(init).exists():
            _atomic_copy(Path(init), champ_pt)
        else:
            if residual:
                raise ValueError("A residual run needs an initial navigation policy")
            ppo.save(ppo.Policy(frontier=not nav, recurrent=recurrent), champ_pt, bootstrap=True)
        _atomic_json(champ_exp_path, champ_explorer.to_dict())
        export_onnx(ppo.load(champ_pt, "cpu"), champ_onnx)

    gate_specs = world_specs(GATE_BASE, gate_worlds)
    def evaluate_gate(checkpoint, explorer, destination):
        rows = [None] * len(gate_specs)

        def done(i, result):
            rows[i] = result
            _atomic_json(destination, [row for row in rows if row])
            print(f"{result['terrain']} seed {result['seed']}  {result['delivered_cave_m2']:.1f} m² delivered  "
                  f"{result['returned_pct']:.0f}% returned  score {result['composite']:.2f}", flush=True)

        eval_missions(checkpoint, explorer, gate_specs, mission_seconds, workers, done, size=world_size, body=b)
        return rows

    champ_gate_rows = evaluate_gate(champ_pt, champ_explorer, out / "baseline.json")
    print("Champion gate baseline:", json.dumps(summarize(champ_gate_rows)), flush=True)

    train_from = candidate_init or champ_pt
    for gen in range(start_gen, start_gen + generations):
        gen_dir = out / f"gen-{gen:03d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Generation {gen} ({b.name}) ===", flush=True)

        # 1. Mine hard failure & friction cases on fresh mining worlds.
        mine_specs = world_specs(MINE_BASE + gen * 100, mine_worlds)
        fresh_cases, mining = [], []
        # A residual candidate is mined for its own failures, as only its correction can learn from them.
        miner = train_from if residual else champ_pt
        for metrics, cases in eval_missions(miner, champ_explorer, mine_specs, mission_seconds, workers, mine=True, size=world_size, body=b):
            fresh_cases.extend(cases)
            mining.append(metrics)
        _atomic_json(gen_dir / "mining.json", mining)
        hard_bank = (hard_bank + fresh_cases)[-96:]
        _atomic_json(gen_dir / "mined_cases.json", fresh_cases)
        _atomic_json(bank_path, hard_bank)
        print(f"Mined {len(fresh_cases)} new hard cases (bank={len(hard_bank)})", flush=True)

        # 2. Fine-tune policy with fresh procedural maps + mined hard bank + mission realism.
        train_dir = gen_dir / "train"
        ppo.train(
            train_dir,
            kinds=list(kinds),
            task=task,
            residual=residual,
            world_size=world_size,
            minutes=minutes_per_gen,
            max_steps=max_steps_per_gen,
            nenv=envs,
            n_maps=maps,
            seed=gen,
            map_seed=TRAIN_BASE + gen * 1000,
            init=train_from,
            start_level=1.0 if candidate_init or gen > 0 else 0.5,
            shielded=1.0,
            **schedule,
            recurrent=recurrent or residual,
            waypoint_mix=0.5,
            shield_penalty=0.08,
            energy_stress=energy_stress,
            hard_bank=[case for case in hard_bank if case.get("size", world_size) == world_size],
            hard_share=0.35 if hard_bank else 0.0,
            body=b,
        )
        torch.cuda.empty_cache()  # the missions run in other processes
        cand_pt = train_dir / "policy.pt"

        # 3. Optionally tune ExplorerConfig for this candidate driver on mining worlds.
        if tune_explorer_trials > 0:
            cand_explorer, _ = tune_explorer(
                cand_pt, champ_explorer, mine_specs, mission_seconds,
                seed=gen + 101, trials=tune_explorer_trials, size=world_size, body=b, workers=workers,
            )
        else:
            cand_explorer = champ_explorer
        _atomic_json(gen_dir / "explorer.json", cand_explorer.to_dict())

        # 4. Evaluate on strictly held-out paired promotion gate.
        cand_gate_rows = evaluate_gate(cand_pt, cand_explorer, gen_dir / "candidate.json")
        promoted, gate_summary = promote_gate(cand_gate_rows, champ_gate_rows, min_gain=min_gain)
        _atomic_json(gen_dir / "gate.json", {"summary": gate_summary, "candidate_rows": cand_gate_rows, "champion_rows": champ_gate_rows})

        entry = {
            "generation": gen,
            "promoted": promoted,
            "mined_cases": len(fresh_cases),
            "bank_size": len(hard_bank),
            "explorer": cand_explorer.to_dict(),
            "gate": gate_summary,
        }
        ledger.append(entry)
        with ledger_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        _write_progress(out, ledger)
        print("Gate result:", json.dumps(gate_summary), flush=True)

        # 5. Atomically promote new champion (+ ONNX export, optional publish).
        if promoted:
            _atomic_copy(cand_pt, champ_pt)
            _atomic_json(champ_exp_path, cand_explorer.to_dict())
            export_onnx(ppo.load(champ_pt, "cpu"), champ_onnx)
            champ_explorer = cand_explorer
            champ_gate_rows = cand_gate_rows
            if publish:
                pub = Path(publish_dir) if publish_dir else Path(__file__).resolve().parents[2] / "policies"
                _atomic_copy(champ_pt, pub / "nav.pt")
                _atomic_copy(champ_onnx, pub / "nav.onnx")
                _atomic_json(pub / "explorer.json", champ_explorer.to_dict())
        # A rejected correction still knows more than none, so the next generation goes on from it.
        train_from = cand_pt if residual and not promoted else champ_pt

    return ledger


def run(a):
    improve(
        out=a.out,
        init=a.init,
        generations=a.generations,
        minutes_per_gen=a.minutes_per_gen,
        mine_worlds=a.mine_worlds,
        gate_worlds=a.gate_worlds,
        mission_seconds=a.mission_seconds,
        envs=a.envs,
        maps=a.maps,
        kinds=a.terrain,
        world_size=a.world_size,
        candidate_init=a.candidate_init,
        recurrent=not a.feedforward,
        tune_explorer_trials=0 if a.skip_explorer else a.explorer_trials,
        energy_stress=a.energy_stress,
        min_gain=a.min_gain,
        publish=a.publish,
        body=getattr(a, "body", None),
        task=a.task,
        residual=a.residual,
        workers=a.workers,
        max_steps_per_gen=a.steps_per_gen,
    )
