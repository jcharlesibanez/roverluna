"""Score drivers on maps they have never seen: a learned policy against a classical planner."""

from __future__ import annotations

import json
from collections import defaultdict

import torch

from .env import RoverlingEnv, make_maps
from .mapping import LidarMap, Navigator, extract_local_sketch, pursue, straight_path, terrain_caution_alpha
from .safety import SafetyShield
from .sensors import MAX_V, MAX_W, frontier_features, goal_vector

EVAL_SEED = 970_000  # training maps start at 10_000. Seeds 900_000 and 950_000 were used for tuning


def episode_scores(env, driver, on_reset, seconds):
    """Run every environment through one fixed-length trial of repeated goals."""
    env.auto_reset = False
    env.max_steps = 10**9
    n = env.nenv
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    res = defaultdict(lambda: torch.zeros(n, device=env.device))
    env.reset()
    obs = env.observe()
    on_reset(torch.arange(n, device=env.device))
    for t in range(int(seconds / env.sim.control_dt)):
        cmd, touched = driver(obs, t)
        before = env.sim.pose()[0][:, 0].clone()
        obs, _, _, info = env.drive(cmd)
        res["distance"] += (env.sim.pose()[0][:, 0] - before).norm(dim=1).nan_to_num() * alive
        res["energy_wh"] += env.sim.motor_energy[:, 0] / 3600 * alive
        res["shield"] += touched.float() * alive
        res["goals"] += info["reached"] * alive
        for k in ("tipped", "stuck", "out", "dead", "broken"):
            res[k] += info[k] * alive
        res["time"] += env.sim.control_dt * alive
        ended = info["terminated"] & alive
        alive = alive & ~info["terminated"]
        if ended.any():
            # Park what has finished on a safe pose, so it cannot disturb the batch.
            idx = torch.nonzero(~alive)[:, 0]
            env.reset(idx)
            on_reset(idx)
    return {k: v.sum().item() for k, v in res.items()} | {"roverlings": n}


def make_driver(name, env, policy=None, shield=True):
    """name: 'policy', 'planner' (lidar map, route planning, pure pursuit) or 'straight' (no perception)."""
    dev, n = env.device, env.nenv
    guard = SafetyShield((n,), env.onboard.dirs, env.onboard.mount[0], env.sim.control_dt, dev, gravity=env.body.gravity_m_s2)
    lmap = LidarMap(n, env.size, dev) if name == "planner" or getattr(policy, "frontier", False) else None
    nav = Navigator(lmap) if lmap else None
    scale = torch.tensor([MAX_V, MAX_W], device=dev)
    alpha = torch.zeros(n, device=dev)

    def reset(idx):
        guard.reset(idx)
        alpha[idx] = 0
        if lmap:
            lmap.reset(idx)
        if policy is not None and hasattr(policy, "reset_state"):
            if len(idx) == n:
                policy.reset_state()
            else:
                policy.reset_state(idx)

    @torch.no_grad()
    def drive(obs, t):
        f, goal = env.frame, env.goal[:, :2]
        if name == "policy":
            if getattr(policy, "frontier", False):
                lmap.update(f, env.onboard.dirs, env.onboard.mount[0])
                sketch = extract_local_sketch(lmap, f.position, f.yaw, 0, exploring_mode=False)
                path = straight_path(lmap, f.position[:, :2], goal)
                alpha[:], ceiling = terrain_caution_alpha(f, 1.0, lmap.cost()[0], path, alpha)
                obs = frontier_features(f, goal, env.last_action, env.onboard.dirs, env.onboard.mount[0], sketch, False, alpha)
            cmd = policy(obs) * scale
            if getattr(policy, "frontier", False):
                vmax = ceiling * MAX_V
                cmd[:, 0] = cmd[:, 0].clamp(-vmax, vmax)
        elif name == "planner":
            lmap.update(f, env.onboard.dirs, env.onboard.mount[0])
            if t % 10 == 0:
                nav.plan(goal)
            cmd = nav.drive(f, goal)
        else:
            cmd = pursue(goal_vector(f, goal))
        if not shield:
            return cmd, torch.zeros(n, dtype=torch.bool, device=dev)
        return guard(cmd, f)

    return drive, reset


def compare(policy, kinds=("surface", "cave", "lola"), n=256, maps=12, seconds=120, dmin=0.4, drivers=None, body=None):
    """Return a list of result rows: one per terrain kind and driver, on the same maps and starting points."""
    rows = []
    drivers = drivers or [("policy", True), ("policy", False), ("planner", True), ("straight", True)]
    for kind in kinds:
        worlds, diff = make_maps([kind], maps, EVAL_SEED, dmin, 1.0, body=body)
        for name, shield in drivers:
            if name == "policy" and policy is None:
                continue
            env = RoverlingEnv(worlds, diff, n, "nav", seed=7, body=body)
            drive, reset = make_driver(name, env, policy, shield)
            r = episode_scores(env, drive, reset, seconds)
            tries = r["goals"] + r["tipped"] + r["stuck"] + r["out"] + r["dead"] + r["broken"]
            rows.append(dict(terrain=kind, driver=name + ("+shield" if shield else ""), goals=int(r["goals"]), success=round(r["goals"] / max(tries, 1), 4),
                             goals_per_min=round(r["goals"] / max(r["time"] / 60, 1e-6), 2), tipped=int(r["tipped"]), stuck=int(r["stuck"]), out=int(r["out"]),
                             dead=int(r["dead"]), broken=int(r["broken"]), wh_per_km=round(1000 * r["energy_wh"] / max(r["distance"], 1e-6), 1),
                             shield_share=round(r["shield"] / max(r["time"] / env.sim.control_dt, 1), 3)))
            print(json.dumps(rows[-1]), flush=True)
            del env
    return rows


def compare_explore(explorer, nav, kinds=("surface", "cave"), n=48, maps=6, seconds=100, dmin=0.3, body=None):
    """Ground seen by a lone roverling: the end-to-end exploration policy, against frontier planning with the nav policy."""
    from .mapping import choose_frontiers, descend, lookahead, travel_cost
    from .sensors import features

    rows, scale = [], None
    for kind in kinds:
        worlds, diff = make_maps([kind], maps, EVAL_SEED + 500, dmin, 0.8, body=body)
        for name in ("learned", "frontier"):
            env = RoverlingEnv(worlds, diff, n, "explore", seed=11, episode_s=1e6, auto_reset=False, shielded=1.0, body=body)
            dev = env.device
            scale = torch.tensor([MAX_V, MAX_W], device=dev)
            obs, alive = env.reset(), torch.ones(n, dtype=torch.bool, device=dev)
            area, fails, lmap, way = torch.zeros(n, device=dev), 0, LidarMap(n, env.size, dev), None
            caution = torch.zeros(n, device=dev)
            with torch.no_grad():
                for t in range(int(seconds / env.sim.control_dt)):
                    if name == "learned":
                        a = explorer(obs)
                    else:
                        f = env.frame
                        lmap.update(f, env.onboard.dirs, env.onboard.mount[0])
                        start = lmap.cell(f.position[:, :2])
                        if t % 15 == 0:
                            target, _, _ = choose_frontiers(lmap, f.position[:, :2], torch.arange(n))
                            cost, _, near = lmap.cost()
                            seeds = torch.zeros_like(near)
                            c = lmap.cell(target)
                            seeds[torch.arange(n, device=dev), c[:, 1], c[:, 0]] = True
                            V = travel_cost(torch.where(near, cost, 6.0), seeds, 240)
                        path = descend(V, start, 10)
                        way = lookahead(path, 2.2)
                        x = features(f, way, env.last_action, env.onboard.dirs, env.onboard.mount[0])
                        if getattr(nav, "frontier", False):
                            sketch = extract_local_sketch(lmap, f.position, f.yaw, 0)
                            caution, _ = terrain_caution_alpha(f, 1.0, lmap.cost()[0], path, caution)
                            x = frontier_features(f, way, env.last_action, env.onboard.dirs, env.onboard.mount[0], sketch, True, caution)
                        a = nav(torch.nan_to_num(x).clamp(-5, 5))
                    obs, _, _, info = env.step(a * alive[:, None])
                    area = torch.where(alive, info["area"], area)
                    fails += int((info["terminated"] & alive).sum())
                    alive &= ~info["terminated"]
            rows.append(dict(terrain=kind, explorer=name, mean_area_m2=round(float(area.mean()), 1), failed=fails, roverlings=n))
            print(json.dumps(rows[-1]), flush=True)
            del env
    return rows
