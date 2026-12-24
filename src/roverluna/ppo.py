"""The policy network and a compact PPO trainer."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

from .env import CROP, N_EXPLORE, RoverlingEnv, make_maps
from .sensors import ELEV, N_AZ, N_BEAMS, N_FEATURES, N_PROPRIO

FAILS = ("tipped", "stuck", "out", "dead", "broken")


class RingConv(nn.Module):
    """1D convolution around the lidar ring, so the seam behind the roverling is not an edge."""

    def __init__(self, a, b, k, stride):
        super().__init__()
        self.pad, self.conv = k // 2, nn.Conv1d(a, b, k, stride)

    def forward(self, x):
        return self.conv(torch.cat([x[..., -self.pad:], x, x[..., : self.pad]], -1))


class Policy(nn.Module):
    def __init__(self, explore=False, hidden=256, recurrent=False):
        super().__init__()
        self.explore = explore
        self.hidden = hidden
        self.recurrent = recurrent
        ch = 2 * len(ELEV)
        enc = lambda: nn.Sequential(RingConv(ch, 48, 5, 1), nn.ELU(), RingConv(48, 48, 5, 2), nn.ELU(), RingConv(48, 32, 3, 2), nn.ELU(), nn.Flatten())
        crop = lambda: nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ELU(), nn.Conv2d(16, 24, 3, 2, 1), nn.ELU(), nn.Flatten())
        n = 32 * (N_AZ // 4) + N_PROPRIO + (24 * (CROP // 4) ** 2 if explore else 0)
        self.enc_a, self.enc_c = enc(), enc()
        self.map_a, self.map_c = (crop(), crop()) if explore else (None, None)
        if recurrent:
            self.gru_a, self.gru_c = nn.GRUCell(n, hidden), nn.GRUCell(n, hidden)
            head = lambda out: nn.Sequential(nn.ELU(), nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, out))
            self.actor, self.critic = head(2), head(1)
        else:
            self.gru_a = self.gru_c = None
            mlp = lambda out: nn.Sequential(nn.Linear(n, hidden), nn.ELU(), nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, out))
            self.actor, self.critic = mlp(2), mlp(1)
        self.log_std = nn.Parameter(torch.full((2,), -0.6))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self._state = None

    def reset_state(self, mask=None):
        """Reset internal recurrent state for all envs (mask=None), a boolean mask, or integer indices."""
        if not self.recurrent or self._state is None:
            return
        if mask is None:
            self._state = None
            return
        if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool:
            if mask.shape[0] == self._state.shape[0]:
                self._state = self._state.masked_fill(mask[:, None], 0.0)
        else:
            self._state[mask] = 0.0

    def init_state(self, batch, device=None, dtype=torch.float32):
        dev = device or next(self.parameters()).device
        return torch.zeros(batch, self.hidden, device=dev, dtype=dtype)

    def _embed(self, x, enc, crop):
        lidar = x[:, : 2 * N_BEAMS].reshape(x.shape[0], 2 * len(ELEV), N_AZ)
        parts = [enc(lidar), x[:, 2 * N_BEAMS : N_FEATURES]]
        if crop is not None:
            parts.append(crop(x[:, N_FEATURES : N_FEATURES + N_EXPLORE].reshape(x.shape[0], 1, CROP, CROP)))
        return torch.cat(parts, 1)

    def step(self, x, state):
        """Stateless recurrent step for ONNX export and explicit state management."""
        h = self.gru_a(self._embed(x, self.enc_a, self.map_a), state)
        return self.actor(h).clamp(-1, 1), h

    def forward(self, x, state=None):
        """The deterministic action in [-1, 1]. This is what gets exported."""
        if not self.recurrent:
            return self.actor(self._embed(x, self.enc_a, self.map_a)).clamp(-1, 1)
        if state is not None:
            return self.step(x, state)
        if self._state is None or self._state.shape[0] != x.shape[0] or self._state.device != x.device:
            self._state = self.init_state(x.shape[0], x.device, x.dtype)
        action, self._state = self.step(x, self._state.detach())
        return action

    def dist_step(self, x, h_a):
        h = self.gru_a(self._embed(x, self.enc_a, self.map_a), h_a)
        mean = self.actor(h)
        return torch.distributions.Normal(mean, self.log_std.clamp(-2.5, 0.0).exp().expand_as(mean), validate_args=False), h

    def value_step(self, x, h_c):
        h = self.gru_c(self._embed(x, self.enc_c, self.map_c), h_c)
        return self.critic(h)[:, 0], h

    def dist(self, x):
        if self.recurrent:
            return self.dist_step(x, self.init_state(x.shape[0], x.device, x.dtype))[0]
        mean = self.actor(self._embed(x, self.enc_a, self.map_a))
        return torch.distributions.Normal(mean, self.log_std.clamp(-2.5, 0.0).exp().expand_as(mean), validate_args=False)

    def value(self, x):
        if self.recurrent:
            return self.value_step(x, self.init_state(x.shape[0], x.device, x.dtype))[0]
        return self.critic(self._embed(x, self.enc_c, self.map_c))[:, 0]


def save(policy, path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(state=policy.state_dict(), explore=policy.explore, recurrent=getattr(policy, "recurrent", False),
             hidden=getattr(policy, "hidden", 256), meta=meta),
        path,
    )


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    p = Policy(ck["explore"], hidden=ck.get("hidden", 256), recurrent=ck.get("recurrent", False)).to(device)
    p.load_state_dict(ck["state"])
    return p.eval()


def _init_policy(init, task, recurrent, dev):
    if not init:
        return Policy(task == "explore", recurrent=recurrent).to(dev)
    loaded = load(init, dev).train()
    if bool(recurrent) == bool(loaded.recurrent):
        return loaded
    # Warm-start a recurrent policy from a feedforward checkpoint's lidar encoders.
    pi = Policy(loaded.explore, hidden=loaded.hidden, recurrent=recurrent).to(dev)
    pi.enc_a.load_state_dict(loaded.enc_a.state_dict())
    pi.enc_c.load_state_dict(loaded.enc_c.state_dict())
    if pi.map_a is not None and loaded.map_a is not None:
        pi.map_a.load_state_dict(loaded.map_a.state_dict())
        pi.map_c.load_state_dict(loaded.map_c.state_dict())
    return pi


def train(out, kinds=("surface", "cave", "surface", "lola"), task="nav", minutes=10.0, nenv=2048, n_maps=48, seed=0, init=None,
          horizon=24, epochs=4, batches=6, gamma=0.99, lam=0.95, lr=5e-4, target_kl=0.012, ent=0.002, start_level=0.25, log_every=10,
          shielded=0.0, max_steps=None, recurrent=False, waypoint_mix=0.0, shield_penalty=0.0, energy_stress=False, hard_bank=None,
          hard_share=0.35, map_seed=None, body=None):
    """Train until the time is up. Saves the policy and a JSONL log under `out`."""
    from .bodies import resolve_body

    bodies = [resolve_body(b) for b in body] if isinstance(body, (list, tuple)) else [resolve_body(body)]
    if len(bodies) > 1:
        # Multi-body domain training: cycle bodies cleanly in sequential stages sharing policy weights.
        out_p = Path(out)
        per_min = minutes / len(bodies)
        per_steps = None if max_steps is None else max(1, max_steps // len(bodies))
        cur_init, pi = init, None
        for idx_b, b in enumerate(bodies):
            stage_dir = out_p / f"stage-{idx_b}-{b.id}"
            pi = train(
                stage_dir, kinds=kinds, task=task, minutes=per_min, nenv=nenv, n_maps=n_maps, seed=seed + idx_b * 17,
                init=cur_init, horizon=horizon, epochs=epochs, batches=batches, gamma=gamma, lam=lam, lr=lr,
                target_kl=target_kl, ent=ent, start_level=start_level if idx_b == 0 else min(1.0, start_level + 0.25),
                log_every=log_every, shielded=shielded, max_steps=per_steps, recurrent=recurrent,
                waypoint_mix=waypoint_mix, shield_penalty=shield_penalty, energy_stress=energy_stress,
                hard_bank=hard_bank, hard_share=hard_share,
                map_seed=(None if map_seed is None else map_seed + idx_b * 100), body=b,
            )
            cur_init = stage_dir / "policy.pt"
        save(pi, out_p / "policy.pt", bodies=[b.id for b in bodies], kinds=list(kinds), task=task, recurrent=pi.recurrent)
        return pi

    b = bodies[0]
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mseed = (10_000 + seed) if map_seed is None else map_seed
    maps, diff = make_maps(list(kinds), n_maps, mseed, body=b)
    extra_worlds = []
    bank_entries = []
    if hard_bank:
        from .terrain import make_world
        seen_keys = {}
        for case in hard_bank:
            wkey = (case["terrain"], int(case["seed"]), round(float(case["difficulty"]), 2))
            if wkey not in seen_keys:
                seen_keys[wkey] = len(maps) + len(extra_worlds)
                extra_worlds.append(make_world(wkey[0], wkey[1], wkey[2], body=b))
            bank_entries.append(dict(case, map_idx=seen_keys[wkey]))
        if extra_worlds:
            import numpy as np
            maps = list(maps) + extra_worlds
            diff = np.concatenate([diff, np.full(len(extra_worlds), 1.0, dtype=np.float32)])
    env = RoverlingEnv(
        maps, diff, nenv, task, seed, episode_s=60 if task == "nav" else 100, shielded=shielded,
        waypoint_mix=waypoint_mix, shield_penalty=shield_penalty, energy_stress=energy_stress,
        hard_bank=bank_entries or None, hard_share=hard_share, body=b,
    )
    env.level = start_level
    env.reset()
    dev = env.device
    pi = _init_policy(init, task, recurrent, dev)
    opt = torch.optim.Adam(pi.parameters(), lr=lr, eps=1e-5)
    obs = env.observe()
    # Spread episode ends out, so resets do not all land on the same step.
    env.steps[:] = torch.randint(env.max_steps, (nenv,), device=dev)
    buf = lambda *s: torch.zeros(horizon, nenv, *s, device=dev)
    O, A, L, R, D, V = buf(env.n_obs), buf(2), buf(), buf(), buf(), buf()
    h_a = pi.init_state(nenv, dev) if pi.recurrent else None
    h_c = pi.init_state(nenv, dev) if pi.recurrent else None
    log = open(out / "log.jsonl", "w")
    t0, it, total, stats, ema = time.time(), 0, 0, defaultdict(float), None
    config = dict(
        body=b.id, kinds=list(kinds), task=task, seed=seed, nenv=nenv, n_maps=n_maps, map_seed=mseed, shielded=shielded,
        recurrent=pi.recurrent, waypoint_mix=waypoint_mix, shield_penalty=shield_penalty, energy_stress=energy_stress,
        hard_cases=len(bank_entries),
    )
    while (total < max_steps if max_steps is not None else time.time() - t0 < minutes * 60):
        with torch.no_grad():
            if pi.recurrent:
                ha0, hc0 = h_a.clone(), h_c.clone()
            for t in range(horizon):
                if pi.recurrent:
                    d, h_a = pi.dist_step(obs, h_a)
                    val, h_c = pi.value_step(obs, h_c)
                else:
                    d, val = pi.dist(obs), pi.value(obs)
                a = d.sample()
                O[t], A[t], L[t], V[t] = obs, a, d.log_prob(a).sum(1), val
                obs, r, done, info = env.step(a)
                tr = info["truncated"]
                if tr.any() and "final_obs" in info:
                    if pi.recurrent:
                        fval, _ = pi.value_step(info["final_obs"], h_c)
                    else:
                        fval = pi.value(info["final_obs"])
                    r = r + gamma * tr * fval
                R[t], D[t] = r, done.float()
                if pi.recurrent and done.any():
                    keep = (~done)[:, None].float()
                    h_a = h_a * keep
                    h_c = h_c * keep
                for k in FAILS + ("reached",):
                    stats[k] += info[k].sum()
                if "shield_touched" in info:
                    stats["shield"] += info["shield_touched"].float().mean() / horizon / log_every
                stats["reward"] += r.mean() / horizon / log_every
                stats["done"] += done.sum()
                if task == "explore":
                    stats["area"] += (info["area"] * tr).sum()
                    stats["full"] += tr.sum()
            nxt = pi.value_step(obs, h_c)[0] if pi.recurrent else pi.value(obs)
            adv, gae = torch.zeros_like(R), 0.0
            for t in reversed(range(horizon)):
                delta = R[t] + gamma * nxt * (1 - D[t]) - V[t]
                gae = delta + gamma * lam * (1 - D[t]) * gae
                adv[t], nxt = gae, V[t]
            ret = adv + V
        kls = []
        if pi.recurrent:
            norm_adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(epochs):
                for eidx in torch.randperm(nenv, device=dev).chunk(batches):
                    ha, hc = ha0[eidx], hc0[eidx]
                    logps, ents, vals = [], [], []
                    for t in range(horizon):
                        if t > 0:
                            keep = (1.0 - D[t - 1, eidx])[:, None]
                            ha, hc = ha * keep, hc * keep
                        d, ha = pi.dist_step(O[t, eidx], ha)
                        v, hc = pi.value_step(O[t, eidx], hc)
                        logps.append(d.log_prob(A[t, eidx]).sum(1))
                        ents.append(d.entropy().sum(1))
                        vals.append(v)
                    lp = torch.stack(logps)
                    v = torch.stack(vals)
                    ent_t = torch.stack(ents)
                    logratio = lp - L[:, eidx]
                    ratio = logratio.exp()
                    ad = norm_adv[:, eidx]
                    fr = ret[:, eidx]
                    fv = V[:, eidx]
                    vclip = fv + (v - fv).clamp(-0.5, 0.5)
                    loss = -torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                    loss = loss + 0.5 * torch.maximum((v - fr) ** 2, (vclip - fr) ** 2).mean() - ent * ent_t.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                    opt.step()
                    kls.append(((ratio - 1) - logratio).mean().detach())
        else:
            fo, fa, fl, fad, fr, fv = O.flatten(0, 1), A.flatten(0, 1), L.flatten(), adv.flatten(), ret.flatten(), V.flatten()
            fad = (fad - fad.mean()) / (fad.std() + 1e-8)
            for _ in range(epochs):
                for idx in torch.randperm(len(fo), device=dev).chunk(batches):
                    d = pi.dist(fo[idx])
                    logratio = d.log_prob(fa[idx]).sum(1) - fl[idx]
                    ratio = logratio.exp()
                    v = pi.value(fo[idx])
                    vclip = fv[idx] + (v - fv[idx]).clamp(-0.5, 0.5)
                    loss = -torch.minimum(ratio * fad[idx], ratio.clamp(0.8, 1.2) * fad[idx]).mean()
                    loss = loss + 0.5 * torch.maximum((v - fr[idx]) ** 2, (vclip - fr[idx]) ** 2).mean() - ent * d.entropy().sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                    opt.step()
                    kls.append(((ratio - 1) - logratio).mean().detach())
        kl = float(torch.stack(kls[-batches:]).mean())
        for g in opt.param_groups:
            g["lr"] = min(max(g["lr"] * (0.75 if kl > 1.6 * target_kl else 1.25 if kl < 0.6 * target_kl else 1.0), 5e-5), 1.5e-3)
        it += 1
        total += horizon * nenv
        if it % log_every == 0:
            s = {k: float(v) for k, v in stats.items()}
            fails = sum(s[k] for k in FAILS)
            tries = s["reached"] + fails
            rate = s["reached"] / max(tries, 1) if task == "nav" else 1 - fails / max(s["done"], 1)
            ema = rate if ema is None else 0.6 * ema + 0.4 * rate
            if ema > (0.93 if task == "nav" else 0.85) and env.level < 1.0:
                env.level = min(env.level + 0.04, 1.0)
            row = dict(it=it, steps=total, minutes=round((time.time() - t0) / 60, 2), level=round(env.level, 2), success=round(rate, 4),
                       reward=round(s["reward"], 4), kl=round(kl, 4), std=round(pi.log_std.detach().exp().mean().item(), 3),
                       shield_share=round(s.get("shield", 0.0), 3),
                       **{k: int(s[k]) for k in FAILS})
            if task == "nav":
                row["goals_per_min"] = round(s["reached"] / (log_every * horizon * nenv * env.sim.control_dt / 60), 2)
            else:
                row["area"] = round(s["area"] / max(s["full"], 1), 1)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            stats = defaultdict(float)
            save(pi, out / "policy.pt", **config, steps=total)
    save(pi, out / "policy.pt", **config, steps=total)
    return pi
