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
    def __init__(self, explore=False, hidden=256):
        super().__init__()
        self.explore = explore
        ch = 2 * len(ELEV)
        enc = lambda: nn.Sequential(RingConv(ch, 48, 5, 1), nn.ELU(), RingConv(48, 48, 5, 2), nn.ELU(), RingConv(48, 32, 3, 2), nn.ELU(), nn.Flatten())
        crop = lambda: nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ELU(), nn.Conv2d(16, 24, 3, 2, 1), nn.ELU(), nn.Flatten())
        n = 32 * (N_AZ // 4) + N_PROPRIO + (24 * (CROP // 4) ** 2 if explore else 0)
        mlp = lambda out: nn.Sequential(nn.Linear(n, hidden), nn.ELU(), nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, out))
        self.enc_a, self.enc_c = enc(), enc()
        self.map_a, self.map_c = (crop(), crop()) if explore else (None, None)
        self.actor, self.critic = mlp(2), mlp(1)
        self.log_std = nn.Parameter(torch.full((2,), -0.6))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def _embed(self, x, enc, crop):
        lidar = x[:, : 2 * N_BEAMS].reshape(x.shape[0], 2 * len(ELEV), N_AZ)
        parts = [enc(lidar), x[:, 2 * N_BEAMS : N_FEATURES]]
        if crop is not None:
            parts.append(crop(x[:, N_FEATURES : N_FEATURES + N_EXPLORE].reshape(x.shape[0], 1, CROP, CROP)))
        return torch.cat(parts, 1)

    def forward(self, x):
        """The deterministic action in [-1, 1]. This is what gets exported."""
        return self.actor(self._embed(x, self.enc_a, self.map_a)).clamp(-1, 1)

    def dist(self, x):
        mean = self.actor(self._embed(x, self.enc_a, self.map_a))
        return torch.distributions.Normal(mean, self.log_std.clamp(-2.5, 0.0).exp().expand_as(mean), validate_args=False)

    def value(self, x):
        return self.critic(self._embed(x, self.enc_c, self.map_c))[:, 0]


def save(policy, path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=policy.state_dict(), explore=policy.explore, meta=meta), path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    p = Policy(ck["explore"]).to(device)
    p.load_state_dict(ck["state"])
    return p.eval()


def train(out, kinds=("surface", "cave", "surface", "lola"), task="nav", minutes=10.0, nenv=2048, n_maps=48, seed=0, init=None,
          horizon=24, epochs=4, batches=6, gamma=0.99, lam=0.95, lr=5e-4, target_kl=0.012, ent=0.002, start_level=0.25, log_every=10, shielded=0.0):
    """Train until the time is up. Saves the policy and a JSONL log under `out`."""
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    maps, diff = make_maps(list(kinds), n_maps, 10_000 + seed)
    env = RoverlingEnv(maps, diff, nenv, task, seed, episode_s=60 if task == "nav" else 100, shielded=shielded)
    env.level = start_level
    env.reset()
    dev = env.device
    pi = (load(init, dev).train() if init else Policy(task == "explore").to(dev))
    opt = torch.optim.Adam(pi.parameters(), lr=lr, eps=1e-5)
    obs = env.observe()
    # Spread episode ends out, so resets do not all land on the same step.
    env.steps[:] = torch.randint(env.max_steps, (nenv,), device=dev)
    buf = lambda *s: torch.zeros(horizon, nenv, *s, device=dev)
    O, A, L, R, D, V = buf(env.n_obs), buf(2), buf(), buf(), buf(), buf()
    log = open(out / "log.jsonl", "w")
    t0, it, total, stats, ema = time.time(), 0, 0, defaultdict(float), None
    config = dict(kinds=list(kinds), task=task, seed=seed, nenv=nenv, n_maps=n_maps, map_seed=10_000 + seed, shielded=shielded)
    while time.time() - t0 < minutes * 60:
        with torch.no_grad():
            for t in range(horizon):
                d = pi.dist(obs)
                a = d.sample()
                O[t], A[t], L[t], V[t] = obs, a, d.log_prob(a).sum(1), pi.value(obs)
                obs, r, done, info = env.step(a)
                tr = info["truncated"]
                if tr.any() and "final_obs" in info:
                    r = r + gamma * tr * pi.value(info["final_obs"])
                R[t], D[t] = r, done.float()
                for k in FAILS + ("reached",):
                    stats[k] += info[k].sum()
                stats["reward"] += r.mean() / horizon / log_every
                stats["done"] += done.sum()
                if task == "explore":
                    stats["area"] += (info["area"] * tr).sum()
                    stats["full"] += tr.sum()
            nxt, adv, gae = pi.value(obs), torch.zeros_like(R), 0.0
            for t in reversed(range(horizon)):
                delta = R[t] + gamma * nxt * (1 - D[t]) - V[t]
                gae = delta + gamma * lam * (1 - D[t]) * gae
                adv[t], nxt = gae, V[t]
            ret = adv + V
        fo, fa, fl, fad, fr, fv = O.flatten(0, 1), A.flatten(0, 1), L.flatten(), adv.flatten(), ret.flatten(), V.flatten()
        fad = (fad - fad.mean()) / (fad.std() + 1e-8)
        kls = []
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
