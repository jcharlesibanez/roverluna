"""The policy network and a compact PPO trainer."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

from .env import CROP, FRONTIER_KINDS, N_EXPLORE, NAV_CAVE_KINDS, ORDINARY, RoverlingEnv, make_maps
from .mapping import pursue
from .sensors import ELEV, MAX_V, MAX_W, N_AZ, N_BEAMS, N_FEATURES, N_MODE, N_PROPRIO, SKETCH_CH, SKETCH_N, alpha_from_features

OVERSHOOT = 2.0  # cost of a residual policy asking for more than the action limits
FAILS = ("tipped", "stuck", "out", "dead", "broken")
QUIETEST, LOUDEST = -2.5, 0.0  # limits of log_std, the exploration noise, which training keeps to with limit_noise
# A residual policy settles on the quietest noise allowed. It needs enough to find out what braking or turning harder does:
# 0.10 m/s and 0.16 rad/s.
RESIDUAL_QUIETEST = (-1.6, -2.0)
BRAKE_GRIP = 4.0  # how sharply the brake of a residual policy closes. At 0 it is fully open, at 1 half closed, and at 2 it holds 98 %
RISK_S = 3.0  # s, how far ahead the tip risk looks
RISK_WEIGHT = 10.0  # of its loss. Falls are so rare that the GRU would hardly notice at 1. This gives it about a sixth of the say
RESIDUAL_TIP_PENALTY = 60.0  # five times what plain navigation pays. Losing a roverling costs a mission far more than a slow descent


class RingConv(nn.Module):
    """1D convolution around the lidar ring, so the seam behind the roverling is not an edge."""

    def __init__(self, a, b, k, stride):
        super().__init__()
        self.pad, self.conv = k // 2, nn.Conv1d(a, b, k, stride)

    def forward(self, x):
        return self.conv(torch.cat([x[..., -self.pad:], x, x[..., : self.pad]], -1))


class Policy(nn.Module):
    """Driver networks. A frontier policy shares the wheels with a plain cruise controller.

    On easy ground it steers smoothly at the waypoint, and as the ground gets harder the network takes over (see
    alpha_from_features). The blend is part of the network, so training, missions and the ONNX file all drive alike.
    It also scales the gradient, so uneventful driving does not overwrite what was learned on rough ground.

    A residual policy drives with a frozen feedforward navigation network, `base`, and adds a small correction from a GRU:
    action = base(x) + limit * tanh(actor(h)). It reads only the fast navigation features. The correction starts at zero,
    so an untrained residual policy drives exactly like its base.

    With `brakes` (Atlas-2), the same GRU also has a brake, which scales the corrected speed down as far as a standstill, and
    says how likely the roverling is to tip over soon. Only the brake acts on the wheels. The tip risk is there to teach the GRU
    what a fall looks like in advance, and for people to watch. The brake starts fully open.
    """

    def __init__(self, explore=False, hidden=256, recurrent=False, frontier=False, blend=None, residual=False, limit=0.25, base_hidden=256, brakes=False):
        super().__init__()
        if residual and (frontier or explore or blend):
            raise ValueError("A residual policy corrects a plain navigation driver, not a frontier, explore or blended one")
        if brakes and not residual:
            raise ValueError("Only a residual policy has brakes")
        recurrent = recurrent or residual
        self.brakes = brakes
        self.residual, self.limit, self.base_hidden = residual, limit, base_hidden
        self.frontier = frontier
        self.blend = frontier if blend is None else blend
        self.explore = explore and not frontier
        self.hidden = hidden
        self.recurrent = recurrent
        ch = 2 * len(ELEV)
        enc = lambda: nn.Sequential(RingConv(ch, 48, 5, 1), nn.ELU(), RingConv(48, 48, 5, 2), nn.ELU(), RingConv(48, 32, 3, 2), nn.ELU(), nn.Flatten())
        crop = lambda: nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ELU(), nn.Conv2d(16, 24, 3, 2, 1), nn.ELU(), nn.Flatten())
        def sketch():
            return nn.Sequential(nn.Conv2d(SKETCH_CH, 16, 3, 2, 1), nn.ELU(),
                                 nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(), nn.Flatten(),
                                 nn.Linear(32 * 3 * 3, 96), nn.ELU())
        self.sketch_a, self.sketch_c = (sketch(), sketch()) if frontier else (None, None)
        n = 32 * (N_AZ // 4) + N_PROPRIO
        n += N_MODE + 96 if frontier else (24 * (CROP // 4) ** 2 if explore else 0)
        self.enc_a, self.enc_c = enc(), enc()
        self.map_a, self.map_c = (crop(), crop()) if self.explore else (None, None)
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
        self.base = None
        if residual:
            # Only the last layer starts at zero. The GRU keeps its random start, so it learns from the second update on.
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.constant_(self.log_std, -2.0)
            self.base = Policy(hidden=base_hidden).requires_grad_(False)
        self.brake = self.risk = None
        if brakes:
            self.brake, self.risk = head(1), head(1)
            for last, start in ((self.brake[-1], 0.0), (self.risk[-1], -5.0)):  # open, and about 1 % of risk
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, start)
        self._state = None

    @classmethod
    def on_top_of(cls, base, hidden=256, limit=0.25):
        """A new residual policy that drives like `base`, with lidar encoders that start from its encoders."""
        if base.recurrent or base.frontier or base.explore:
            raise ValueError("The base of a residual policy must be a feedforward navigation policy")
        pi = cls(hidden=hidden, residual=True, limit=limit, base_hidden=base.hidden).to(next(base.parameters()).device)
        pi.base.load_state_dict(base.state_dict())
        pi.enc_a.load_state_dict(base.enc_a.state_dict())
        pi.enc_c.load_state_dict(base.enc_c.state_dict())
        return pi

    def with_brakes(self):
        """This residual policy with a brake and a tip risk added. Until they learn something, it drives exactly as before."""
        if self.brakes:
            return self
        pi = Policy(hidden=self.hidden, residual=True, limit=self.limit, base_hidden=self.base_hidden, brakes=True).to(self.log_std.device)
        missing, extra = pi.load_state_dict(self.state_dict(), strict=False)
        assert not extra and all(k.startswith(("brake.", "risk.")) for k in missing)
        return pi.train(self.training)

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
        if self.frontier:
            sketch = self.sketch_a if enc is self.enc_a else self.sketch_c
            split = N_FEATURES + N_MODE
            parts.extend([x[:, N_FEATURES:split], sketch(x[:, split:].reshape(-1, SKETCH_CH, SKETCH_N, SKETCH_N))])
        elif crop is not None:
            parts.append(crop(x[:, N_FEATURES : N_FEATURES + N_EXPLORE].reshape(x.shape[0], 1, CROP, CROP)))
        return torch.cat(parts, 1)

    def _cruise_action(self, x):
        """Steer smoothly at the compass waypoint, at full speed when facing it."""
        prop = x[:, 2 * N_BEAMS : N_FEATURES]
        dist = torch.expm1(2 * prop[:, 2:3].clamp(-1, 3)).clamp(min=0)
        cmd = pursue(prop[:, :2] * dist, vmax=MAX_V)
        return torch.stack((cmd[:, 0] / MAX_V, cmd[:, 1] / MAX_W), 1).clamp(-1, 1)

    def correction(self, h):
        """What the GRU of a residual policy adds to the action of its base."""
        return self.limit * torch.tanh(self.actor(h))

    def let_through(self, h):
        """The share of the speed that the brake lets through, (n, 1): 1 when open and 0 when it holds the roverling still.

        A sigmoid that starts near its upper end. Unlike a clamp, it has a gradient even when fully open, so it can always learn.
        """
        grip = BRAKE_GRIP * self.brake(h)
        return torch.sigmoid(BRAKE_GRIP - grip) / torch.sigmoid(torch.full_like(grip, BRAKE_GRIP))

    def tip_risk(self, h):
        """How likely the roverling is to tip over within the next few seconds, (n,). A fall counts for more the nearer it is."""
        return torch.sigmoid(self.risk(h))[:, 0]

    def _mean(self, x, h):
        """The action that the network asks for, blended with cruising if this policy does that.

        A residual sum is not clamped here but by its callers and the environment, like the feedforward action. Clamping the
        mean would cut the gradient wherever the base already asks for full speed.
        """
        if self.residual:
            mean = self.base(x) + self.correction(h)
            return torch.cat([mean[:, :1] * self.let_through(h), mean[:, 1:]], 1) if self.brakes else mean
        if not self.blend:
            return self.actor(h)
        alpha = alpha_from_features(x)[:, None]
        return ((1 - alpha) * self._cruise_action(x) + alpha * torch.tanh(self.actor(h))).clamp(-1, 1)

    def step(self, x, state):
        """Stateless recurrent step for ONNX export and explicit state management."""
        h = self.gru_a(self._embed(x, self.enc_a, self.map_a), state)
        return self._mean(x, h).clamp(-1, 1), h

    def forward(self, x, state=None):
        """The deterministic action in [-1, 1]. This is what gets exported."""
        if not self.recurrent:
            return self._mean(x, self._embed(x, self.enc_a, self.map_a)).clamp(-1, 1)
        if state is not None:
            return self.step(x, state)
        if self._state is None or self._state.shape[0] != x.shape[0] or self._state.device != x.device:
            self._state = self.init_state(x.shape[0], x.device, x.dtype)
        action, self._state = self.step(x, self._state.detach())
        return action

    def dist_step(self, x, h_a):
        h = self.gru_a(self._embed(x, self.enc_a, self.map_a), h_a)
        mean = self._mean(x, h)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean), validate_args=False), h

    def value_step(self, x, h_c):
        h = self.gru_c(self._embed(x, self.enc_c, self.map_c), h_c)
        return self.critic(h)[:, 0], h

    def dist(self, x):
        if self.recurrent:
            return self.dist_step(x, self.init_state(x.shape[0], x.device, x.dtype))[0]
        mean = self._mean(x, self._embed(x, self.enc_a, self.map_a))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean), validate_args=False)

    def value(self, x):
        if self.recurrent:
            return self.value_step(x, self.init_state(x.shape[0], x.device, x.dtype))[0]
        return self.critic(self._embed(x, self.enc_c, self.map_c))[:, 0]


def save(policy, path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(state=policy.state_dict(), explore=policy.explore, frontier=policy.frontier, recurrent=getattr(policy, "recurrent", False),
             hidden=getattr(policy, "hidden", 256), blend=policy.blend, residual=policy.residual, limit=policy.limit,
             base_hidden=policy.base_hidden, brakes=policy.brakes, meta=meta),
        path,
    )


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    # Checkpoints from before the blend drove on the network alone, and still do.
    p = Policy(ck["explore"], hidden=ck.get("hidden", 256), recurrent=ck.get("recurrent", False), frontier=ck.get("frontier", False),
               blend=ck.get("blend", False), residual=ck.get("residual", False), limit=ck.get("limit", 0.25),
               base_hidden=ck.get("base_hidden", 256), brakes=ck.get("brakes", False)).to(device)
    p.load_state_dict(ck["state"])
    return p.eval()


@torch.no_grad()
def limit_noise(policy, quietest=QUIETEST):
    """Bring the parameter itself back within its limits. Clamping it where it is used gives it no gradient at or beyond a limit,
    so noise that once came down there could never rise again."""
    policy.log_std.copy_(policy.log_std.maximum(torch.as_tensor(quietest, dtype=policy.log_std.dtype, device=policy.log_std.device)).clamp(max=LOUDEST))


def tip_targets(tipped, done, risk, after, gamma, lam):
    """What the tip risk should have said at each step (T, n): 1 as a roverling tips over, fading by `gamma` per step before that.

    Like the value, it falls back on its own forecast, `risk` and `after` the last step, because most rollouts end before it is
    known what happens. Learning only from the falls that were seen would make every one of the last steps look dangerous.
    """
    out = torch.zeros_like(tipped)
    following = after
    for t in reversed(range(len(tipped))):
        out[t] = tipped[t] + gamma * (1 - done[t]) * following
        following = (1 - lam) * risk[t] + lam * out[t]
    return out.clamp(0, 1)


def before_a_fall(tipped, done, steps):
    """The steps (T, n) from which a roverling tips over within `steps`, the fall itself included."""
    out, left = torch.zeros_like(tipped), torch.zeros_like(tipped, dtype=torch.long)[0]
    for t in reversed(range(len(tipped))):
        left = torch.where(tipped[t], steps, torch.where(done[t] > 0, 0, left))
        out[t] = left > 0
        left = (left - 1).clamp(min=0)
    return out


def _init_policy(init, task, recurrent, dev, residual=False):
    if residual:
        if task != "nav" or not init:
            raise ValueError("Residual training needs task='nav' and an initial navigation policy to correct")
        loaded = load(init, dev).train()
        return (loaded if loaded.residual else Policy.on_top_of(loaded)).with_brakes().train()
    if not init:
        return Policy(task == "explore", recurrent=recurrent, frontier=task == "frontier").to(dev)
    loaded = load(init, dev).train()
    if loaded.residual:
        raise ValueError("Continue a residual policy with residual=True")
    if (recurrent, task == "frontier", task == "explore", task == "frontier") == (loaded.recurrent, loaded.frontier, loaded.explore, loaded.blend):
        return loaded
    # Warm-start a recurrent policy from a feedforward checkpoint's lidar encoders.
    pi = Policy(task == "explore", hidden=loaded.hidden, recurrent=recurrent, frontier=task == "frontier").to(dev)
    pi.enc_a.load_state_dict(loaded.enc_a.state_dict())
    pi.enc_c.load_state_dict(loaded.enc_c.state_dict())
    if pi.map_a is not None and loaded.map_a is not None:
        pi.map_a.load_state_dict(loaded.map_a.state_dict())
        pi.map_c.load_state_dict(loaded.map_c.state_dict())
    if pi.frontier and loaded.frontier:
        pi.sketch_a.load_state_dict(loaded.sketch_a.state_dict())
        pi.sketch_c.load_state_dict(loaded.sketch_c.state_dict())
    return pi


def _pursuit_teacher(features):
    """Reconstruct just the odometry compass vector for a forward-only driving demonstration."""
    prop = features[:, 2*N_BEAMS:]
    goal = prop[:, :2] * torch.expm1(2 * prop[:, 2:3])
    cmd = pursue(goal, vmax=0.43)
    return torch.stack((cmd[:, 0] / MAX_V, cmd[:, 1] / MAX_W), 1)


def _imitate_navigation(pi, teacher, env, updates):
    """Optional feedforward-to-GRU transfer on actual onboard observations.

    Sample a range of compass bearings on each scan, including turnarounds.
    Teach steering over a turn, slowing for sharp turns, narrow passages, slopes and rough ground.
    Every sample asks for some caution, since the network has no say where the ground is easy.
    PPO then optimizes both encoders and the recurrent controller together.
    """
    dev = env.device
    steer = teacher if teacher is not None else _pursuit_teacher
    with torch.no_grad():
        sample = []
        obs = env.reset()
        for _ in range(100):
            sample.append(obs)
            obs, _, _, _ = env.step(steer(obs[:, :N_FEATURES]))
        bank = torch.cat(sample)
    opt = torch.optim.Adam(pi.parameters(), lr=0.00065)
    batch = 192
    for _ in range(updates):
        x = bank[torch.randint(len(bank), (batch,), device=dev)]
        angle = (torch.rand(batch, device=dev) * 2 - 1) * torch.pi
        angle[:batch // 2] *= 0.25
        x = x.clone()
        caution = 0.35 + 0.65 * torch.rand(batch, device=dev)
        x[:, N_FEATURES + 1] = torch.maximum(x[:, N_FEATURES + 1], caution)
        # Half of the samples also lean and bounce, as on a slope or over rocks. The teacher never saw that.
        g, level = 2 * N_BEAMS + 4, x[:, 2 * N_BEAMS + 4 : 2 * N_BEAMS + 9].clone()
        shaken = (torch.rand(batch, 1, device=dev) < 0.5).float()
        lean = (torch.rand(batch, 2, device=dev) * 2 - 1) * torch.tensor([0.50, 0.40], device=dev) * shaken
        x[:, g : g + 2] = torch.where(shaken > 0, 3 * lean, level[:, :2])
        x[:, g + 2 : g + 4] += torch.randn(batch, 2, device=dev) * 0.35 * shaken
        bounce = x[:, g + 2 : g + 4].norm(dim=1) * MAX_W
        shaky = torch.maximum((lean.norm(dim=1) - 0.15) / 0.30, (bounce - 0.25) / 0.60).clamp(0, 1)
        state = pi.init_state(batch, dev)
        loss = 0.
        # Unroll beyond the two-second planning period. Propagate the
        # preceding command too, so the student learns to straighten out
        # after a turn instead of seeing a fixed action history. Now and then the goal
        # jumps, or the preceding command is not what the teacher asked for. Otherwise the
        # student learns to repeat itself, and steers past its waypoints.
        previous = x[:, N_FEATURES-4:N_FEATURES-2]
        for _ in range(16):
            jump = torch.rand(batch, device=dev) < 0.12
            angle = torch.where(jump, (torch.rand(batch, device=dev) * 2 - 1) * torch.pi, angle)
            wrong = torch.rand(batch, 1, device=dev) < 0.25
            previous = torch.where(wrong, torch.rand_like(previous) * 2 - 1, previous)
            obs = x.clone()
            obs[:, 2*N_BEAMS:2*N_BEAMS+2] = torch.stack((angle.cos(), angle.sin()), 1)
            obs[:, N_FEATURES-4:N_FEATURES-2] = previous
            with torch.no_grad():
                flat = obs[:, :N_FEATURES].clone()
                flat[:, g : g + 5] = level
                target = steer(flat).clone()
                target[:, 1] = target[:, 1] * (1 - 0.20 * shaky)  # the shield limits the rest
                cap = torch.minimum(1 - 0.4 * obs[:, N_FEATURES + 1], 0.86 - 0.35 * target[:, 1].abs()) * (1 - 0.35 * shaky)
                target[:, 0] = target[:, 0].clamp(-cap, cap)
            dist, state = pi.dist_step(obs, state)
            loss = loss + (dist.mean - target).square().mean()
            previous = target
            angle = angle - target[:, 1] * env.sim.control_dt * MAX_W
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        if teacher is None:
            pi.log_std.fill_(-2.)
        else:
            pi.log_std.copy_(teacher.log_std.clamp(-2.2, -1.3))
    env.reset()


def train(out, kinds=None, task="frontier", minutes=10.0, nenv=None, n_maps=48, seed=0, init=None,
          horizon=24, epochs=4, batches=6, gamma=0.99, lam=0.95, lr=5e-4, target_kl=0.012, ent=0.002, start_level=0.25, log_every=10,
          shielded=None, max_steps=None, recurrent=None, waypoint_mix=0.0, shield_penalty=None, energy_stress=False, hard_bank=None,
          hard_share=0.35, practice_share=None, tip_penalty=None, map_seed=None, body=None, world_size=None, imitate_updates=0, residual=False):
    """Train until the time is up. Saves the policy and a JSONL log under `out`.

    With `residual`, the navigation policy at `init` stays frozen and a GRU learns to correct it, to brake and to foresee
    tip-overs. If `init` is already a residual policy, its GRU goes on learning, and gets a brake if it had none. `hard_share` of the roverlings start only from the mined cases in `hard_bank`,
    and `practice_share` only beside the rover, on ramps and at drops (see practice.py).
    """
    from .bodies import resolve_body

    frontier = task == "frontier"
    if kinds is None:
        kinds = FRONTIER_KINDS if frontier else NAV_CAVE_KINDS if residual else ("surface", "cave", "surface", "lola")
    if nenv is None:
        nenv = 24 if frontier else 2048
    if recurrent is None:
        recurrent = frontier or residual
    if shielded is None:
        shielded = float(frontier)
    if shield_penalty is None:
        shield_penalty = 0.08 if frontier else 0.
    if practice_share is None:
        practice_share = 0.25 if residual else 0.
    if tip_penalty is None and residual:
        tip_penalty = RESIDUAL_TIP_PENALTY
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
                hard_bank=hard_bank, hard_share=hard_share, practice_share=practice_share, tip_penalty=tip_penalty,
                map_seed=(None if map_seed is None else map_seed + idx_b * 100), body=b, world_size=world_size, imitate_updates=imitate_updates if idx_b == 0 else 0, residual=residual,
            )
            cur_init = stage_dir / "policy.pt"
        save(pi, out_p / "policy.pt", bodies=[b.id for b in bodies], kinds=list(kinds), task=task, recurrent=pi.recurrent)
        return pi

    b = bodies[0]
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mseed = (10_000 + seed) if map_seed is None else map_seed
    from .terrain import RES as terrain_res
    n = round(world_size / terrain_res) if world_size else (960 if "hub-cave" in kinds else 640 if frontier else 512)
    maps, diff = make_maps(list(kinds), n_maps, mseed, n=n, body=b)
    extra_worlds = []
    bank_entries = []
    if hard_bank:
        from .sites import mission_world
        seen_keys = {}
        for case in hard_bank:
            wkey = (case["terrain"], int(case["seed"]), round(float(case["difficulty"]), 2))
            if wkey not in seen_keys:
                seen_keys[wkey] = len(maps) + len(extra_worlds)
                extra_worlds.append(mission_world(*wkey, size=n * terrain_res, body=b)[0])
            bank_entries.append(dict(case, map_idx=seen_keys[wkey]))
        if extra_worlds:
            import numpy as np
            maps = list(maps) + extra_worlds
            diff = np.concatenate([diff, np.full(len(extra_worlds), 1.0, dtype=np.float32)])
    env = RoverlingEnv(
        maps, diff, nenv, task, seed, episode_s=60 if task == "nav" else 100, shielded=shielded,
        waypoint_mix=waypoint_mix, shield_penalty=shield_penalty, energy_stress=energy_stress,
        hard_bank=bank_entries or None, hard_share=hard_share, practice_share=practice_share, tip_penalty=tip_penalty, body=b,
    )
    env.level = start_level
    env.reset()
    dev = env.device
    pi = _init_policy(init, task, recurrent, dev, residual)
    if imitate_updates:
        teacher = load(init, dev) if init else None
        if not (pi.frontier and pi.recurrent) or (teacher and (teacher.frontier or teacher.explore or teacher.recurrent)):
            raise ValueError("Imitation needs a recurrent frontier student and an optional feedforward navigation teacher")
        _imitate_navigation(pi, teacher, env, imitate_updates)
    quietest = RESIDUAL_QUIETEST if residual else QUIETEST
    limit_noise(pi, quietest)
    learned = [p for p in pi.parameters() if p.requires_grad]
    # The critic of a residual policy gets gradients some sixty times larger than its actor, and more with a larger tip penalty.
    # Clipped together, the critic would decide how much the actor learns. They share no weights, so clip them apart.
    critic = [p for k, p in pi.named_parameters() if p.requires_grad and k.split(".")[0] in ("enc_c", "gru_c", "critic")]
    clipped = [[p for p in learned if not any(p is c for c in critic)], critic] if residual else [learned]
    opt = torch.optim.Adam(learned, lr=lr, eps=1e-5)
    obs = env.observe()
    # Spread episode ends out, so resets do not all land on the same step.
    if not frontier:
        env.steps[:] = torch.randint(env.max_steps, (nenv,), device=dev)
    buf = lambda *s: torch.zeros(horizon, nenv, *s, device=dev)
    O, A, L, R, D, V = buf(env.n_obs), buf(2), buf(), buf(), buf(), buf()
    if residual:
        T, K, gamma_tip = buf(), buf(), math.exp(-env.sim.control_dt / RISK_S)
    h_a = pi.init_state(nenv, dev) if pi.recurrent else None
    h_c = pi.init_state(nenv, dev) if pi.recurrent else None
    ordinary = env.role == ORDINARY
    log = open(out / "log.jsonl", "w")
    t0, it, total, stats, ema = time.time(), 0, 0, defaultdict(float), None
    config = dict(
        body=b.id, kinds=list(kinds), task=task, seed=seed, nenv=nenv, n_maps=n_maps, map_seed=mseed, shielded=shielded,
        recurrent=pi.recurrent, lr=lr, target_kl=target_kl, waypoint_mix=waypoint_mix, shield_penalty=shield_penalty, energy_stress=energy_stress,
        hard_cases=len(bank_entries), hard_share=hard_share, practice_share=practice_share, tip_penalty=env.tip_penalty, imitate_updates=imitate_updates, world_size=n * terrain_res,
        teacher=("navigation" if init else "pursuit") if imitate_updates else None,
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
                if residual:
                    K[t] = pi.tip_risk(h_a)
                obs, r, done, info = env.step(a)
                tr = info["truncated"]
                if tr.any() and "final_obs" in info:
                    if pi.recurrent:
                        fval, _ = pi.value_step(info["final_obs"], h_c)
                    else:
                        fval = pi.value(info["final_obs"])
                    r = r + gamma * tr * fval
                R[t], D[t] = r, done.float()
                if residual:
                    T[t] = info["tipped"].float()
                    if tr.any() and "final_obs" in info:  # cut short, so go by what the network expects from there
                        T[t] += gamma_tip * tr * pi.tip_risk(pi.dist_step(info["final_obs"], h_a)[1])
                if pi.recurrent and done.any():
                    keep = (~done)[:, None].float()
                    h_a = h_a * keep
                    h_c = h_c * keep
                for k in FAILS + ("reached",):
                    stats[k] += info[k].sum()
                    stats["ordinary_" + k] += (info[k] & ordinary).sum()
                if "shield_touched" in info:
                    stats["shield"] += info["shield_touched"].float().mean() / horizon / log_every
                stats["reward"] += r.mean() / horizon / log_every
                stats["done"] += done.sum()
                if frontier:
                    stats["floor"] += info["new_area"].sum()
                    stats["exploring"] += info["exploring"].sum()
                    stats["stalls"] += info["stalled"].sum()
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
            if residual:
                risk = tip_targets(T, D, K, pi.tip_risk(pi.dist_step(obs, h_a)[1]), gamma_tip, lam)
        kls = []
        if pi.recurrent:
            norm_adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(epochs):
                for eidx in torch.randperm(nenv, device=dev).chunk(batches):
                    ha, hc = ha0[eidx], hc0[eidx]
                    logps, ents, vals, over, danger = [], [], [], 0.0, []
                    for t in range(horizon):
                        if t > 0:
                            keep = (1.0 - D[t - 1, eidx])[:, None]
                            ha, hc = ha * keep, hc * keep
                        d, ha = pi.dist_step(O[t, eidx], ha)
                        v, hc = pi.value_step(O[t, eidx], hc)
                        logps.append(d.log_prob(A[t, eidx]).sum(1))
                        ents.append(d.entropy().sum(1))
                        vals.append(v)
                        if residual:
                            over = over + (d.mean - d.mean.clamp(-1, 1)).square().sum(1).mean() / horizon
                            danger.append(pi.risk(ha)[:, 0])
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
                    # Asking for more than full speed changes nothing, but it hides the driver from its own exploration
                    # noise. Without this cost the correction moves out there and can no longer learn to slow down.
                    loss = loss + OVERSHOOT * over
                    if residual:
                        loss = loss + RISK_WEIGHT * nn.functional.binary_cross_entropy_with_logits(torch.stack(danger), risk[:, eidx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    for part in clipped:
                        nn.utils.clip_grad_norm_(part, 1.0)
                    opt.step()
                    limit_noise(pi, quietest)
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
                    for part in clipped:
                        nn.utils.clip_grad_norm_(part, 1.0)
                    opt.step()
                    limit_noise(pi, quietest)
                    kls.append(((ratio - 1) - logratio).mean().detach())
        kl = float(torch.stack(kls[-batches:]).mean())
        for g in opt.param_groups:
            change = 0.75 if kl > 1.6 * target_kl else 1.25 if kl < 0.6 * target_kl else 1.0
            if frontier or residual:
                # Only ever slow down from the rate that was asked for. A low KL used to raise it up to thirtyfold, and over
                # 80 thousand steps the driver forgot how to steer at its waypoints.
                g["lr"] = min(max(g["lr"] * change, 1e-5), lr)
            else:
                g["lr"] = min(max(g["lr"] * change, min(lr, 5e-5)), 1.5e-3)
        it += 1
        total += horizon * nenv
        if it % log_every == 0:
            s = {k: float(v) for k, v in stats.items()}
            fails = sum(s[k] for k in FAILS)
            tries = s["reached"] + fails
            rate = s["reached"] / max(tries, 1) if task == "nav" else 1 - fails / max(s["done"], 1)
            if task == "nav" and env.has_cases:
                # Difficult starts are meant to go wrong now and then, so they do not hold back the difficulty of the maps.
                won, lost = s["ordinary_reached"], sum(s["ordinary_" + k] for k in FAILS)
                case_rate = (s["reached"] - won) / max(tries - won - lost, 1)
                rate = won / max(won + lost, 1) if ordinary.any() else rate
            ema = rate if ema is None else 0.6 * ema + 0.4 * rate
            progressing = not frontier or (s["exploring"] > 0 and s["floor"] / s["exploring"] > 0.025)
            if progressing and ema > (0.93 if task == "nav" else 0.85) and env.level < 1.0:
                env.level = min(env.level + 0.04, 1.0)
            row = dict(it=it, steps=total, minutes=round((time.time() - t0) / 60, 2), level=round(env.level, 2), success=round(rate, 4),
                       reward=round(s["reward"], 4), kl=round(kl, 4), std=round(pi.log_std.detach().exp().mean().item(), 3),
                       shield_share=round(s.get("shield", 0.0), 3),
                       **{k: int(s[k]) for k in FAILS})
            if task == "nav":
                row["goals_per_min"] = round(s["reached"] / (log_every * horizon * nenv * env.sim.control_dt / 60), 2)
                if env.has_cases:
                    row["case_success"], row["case_tipped"] = round(case_rate, 4), int(s["tipped"] - s["ordinary_tipped"])
                if residual:
                    with torch.no_grad():
                        push, brake = pi.correction(h_a), 1 - pi.let_through(h_a)[:, 0]
                    row["push"] = [round(v, 3) for v in push.abs().mean(0).tolist()]  # speed, turn
                    # Means over the ordinary and the difficult starts. A good driver only brakes in difficult places.
                    row["brake"] = [round(float(brake[who].mean()), 3) if who.any() else None for who in (ordinary, ~ordinary)]
                    # What it foresaw on average, and in the last seconds before a tip-over. Only the last rollout counts here.
                    doomed = before_a_fall(T >= 1, D, round(RISK_S / env.sim.control_dt))
                    row["risk"] = [round(float(K.mean()), 4), round(float(K[doomed].mean()), 4) if doomed.any() else None]
                    row["lr"] = float(f"{opt.param_groups[0]['lr']:.2g}")
            elif frontier:
                row["expansion_m2_min"] = round(60 * s["floor"] / max(1., s["exploring"] * env.sim.control_dt), 2)
                row["stalls"] = int(s["stalls"])
            else:
                row["area"] = round(s["area"] / max(s["full"], 1), 1)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            stats = defaultdict(float)
            save(pi, out / "policy.pt", **config, steps=total, level=env.level)
    save(pi, out / "policy.pt", **config, steps=total, level=env.level)
    return pi
