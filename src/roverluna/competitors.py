"""RoverLuna adaptations of the DRL Robot Navigation and Mapless DRL drivers."""

import torch
from torch import nn

from . import ppo
from .env import RoverlingEnv, make_maps
from .sensors import N_AZ, N_BEAMS

KINDS = ("surface", "cave")
MAPS = 16


def trained(name, seed, folder, envs, updates, device):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "final.pt"
    steps = updates * envs * 24
    if name == "ppo":
        if not path.exists():
            ppo.train(folder, task="nav", kinds=KINDS, seed=seed, nenv=envs, n_maps=MAPS, start_level=1.0, max_steps=steps)
            (folder / "policy.pt").replace(path)
        return ppo.load(path, device)
    torch.manual_seed(seed)
    driver = Driver(name).to(device)
    if not path.exists():
        train(driver, seed, envs, steps, device)
        tmp = folder / "pending.pt"
        torch.save(driver.state_dict(), tmp)
        tmp.replace(path)
    driver.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return driver.eval()


def mlp(inputs, widths, outputs):
    a, b = widths
    return nn.Sequential(nn.Linear(inputs, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, outputs))


class Driver(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.discrete = name == "dqn"
        self.drl = name == "td3"
        self.widths = (800, 600) if self.drl else (256, 256)
        self.inputs = 24 if self.drl else 26
        self.net = mlp(self.inputs, self.widths, 4 if self.discrete else 2)
        self.register_buffer("commands", torch.tensor([[1.0, 0.0], [0.0, 0.75], [0.0, -0.75], [0.0, 0.0]]))

    def encode(self, x):
        # Nearest obstacle in the near-horizontal rings. Keep terrain in the common shield.
        scan = x[:, :N_BEAMS].reshape(len(x), -1, N_AZ)[:, 6:8].amax(1)
        if self.drl:
            scan = torch.cat((scan[:, -8:], scan[:, :9]), 1)
        beams = nn.functional.adaptive_max_pool1d(scan.unsqueeze(1), 20 if self.drl else 24).squeeze(1)
        p = x[:, 2 * N_BEAMS :]
        angle = torch.atan2(p[:, 1], p[:, 0]) / torch.pi
        state = torch.cat((beams, p[:, 2:3], angle[:, None]), 1)
        return torch.cat((state, p[:, -4:-2]), 1) if self.drl else state

    def act(self, state):
        values = self.net(state)
        return self.commands[values.argmax(1)] if self.discrete else values.tanh()

    def forward(self, x):
        return self.act(self.encode(x))


@torch.no_grad()
def update_target(target, live):
    for a, b in zip(target.parameters(), live.parameters()):
        a.lerp_(b, 0.005)


def train(driver, seed, envs, steps, device):
    from copy import deepcopy

    from torch.nn.functional import smooth_l1_loss

    worlds, diff = make_maps(KINDS, MAPS, 10000 + seed)
    env = RoverlingEnv(worlds, diff, envs, seed=seed)
    env.reset()
    env.steps[:] = torch.randint(env.max_steps, (envs,), device=device)
    state = driver.encode(env.observe())
    target = deepcopy(driver).requires_grad_(False)
    opt = torch.optim.Adam(driver.parameters(), lr=3e-4)
    if not driver.discrete:
        critics = nn.ModuleList([mlp(driver.inputs + 2, driver.widths, 1) for _ in range(2)]).to(device)
        frozen = deepcopy(critics).requires_grad_(False)
        qopt = torch.optim.Adam(critics.parameters(), lr=3e-4)
    capacity = max(envs, min(steps, 250000) // envs * envs)
    replay = torch.empty(capacity, 2 * driver.inputs + 4, device=device)
    for i in range(steps // envs):
        with torch.no_grad():
            action = driver.act(state)
            if driver.discrete:
                random = driver.commands[torch.randint(4, (envs,), device=device)]
                epsilon = max(0.05, 1 - 1.5 * i * envs / steps)
                action = torch.where(torch.rand(envs, 1, device=device) < epsilon, random, action)
            else:
                action = (action + 0.2 * torch.randn_like(action)).clamp(-1, 1)
                if i < 16:
                    action.uniform_(-1, 1)
            obs, reward, done, info = env.step(action)
            nxt = driver.encode(obs)
            final = driver.encode(info["final_obs"]) if "final_obs" in info else nxt
            offset = i * envs % capacity
            replay[offset : offset + envs] = torch.cat(
                (state, action, reward[:, None], info["terminated"][:, None], torch.where(done[:, None], final, nxt)), 1
            )
            state = nxt
            if i < 16:
                continue
            sample = replay[torch.randint(min((i + 1) * envs, capacity), (256,), device=device)]
            s, a, r, terminal, f = sample.split([driver.inputs, 2, 1, 1, driver.inputs], 1)
            if driver.discrete:
                future = target.net(f).amax(1, keepdim=True)
            else:
                noise = (0.2 * torch.randn_like(a)).clamp(-0.5, 0.5)
                pair = torch.cat((f, (target.act(f) + noise).clamp(-1, 1)), 1)
                future = torch.minimum(frozen[0](pair), frozen[1](pair))
            y = r + 0.99 * (1 - terminal) * future
        if driver.discrete:
            idx = (driver.commands[None] - a[:, None]).square().sum(-1).argmin(1, keepdim=True)
            loss = smooth_l1_loss(driver.net(s).gather(1, idx), y)
        else:
            pair = torch.cat((s, a), 1)
            qloss = sum((q(pair) - y).square().mean() for q in critics)
            qopt.zero_grad()
            qloss.backward()
            qopt.step()
            if i % 2:
                continue
            update_target(frozen, critics)
            loss = -critics[0](torch.cat((s, driver.act(s)), 1)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(driver.parameters(), 10.0)
        opt.step()
        update_target(target, driver)
        if i % 240 == 0:
            print("Training steps", (i + 1) * envs, "loss", float(loss.detach()), flush=True)
