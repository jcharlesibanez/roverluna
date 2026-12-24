"""Radio routing for one batched mission or multiple carriers on the same map."""

import torch


def network(teams, rock_limit):
    antennas, alive, bases = [], [], []
    for m in teams:
        ant = m.sim.pose()[0] + torch.tensor([0, 0, 0.3], device=m.dev)
        ant[:, 0, 2] += 1.0
        antennas.append(ant)
        ok = ~m.power.dead
        ok[:, 1:] &= ~m.lost.view(m.M, m.K)
        alive.append(ok)
        base = torch.zeros_like(ok)
        base[:, 0] = ok[:, 0]
        bases.append(base)
    p, ok, base = (torch.cat(v, dim=1) for v in (antennas, alive, bases))
    m = teams[0]
    near = (p[:, :, None] - p[:, None]).norm(dim=-1) < m.design.radio_m
    link = near & (m.sim.rock_between(p) < rock_limit) & ok[:, None] & ok[:, :, None]
    # A disconnected node gets its own component, even when its radio is off.
    reach = (link | torch.eye(link.size(-1), dtype=torch.bool, device=m.dev)).float()
    for _ in range((link.size(-1) - 1).bit_length()):
        reach = (reach @ reach).clamp(max=1)
    groups = reach.argmax(-1)
    connected = (reach.bool() & base[:, None]).any(-1)
    return link, groups, connected
