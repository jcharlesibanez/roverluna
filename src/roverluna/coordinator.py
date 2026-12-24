"""Mission-level choices using the scout's estimated position, remaining time and radio state."""

import torch


def assignments(m, pos, base, low):
    """Reassign angular sectors within each radio component. Hold a direct relay
    while it is the sole direct neighbour of a connected, non-direct teammate.
    A scout that cannot upload for too long heads home until it reconnects.
    """
    k = m.K
    homes = low | m.recall
    if m.design.strategy != "resilient":
        return homes, None
    elapsed = m.sim.control_dt * m.t
    eta = 1.3 * (pos - base).norm(dim=1) / min(m.design.max_speed, 0.2)
    m.deadline_return |= m.deadline_s - elapsed <= eta + 3
    m.courier = ~m.with_rover & (m.outage >= m.design.outage_s)
    homes = homes | m.deadline_return | m.courier
    direct = m.links[:, 0, 1:]
    edges = m.links[:, 1:, 1:]
    available = ~(homes | m.lost).view(m.M, k)
    bridges = edges & direct[:, :, None] & ~direct[:, None, :]
    needed = bridges & (bridges.sum(1, keepdim=True) == 1)
    m.relay = (needed.any(2) & available).flatten()
    # Bias the existing cost planner toward a sector, but allow any reachable
    # frontier if the assigned sector has no useful terrain left.
    group = m.groups.view(m.M, k)
    peers = (group[:, :, None] == group[:, None, :]) & (available & ~m.relay.view(m.M, k))[:, None]
    rank = peers.tril(-1).sum(-1)
    angle = 2 * torch.pi * rank / peers.sum(-1).clamp(min=1)
    axis = torch.stack([angle.cos(), angle.sin()], -1) * (peers.sum(-1) > 1)[..., None]
    return homes, (base, axis.flatten(0, 1))
