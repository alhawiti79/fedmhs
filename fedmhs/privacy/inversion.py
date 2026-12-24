"""Gradient inversion against one participant's update (Geiping et al., NeurIPS 2020), features mode.

Threat: an honest-but-curious server that could see ONE site's update for a batch of one
participant (i.e. WITHOUT secure aggregation). The attacker knows the model, the label and
the segment shapes, and optimises dummy inputs so their gradient matches the observed one
(cosine distance + total-variation prior along time).

Report: cosine similarity between reconstructed and true inputs per modality, with the
observed gradient (a) clean, (b) clipped + DP noise. Secure aggregation removes the
single-participant view altogether; this attack shows what it prevents.
"""
from __future__ import annotations

import torch

from ..models import participant_loss, to_device


def _grads(model, participant, names, sev_max, lam, device, create_graph=False):
    params = dict(model.named_parameters())
    loss = participant_loss(model, participant, sev_max, lam, 1.0, device, train=False)
    return torch.autograd.grad(loss, [params[n] for n in names], create_graph=create_graph, allow_unused=True)


def invert(model, participant, observed: list[torch.Tensor], names: list[str], sev_max: float, lam: dict,
           device, steps: int = 2000, lr: float = 0.05, tv: float = 1e-3, seed: int = 0):
    """Returns (reconstructed participant, {modality: mean cosine(recon, true)})."""
    import copy

    torch.manual_seed(seed)
    model.eval()  # deterministic forward; no modality dropout
    true = [to_device(s, device) for s in participant.segments]
    dummy_segs = [{m: torch.randn_like(x).requires_grad_(True) for m, x in s.items() if torch.is_tensor(x)}
                  for s in true]
    leaves = [x for s in dummy_segs for x in s.values()]
    opt = torch.optim.Adam(leaves, lr=lr)
    dummy = copy.copy(participant)
    for _ in range(steps):
        opt.zero_grad()
        dummy.segments = dummy_segs
        g = _grads(model, dummy, names, sev_max, lam, device, create_graph=True)
        num = sum((a * b).sum() for a, b in zip(g, observed) if a is not None)
        den = torch.sqrt(sum((a ** 2).sum() for a in g if a is not None)) * \
            torch.sqrt(sum((b ** 2).sum() for b in observed))
        loss = 1 - num / (den + 1e-12)
        loss = loss + tv * sum((x[1:] - x[:-1]).abs().mean() for x in leaves if x.shape[0] > 1)
        loss.backward()
        opt.step()
    sims: dict[str, list[float]] = {}
    for s_true, s_rec in zip(true, dummy_segs):
        for m, x in s_rec.items():
            c = torch.nn.functional.cosine_similarity(x.detach().flatten(), s_true[m].flatten(), dim=0)
            sims.setdefault(m, []).append(float(c))
    return dummy, {m: sum(v) / len(v) for m, v in sims.items()}


def observed_update(model, participant, names, sev_max, lam, device, clip=None, sigma=0.0, seed=0):
    """The single-participant gradient an attacker would see, optionally clipped and noised."""
    g = [x if x is not None else torch.zeros(1, device=device)
         for x in _grads(model, participant, names, sev_max, lam, device)]
    if clip is not None:
        norm = torch.sqrt(sum((x ** 2).sum() for x in g))
        g = [x * min(1.0, clip / (norm.item() + 1e-12)) for x in g]
        if sigma > 0:
            gen = torch.Generator().manual_seed(seed)
            g = [x + torch.randn(x.shape, generator=gen).to(device) * sigma * clip for x in g]
    return [x.detach() for x in g]
