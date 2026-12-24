"""Site-side training for FedMHS (PyTorch).

One federated round = ONE DP step at every site (distributed-DP mode):
  1. Poisson-sample participants with rate q_s = B / N_s (same expected batch B everywhere).
  2. For each sampled participant, compute the gradient of its own loss over every
     parameter the site trains (shared blocks it holds + personal params), clip the
     joint vector to norm C.
  3. Sum clipped gradients; add Gaussian noise with the per-parameter std from
     fl/aggregation.noise_std_per_param (shared: sigma*C/sqrt(|S_m|), personal: sigma*C).
  4. Shared sums go to secure aggregation; personal sums update personal params locally.
Why one step per round: with multi-step local training, intermediate local states would
depend on gradients carrying only the site's share of the noise, so the released update
would not be protected by the full noise. One step per round keeps the analysis exact.

Personal params are trained with the same noisy mechanism because the shared gradients of
later rounds are computed through them; a non-private personal layer would make other
participants' gradients depend on participant u's data.

The Ditto model v_s is a separate copy trained without DP. It never influences what is
sent, but it IS released at the site, so audit it with LiRA (scripts/run_lira.py).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

import contextlib

from ..models import batch_participant_losses, participant_loss
from .aggregation import default_is_personal, noise_std_per_param


@dataclass
class DPConfig:
    sigma: float          # noise multiplier; 0 => no noise (eps = inf)
    clip: float           # per-participant clipping norm C; inf => no clipping
    expected_batch: int   # B, identical across sites
    batched_grads: bool = True  # one forward + one batched backward per chunk instead of a loop
    grad_chunk: int = 16        # participants per batched backward (memory vs speed)


def trainable_names(model: torch.nn.Module, site_modalities: set[str]) -> list[str]:
    """Parameters this site trains: personal params + shared params of blocks it holds."""
    out = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("enc."):
            mod = n.split(".")[1]
            if mod not in site_modalities:
                continue
        out.append(n)
    return out


def poisson_sample(n: int, q: float, rng: np.random.Generator) -> np.ndarray:
    return np.flatnonzero(rng.random(n) < q)


def dp_noisy_grad_sums(
    model: torch.nn.Module,
    participants: list,
    names: list[str],
    noise_std: dict[str, float],
    dp: DPConfig,
    sev_max: float,
    lam: dict,
    pos_weight: float,
    device,
    gen: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Sum over participants of clipped per-participant gradients, plus noise."""
    params = dict(model.named_parameters())
    sums = {n: torch.zeros_like(params[n]) for n in names}
    norms = []
    model.train()
    if dp.batched_grads and participants:
        try:
            for i in range(0, len(participants), dp.grad_chunk):
                chunk = participants[i:i + dp.grad_chunk]
                _batched_clipped_sum(model, chunk, names, params, sums, norms, dp, sev_max, lam, pos_weight, device)
            participants = []  # done
        except RuntimeError as e:  # an op without a batching rule: fall back to the exact loop
            if not getattr(dp_noisy_grad_sums, "_warned", False):
                print(f"[fedmhs] batched per-participant gradients unavailable ({str(e)[:120]}); using loop")
                dp_noisy_grad_sums._warned = True
            sums = {n: torch.zeros_like(params[n]) for n in names}
            norms = []
            participants = list(participants)
    for p in participants:
        model.zero_grad(set_to_none=True)
        loss = participant_loss(model, p, sev_max, lam, pos_weight, device, train=True)
        loss.backward()
        grads = {n: (params[n].grad if params[n].grad is not None else torch.zeros_like(params[n])) for n in names}
        norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads.values())).item()
        norms.append(norm)
        factor = min(1.0, dp.clip / (norm + 1e-12)) if np.isfinite(dp.clip) else 1.0
        for n in names:
            sums[n].add_(grads[n], alpha=factor)
    model.zero_grad(set_to_none=True)
    if dp.sigma > 0:
        for n in names:
            std = noise_std[n]
            if std > 0:
                sums[n].add_(torch.randn(sums[n].shape, generator=gen, device="cpu").to(device) * std)
    return sums, {"n_sampled": len(participants), "median_grad_norm": float(np.median(norms)) if norms else 0.0}


def _math_attention():
    """Use the composite (math) attention kernel, whose backward can be batched over grad_outputs."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(SDPBackend.MATH)
    except Exception:
        return contextlib.nullcontext()


def _batched_clipped_sum(model, chunk, names, params, sums, norms, dp, sev_max, lam, pos_weight, device):
    """Per-participant gradients of a chunk in ONE batched backward (rows of the Jacobian), then clip."""
    plist = [params[n] for n in names]
    with _math_attention():
        losses = batch_participant_losses(model, chunk, sev_max, lam, pos_weight, device, train=True)
        B = losses.shape[0]
        eye = torch.eye(B, device=losses.device, dtype=losses.dtype)
        grads = torch.autograd.grad(losses, plist, grad_outputs=eye, is_grads_batched=True, allow_unused=True)
    grads = [g if g is not None else torch.zeros((B,) + tuple(p.shape), device=p.device, dtype=p.dtype)
             for g, p in zip(grads, plist)]
    sq = sum(g.reshape(B, -1).float().pow(2).sum(1) for g in grads)
    norm = sq.sqrt()
    norms.extend(norm.tolist())
    if np.isfinite(dp.clip):
        factor = (dp.clip / (norm + 1e-12)).clamp(max=1.0)
    else:
        factor = torch.ones_like(norm)
    for n, g in zip(names, grads):
        sums[n].add_((g * factor.view((B,) + (1,) * (g.dim() - 1)).to(g.dtype)).sum(0))


class SiteClient:
    def __init__(self, site, model: torch.nn.Module, site_modalities_all: dict[str, set[str]], dp: DPConfig,
                 lam: dict, personal_lr: float, ditto_mu: float, ditto_lr: float, ditto_steps: int,
                 device, seed: int, personal_optim: str = "sgd", personal_momentum: float = 0.0,
                 personal_decay: float = 0.05, head_max_norm: float = 1.0,
                 sigma_personal: float | None = None):
        self.site = site
        self.model = model.to(device)          # global-track model: shared params synced each round
        self.device = device
        self.dp, self.lam = dp, lam
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.names = trainable_names(self.model, site.modalities)
        self.shared_names = [n for n in self.names if not default_is_personal(n)]
        self.personal_names = [n for n in self.names if default_is_personal(n)]
        self.noise_std = noise_std_per_param(self.names, site.name, site_modalities_all, dp.sigma, dp.clip,
                                             sigma_personal=sigma_personal)
        params = dict(self.model.named_parameters())
        # SGD for noised personal params: Adam rescales by the noise variance and turns weak-signal
        # heads (severity, items) into a random walk under DP.
        pp = [params[n] for n in self.personal_names]
        self.personal_opt = (torch.optim.SGD(pp, lr=personal_lr, momentum=personal_momentum)
                             if personal_optim == "sgd" else torch.optim.Adam(pp, lr=personal_lr))
        # Under DP each personal parameter receives fresh N(0, (sigma*C/B)^2) noise every round and is
        # never averaged away, so without a restoring force it drifts as a random walk (norm ~ sqrt(rounds)).
        # A drifting head inflates the per-participant gradient of every shared layer beneath it, clipping
        # then flattens the signal, and the site stops learning (seen first on the 9-way Arabic head).
        # Two post-processing steps keep personal parameters bounded at no privacy cost:
        #   decay towards initialisation, p <- p0 + (1 - lambda)(p - p0), giving a stationary noise level;
        #   max-norm projection of each output row of the personal heads.
        self.personal_decay, self.head_max_norm = personal_decay, head_max_norm
        self.personal_init = {n: params[n].detach().clone() for n in self.personal_names}
        train = site.splits["train"]
        self.q = min(1.0, dp.expected_batch / len(train))
        labelled = [p.y_bin for p in train if p.y_bin is not None and p.y_bin >= 0]
        pos = sum(labelled)
        self.pos_weight = (len(labelled) - pos) / max(pos, 1) if labelled else 1.0
        # Ditto personalised copy (non-private, local only)
        self.ditto_mu, self.ditto_steps = ditto_mu, ditto_steps
        self.ditto = copy.deepcopy(self.model) if ditto_steps > 0 else None
        if self.ditto is not None:
            self.ditto_opt = torch.optim.Adam([p for p in self.ditto.parameters() if p.requires_grad], lr=ditto_lr)

    # ---- sync
    def load_shared(self, global_state: dict[str, torch.Tensor]):
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for n in self.shared_names:
                params[n].copy_(global_state[n])

    # ---- one DP round
    def dp_round(self) -> tuple[dict[str, torch.Tensor], dict]:
        train = self.site.splits["train"]
        idx = poisson_sample(len(train), self.q, self.rng)
        batch = [train[i] for i in idx]
        sums, info = dp_noisy_grad_sums(self.model, batch, self.names, self.noise_std, self.dp,
                                        self.site.sev_max, self.lam, self.pos_weight, self.device, self.gen)
        # personal params: local update from their noisy sum (divided by the EXPECTED batch size)
        params = dict(self.model.named_parameters())
        self.personal_opt.zero_grad(set_to_none=True)
        for n in self.personal_names:
            params[n].grad = sums[n] / self.dp.expected_batch
        self.personal_opt.step()
        self._bound_personal(params)
        shared = {n: sums[n] for n in self.shared_names}
        return shared, info

    @torch.no_grad()
    def _bound_personal(self, params):
        if self.dp.sigma <= 0:  # no noise, nothing to bound
            return
        lam = self.personal_decay
        for n in self.personal_names:
            p = params[n]
            if lam > 0:
                p0 = self.personal_init[n]
                p.copy_(p0 + (1.0 - lam) * (p - p0))
            if self.head_max_norm and n.startswith("head_") and n.endswith("weight") and p.dim() == 2:
                norms = p.norm(dim=1, keepdim=True).clamp(min=1e-12)
                p.mul_(torch.clamp(self.head_max_norm / norms, max=1.0))

    # ---- Ditto
    def ditto_round(self, global_state: dict[str, torch.Tensor]):
        if self.ditto is None:
            return
        train = self.site.splits["train"]
        self.ditto.train()
        dparams = dict(self.ditto.named_parameters())
        for _ in range(self.ditto_steps):
            idx = self.rng.choice(len(train), size=min(self.dp.expected_batch, len(train)), replace=False)
            self.ditto_opt.zero_grad(set_to_none=True)
            loss = batch_participant_losses(self.ditto, [train[i] for i in idx], self.site.sev_max, self.lam,
                                            self.pos_weight, self.device, train=True).mean()
            prox = sum(((dparams[n] - global_state[n]) ** 2).sum() for n in self.shared_names)
            (loss + 0.5 * self.ditto_mu * prox).backward()
            self.ditto_opt.step()
