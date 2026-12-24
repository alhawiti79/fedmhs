"""FedMHS model (PyTorch).

Parameter naming is load-bearing: fl/aggregation.py maps names to blocks
    enc.<modality>.*      modality block (text / audio / visual), shared
    fusion.*, head_bin.*  fusion block, shared
    *norm*                personal (FedBN-style, never sent)
    head_sev.*, head_item.*  personal instrument heads (never sent)
Frozen backbone weights have requires_grad=False and are never trained or sent.

Two encoder kinds per modality:
    FeatureEncoder  - input = precomputed frozen-encoder states or OpenFace features;
                      trainable = input projection + small adapter transformer.
    HFEncoder       - input = raw text / waveform; frozen HuggingFace backbone with
                      LoRA on attention query/value; trainable = LoRA + projection.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITIES = ("text", "audio", "visual")


# ------------------------------------------------------------------ LoRA

class LoRALinear(nn.Module):
    """y = W0 x + (alpha / r) * B A x, with W0 frozen and B initialised to zero."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)


def inject_lora(model: nn.Module, target_suffixes: Sequence[str], r: int, alpha: float) -> int:
    """Replace every nn.Linear whose attribute name is in target_suffixes by LoRALinear."""
    n = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_suffixes:
                setattr(module, child_name, LoRALinear(child, r, alpha))
                n += 1
    return n


# ------------------------------------------------------------------ encoders

def _pad(seqs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """List of (L_i, D) -> (B, L_max, D) and pad mask (B, L_max), True = padding."""
    L = max(s.shape[0] for s in seqs)
    out = seqs[0].new_zeros(len(seqs), L, seqs[0].shape[1])
    mask = torch.ones(len(seqs), L, dtype=torch.bool, device=seqs[0].device)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
        mask[i, : s.shape[0]] = False
    return out, mask


def _pool_tokens(x: torch.Tensor, mask: torch.Tensor, max_tokens: int):
    """Average-pool along time to at most max_tokens tokens, PER SEQUENCE.

    Each sequence is pooled according to its OWN length (position j of a sequence of length L > T
    goes to bucket floor(j * T / L)), so a sequence's output never depends on the other sequences in
    the batch. This keeps every participant's gradient a function of that participant's data alone
    when participants are batched together for per-participant DP clipping.
    """
    B, L, D = x.shape
    if L <= max_tokens:
        return x, mask
    T = max_tokens
    lengths = (~mask).sum(1)                                      # (B,)
    pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
    long_seq = (lengths > T).unsqueeze(1)
    bucket = torch.where(long_seq, (pos * T) // lengths.clamp(min=1).unsqueeze(1), pos)
    valid = (~mask) & (bucket < T)
    bucket = torch.where(valid, bucket, torch.full_like(bucket, T))  # invalid -> overflow slot
    out = x.new_zeros(B, T + 1, D)
    cnt = x.new_zeros(B, T + 1)
    out.scatter_add_(1, bucket.unsqueeze(-1).expand(B, L, D), x * valid.unsqueeze(-1))
    cnt.scatter_add_(1, bucket, valid.to(x.dtype))
    out, cnt = out[:, :T], cnt[:, :T]
    return out / cnt.clamp(min=1).unsqueeze(-1), cnt == 0


class FeatureEncoder(nn.Module):
    def __init__(self, in_dim: int, d: int = 256, layers: int = 2, heads: int = 4, max_tokens: int = 32,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.adapter = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.max_tokens = max_tokens

    def forward(self, inputs: list[torch.Tensor]):
        x, mask = _pad(inputs)
        x = self.adapter(self.inp(x), src_key_padding_mask=mask)
        return _pool_tokens(x, mask, self.max_tokens)


class HFEncoder(nn.Module):
    """Frozen HuggingFace backbone + LoRA. kind = 'text' (XLM-R) or 'audio' (WavLM)."""

    TARGETS = {"text": ("query", "value"), "audio": ("q_proj", "v_proj")}

    def __init__(self, kind: str, model_name: str, d: int = 256, lora_r: int = 8, lora_alpha: float = 16.0,
                 max_tokens: int = 32, full_finetune: bool = False):
        super().__init__()
        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

        self.kind, self.max_tokens = kind, max_tokens
        self.backbone = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        if kind == "text":
            self.processor = AutoTokenizer.from_pretrained(model_name)
        else:
            self.processor = AutoFeatureExtractor.from_pretrained(model_name)
        if full_finetune:  # ablation: "full fine-tuning instead of LoRA"
            for p in self.backbone.parameters():
                p.requires_grad_(True)
        else:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            n = inject_lora(self.backbone, self.TARGETS[kind], lora_r, lora_alpha)
            assert n > 0, f"no LoRA targets found in {model_name}"
        n_layers = self.backbone.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.inp = nn.Linear(self.backbone.config.hidden_size, d)

    def forward(self, inputs):
        dev = self.layer_weights.device
        if self.kind == "text":
            enc = self.processor(list(inputs), return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(dev) for k, v in enc.items()}
            out = self.backbone(**enc)
            mask = enc["attention_mask"] == 0
        else:
            enc = self.processor([np.asarray(w) for w in inputs], sampling_rate=16000, return_tensors="pt",
                                 padding=True, return_attention_mask=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            out = self.backbone(**enc)
            frames = out.hidden_states[-1].shape[1]
            mask = self.backbone._get_feature_vector_attention_mask(frames, enc["attention_mask"]) == 0
        hs = torch.stack(out.hidden_states, 0)  # (layers, B, L, H)
        w = torch.softmax(self.layer_weights, 0).view(-1, 1, 1, 1)
        x = self.inp((w * hs).sum(0))
        return _pool_tokens(x, mask, self.max_tokens)


# ------------------------------------------------------------------ full model

class FedMHSModel(nn.Module):
    def __init__(self, encoders: dict[str, nn.Module], d: int = 256, fusion_layers: int = 2, heads: int = 4,
                 n_items: int = 0, dropout: float = 0.1, modality_dropout: float = 0.3, n_cat: int = 0):
        super().__init__()
        self.enc = nn.ModuleDict(encoders)
        self.modalities = tuple(encoders.keys())
        self.modality_dropout = modality_dropout
        self.fusion = nn.ModuleDict({
            "cls": nn.ParameterDict({"tok": nn.Parameter(torch.zeros(1, 1, d))}),
            "type_emb": nn.Embedding(len(MODALITIES), d),
            "tf": nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True),
                fusion_layers, enable_nested_tensor=False),
        })
        self.fusion_norm = nn.LayerNorm(d)  # personal (name contains 'norm')
        self.head_bin = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d // 2, 1))
        self.n_items = n_items
        self.head_item = nn.Linear(d, n_items) if n_items else None
        self.head_sev = None if n_items else nn.Linear(d, 1)
        self.n_cat = n_cat
        self.head_cat = nn.Linear(d, n_cat) if n_cat else None  # PHQ-9 symptom category (personal)

    # segments: list of dicts modality -> tensor / raw input (missing modality = absent key)
    def forward(self, segments: list[dict], drop_modalities: bool = False):
        B = len(segments)
        dev = self.fusion["cls"]["tok"].device
        tokens, masks, pooled = [], [], {}
        for mi, m in enumerate(MODALITIES):
            if m not in self.enc:
                continue
            present = [i for i, s in enumerate(segments) if m in s]
            if not present:
                continue
            x, msk = self.enc[m]([segments[i][m] for i in present])
            full_x = x.new_zeros(B, x.shape[1], x.shape[2])
            full_m = torch.ones(B, x.shape[1], dtype=torch.bool, device=dev)
            idx = torch.tensor(present, device=dev)
            full_x[idx], full_m[idx] = x, msk
            full_x = full_x + self.fusion["type_emb"].weight[mi]
            tokens.append(full_x)
            masks.append(full_m)
            valid = (~full_m).float().unsqueeze(-1)
            pooled[m] = ((full_x * valid).sum(1) / valid.sum(1).clamp(min=1), (~full_m).any(1))
        x = torch.cat(tokens, 1)
        mask = torch.cat(masks, 1)
        if drop_modalities and self.training and len(tokens) > 1:
            mask = self._modality_dropout(mask, [t.shape[1] for t in tokens])
        cls = self.fusion["cls"]["tok"].expand(B, -1, -1)
        x = torch.cat([cls, x], 1)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), mask], 1)
        z = self.fusion_norm(self.fusion["tf"](x, src_key_padding_mask=mask)[:, 0])
        out = {"z": z, "logit": self.head_bin(z).squeeze(-1), "pooled": pooled}
        if self.head_item is not None:
            items = self.head_item(z)
            out["items"] = items
            out["sev"] = items.sum(-1)  # severity = sum of item predictions (exact explanation)
        else:
            out["sev"] = self.head_sev(z).squeeze(-1)
        if self.head_cat is not None:
            out["cat_logits"] = self.head_cat(z)
        return out

    def _modality_dropout(self, mask: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        """Drop each present modality with prob p per segment, keeping at least one."""
        B = mask.shape[0]
        starts = np.cumsum([0] + lengths)
        present = torch.stack([(~mask[:, a:b]).any(1) for a, b in zip(starts[:-1], starts[1:])], 1)
        drop = (torch.rand_like(present.float()) < self.modality_dropout) & present
        keep_any = (present & ~drop).any(1)
        drop[~keep_any] = False  # never drop everything
        mask = mask.clone()
        for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
            mask[drop[:, k], a:b] = True
        return mask


# ------------------------------------------------------------------ losses

def info_nce_within_participant(pooled: dict, tau: float = 0.1) -> torch.Tensor:
    """Text-audio alignment using only one participant's own segments as negatives.

    Restricting negatives to the same participant keeps each participant's gradient a
    function of that participant's data alone, which per-participant DP clipping requires.
    """
    if "text" not in pooled or "audio" not in pooled:
        return torch.zeros((), device=next(iter(pooled.values()))[0].device)
    (t, t_ok), (a, a_ok) = pooled["text"], pooled["audio"]
    ok = t_ok & a_ok
    if ok.sum() < 2:
        return t.new_zeros(())
    t, a = F.normalize(t[ok], dim=-1), F.normalize(a[ok], dim=-1)
    logits = t @ a.T / tau
    target = torch.arange(len(t), device=t.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def participant_loss(model: FedMHSModel, p, sev_max: float, lam: dict, pos_weight: float,
                     device, train: bool = True) -> torch.Tensor:
    """Loss for ONE participant (segments averaged at logit level)."""
    segs = [to_device(s, device) for s in p.segments]
    out = model(segs, drop_modalities=train)
    return loss_from_outputs(out, p, sev_max, lam, pos_weight, device)


def _slice_out(out: dict, a: int, b: int) -> dict:
    res = {}
    for k, v in out.items():
        if k == "pooled":
            res[k] = {m: (e[a:b], ok[a:b]) for m, (e, ok) in v.items()}
        elif torch.is_tensor(v):
            res[k] = v[a:b]
    return res


def batch_participant_losses(model: FedMHSModel, participants, sev_max: float, lam: dict, pos_weight: float,
                             device, train: bool = True) -> torch.Tensor:
    """Per-participant losses (B,) from ONE forward pass over all their segments.

    Segments are independent rows of the model (per-sequence pooling, per-row LayerNorm, masked
    attention, InfoNCE negatives from the same participant), so loss b depends only on participant b.
    """
    segs, bounds = [], []
    for p in participants:
        a = len(segs)
        segs.extend(to_device(s, device) for s in p.segments)
        bounds.append((a, len(segs)))
    out = model(segs, drop_modalities=train)
    return torch.stack([loss_from_outputs(_slice_out(out, a, b), p, sev_max, lam, pos_weight, device)
                        for p, (a, b) in zip(participants, bounds)])


def loss_from_outputs(out: dict, p, sev_max: float, lam: dict, pos_weight: float, device) -> torch.Tensor:
    loss = out["logit"].new_zeros(())
    if p.y_bin is not None and p.y_bin >= 0:  # screening label available
        y = torch.tensor(float(p.y_bin), device=device)
        loss = loss + F.binary_cross_entropy_with_logits(out["logit"].mean(), y,
                                                         pos_weight=torch.tensor(pos_weight, device=device))
    if p.y_sev is not None and np.isfinite(p.y_sev):
        sev_hat = out["sev"].mean() / sev_max
        loss = loss + lam.get("sev", 0.0) * (sev_hat - p.y_sev / sev_max) ** 2
    if getattr(p, "y_cat", None) is not None and "cat_logits" in out:
        target = torch.tensor(int(p.y_cat), device=device)
        loss = loss + lam.get("cat", 1.0) * F.cross_entropy(out["cat_logits"].mean(0, keepdim=True), target[None])
    if "items" in out and p.y_items is not None:
        it = torch.as_tensor(p.y_items, device=device) / sev_max
        loss = loss + lam.get("item", 0.0) * F.mse_loss(out["items"].mean(0) / sev_max, it, reduction="sum")
    loss = loss + lam.get("align", 0.0) * info_nce_within_participant(out["pooled"])
    return loss


def to_device(seg: dict, device) -> dict:
    out = {}
    for k, v in seg.items():
        out[k] = torch.as_tensor(v, device=device) if isinstance(v, np.ndarray) and v.ndim == 2 else v
    return out


@torch.no_grad()
def predict_participants(model: FedMHSModel, participants, device, mc_samples: int = 0):
    """Participant-level p(y=1), severity, items, fused embedding (mean over segments).

    mc_samples > 0 returns MC-dropout mean and std (for the PP-XMDA routing baseline).
    """
    model.eval()
    p1, sev, items, z, sd, cat = [], [], [], [], [], []
    for p in participants:
        segs = [to_device(s, device) for s in p.segments]
        out = model(segs)
        p1.append(torch.sigmoid(out["logit"].mean()).item())
        sev.append(out["sev"].mean().item())
        items.append(out["items"].mean(0).cpu().numpy() if "items" in out else None)
        z.append(out["z"].mean(0).cpu().numpy())
        if "cat_logits" in out:
            cat.append(torch.softmax(out["cat_logits"].mean(0), -1).cpu().numpy())
        if mc_samples:
            model.train()
            draws = [torch.sigmoid(model(segs)["logit"].mean()).item() for _ in range(mc_samples)]
            model.eval()
            sd.append(float(np.std(draws)))
    res = {"p1": np.array(p1), "sev": np.array(sev), "items": items, "z": np.stack(z)}
    if cat:
        res["cat_probs"] = np.stack(cat)
    if mc_samples:
        res["mc_sd"] = np.array(sd)
    return res


def build_model(site_dims: dict[str, int], cfg: dict, n_items: int = 0, n_cat: int = 0) -> FedMHSModel:
    """Build encoders for every modality any site holds (features mode or HF/LoRA)."""
    d = cfg["d"]
    encs: dict[str, nn.Module] = {}
    for m, dim in site_dims.items():
        hf = cfg.get("hf_models", {}).get(m)
        if cfg.get("encoder_mode") == "lora" and hf:
            encs[m] = HFEncoder(m, hf, d, cfg["lora_r"], cfg["lora_alpha"], cfg["max_tokens"],
                                full_finetune=cfg.get("full_finetune", False))
        else:
            encs[m] = FeatureEncoder(dim, d, cfg["adapter_layers"], cfg["heads"], cfg["max_tokens"])
    return FedMHSModel(encs, d, cfg["fusion_layers"], cfg["heads"], n_items,
                          modality_dropout=cfg["modality_dropout"], n_cat=n_cat)
