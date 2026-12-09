"""Interacting Multi-Head Attention (IMHA) network (PyTorch).

Port of the Kaggle notebook used for the CVIP 2026 paper
("IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant
Disease Detection"). Equation numbers refer to Sec. 3.1 of the paper.

    F      = CNN(X)                                   residual-SE multi-scale backbone
    h^(0)  = Proj(L2Norm(Reshape(F)))                 N = H'W' spatial tokens, dim D
    for t in 0..T-1:
        p_k   = softmax(W_k h^(t))                    K token-level local classifiers
        e_k   = -sum_c p_k log p_k                    Shannon entropy per token
        a_k   = softmax_N(-e_k / tau)                 confidence-aware token weights
        z     = 1/K sum_k sum_n a_k(n) h^(t)(n)       global descriptor
        g, f  = sigmoid(W_g[h; z]), relu(W_f[h; z])
        h^(t+1) = h^(t) + g * f                       gated global-local interaction
    y_hat  = W_c z^(T)

    L = CE + beta * L_ent + lambda * L_div

`variant` selects the ablation rows of Table 1:
    baseline  - backbone + GAP + linear classifier
    mha       - + standard multi-head aggregation (learned token scores, T=1)
    entropy   - + entropy-guided weighting (T=1, L_ent)
    iterative - + iterative refinement (T=num_iterations, L_ent)
    full      - + diversity regularisation (full IMHA)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import build_backbone, init_keras_

VARIANTS = ("baseline", "mha", "entropy", "iterative", "full")
EPS = 1e-8


# --------------------------------------------------------------------------- #
# Functional pieces (free functions so they are unit-testable)
# --------------------------------------------------------------------------- #
def compute_multihead_entropy(probs_heads: torch.Tensor) -> torch.Tensor:
    """(B, K, N, C) probabilities -> (B, K, N) Shannon entropy (Eq. 4)."""
    return -(probs_heads * torch.log(probs_heads + EPS)).sum(-1)


def entropy_attention(entropy: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax over tokens of negative entropy (Eq. 5). (B, K, N) -> (B, K, N)."""
    return torch.softmax(-entropy / temperature, dim=-1)


def multihead_aggregate(h: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    """z = 1/K sum_k sum_n a_k(n) h(n) (Eqs. 6-7). h: (B,N,D), attention: (B,K,N) -> (B,D)."""
    return torch.einsum("bkn,bnd->bkd", attention, h).mean(1)


def diversity_loss(attention: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Orthogonality penalty ||A A^T - I||^2 on L2-normalised head maps (Eq. 13).

    reduction="mean" reproduces the notebook (mean over B, K, K entries);
    reduction="frobenius" is the literal paper form (sum over K x K, mean over batch).
    """
    a = F.normalize(attention, dim=-1, eps=1e-12)
    sim = a @ a.transpose(1, 2)  # (B, K, K)
    eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
    sq = (sim - eye).pow(2)
    if reduction == "frobenius":
        return sq.sum((1, 2)).mean()
    return sq.mean()


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
class MultiHeadLocalPrediction(nn.Module):
    """K independent token-level linear classifiers -> (B, K, N, C) probabilities (Eq. 3)."""

    def __init__(self, dim: int, num_classes: int, num_heads: int):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(dim, num_classes) for _ in range(num_heads))

    def forward(self, h):
        h = h.float()  # entropy / softmax are kept in fp32 under autocast
        with torch.autocast(device_type=h.device.type, enabled=False):
            return torch.stack([torch.softmax(head(h), dim=-1) for head in self.heads], dim=1)


class LearnedTokenAttention(nn.Module):
    """Ablation 'standard multi-head aggregation': a_k = softmax_N(w_k^T h)."""

    def __init__(self, dim: int, num_heads: int, temperature: float = 1.0):
        super().__init__()
        self.score = nn.Linear(dim, num_heads)
        self.temperature = temperature

    def forward(self, h):
        h = h.float()
        with torch.autocast(device_type=h.device.type, enabled=False):
            return torch.softmax(self.score(h).transpose(1, 2) / self.temperature, dim=-1)


class InteractionBlock(nn.Module):
    """Gated global-local refinement h + sigmoid(W_g[h;z]) * relu(W_f[h;z]) (Eqs. 8-11)."""

    def __init__(self, dim: int):
        super().__init__()
        self.z_proj = nn.Linear(dim, dim)
        self.gate = nn.Linear(2 * dim, dim)
        self.transform = nn.Linear(2 * dim, dim)

    def forward(self, h, z):
        z = self.z_proj(z).to(h.dtype)
        z = z[:, None, :].expand(-1, h.shape[1], -1)  # broadcast (Eq. 8)
        hz = torch.cat([h, z], dim=-1)
        return h + torch.sigmoid(self.gate(hz)) * F.relu(self.transform(hz))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class IMHANet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        variant: str = "full",
        num_heads: int = 4,
        num_iterations: int = 3,
        feature_dim: int = 256,
        temperature: float = 1.0,
        beta: float = 0.1,
        lambda_div: float = 0.05,
        entropy_reduction: str = "sum",
        diversity_reduction: str = "mean",
        diversity_on: str = "last",
        dropout: float = 0.0,
        backbone: dict | None = None,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.num_classes = num_classes
        self.temperature = float(temperature)
        self.T = 1 if variant in ("mha", "entropy") else int(num_iterations)
        self.beta, self.lambda_div = float(beta), float(lambda_div)
        self.use_entropy_loss = variant in ("entropy", "iterative", "full") and beta > 0
        self.use_diversity = variant == "full" and lambda_div > 0
        self.entropy_reduction, self.diversity_reduction = entropy_reduction, diversity_reduction
        self.diversity_on = diversity_on

        bb = backbone or {}
        self.backbone = build_backbone(bb.get("arch", "custom"), weights=bb.get("weights", "imagenet"),
                                       trainable=bool(bb.get("trainable", True)))
        c = self.backbone.out_channels
        if variant == "baseline":
            head_dim = c
        else:
            head_dim = feature_dim
            self.feature_proj = nn.Linear(c, feature_dim)
            if variant == "mha":
                self.token_attn = LearnedTokenAttention(feature_dim, num_heads, temperature)
            else:
                self.local_head = MultiHeadLocalPrediction(feature_dim, num_classes, num_heads)
            # The interaction output of the last iteration never reaches the classifier
            # (y_hat = W_c z^(T) is computed before it), so it is only built when T > 1.
            if self.T > 1:
                self.interaction = InteractionBlock(feature_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(head_dim, num_classes)
        for child in self.children():  # Keras init everywhere except pretrained weights
            if not getattr(child, "pretrained", False):
                init_keras_(child)

    def forward(self, x):
        """x: (B,3,H,W) in [0,1]. Returns dict(logits, aux_loss, ent_loss, div_loss,
        attentions[T x (B,K,N)], entropies[T x (B,K,N)], grid=(H',W'), features)."""
        feat = self.backbone(x)
        out = {"attentions": [], "entropies": [], "grid": tuple(feat.shape[-2:])}

        if self.variant == "baseline":
            z = feat.mean(dim=(2, 3))
        else:
            h = feat.flatten(2).transpose(1, 2)  # (B, N, C), row-major tokens
            h = self.feature_proj(F.normalize(h, dim=-1, eps=1e-12))
            for t in range(self.T):
                if self.variant == "mha":
                    attention = self.token_attn(h)
                else:
                    entropy = compute_multihead_entropy(self.local_head(h))
                    attention = entropy_attention(entropy, self.temperature)
                    out["entropies"].append(entropy)
                out["attentions"].append(attention)
                z = multihead_aggregate(h.float(), attention)
                if t < self.T - 1:
                    h = self.interaction(h, z)

        out["features"] = z
        out["logits"] = self.classifier(self.dropout(z)).float()

        aux = out["logits"].new_zeros(())
        if self.use_entropy_loss:
            terms = [(a * e).mean() for a, e in zip(out["attentions"], out["entropies"])]
            ent = torch.stack(terms).sum()
            if self.entropy_reduction == "mean":  # paper Eq. 14 normalisation (1/T)
                ent = ent / len(terms)
            out["ent_loss"] = ent
            aux = aux + self.beta * ent
        if self.use_diversity:
            maps = out["attentions"] if self.diversity_on == "all" else out["attentions"][-1:]
            div = torch.stack([diversity_loss(a, self.diversity_reduction) for a in maps]).mean()
            out["div_loss"] = div
            aux = aux + self.lambda_div * div
        out["aux_loss"] = aux
        return out
