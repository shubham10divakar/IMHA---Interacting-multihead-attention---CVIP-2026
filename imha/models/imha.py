"""Interacting Multi-Head Attention (IMHA) network.

Faithful port of the Kaggle notebook used for the CVIP 2026 paper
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

import keras
import tensorflow as tf
from keras import layers

from .backbone import OptimizedBackbone

VARIANTS = ("baseline", "mha", "entropy", "iterative", "full")
EPS = 1e-8


# --------------------------------------------------------------------------- #
# Functional pieces (kept as free functions so they are unit-testable)
# --------------------------------------------------------------------------- #
def compute_multihead_entropy(probs_heads: tf.Tensor) -> tf.Tensor:
    """(B, K, N, C) probabilities -> (B, K, N) Shannon entropy (Eq. 4)."""
    return -tf.reduce_sum(probs_heads * tf.math.log(probs_heads + EPS), axis=-1)


def entropy_attention(entropy: tf.Tensor, temperature: float) -> tf.Tensor:
    """Softmax over tokens of negative entropy (Eq. 5). (B, K, N) -> (B, K, N)."""
    return tf.nn.softmax(-entropy / temperature, axis=-1)


def multihead_aggregate(h: tf.Tensor, attention: tf.Tensor) -> tf.Tensor:
    """z = 1/K sum_k sum_n a_k(n) h(n) (Eqs. 6-7). h: (B,N,D), attention: (B,K,N) -> (B,D)."""
    z_heads = tf.einsum("bkn,bnd->bkd", attention, h)
    return tf.reduce_mean(z_heads, axis=1)


def diversity_loss(attention: tf.Tensor, reduction: str = "mean") -> tf.Tensor:
    """Orthogonality penalty ||A A^T - I||^2 on L2-normalised head maps (Eq. 13).

    reduction="mean" reproduces the notebook (mean over B, K, K entries);
    reduction="frobenius" is the literal paper form (sum over K x K, mean over batch).
    """
    a = tf.math.l2_normalize(attention, axis=-1)
    sim = tf.matmul(a, a, transpose_b=True)  # (B, K, K)
    eye = tf.eye(tf.shape(a)[1], dtype=a.dtype)
    sq = tf.square(sim - eye)
    if reduction == "frobenius":
        return tf.reduce_mean(tf.reduce_sum(sq, axis=[1, 2]))
    return tf.reduce_mean(sq)


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="imha")
class MultiHeadLocalPrediction(layers.Layer):
    """K independent token-level linear classifiers -> (B, K, N, C) probabilities (Eq. 3)."""

    def __init__(self, num_classes: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        self.num_classes, self.num_heads = num_classes, num_heads
        self.heads = [layers.Dense(num_classes, dtype="float32", name=f"head_{k}") for k in range(num_heads)]

    def call(self, h):
        h = tf.cast(h, tf.float32)  # entropy / softmax are kept in fp32 under mixed precision
        return tf.stack([tf.nn.softmax(head(h), axis=-1) for head in self.heads], axis=1)

    def get_config(self):
        return {**super().get_config(), "num_classes": self.num_classes, "num_heads": self.num_heads}


@keras.saving.register_keras_serializable(package="imha")
class LearnedTokenAttention(layers.Layer):
    """Ablation 'standard multi-head aggregation': a_k = softmax_N(w_k^T h)."""

    def __init__(self, num_heads: int, temperature: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_heads, self.temperature = num_heads, temperature
        self.score = layers.Dense(num_heads, dtype="float32", name="token_scores")

    def call(self, h):
        s = self.score(tf.cast(h, tf.float32))  # (B, N, K)
        return tf.nn.softmax(tf.transpose(s, [0, 2, 1]) / self.temperature, axis=-1)

    def get_config(self):
        return {**super().get_config(), "num_heads": self.num_heads, "temperature": self.temperature}


@keras.saving.register_keras_serializable(package="imha")
class InteractionBlock(layers.Layer):
    """Gated global-local refinement h + sigmoid(W_g[h;z]) * relu(W_f[h;z]) (Eqs. 8-11)."""

    def __init__(self, feature_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        self.z_proj = layers.Dense(feature_dim, name="z_proj")
        self.gate = layers.Dense(feature_dim, activation="sigmoid", name="gate")
        self.transform = layers.Dense(feature_dim, activation="relu", name="transform")

    def call(self, h, z):
        z = tf.cast(self.z_proj(z), h.dtype)
        z = tf.tile(z[:, None, :], [1, tf.shape(h)[1], 1])  # broadcast (Eq. 8)
        hz = tf.concat([h, z], axis=-1)
        return h + self.gate(hz) * self.transform(hz)

    def get_config(self):
        return {**super().get_config(), "feature_dim": self.feature_dim}


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="imha")
class IMHANet(keras.Model):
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
        **kwargs,
    ):
        super().__init__(**kwargs)
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.cfg = dict(
            num_classes=num_classes, variant=variant, num_heads=num_heads,
            num_iterations=num_iterations, feature_dim=feature_dim, temperature=temperature,
            beta=beta, lambda_div=lambda_div, entropy_reduction=entropy_reduction,
            diversity_reduction=diversity_reduction, diversity_on=diversity_on, dropout=dropout,
        )
        self.variant = variant
        self.num_classes = num_classes
        self.temperature = float(temperature)
        self.T = 1 if variant in ("mha", "entropy") else int(num_iterations)
        self.use_entropy_loss = variant in ("entropy", "iterative", "full") and beta > 0
        self.use_diversity = variant == "full" and lambda_div > 0
        self.beta, self.lambda_div = float(beta), float(lambda_div)
        self.entropy_reduction, self.diversity_reduction = entropy_reduction, diversity_reduction
        self.diversity_on = diversity_on

        self.backbone = OptimizedBackbone(name="backbone")
        self.dropout = layers.Dropout(dropout) if dropout > 0 else None
        self.classifier = layers.Dense(num_classes, dtype="float32", name="classifier")

        if variant == "baseline":
            self.gap = layers.GlobalAveragePooling2D()
        else:
            self.feature_proj = layers.Dense(feature_dim, name="feature_proj")
            if variant == "mha":
                self.token_attn = LearnedTokenAttention(num_heads, temperature, name="token_attention")
            else:
                self.local_head = MultiHeadLocalPrediction(num_classes, num_heads, name="local_heads")
            # The interaction output of the last iteration never reaches the classifier
            # (y_hat = W_c z^(T) is computed before it), so it is only built when T > 1.
            if self.T > 1:
                self.interaction = InteractionBlock(feature_dim, name="interaction")

        self.ent_tracker = keras.metrics.Mean(name="ent_loss")
        self.div_tracker = keras.metrics.Mean(name="div_loss")

    # ---- forward --------------------------------------------------------- #
    def forward(self, x, training=False):
        """Returns dict(logits, attentions[T x (B,K,N)], entropies[T x (B,K,N)], grid=(H',W'))."""
        feat = self.backbone(x, training=training)
        grid = tf.shape(feat)[1:3]
        out = {"attentions": [], "entropies": [], "grid": grid}

        if self.variant == "baseline":
            z = self.gap(feat)
        else:
            b = tf.shape(feat)[0]
            h = tf.reshape(feat, (b, -1, feat.shape[-1]))  # (B, N, C)
            h = tf.math.l2_normalize(h, axis=-1)
            h = self.feature_proj(h)
            for t in range(self.T):
                if self.variant == "mha":
                    attention = self.token_attn(h)
                else:
                    entropy = compute_multihead_entropy(self.local_head(h))
                    attention = entropy_attention(entropy, self.temperature)
                    out["entropies"].append(entropy)
                out["attentions"].append(attention)
                z = multihead_aggregate(tf.cast(h, attention.dtype), attention)
                if t < self.T - 1:
                    h = self.interaction(h, z)

        if self.dropout is not None:
            z = self.dropout(z, training=training)
        out["logits"] = self.classifier(z)
        out["features"] = z
        return out

    def call(self, x, training=False):
        out = self.forward(x, training=training)

        if self.use_entropy_loss:
            terms = [tf.reduce_mean(a * e) for a, e in zip(out["attentions"], out["entropies"])]
            ent = tf.add_n(terms)
            if self.entropy_reduction == "mean":  # paper Eq. 14 normalisation (1/T)
                ent = ent / float(len(terms))
            self.add_loss(self.beta * ent)
            self.ent_tracker.update_state(ent)
        if self.use_diversity:
            maps = out["attentions"] if self.diversity_on == "all" else out["attentions"][-1:]
            div = tf.add_n([diversity_loss(a, self.diversity_reduction) for a in maps]) / float(len(maps))
            self.add_loss(self.lambda_div * div)
            self.div_tracker.update_state(div)
        return out["logits"]

    def get_config(self):
        return {**super().get_config(), **self.cfg}

    @classmethod
    def from_config(cls, config):
        return cls(**config)
