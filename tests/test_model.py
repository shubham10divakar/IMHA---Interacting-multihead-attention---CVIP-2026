import numpy as np
import pytest
import tensorflow as tf

from imha.models import VARIANTS, build_model, count_params
from imha.models.imha import (
    compute_multihead_entropy,
    diversity_loss,
    entropy_attention,
    multihead_aggregate,
)


def _cfg(variant="full", **m):
    return {"model": {"name": "imha", "variant": variant, **m}, "data": {"image_size": 224}}


def test_param_counts_match_paper():
    """Paper Table 4: backbone 1.23M, full IMHA 1.72M (38 classes)."""
    pc = count_params(build_model(_cfg("full"), 38))
    assert round(pc["backbone"] / 1e6, 2) == 1.23
    assert round(pc["total"] / 1e6, 2) == 1.72
    assert round(pc["head"] / 1e6, 2) == 0.49


def test_params_constant_across_iterations():
    p2 = count_params(build_model(_cfg(num_iterations=2), 38))["total"]
    p5 = count_params(build_model(_cfg(num_iterations=5), 38))["total"]
    assert p2 == p5


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_forward_and_losses(variant):
    cfg = _cfg(variant, feature_dim=32)
    cfg["data"]["image_size"] = 64
    m = build_model(cfg, 5)
    out = m.forward(tf.random.uniform((2, 64, 64, 3)))
    assert out["logits"].shape == (2, 5)
    expected_T = {"baseline": 0, "mha": 1, "entropy": 1, "iterative": 3, "full": 3}[variant]
    assert len(out["attentions"]) == expected_T
    m(tf.random.uniform((2, 64, 64, 3)))
    n_losses = {"baseline": 0, "mha": 0, "entropy": 1, "iterative": 1, "full": 2}[variant]
    assert len(m.losses) == n_losses


def test_entropy_attention_prefers_confident_tokens():
    # token 0 confident, token 1 uniform
    p = tf.constant([[[[0.97, 0.01, 0.01, 0.01], [0.25, 0.25, 0.25, 0.25]]]])  # (1,1,2,4)
    e = compute_multihead_entropy(p)
    np.testing.assert_allclose(e.numpy()[0, 0, 1], np.log(4), rtol=1e-5)
    a = entropy_attention(e, 1.0).numpy()
    assert a[0, 0, 0] > a[0, 0, 1]
    np.testing.assert_allclose(a.sum(-1), 1.0, rtol=1e-6)


def test_aggregate_matches_paper_equations():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(2, 6, 3)).astype("float32")
    a = rng.dirichlet(np.ones(6), size=(2, 4)).astype("float32")  # (B,K,N)
    z = multihead_aggregate(tf.constant(h), tf.constant(a)).numpy()
    ref = np.mean([(a[:, k, :, None] * h).sum(1) for k in range(4)], axis=0)
    np.testing.assert_allclose(z, ref, rtol=1e-5, atol=1e-6)


def test_diversity_loss_zero_for_orthogonal_heads():
    eye = tf.eye(4, 8)[None]  # 4 heads on disjoint tokens
    assert float(diversity_loss(eye)) == pytest.approx(0.0, abs=1e-7)
    same = tf.ones((1, 4, 8)) / 8.0  # all heads identical -> maximal redundancy
    assert float(diversity_loss(same)) == pytest.approx(12 / 16, rel=1e-5)
    assert float(diversity_loss(same, "frobenius")) == pytest.approx(12.0, rel=1e-5)


def test_entropy_reduction_mean_is_sum_over_T():
    x = tf.random.uniform((2, 64, 64, 3), seed=1)
    tf.keras.utils.set_random_seed(0)
    cfg = _cfg(feature_dim=16, lambda_div=0.0)
    cfg["data"]["image_size"] = 64
    a = build_model(cfg, 3)
    a(x)
    s = float(a.losses[0])
    cfg["model"]["entropy_reduction"] = "mean"
    tf.keras.utils.set_random_seed(0)
    b = build_model(cfg, 3)
    b.set_weights(a.get_weights())
    b(x)
    assert float(b.losses[0]) == pytest.approx(s / 3, rel=1e-4)


def test_weights_roundtrip(tmp_path):
    cfg = _cfg(feature_dim=16)
    cfg["data"]["image_size"] = 64
    m = build_model(cfg, 4)
    x = tf.random.uniform((1, 64, 64, 3))
    path = str(tmp_path / "w.weights.h5")
    m.save_weights(path)
    m2 = build_model(cfg, 4)
    m2.load_weights(path)
    np.testing.assert_allclose(m(x).numpy(), m2(x).numpy(), rtol=1e-5, atol=1e-6)


def test_keras_file_roundtrip(tmp_path):
    import keras

    cfg = _cfg(feature_dim=16)
    cfg["data"]["image_size"] = 64
    m = build_model(cfg, 4)
    x = tf.random.uniform((1, 64, 64, 3))
    path = str(tmp_path / "m.keras")
    m.save(path)
    m2 = keras.models.load_model(path)
    np.testing.assert_allclose(m(x).numpy(), m2(x).numpy(), rtol=1e-5, atol=1e-6)
