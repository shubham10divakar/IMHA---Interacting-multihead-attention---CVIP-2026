import numpy as np
import pytest
import torch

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
    """Paper Table 4: backbone 1.23M, full IMHA 1.72M (38 classes) - identical to the Keras model."""
    pc = count_params(build_model(_cfg("full"), 38))
    assert pc["backbone"] == 1_231_070
    assert pc["total"] == 1_723_292
    assert round(pc["head"] / 1e6, 2) == 0.49


def test_params_constant_across_iterations():
    p2 = count_params(build_model(_cfg(num_iterations=2), 38))["total"]
    p5 = count_params(build_model(_cfg(num_iterations=5), 38))["total"]
    assert p2 == p5


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_forward_and_losses(variant):
    m = build_model(_cfg(variant, feature_dim=32), 5)
    out = m(torch.rand(2, 3, 64, 64))
    assert out["logits"].shape == (2, 5)
    assert out["grid"] == (8, 8)
    expected_T = {"baseline": 0, "mha": 1, "entropy": 1, "iterative": 3, "full": 3}[variant]
    assert len(out["attentions"]) == expected_T
    assert ("ent_loss" in out) == (variant in ("entropy", "iterative", "full"))
    assert ("div_loss" in out) == (variant == "full")
    out["logits"].sum().add(out["aux_loss"]).backward()  # whole graph is differentiable
    unused = [n for n, p in m.named_parameters() if p.grad is None]
    assert not unused, unused


def test_entropy_attention_prefers_confident_tokens():
    p = torch.tensor([[[[0.97, 0.01, 0.01, 0.01], [0.25, 0.25, 0.25, 0.25]]]])  # (1,1,2,4)
    e = compute_multihead_entropy(p)
    assert float(e[0, 0, 1]) == pytest.approx(np.log(4), rel=1e-5)
    a = entropy_attention(e, 1.0)
    assert a[0, 0, 0] > a[0, 0, 1]
    assert float(a.sum()) == pytest.approx(1.0, rel=1e-6)


def test_aggregate_matches_paper_equations():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(2, 6, 3)).astype("float32")
    a = rng.dirichlet(np.ones(6), size=(2, 4)).astype("float32")  # (B,K,N)
    z = multihead_aggregate(torch.from_numpy(h), torch.from_numpy(a)).numpy()
    ref = np.mean([(a[:, k, :, None] * h).sum(1) for k in range(4)], axis=0)
    np.testing.assert_allclose(z, ref, rtol=1e-5, atol=1e-6)


def test_diversity_loss_zero_for_orthogonal_heads():
    eye = torch.eye(4, 8)[None]  # 4 heads on disjoint tokens
    assert float(diversity_loss(eye)) == pytest.approx(0.0, abs=1e-7)
    same = torch.ones(1, 4, 8) / 8.0  # all heads identical -> maximal redundancy
    assert float(diversity_loss(same)) == pytest.approx(12 / 16, rel=1e-5)
    assert float(diversity_loss(same, "frobenius")) == pytest.approx(12.0, rel=1e-5)


def test_entropy_reduction_mean_is_sum_over_T():
    x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    a = build_model(_cfg(feature_dim=16, lambda_div=0.0), 3).eval()
    b = build_model(_cfg(feature_dim=16, lambda_div=0.0, entropy_reduction="mean"), 3).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert float(b(x)["ent_loss"]) == pytest.approx(float(a(x)["ent_loss"]) / 3, rel=1e-5)


def test_state_dict_roundtrip(tmp_path):
    m = build_model(_cfg(feature_dim=16), 4).eval()
    x = torch.rand(1, 3, 64, 64)
    torch.save(m.state_dict(), tmp_path / "w.pt")
    m2 = build_model(_cfg(feature_dim=16), 4).eval()
    m2.load_state_dict(torch.load(tmp_path / "w.pt"))
    with torch.no_grad():
        torch.testing.assert_close(m(x)["logits"], m2(x)["logits"])


def test_torch_export(tmp_path):
    """The model exports with torch.export for deployment (logits only)."""
    m = build_model(_cfg(feature_dim=16), 4).eval()
    x = torch.rand(1, 3, 64, 64)

    class Logits(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, inp):
            return self.net(inp)["logits"]

    ep = torch.export.export(Logits(m), (x,))
    torch.export.save(ep, str(tmp_path / "imha.pt2"))
    loaded = torch.export.load(str(tmp_path / "imha.pt2")).module()
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), m(x)["logits"])


@pytest.mark.parametrize("arch", ["ResNet50", "DenseNet121", "ConvNeXtTiny", "ViT-B16"])
def test_torchvision_baselines(arch):
    cfg = {"model": {"name": "torchvision", "torchvision": {"arch": arch, "weights": None}}}
    m = build_model(cfg, 7).eval()
    with torch.no_grad():
        out = m(torch.rand(1, 3, 224, 224))
    assert out["logits"].shape == (1, 7) and float(out["aux_loss"]) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_amp_forward():
    m = build_model(_cfg(feature_dim=32), 5).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        out = m(torch.rand(2, 3, 64, 64, device="cuda"))
    assert out["logits"].dtype == torch.float32
    assert out["attentions"][0].dtype == torch.float32  # entropy path stays in fp32
    assert torch.isfinite(out["aux_loss"])


@pytest.mark.parametrize("arch", ["ResNet18", "DenseNet121", "MobileNetV2", "EfficientNetB0", "ConvNeXtTiny"])
def test_pretrained_backbone_archs(arch):
    cfg = {"model": {"name": "imha", "feature_dim": 32, "backbone": {"arch": arch, "weights": None}}}
    m = build_model(cfg, 5).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, 224, 224))
    assert out["logits"].shape == (2, 5) and out["grid"] == (28, 28)  # same 784 tokens as the custom CNN


def test_pretrained_backbone_keeps_weights(monkeypatch):
    """Keras init must not overwrite the torchvision weights; freezing only touches the backbone."""
    import torchvision

    ref = torchvision.models.resnet18(weights=None)
    monkeypatch.setattr(torchvision.models, "resnet18", lambda weights=None: ref)
    w0 = ref.conv1.weight.detach().clone()
    cfg = {"model": {"name": "imha", "feature_dim": 32,
                     "backbone": {"arch": "ResNet18", "weights": "imagenet", "trainable": False}}}
    m = build_model(cfg, 5)
    torch.testing.assert_close(m.backbone.body.conv1.weight, w0)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    assert all(p.requires_grad for n, p in m.named_parameters() if not n.startswith("backbone."))
