"""Unit tests for chunkwise Gated DeltaNet equivalence and all 5 model variants."""

import torch
import torch.nn.functional as F

from data import generate_mqar_batch
from models import (
    ModelConfig,
    TinyLM,
    gated_deltanet_chunkwise,
    gated_deltanet_recurrent,
)


def test_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    B, H, T, D = 2, 3, 70, 16  # T=70 is non-multiple of chunk_size=16 to test padding too
    q = F.normalize(torch.randn(B, H, T, D), dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, D), dim=-1).detach().requires_grad_(True)
    v = torch.randn(B, H, T, D, requires_grad=True)
    log_alpha = (-F.softplus(torch.randn(B, H, T))).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, H, T)).detach().requires_grad_(True)

    # Clone leaves for independent autograd check
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    la2 = log_alpha.detach().clone().requires_grad_(True)
    b2 = beta.detach().clone().requires_grad_(True)

    out_rec = gated_deltanet_recurrent(q, k, v, log_alpha, beta)
    out_chk = gated_deltanet_chunkwise(q2, k2, v2, la2, b2, chunk_size=16)

    fwd_err = (out_rec - out_chk).abs().max().item()
    assert fwd_err < 1e-4, f"Forward mismatch: {fwd_err}"

    grad_out = torch.randn_like(out_rec)
    out_rec.backward(grad_out)
    out_chk.backward(grad_out)

    for name, g1, g2 in [
        ("q", q.grad, q2.grad),
        ("k", k.grad, k2.grad),
        ("v", v.grad, v2.grad),
        ("log_alpha", log_alpha.grad, la2.grad),
        ("beta", beta.grad, b2.grad),
    ]:
        err = (g1 - g2).abs().max().item()
        assert err < 2e-4, f"Backward mismatch for {name}: {err}"

    print(f"[PASS] chunkwise == recurrent (fwd_err={fwd_err:.2e})")


def test_all_variants_forward_backward():
    torch.manual_seed(42)
    B, T = 2, 64
    x = torch.randint(0, 1000, (B, T))
    y = torch.randint(0, 1000, (B, T))

    print("\nParameter accounting (4-layer, d_model=384, core=64, blocks=16x32 top2):")
    for variant in (
        "attn", "deltanet", "dense_basis", "sparse_all", "sparse_vgo",
        "block_sparse_vg", "block_sparse_qkvg", "hybrid_core_qkvg", "hybrid_core_vg",
    ):
        cfg = ModelConfig(
            variant=variant,
            vocab_size=1000,
            n_layer=4,
            d_model=384,
            n_head=6,
            d_ff=1024,
            max_seq_len=64,
            basis_dim=768,
            active_k=64,
            core_dim=64,
            num_blocks=16,
            block_size=32,
            top_k_blocks=2,
            chunk_size=16,
        )
        m = TinyLM(cfg)
        out = m(x, targets=y, return_hidden=True, return_mixer_outputs=True)
        out["loss"].backward()
        ps = m.param_summary()
        print(
            f"  {variant:<18} | total={ps['total_params']:>10,} "
            f"| active_non_emb={ps['active_non_emb_params']:>9,} "
            f"| mixer_active/layer={ps['mixer_proj_active_per_layer']:>7,} "
            f"| loss={out['loss'].item():.3f}"
        )
        assert torch.isfinite(out["loss"]), f"Non-finite loss for {variant}"
        assert len(out["mixer_outputs"]) == 4

    print("[PASS] all 9 variants forward + backward + param accounting")


def test_mqar_batch():
    x, y = generate_mqar_batch(batch_size=4, seq_len=128, vocab_size=256, num_kv_pairs=8)
    assert x.shape == (4, 128) and y.shape == (4, 128)
    # Exactly 8 targets per sequence
    assert ((y != -100).sum(dim=1) == 8).all()
    print("[PASS] MQAR batch generation")


if __name__ == "__main__":
    test_chunkwise_matches_recurrent()
    test_all_variants_forward_backward()
    test_mqar_batch()
