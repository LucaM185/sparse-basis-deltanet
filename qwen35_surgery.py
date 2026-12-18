"""
Qwen3.5-0.8B GatedDeltaNet Shared-Basis Surgery
===============================================
Replaces the 18 GatedDeltaNet layers' `in_proj_qkv` (1024 -> 6144) and `in_proj_z`
(1024 -> 2048) projections with a single HBM-coalesced HybridCoreBlockSparseBasis
(always-on dense core + top-k contiguous routed blocks), keeping `out_proj`, MLPs,
embeddings, and all 6 Full Attention layers completely frozen.

Pipeline:
  Phase 0: Baseline evaluation (FineWeb-Edu val PPL + sample generations)
  Phase 1: Activation-Aware SVD (ASVD) warm start of the always-on shared core
  Phase 2: Block-of-4 Macro-Block Distillation ([3x DeltaNet + 1x FullAttn] x 6)
  Phase 3: End-to-End Annealed KL + CE Healing across all 18 sparse-basis mixers
  Phase 4: Final evaluation (val PPL + side-by-side generations + param summary)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import HybridCoreBlockSparseBasis


# ---------------------------------------------------------------------------
# Drop-in Proxy Modules for Qwen3.5 GatedDeltaNet (in_proj_qkv + in_proj_z)
# ---------------------------------------------------------------------------

class SharedQKVZProxyQKV(nn.Module):
    """
    Replaces `linear_attn.in_proj_qkv`. Runs the shared HybridCoreBlockSparseBasis
    once, caches `z` and routing stats for `SharedQKVZProxyZ`, and returns `qkv`.
    """

    def __init__(self, basis: HybridCoreBlockSparseBasis):
        super().__init__()
        self.basis = basis
        self._cached_z: Optional[torch.Tensor] = None
        self.last_stats: Dict[str, torch.Tensor] = {}
        self.last_qkvz: Optional[torch.Tensor] = None
        self.capture_qkvz: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs, stats = self.basis(x)
        qkv, z = outs["qkv"], outs["z"]
        self._cached_z = z
        self.last_stats = stats
        if self.capture_qkvz:
            self.last_qkvz = torch.cat([qkv, z], dim=-1)
        return qkv


class SharedQKVZProxyZ(nn.Module):
    """Replaces `linear_attn.in_proj_z`. Returns the cached `z` from SharedQKVZProxyQKV."""

    def __init__(self, qkv_proxy: SharedQKVZProxyQKV):
        super().__init__()
        # Store as a list so nn.Module doesn't register duplicate parameters
        self._ref = [qkv_proxy]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proxy = self._ref[0]
        z = proxy._cached_z
        if z is None:
            # Fallback if in_proj_z is ever called before in_proj_qkv
            outs, stats = proxy.basis(x)
            proxy.last_stats = stats
            return outs["z"]
        proxy._cached_z = None
        return z


def get_text_model(model: nn.Module) -> nn.Module:
    """Extract the underlying Qwen3.5 language model holding `.layers` and `.embed_tokens`."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise AttributeError("Could not locate language_model.layers on model")


def get_deltanet_layer_indices(text_model: nn.Module) -> List[int]:
    return [i for i, layer in enumerate(text_model.layers) if hasattr(layer, "linear_attn")]


# ---------------------------------------------------------------------------
# Phase 1: Activation-Aware SVD (ASVD) Initialization
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_input_covariances(
    model: nn.Module,
    calib_batches: List[torch.Tensor],
    layer_indices: List[int],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Accumulate X^T X (in float64) for the input to each GatedDeltaNet's in_proj_qkv."""
    text_model = get_text_model(model)
    covs: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {i: 0 for i in layer_indices}
    hooks = []

    def make_hook(idx: int):
        def hook_fn(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
            gram = x.T @ x
            if idx not in covs:
                covs[idx] = gram.cpu()
            else:
                covs[idx] += gram.cpu()
            counts[idx] += x.shape[0]
        return hook_fn

    for idx in layer_indices:
        hooks.append(text_model.layers[idx].linear_attn.in_proj_qkv.register_forward_hook(make_hook(idx)))

    model.eval()
    for batch in calib_batches:
        model(input_ids=batch.to(device), use_cache=False)

    for h in hooks:
        h.remove()

    for idx in layer_indices:
        covs[idx] = covs[idx] / max(1, counts[idx])
    return covs


@torch.no_grad()
def install_hybrid_bases_with_asvd(
    student: nn.Module,
    covs: Dict[int, torch.Tensor],
    layer_indices: List[int],
    core_dim: int = 128,
    num_blocks: int = 16,
    block_size: int = 64,
    top_k_blocks: int = 2,
    device: torch.device = torch.device("cuda"),
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[int, SharedQKVZProxyQKV]:
    """
    Replace each GatedDeltaNet layer's (in_proj_qkv, in_proj_z) with
    HybridCoreBlockSparseBasis, warm-starting the always-on core via
    Activation-Aware SVD of W_qkvz = [W_qkv; W_z].
    """
    text_model = get_text_model(student)
    proxies: Dict[int, SharedQKVZProxyQKV] = {}

    for idx in layer_indices:
        la = text_model.layers[idx].linear_attn
        w_qkv = la.in_proj_qkv.weight.detach().to(torch.float64).cpu()  # [d_qkv, d_in]
        w_z = la.in_proj_z.weight.detach().to(torch.float64).cpu()      # [d_z, d_in]
        d_qkv, d_in = w_qkv.shape
        d_z = w_z.shape[0]

        W = torch.cat([w_qkv, w_z], dim=0)  # [d_qkv + d_z, d_in]

        # Activation-aware SVD: W_eff = W @ R^T where C = R^T R
        C = covs[idx]
        diag_mean = C.diag().mean().item()
        C_reg = C + (1e-4 * max(diag_mean, 1e-6)) * torch.eye(d_in, dtype=torch.float64)
        # Cholesky: C_reg = L @ L^T -> R = L^T
        L_chol = torch.linalg.cholesky(C_reg)
        R = L_chol.T
        R_inv = torch.linalg.solve_triangular(R, torch.eye(d_in, dtype=torch.float64), upper=True)

        # W @ R^T = U @ diag(S) @ Vh  =>  W = U @ diag(S) @ Vh @ R^{-T}
        W_weighted = W @ R.T
        U, S, Vh = torch.linalg.svd(W_weighted, full_matrices=False)

        r = min(core_dim, S.shape[0])
        s_sqrt = S[:r].clamp(min=1e-12).sqrt()
        # Core down-projection B: [r, d_in] such that z = x @ B^T
        # Output y = x @ (B^T @ A^T) = x @ W^T => A @ B = W
        # So B = diag(s_sqrt) @ Vh[:r] @ R^{-T}, A = U[:, :r] @ diag(s_sqrt)
        B_core = (s_sqrt.unsqueeze(1) * Vh[:r]) @ R_inv.T  # [r, d_in]
        A_core = U[:, :r] * s_sqrt.unsqueeze(0)             # [d_qkv + d_z, r]

        # Verify reconstruction error in activation-weighted norm
        W_hat = A_core @ B_core
        rel_err = ((W - W_hat) @ R.T).norm().item() / max(1e-12, W_weighted.norm().item())

        basis = HybridCoreBlockSparseBasis(
            d_in=d_in,
            core_dim=core_dim,
            num_blocks=num_blocks,
            block_size=block_size,
            top_k_blocks=top_k_blocks,
            out_dims={"qkv": d_qkv, "z": d_z},
        )
        # Load ASVD weights into always-on core
        basis.core.B.weight.copy_(B_core.to(dtype))
        basis.core.A["qkv"].weight.copy_(A_core[:d_qkv].to(dtype))
        basis.core.A["z"].weight.copy_(A_core[d_qkv:].to(dtype))

        # Near-zero init on routed up-projections so step 0 starts cleanly at ASVD solution
        for proj in basis.routed.A.values():
            nn.init.normal_(proj.weight, mean=0.0, std=0.005 / math.sqrt(basis.routed.active_k))

        basis = basis.to(device=device, dtype=dtype)
        qkv_proxy = SharedQKVZProxyQKV(basis)
        z_proxy = SharedQKVZProxyZ(qkv_proxy)

        la.in_proj_qkv = qkv_proxy
        la.in_proj_z = z_proxy
        proxies[idx] = qkv_proxy

        if idx in (layer_indices[0], layer_indices[-1]):
            print(f"  [ASVD] layer {idx:2d}: rank={r}/{d_in}, weighted_rel_err={rel_err:.4f}")

    return proxies


# ---------------------------------------------------------------------------
# Data & Evaluation Helpers
# ---------------------------------------------------------------------------

def build_token_batches(
    tokenizer,
    num_tokens: int,
    seq_len: int,
    batch_size: int,
    skip_docs: int = 0,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
) -> List[torch.Tensor]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)
    buf: List[int] = []
    batches: List[torch.Tensor] = []
    tokens_per_batch = batch_size * seq_len
    target_batches = max(1, num_tokens // tokens_per_batch)
    eos = tokenizer.eos_token_id or 0

    for doc_i, doc in enumerate(ds):
        if doc_i < skip_docs:
            continue
        ids = tokenizer.encode(doc["text"], add_special_tokens=False) + [eos]
        buf.extend(ids)
        while len(buf) >= tokens_per_batch:
            chunk = buf[:tokens_per_batch]
            buf = buf[tokens_per_batch:]
            batches.append(torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len))
            if len(batches) >= target_batches:
                return batches
    return batches


@torch.no_grad()
def evaluate_ppl(model: nn.Module, val_batches: List[torch.Tensor], device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    for batch in val_batches:
        x = batch.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=x, labels=x, use_cache=False)
        total_loss += out.loss.float().item()
    avg_loss = total_loss / len(val_batches)
    return avg_loss, math.exp(min(20.0, avg_loss))


@torch.no_grad()
def generate_samples(model: nn.Module, tokenizer, device: torch.device, max_new_tokens: int = 80) -> List[Dict[str, str]]:
    model.eval()
    prompts = [
        "Explain in two sentences why memory bandwidth limits LLM decoding speed:",
        "Write a short Python function to compute the nth Fibonacci number iteratively:\n```python\n",
        "Question: If a train travels 120 km in 1.5 hours, what is its average speed?\nAnswer:",
    ]
    results = []
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(device)
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"prompt": p, "completion": gen.strip()})
    return results


# ---------------------------------------------------------------------------
# Phase 2: Block-of-4 Macro-Block Distillation ([3x DeltaNet + 1x FullAttn])
# ---------------------------------------------------------------------------

def run_block_of_4_distillation(
    teacher: nn.Module,
    student: nn.Module,
    proxies: Dict[int, SharedQKVZProxyQKV],
    train_batches: List[torch.Tensor],
    steps_per_block: int = 300,
    lr: float = 1e-3,
    aux_coef: float = 0.001,
    qkvz_coef: float = 0.5,
    device: torch.device = torch.device("cuda"),
):
    t_text = get_text_model(teacher)
    s_text = get_text_model(student)
    n_layers = len(s_text.layers)
    assert n_layers % 4 == 0
    n_blocks = n_layers // 4

    # Freeze everything first
    for p in student.parameters():
        p.requires_grad_(False)

    print(f"\n=== Phase 2: Block-of-4 Macro-Block Distillation ({n_blocks} blocks x {steps_per_block} steps) ===")
    t0 = time.time()

    for b in range(n_blocks):
        l_start = b * 4
        l_end = l_start + 4  # exclusive
        dn_indices = [i for i in range(l_start, l_end) if i in proxies]

        # Unfreeze only the 3 HybridCoreBlockSparseBasis modules in this macro-block
        block_params = []
        for idx in dn_indices:
            proxies[idx].capture_qkvz = True
            for p in proxies[idx].basis.parameters():
                p.requires_grad_(True)
                block_params.append(p)

        opt = torch.optim.AdamW(block_params, lr=lr, weight_decay=0.01)

        # Register lightweight hooks on teacher to capture block input, block output, and target qkv/z
        t_cache: Dict[str, object] = {}
        t_hooks = []

        def make_in_hook(li: int):
            def fn(_m, args, kwargs):
                t_cache[f"args_{li}"] = args
                t_cache[f"kwargs_{li}"] = kwargs
            return fn

        def make_out_hook():
            def fn(_m, _inp, out):
                t_cache["block_out"] = out[0] if isinstance(out, tuple) else out
            return fn

        def make_proj_hook(key: str):
            def fn(_m, _inp, out):
                t_cache[key] = out.detach()
            return fn

        for li in range(l_start, l_end):
            t_hooks.append(t_text.layers[li].register_forward_pre_hook(make_in_hook(li), with_kwargs=True))
        t_hooks.append(t_text.layers[l_end - 1].register_forward_hook(make_out_hook()))
        for idx in dn_indices:
            t_hooks.append(t_text.layers[idx].linear_attn.in_proj_qkv.register_forward_hook(make_proj_hook(f"qkv_{idx}")))
            t_hooks.append(t_text.layers[idx].linear_attn.in_proj_z.register_forward_hook(make_proj_hook(f"z_{idx}")))

        bt0 = time.time()
        last_out_mse = 0.0
        last_qkvz_mse = 0.0

        for step in range(1, steps_per_block + 1):
            # Cosine LR
            prog = (step - 1) / max(1, steps_per_block)
            cur_lr = lr * 0.05 + 0.5 * (lr * 0.95) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            batch = train_batches[(b * steps_per_block + step - 1) % len(train_batches)].to(device)
            t_cache.clear()
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    teacher(input_ids=batch, use_cache=False)

            # Run ONLY the 4 layers of student block b starting from teacher's exact block input
            a0 = t_cache[f"args_{l_start}"]
            kw0 = dict(t_cache[f"kwargs_{l_start}"])
            cur = a0[0].detach() if len(a0) > 0 else kw0["hidden_states"].detach()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for li in range(l_start, l_end):
                    ai = t_cache[f"args_{li}"]
                    kwi = dict(t_cache[f"kwargs_{li}"])
                    if len(ai) > 0:
                        layer_out = s_text.layers[li](cur, *ai[1:], **kwi)
                    else:
                        kwi["hidden_states"] = cur
                        layer_out = s_text.layers[li](**kwi)
                    cur = layer_out[0] if isinstance(layer_out, tuple) else layer_out

                target_out = t_cache["block_out"].detach()
                out_mse = F.mse_loss(cur.float(), target_out.float())

                qkvz_mse = torch.zeros((), device=device, dtype=torch.float32)
                aux_loss = torch.zeros((), device=device, dtype=torch.float32)
                for idx in dn_indices:
                    t_qkvz = torch.cat([t_cache[f"qkv_{idx}"], t_cache[f"z_{idx}"]], dim=-1)
                    qkvz_mse = qkvz_mse + F.mse_loss(proxies[idx].last_qkvz.float(), t_qkvz.float()) / len(dn_indices)
                    aux_loss = aux_loss + proxies[idx].last_stats["aux_loss"] / len(dn_indices)

                loss = out_mse + qkvz_coef * qkvz_mse + aux_coef * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(block_params, 1.0)
            opt.step()

            last_out_mse = out_mse.item()
            last_qkvz_mse = qkvz_mse.item()
            if step in (1, steps_per_block // 2, steps_per_block):
                r_ent = sum(proxies[idx].last_stats["router_entropy"].item() for idx in dn_indices) / len(dn_indices)
                print(
                    f"  [Block {b} L{l_start}-{l_end-1}] step {step:3d}/{steps_per_block} | "
                    f"out_mse={last_out_mse:.5f} | qkvz_mse={last_qkvz_mse:.5f} | "
                    f"r_ent={r_ent:.3f} | elapsed={time.time()-bt0:.1f}s",
                    flush=True,
                )

        # Clean up hooks and re-freeze this block before moving to next
        for hk in t_hooks:
            hk.remove()
        for idx in dn_indices:
            proxies[idx].capture_qkvz = False
            proxies[idx].last_qkvz = None
            for p in proxies[idx].basis.parameters():
                p.requires_grad_(False)

    print(f"=== Phase 2 Complete ({time.time()-t0:.1f}s) ===")


# ---------------------------------------------------------------------------
# Phase 3: End-to-End Annealed KL + CE Healing
# ---------------------------------------------------------------------------

def run_e2e_kl_healing(
    teacher: nn.Module,
    student: nn.Module,
    proxies: Dict[int, SharedQKVZProxyQKV],
    train_batches: List[torch.Tensor],
    val_batches: List[torch.Tensor],
    steps: int = 400,
    grad_accum: int = 2,
    lr: float = 3e-4,
    aux_coef: float = 0.001,
    device: torch.device = torch.device("cuda"),
):
    for p in student.parameters():
        p.requires_grad_(False)

    trainable = []
    for idx, proxy in proxies.items():
        proxy.capture_qkvz = False
        for p in proxy.basis.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    print(f"\n=== Phase 3: End-to-End Annealed KL Healing ({steps} steps, grad_accum={grad_accum}) ===")
    t0 = time.time()

    batch_ptr = 0
    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * 0.05 + 0.5 * (lr * 0.95) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Anneal KL weight 0.8 -> 0.2 and T 2.0 -> 1.0 over the second half
        if step <= steps // 2:
            decay = 1.0
        else:
            p2 = (step - steps // 2) / max(1, steps - steps // 2)
            decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, p2)))
        cur_alpha = 0.2 + 0.6 * decay
        cur_temp = 1.0 + 1.0 * decay

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0

        for _ in range(grad_accum):
            batch = train_batches[batch_ptr % len(train_batches)].to(device)
            batch_ptr += 1

            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    t_out = teacher(input_ids=batch, use_cache=False)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_out = student(input_ids=batch, labels=batch, use_cache=False)
                ce_loss = s_out.loss.float()

                # Chunked KL over sequence length (critical for 248k vocab on 16GB GPU!)
                T_seq = s_out.logits.size(1)
                kl_chunk = 32
                kl_sum = 0.0
                for st in range(0, T_seq, kl_chunk):
                    en = min(T_seq, st + kl_chunk)
                    s_log = s_out.logits[:, st:en].float() / cur_temp
                    t_log = t_out.logits[:, st:en].float() / cur_temp
                    kl_sum = kl_sum + F.kl_div(
                        F.log_softmax(s_log.reshape(-1, s_log.size(-1)), dim=-1),
                        F.softmax(t_log.reshape(-1, t_log.size(-1)), dim=-1),
                        reduction="batchmean",
                    ) * (en - st)
                kl_loss = (kl_sum / T_seq) * (cur_temp ** 2)

                aux_loss = sum(p.last_stats["aux_loss"] for p in proxies.values()) / len(proxies)
                loss = ((1.0 - cur_alpha) * ce_loss + cur_alpha * kl_loss + aux_coef * aux_loss) / grad_accum

            loss.backward()
            step_ce += ce_loss.item() / grad_accum
            step_kl += kl_loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % max(1, steps // 8) == 0 or step == 1:
            r_ent = sum(p.last_stats["router_entropy"].item() for p in proxies.values()) / len(proxies)
            print(
                f"  [E2E] step {step:3d}/{steps} | ce={step_ce:.4f} | kl={step_kl:.4f} | "
                f"alpha={cur_alpha:.2f} | r_ent={r_ent:.3f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        if step % max(1, steps // 2) == 0 or step == steps:
            v_loss, v_ppl = evaluate_ppl(student, val_batches, device)
            print(f"  [E2E EVAL step {step}] val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f}", flush=True)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Qwen3.5-0.8B Shared-Basis DeltaNet Surgery")
    p.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--out_dir", type=str, default="./outputs_qwen35_surgery")
    p.add_argument("--core_dim", type=int, default=128)
    p.add_argument("--num_blocks", type=int, default=16)
    p.add_argument("--block_size", type=int, default=64)
    p.add_argument("--top_k_blocks", type=int, default=2)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--calib_tokens", type=int, default=262_144)
    p.add_argument("--val_tokens", type=int, default=131_072)
    p.add_argument("--train_tokens", type=int, default=6_000_000)
    p.add_argument("--block_steps", type=int, default=300)
    p.add_argument("--e2e_steps", type=int, default=400)
    p.add_argument("--e2e_grad_accum", type=int, default=2)
    p.add_argument("--block_lr", type=float, default=1e-3)
    p.add_argument("--e2e_lr", type=float, default=3e-4)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[init] Loading {args.model_id} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    try:
        teacher = AutoModelForCausalLM.from_pretrained(
            args.model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
    except Exception:
        from transformers import AutoModelForImageTextToText
        teacher = AutoModelForImageTextToText.from_pretrained(
            args.model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device)

    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    t_text = get_text_model(teacher)
    dn_indices = get_deltanet_layer_indices(t_text)
    print(f"[init] Found {len(dn_indices)} GatedDeltaNet layers: {dn_indices}", flush=True)

    # Prepare disjoint val, calib, and train batches from FineWeb-Edu
    print("[data] Streaming FineWeb-Edu val / calib / train batches...", flush=True)
    val_batches = build_token_batches(tokenizer, args.val_tokens, args.seq_len, args.batch_size, skip_docs=0)
    calib_batches = build_token_batches(tokenizer, args.calib_tokens, args.seq_len, args.batch_size, skip_docs=500)
    train_batches = build_token_batches(tokenizer, args.train_tokens, args.seq_len, args.batch_size, skip_docs=1500)
    print(f"[data] Batches ready: val={len(val_batches)}, calib={len(calib_batches)}, train={len(train_batches)}", flush=True)

    # Phase 0: Baseline Teacher Evaluation
    orig_loss, orig_ppl = evaluate_ppl(teacher, val_batches, device)
    orig_gens = generate_samples(teacher, tokenizer, device)
    print(f"\n[Phase 0 — Original Qwen3.5-0.8B] val_loss={orig_loss:.4f} | val_ppl={orig_ppl:.2f}", flush=True)

    # Phase 1: Activation-Aware SVD Warm Start
    print("\n=== Phase 1: Activation-Aware SVD Warm Start ===", flush=True)
    covs = collect_input_covariances(teacher, calib_batches, dn_indices, device)
    student = copy.deepcopy(teacher)
    proxies = install_hybrid_bases_with_asvd(
        student=student,
        covs=covs,
        layer_indices=dn_indices,
        core_dim=args.core_dim,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        top_k_blocks=args.top_k_blocks,
        device=device,
        dtype=dtype,
    )
    asvd_loss, asvd_ppl = evaluate_ppl(student, val_batches, device)
    print(f"[Phase 1 — Post-ASVD Zero-Shot] val_loss={asvd_loss:.4f} | val_ppl={asvd_ppl:.2f}", flush=True)

    # Phase 2: Block-of-4 Macro-Block Distillation
    run_block_of_4_distillation(
        teacher=teacher,
        student=student,
        proxies=proxies,
        train_batches=train_batches,
        steps_per_block=args.block_steps,
        lr=args.block_lr,
        device=device,
    )
    blk_loss, blk_ppl = evaluate_ppl(student, val_batches, device)
    print(f"[Phase 2 — Post-Block-of-4] val_loss={blk_loss:.4f} | val_ppl={blk_ppl:.2f}", flush=True)

    # Phase 3: End-to-End Annealed KL Healing
    run_e2e_kl_healing(
        teacher=teacher,
        student=student,
        proxies=proxies,
        train_batches=train_batches,
        val_batches=val_batches,
        steps=args.e2e_steps,
        grad_accum=args.e2e_grad_accum,
        lr=args.e2e_lr,
        device=device,
    )
    final_loss, final_ppl = evaluate_ppl(student, val_batches, device)
    final_gens = generate_samples(student, tokenizer, device)

    # Compute exact active mixer reduction
    active_k = args.core_dim + args.top_k_blocks * args.block_size
    orig_qkvz_per_l = 1024 * 8192
    new_qkvz_per_l = 1024 * active_k + active_k * 8192
    orig_mixer_per_l = orig_qkvz_per_l + 2048 * 1024
    new_mixer_per_l = new_qkvz_per_l + 2048 * 1024

    report = {
        "model_id": args.model_id,
        "core_dim": args.core_dim,
        "num_blocks": args.num_blocks,
        "block_size": args.block_size,
        "top_k_blocks": args.top_k_blocks,
        "active_k": active_k,
        "qkvz_reduction_x": round(orig_qkvz_per_l / new_qkvz_per_l, 2),
        "full_mixer_reduction_x": round(orig_mixer_per_l / new_mixer_per_l, 2),
        "active_params_saved_18_layers": (orig_qkvz_per_l - new_qkvz_per_l) * len(dn_indices),
        "orig_val_loss": round(orig_loss, 4),
        "orig_val_ppl": round(orig_ppl, 2),
        "asvd_val_loss": round(asvd_loss, 4),
        "asvd_val_ppl": round(asvd_ppl, 2),
        "block4_val_loss": round(blk_loss, 4),
        "block4_val_ppl": round(blk_ppl, 2),
        "final_val_loss": round(final_loss, 4),
        "final_val_ppl": round(final_ppl, 2),
        "delta_loss": round(final_loss - orig_loss, 4),
        "delta_ppl_pct": round((final_ppl / orig_ppl - 1.0) * 100.0, 2),
        "orig_generations": orig_gens,
        "final_generations": final_gens,
    }

    with open(out_dir / "surgery_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 72)
    print("QWEN3.5-0.8B SHARED-BASIS SURGERY REPORT")
    print("=" * 72)
    print(json.dumps({k: v for k, v in report.items() if "generations" not in k}, indent=2))
    print("\n=== SIDE-BY-SIDE GENERATIONS ===")
    for o, f_g in zip(orig_gens, final_gens):
        print(f"\nPROMPT: {o['prompt']}")
        print(f"  [ORIG]: {o['completion']}")
        print(f"  [SURG]: {f_g['completion']}")


if __name__ == "__main__":
    main()
