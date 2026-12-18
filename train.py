"""
Training & evaluation script for the Sparse Shared Basis DeltaNet experiment.

Supports:
  - FineWeb-Edu Language Modeling (from scratch or KL+MSE distillation from a dense teacher)
  - Synthetic MQAR (Multi-Query Associative Recall) probe
  - Full automated 6-run suite (--suite) designed for a ~3h T4 GPU budget
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from data import BinTokenLoader, generate_mqar_batch, prepare_fineweb_edu
from models import ModelConfig, TinyLM


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        # T4 supports FP16 Tensor Cores (not native BF16)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = dtype == torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype), use_scaler
    return torch.amp.autocast(device_type="cpu", enabled=False), False


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_lm(
    model: TinyLM,
    val_bin: Path,
    seq_len: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loader = BinTokenLoader(val_bin, seq_len=seq_len, batch_size=batch_size, seed=12345)
    amp_ctx, _ = get_amp_context(device)

    total_ce = 0.0
    active_fracs = []
    entropies = []

    for _ in range(eval_batches):
        x, y = loader.next_batch(device)
        with amp_ctx:
            out = model(x, targets=y)
        total_ce += out["ce_loss"].item()
        if "active_basis_frac" in out:
            active_fracs.append(out["active_basis_frac"].item())
            entropies.append(out["router_entropy"].item())

    val_loss = total_ce / eval_batches
    res = {
        "val_loss": val_loss,
        "val_ppl": math.exp(min(20.0, val_loss)),
    }
    if active_fracs:
        res["active_basis_frac"] = sum(active_fracs) / len(active_fracs)
        res["router_entropy"] = sum(entropies) / len(entropies)
    model.train()
    return res


def train_lm_run(
    run_name: str,
    cfg: ModelConfig,
    train_bin: Path,
    val_bin: Path,
    out_dir: Path,
    steps: int = 2000,
    batch_size: int = 32,
    grad_accum: int = 1,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup_steps: int = 100,
    eval_interval: int = 250,
    eval_batches: int = 30,
    seed: int = 42,
    teacher_ckpt: Optional[Path] = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
    hidden_mse_coef: float = 0.1,
    mixer_mse_coef: float = 0.0,
    anneal_distill: bool = False,
) -> Dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device()
    amp_ctx, use_scaler = get_amp_context(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = TinyLM(cfg).to(device)
    psummary = model.param_summary()

    teacher = None
    if teacher_ckpt is not None:
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        t_cfg = ModelConfig(**ckpt["config"])
        teacher = TinyLM(t_cfg).to(device)
        teacher.load_state_dict(ckpt["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[{run_name}] Loaded teacher from {teacher_ckpt} ({t_cfg.variant})")

    # Parameter groups: no weight decay on norms/biases/1D params
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    train_loader = BinTokenLoader(train_bin, seq_len=cfg.max_seq_len, batch_size=batch_size, seed=seed)
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    tokens_per_step = batch_size * grad_accum * cfg.max_seq_len
    total_tokens = steps * tokens_per_step
    print(
        f"\n=== LM Run: {run_name} (variant={cfg.variant}) ===\n"
        f"  device={device} | total_params={psummary['total_params']:,} "
        f"| active_non_emb={psummary['active_non_emb_params']:,} "
        f"| mixer_active/layer={psummary['mixer_proj_active_per_layer']:,}\n"
        f"  steps={steps} | tok/step={tokens_per_step:,} | total_tokens={total_tokens:,}"
    )

    t0 = time.time()
    best_val_loss = float("inf")
    history: List[Dict] = []

    model.train()
    for step in range(1, steps + 1):
        cur_lr = cosine_lr(step - 1, steps, lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0
        step_aux = 0.0

        # Optional distillation annealing over the second half of training
        if teacher is not None and anneal_distill:
            half = steps // 2
            if step <= half:
                decay = 1.0
            else:
                prog = (step - half) / max(1, steps - half)
                decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            cur_alpha = distill_alpha * decay
            cur_temp = 1.0 + (distill_temp - 1.0) * decay
            cur_hmse = hidden_mse_coef * decay
            cur_mmse = mixer_mse_coef * decay
        else:
            cur_alpha = distill_alpha
            cur_temp = distill_temp
            cur_hmse = hidden_mse_coef
            cur_mmse = mixer_mse_coef

        use_teacher_step = teacher is not None and (cur_alpha > 1e-5 or cur_hmse > 1e-5 or cur_mmse > 1e-5)

        for _ in range(grad_accum):
            x, y = train_loader.next_batch(device)
            with amp_ctx:
                out = model(
                    x,
                    targets=y,
                    return_hidden=use_teacher_step,
                    return_mixer_outputs=(use_teacher_step and cur_mmse > 1e-5),
                )
                ce_loss = out["ce_loss"]
                aux_loss = out["aux_loss"]

                if use_teacher_step:
                    with torch.no_grad():
                        t_out = teacher(
                            x,
                            return_hidden=True,
                            return_mixer_outputs=(cur_mmse > 1e-5),
                        )
                    # Memory-efficient chunked KL divergence over sequence length (avoids OOM on 16GB T4)
                    T_seq = out["logits"].size(1)
                    kl_chunk = 64
                    kl_sum = 0.0
                    for start in range(0, T_seq, kl_chunk):
                        end = min(T_seq, start + kl_chunk)
                        s_log = out["logits"][:, start:end].float() / cur_temp
                        t_log = t_out["logits"][:, start:end].float() / cur_temp
                        kl_sum = kl_sum + F.kl_div(
                            F.log_softmax(s_log.reshape(-1, s_log.size(-1)), dim=-1),
                            F.softmax(t_log.reshape(-1, t_log.size(-1)), dim=-1),
                            reduction="batchmean",
                        ) * (end - start)
                    kl_loss = (kl_sum / T_seq) * (cur_temp ** 2)
                    h_mse = F.mse_loss(out["hidden"].float(), t_out["hidden"].float())
                    m_mse = torch.zeros((), device=device, dtype=torch.float32)
                    if cur_mmse > 1e-5:
                        m_mse = sum(
                            F.mse_loss(sm.float(), tm.float())
                            for sm, tm in zip(out["mixer_outputs"], t_out["mixer_outputs"])
                        ) / len(out["mixer_outputs"])
                    loss = (
                        (1.0 - cur_alpha) * ce_loss
                        + cur_alpha * kl_loss
                        + cur_hmse * h_mse
                        + cur_mmse * m_mse
                        + cfg.aux_loss_coef * aux_loss
                    )
                    step_kl += kl_loss.item() / grad_accum
                else:
                    loss = out["loss"]

                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            step_ce += ce_loss.item() / grad_accum
            step_aux += aux_loss.item() / grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % max(1, eval_interval // 5) == 0 or step == 1:
            elapsed = time.time() - t0
            tok_s = (step * tokens_per_step) / max(1e-6, elapsed)
            extra = f" | kl={step_kl:.4f}" if teacher is not None else ""
            if "router_entropy" in out:
                extra += f" | r_ent={out['router_entropy'].item():.3f} | act_b={out['active_basis_frac'].item():.2f}"
            print(
                f"  step {step:4d}/{steps} | ce={step_ce:.4f} | aux={step_aux:.3f}{extra} "
                f"| lr={cur_lr:.2e} | {tok_s:,.0f} tok/s"
            )

        if step % eval_interval == 0 or step == steps:
            val_metrics = evaluate_lm(model, val_bin, cfg.max_seq_len, batch_size, eval_batches, device)
            elapsed = time.time() - t0
            rec = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_ce": step_ce,
                "elapsed_s": round(elapsed, 1),
                **val_metrics,
            }
            history.append(rec)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                torch.save({"config": asdict(cfg), "model": model.state_dict()}, run_dir / "best.pt")

            print(
                f"  [EVAL step {step}] val_loss={val_metrics['val_loss']:.4f} "
                f"| val_ppl={val_metrics['val_ppl']:.2f} | elapsed={elapsed:.1f}s"
            )

    total_time = time.time() - t0
    summary = {
        "run_name": run_name,
        "variant": cfg.variant,
        "distilled": teacher is not None,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"],
        "final_val_ppl": history[-1]["val_ppl"],
        "router_entropy": history[-1].get("router_entropy"),
        "active_basis_frac": history[-1].get("active_basis_frac"),
        "elapsed_s": round(total_time, 1),
        "tokens": total_tokens,
        **psummary,
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# MQAR Synthetic Probe
# ---------------------------------------------------------------------------

def train_mqar_run(
    run_name: str,
    cfg: ModelConfig,
    out_dir: Path,
    steps: int = 1200,
    batch_size: int = 64,
    num_kv_pairs: int = 16,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device()
    amp_ctx, use_scaler = get_amp_context(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = TinyLM(cfg).to(device)
    psummary = model.param_summary()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_gen = torch.Generator().manual_seed(seed)
    val_gen = torch.Generator().manual_seed(99999)
    # Fixed validation set (16 batches = 1024 sequences)
    val_batches = [
        generate_mqar_batch(
            batch_size, cfg.max_seq_len, cfg.vocab_size, num_kv_pairs, device="cpu", generator=val_gen
        )
        for _ in range(16)
    ]

    t0 = time.time()
    best_acc = 0.0
    print(f"\n=== MQAR Probe: {run_name} (variant={cfg.variant}, kv_pairs={num_kv_pairs}, seq_len={cfg.max_seq_len}) ===")

    model.train()
    for step in range(1, steps + 1):
        cur_lr = cosine_lr(step - 1, steps, lr, lr * 0.05, warmup_steps=min(100, steps // 10))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        x, y = generate_mqar_batch(
            batch_size, cfg.max_seq_len, cfg.vocab_size, num_kv_pairs, device=device, generator=train_gen
        )
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = model(x, targets=y)
            loss = out["loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % max(1, steps // 4) == 0 or step == steps:
            model.eval()
            correct = 0
            total = 0
            val_loss_sum = 0.0
            with torch.no_grad():
                for vx, vy in val_batches:
                    vx, vy = vx.to(device), vy.to(device)
                    with amp_ctx:
                        vout = model(vx, targets=vy)
                    val_loss_sum += vout["ce_loss"].item()
                    preds = vout["logits"].argmax(dim=-1)
                    mask = vy != -100
                    correct += (preds[mask] == vy[mask]).sum().item()
                    total += mask.sum().item()
            acc = correct / max(1, total)
            best_acc = max(best_acc, acc)
            model.train()
            print(
                f"  step {step:4d}/{steps} | val_ce={val_loss_sum/len(val_batches):.4f} "
                f"| mqar_acc={acc*100:.2f}% | elapsed={time.time()-t0:.1f}s"
            )

    summary = {
        "run_name": run_name,
        "variant": cfg.variant,
        "mqar_best_acc": round(best_acc * 100.0, 2),
        "mqar_final_acc": round(acc * 100.0, 2),
        "elapsed_s": round(time.time() - t0, 1),
        **psummary,
    }
    run_dir = out_dir / f"mqar_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Suite Runner
# ---------------------------------------------------------------------------

def run_full_suite(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare FineWeb-Edu shards once
    train_bin, val_bin = prepare_fineweb_edu(
        data_dir=args.data_dir,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
    )

    lm_variants = [
        ("1_attn", "attn", None),
        ("2_deltanet", "deltanet", None),
        ("3_dense_basis", "dense_basis", None),
        ("4_sparse_all", "sparse_all", None),
        ("5_sparse_vgo", "sparse_vgo", None),
        ("6_distill_sparse_vgo", "sparse_vgo", out_dir / "2_deltanet" / "best.pt"),
    ]

    lm_results = []
    for run_name, variant, teacher_ckpt in lm_variants:
        cfg = ModelConfig(
            variant=variant,
            vocab_size=50304,
            n_layer=args.n_layer,
            d_model=args.d_model,
            n_head=args.n_head,
            d_ff=args.d_ff,
            max_seq_len=args.seq_len,
            basis_dim=args.basis_dim,
            active_k=args.active_k,
            chunk_size=args.chunk_size,
        )
        res = train_lm_run(
            run_name=run_name,
            cfg=cfg,
            train_bin=train_bin,
            val_bin=val_bin,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_interval=args.eval_interval,
            seed=args.seed,
            teacher_ckpt=teacher_ckpt,
        )
        lm_results.append(res)

    # 2. MQAR Synthetic Probe (tests DeltaNet memory addressing directly)
    mqar_results = []
    if not args.skip_mqar:
        for variant in ("attn", "deltanet", "dense_basis", "sparse_all", "sparse_vgo"):
            mcfg = ModelConfig(
                variant=variant,
                vocab_size=512,
                n_layer=2,
                d_model=192,
                n_head=4,
                d_ff=512,
                max_seq_len=256,
                basis_dim=384,
                active_k=32,
                chunk_size=32,
            )
            mres = train_mqar_run(
                run_name=variant,
                cfg=mcfg,
                out_dir=out_dir,
                steps=args.mqar_steps,
                batch_size=64,
                num_kv_pairs=16,
                seed=args.seed,
            )
            mqar_results.append(mres)

    # 3. Save combined results & print summary table
    combined = {"lm": lm_results, "mqar": mqar_results}
    with open(out_dir / "suite_results.json", "w") as f:
        json.dump(combined, f, indent=2)

    print("\n" + "=" * 92)
    print("FINAL LM RESULTS (FineWeb-Edu)")
    print("=" * 92)
    print(
        f"{'Run':<22} {'Variant':<12} {'MixerAct/L':>10} {'ValLoss':>9} {'ValPPL':>8} "
        f"{'R_Ent':>7} {'ActB':>6} {'Time(s)':>8}"
    )
    print("-" * 92)
    for r in lm_results:
        rent = f"{r['router_entropy']:.3f}" if r.get("router_entropy") is not None else "  -  "
        actb = f"{r['active_basis_frac']:.2f}" if r.get("active_basis_frac") is not None else "  - "
        print(
            f"{r['run_name']:<22} {r['variant']:<12} {r['mixer_proj_active_per_layer']:>10,} "
            f"{r['best_val_loss']:>9.4f} {r['final_val_ppl']:>8.2f} {rent:>7} {actb:>6} {r['elapsed_s']:>8.1f}"
        )

    if mqar_results:
        print("\n" + "=" * 68)
        print("MQAR ASSOCIATIVE RECALL PROBE (2-layer, 16 KV pairs, seq_len=256)")
        print("=" * 68)
        print(f"{'Variant':<16} {'MixerAct/L':>12} {'BestAcc(%)':>12} {'FinalAcc(%)':>12} {'Time(s)':>10}")
        print("-" * 68)
        for r in mqar_results:
            print(
                f"{r['variant']:<16} {r['mixer_proj_active_per_layer']:>12,} "
                f"{r['mqar_best_acc']:>11.2f}% {r['mqar_final_acc']:>11.2f}% {r['elapsed_s']:>10.1f}"
            )


def run_v2_suite(args):
    """
    Targeted v2 follow-up reusing the trained dense 2_deltanet teacher:
      1. block_sparse_vg (from scratch)   - Dense Q, K, O + Block-Sparse V, g (16x32, top-2)
      2. distill_block_sparse_vg          - Distilled from 2_deltanet/best.pt
      3. distill_block_sparse_qkvg        - Block-Sparse Q, K, V, g + Dense O, distilled from 2_deltanet/best.pt
      4. MQAR associative recall probe on deltanet, dense_basis, block_sparse_qkvg, block_sparse_vg
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert args.teacher_ckpt is not None, "--suite_v2 requires --teacher_ckpt pointing to 2_deltanet/best.pt"
    teacher_path = Path(args.teacher_ckpt)
    assert teacher_path.exists(), f"Teacher checkpoint not found: {teacher_path}"

    train_bin, val_bin = prepare_fineweb_edu(
        data_dir=args.data_dir,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
    )

    lm_variants = [
        ("v2_1_block_sparse_vg", "block_sparse_vg", None),
        ("v2_2_distill_block_vg", "block_sparse_vg", teacher_path),
        ("v2_3_distill_block_qkvg", "block_sparse_qkvg", teacher_path),
    ]

    lm_results = []
    for run_name, variant, t_ckpt in lm_variants:
        cfg = ModelConfig(
            variant=variant,
            vocab_size=50304,
            n_layer=args.n_layer,
            d_model=args.d_model,
            n_head=args.n_head,
            d_ff=args.d_ff,
            max_seq_len=args.seq_len,
            num_blocks=args.num_blocks,
            block_size=args.block_size,
            top_k_blocks=args.top_k_blocks,
            aux_loss_coef=args.aux_loss_coef,
            chunk_size=args.chunk_size,
        )
        res = train_lm_run(
            run_name=run_name,
            cfg=cfg,
            train_bin=train_bin,
            val_bin=val_bin,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_interval=args.eval_interval,
            seed=args.seed,
            teacher_ckpt=t_ckpt,
        )
        lm_results.append(res)

    mqar_results = []
    if not args.skip_mqar:
        for variant in ("deltanet", "dense_basis", "block_sparse_qkvg", "block_sparse_vg"):
            mcfg = ModelConfig(
                variant=variant,
                vocab_size=512,
                n_layer=2,
                d_model=192,
                n_head=4,
                d_ff=512,
                max_seq_len=256,
                active_k=32,
                num_blocks=16,
                block_size=16,
                top_k_blocks=2,
                aux_loss_coef=args.aux_loss_coef,
                chunk_size=32,
            )
            mres = train_mqar_run(
                run_name=variant,
                cfg=mcfg,
                out_dir=out_dir,
                steps=args.mqar_steps,
                batch_size=64,
                num_kv_pairs=16,
                seed=args.seed,
            )
            mqar_results.append(mres)

    combined = {"lm": lm_results, "mqar": mqar_results}
    with open(out_dir / "v2_suite_results.json", "w") as f:
        json.dump(combined, f, indent=2)

    print("\n" + "=" * 96)
    print("FINAL V2 LM RESULTS (FineWeb-Edu, Block-Sparse + Distillation)")
    print("=" * 96)
    print(
        f"{'Run':<24} {'Variant':<18} {'MixerAct/L':>10} {'ValLoss':>9} {'ValPPL':>8} "
        f"{'R_Ent':>7} {'ActB':>6} {'Time(s)':>8}"
    )
    print("-" * 96)
    for r in lm_results:
        rent = f"{r['router_entropy']:.3f}" if r.get("router_entropy") is not None else "  -  "
        actb = f"{r['active_basis_frac']:.2f}" if r.get("active_basis_frac") is not None else "  - "
        print(
            f"{r['run_name']:<24} {r['variant']:<18} {r['mixer_proj_active_per_layer']:>10,} "
            f"{r['best_val_loss']:>9.4f} {r['final_val_ppl']:>8.2f} {rent:>7} {actb:>6} {r['elapsed_s']:>8.1f}"
        )

    if mqar_results:
        print("\n" + "=" * 72)
        print("MQAR ASSOCIATIVE RECALL PROBE (2-layer, 16 KV pairs, seq_len=256)")
        print("=" * 72)
        print(f"{'Variant':<20} {'MixerAct/L':>12} {'BestAcc(%)':>12} {'FinalAcc(%)':>12} {'Time(s)':>10}")
        print("-" * 72)
        for r in mqar_results:
            print(
                f"{r['variant']:<20} {r['mixer_proj_active_per_layer']:>12,} "
                f"{r['mqar_best_acc']:>11.2f}% {r['mqar_final_acc']:>11.2f}% {r['elapsed_s']:>10.1f}"
            )


def main():
    p = argparse.ArgumentParser(description="Sparse Shared Basis DeltaNet Benchmark")
    p.add_argument("--suite", action="store_true", help="Run full 6-model LM + MQAR suite")
    p.add_argument("--suite_v2", action="store_true", help="Run targeted v2 block-sparse + distillation + MQAR suite")
    p.add_argument("--task", choices=["lm", "mqar"], default="lm")
    p.add_argument(
        "--variant",
        choices=[
            "attn", "deltanet", "dense_basis", "sparse_all", "sparse_vgo",
            "block_sparse_vg", "block_sparse_qkvg", "hybrid_core_qkvg", "hybrid_core_vg",
        ],
        default="deltanet",
    )
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--anneal_distill", action="store_true")
    p.add_argument("--mixer_mse_coef", type=float, default=0.0)

    p.add_argument("--data_dir", type=str, default="./data_cache")
    p.add_argument("--out_dir", type=str, default="./outputs")
    p.add_argument("--train_tokens", type=int, default=40_000_000)
    p.add_argument("--val_tokens", type=int, default=1_000_000)

    # Model size (4-layer tiny GPT/DeltaNet)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--basis_dim", type=int, default=768)
    p.add_argument("--active_k", type=int, default=64)
    p.add_argument("--core_dim", type=int, default=64)
    p.add_argument("--num_blocks", type=int, default=16)
    p.add_argument("--block_size", type=int, default=32)
    p.add_argument("--top_k_blocks", type=int, default=2)
    p.add_argument("--aux_loss_coef", type=float, default=0.01)
    p.add_argument("--chunk_size", type=int, default=32)

    # Training
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--mqar_steps", type=int, default=1200)
    p.add_argument("--skip_mqar", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.suite:
        run_full_suite(args)
    elif args.suite_v2:
        run_v2_suite(args)
    elif args.task == "lm":
        train_bin, val_bin = prepare_fineweb_edu(args.data_dir, args.train_tokens, args.val_tokens)
        cfg = ModelConfig(
            variant=args.variant,
            n_layer=args.n_layer,
            d_model=args.d_model,
            n_head=args.n_head,
            d_ff=args.d_ff,
            max_seq_len=args.seq_len,
            basis_dim=args.basis_dim,
            active_k=args.active_k,
            core_dim=args.core_dim,
            num_blocks=args.num_blocks,
            block_size=args.block_size,
            top_k_blocks=args.top_k_blocks,
            aux_loss_coef=args.aux_loss_coef,
            chunk_size=args.chunk_size,
        )
        train_lm_run(
            run_name=args.run_name or args.variant,
            cfg=cfg,
            train_bin=train_bin,
            val_bin=val_bin,
            out_dir=Path(args.out_dir),
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_interval=args.eval_interval,
            seed=args.seed,
            teacher_ckpt=Path(args.teacher_ckpt) if args.teacher_ckpt else None,
            mixer_mse_coef=args.mixer_mse_coef,
            anneal_distill=args.anneal_distill,
        )
    else:
        cfg = ModelConfig(
            variant=args.variant,
            vocab_size=512,
            n_layer=2,
            d_model=192,
            n_head=4,
            d_ff=512,
            max_seq_len=256,
            basis_dim=384,
            active_k=32,
            chunk_size=32,
        )
        train_mqar_run(
            run_name=args.run_name or args.variant,
            cfg=cfg,
            out_dir=Path(args.out_dir),
            steps=args.mqar_steps,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
