"""
Colab T4 runner for v3:
  HybridCoreBlockSparseBasis (64 always-on dense core + top-2 of 16x32 routed = 128 active dims)
  on Q, K, V, g + dense O (393,216 active mixer params/layer)
  with annealed logit + layer-wise mixer distillation from 2_deltanet/best.pt.

Usage:
  colab run --gpu T4 --timeout 0 --env KAGGLE_API_TOKEN=<token> colab_run_v3.py
"""

import os
import subprocess
import sys
from pathlib import Path


def run(cmd: str):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    run("nvidia-smi")
    run("pip install -q tiktoken datasets kaggle")

    # Download teacher checkpoint cloud-to-cloud from private Kaggle Dataset
    teacher_dir = Path("/tmp/teacher_ds")
    teacher_dir.mkdir(parents=True, exist_ok=True)
    assert os.environ.get("KAGGLE_API_TOKEN"), "KAGGLE_API_TOKEN env var is required"
    run(f"kaggle datasets download -d lucamig/deltanet-teacher-4l -p {teacher_dir} --unzip")
    teacher_ckpt = teacher_dir / "best.pt"
    assert teacher_ckpt.exists(), f"Missing teacher checkpoint at {teacher_ckpt}"
    print(f"[v3] Teacher ready: {teacher_ckpt} ({teacher_ckpt.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Clone latest repo from GitHub
    repo_dir = Path("/tmp/sparse-basis-deltanet")
    if repo_dir.exists():
        run(f"rm -rf {repo_dir}")
    run(f"git clone --depth 1 https://github.com/LucaM185/sparse-basis-deltanet.git {repo_dir}")
    os.chdir(repo_dir)

    run("python3 test_models.py")

    out_dir = Path("/tmp/outputs_v3")
    data_dir = Path("/tmp/data_cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run v3 hero experiment: 64 dense core + top-2x32 routed = 128 active dims (393k mixer active/layer)
    # Annealed distillation + layer-wise mixer output MSE
    # batch_size=8, grad_accum=4 -> exact 16,384 tok/step, guaranteed OOM-safe on 15GB T4
    run(
        "python3 -u train.py --task lm "
        "--variant hybrid_core_qkvg "
        "--run_name v3_1_hybrid_core_qkvg "
        f"--teacher_ckpt {teacher_ckpt} "
        "--anneal_distill --mixer_mse_coef 0.5 "
        f"--data_dir {data_dir} --out_dir {out_dir} "
        "--train_tokens 40000000 --val_tokens 1000000 "
        "--n_layer 4 --d_model 384 --n_head 6 --d_ff 1024 --seq_len 512 "
        "--core_dim 64 --num_blocks 16 --block_size 32 --top_k_blocks 2 "
        "--aux_loss_coef 0.001 --chunk_size 32 "
        "--steps 2000 --batch_size 8 --grad_accum 4 --lr 1e-3 --eval_interval 250 --seed 42"
    )

    print("\n=== V3 SUMMARY JSON ===", flush=True)
    print((out_dir / "v3_1_hybrid_core_qkvg" / "summary.json").read_text(), flush=True)
    print("\n=== V3 METRICS JSONL ===", flush=True)
    print((out_dir / "v3_1_hybrid_core_qkvg" / "metrics.jsonl").read_text(), flush=True)


if __name__ == "__main__":
    main()
