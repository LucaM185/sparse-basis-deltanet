"""
Kaggle T4 runner for v3:
  HybridCoreBlockSparseBasis (64 always-on dense core + top-2 of 16x32 routed = 128 active dims)
  on Q, K, V, g + dense O (393,216 active mixer params/layer)
  with annealed logit + layer-wise mixer distillation from 2_deltanet/best.pt.
"""

import glob
import os
import subprocess
import sys


def run(cmd: str):
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    run("nvidia-smi")
    run("pip install -q tiktoken datasets")

    candidates = glob.glob("/kaggle/input/**/best.pt", recursive=True)
    assert candidates, f"Could not find teacher best.pt under /kaggle/input! Found: {os.listdir('/kaggle/input')}"
    teacher_ckpt = candidates[0]
    print(f"[v3] Using teacher checkpoint: {teacher_ckpt}", flush=True)

    repo_dir = "/tmp/sparse-basis-deltanet"
    if os.path.exists(repo_dir):
        run(f"rm -rf {repo_dir}")
    run(f"git clone --depth 1 https://github.com/LucaM185/sparse-basis-deltanet.git {repo_dir}")

    os.chdir(repo_dir)
    run("python3 test_models.py")

    out_dir = "/kaggle/working/outputs_v3"
    data_dir = "/tmp/data_cache"
    os.makedirs(out_dir, exist_ok=True)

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

    run(f"ls -lh {out_dir}/v3_1_hybrid_core_qkvg")


if __name__ == "__main__":
    main()
