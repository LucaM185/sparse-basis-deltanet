"""
Kaggle T4 runner for the Sparse Shared Basis DeltaNet benchmark suite.
Clones the latest code from GitHub, verifies unit tests on GPU, and runs
the full 6-model FineWeb-Edu LM + 5-model MQAR suite.
"""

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

    repo_dir = "/tmp/sparse-basis-deltanet"
    if os.path.exists(repo_dir):
        run(f"rm -rf {repo_dir}")
    run(f"git clone --depth 1 https://github.com/LucaM185/sparse-basis-deltanet.git {repo_dir}")

    os.chdir(repo_dir)
    run("python3 test_models.py")

    # Save outputs in /kaggle/working/outputs (persisted by Kaggle)
    # Keep data cache in /tmp/data_cache so it isn't uploaded as kernel output
    out_dir = "/kaggle/working/outputs"
    data_dir = "/tmp/data_cache"
    os.makedirs(out_dir, exist_ok=True)

    run(
        "python3 -u train.py --suite "
        f"--data_dir {data_dir} "
        f"--out_dir {out_dir} "
        "--train_tokens 40000000 "
        "--val_tokens 1000000 "
        "--n_layer 4 --d_model 384 --n_head 6 --d_ff 1024 --seq_len 512 "
        "--basis_dim 768 --active_k 64 --chunk_size 32 "
        "--steps 2000 --batch_size 16 --grad_accum 2 --lr 1e-3 --eval_interval 250 "
        "--mqar_steps 1200 --seed 42"
    )

    # Remove heavy checkpoints if not needed, or keep only lightweight JSON/metrics
    # (keep best.pt? 4-layer model is only ~95MB each -> ~550MB total, totally fine for Kaggle output)
    run(f"ls -lh {out_dir}")


if __name__ == "__main__":
    main()
