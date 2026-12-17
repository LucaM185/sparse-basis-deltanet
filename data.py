"""
Data utilities for:
  1. FineWeb-Edu streaming -> deterministic uint16 binary shards (train.bin / val.bin)
  2. Synthetic MQAR (Multi-Query Associative Recall) probe for DeltaNet memory addressing
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


def _get_tokenizer():
    """Prefer tiktoken (fast C++ BPE); fall back to transformers GPT2TokenizerFast."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        eot = enc.eot_token

        def encode(text: str):
            return enc.encode_ordinary(text) + [eot]

        return encode, enc.n_vocab
    except ImportError:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("gpt2")
        eot = tok.eos_token_id

        def encode(text: str):
            return tok.encode(text, add_special_tokens=False) + [eot]

        return encode, len(tok)


def prepare_fineweb_edu(
    data_dir: str | Path,
    train_tokens: int = 40_000_000,
    val_tokens: int = 1_000_000,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
) -> Tuple[Path, Path]:
    """
    Stream FineWeb-Edu once and write deterministic uint16 binary files
    train.bin and val.bin so every architecture sees identical batches.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"

    if train_path.exists() and val_path.exists():
        n_tr = os.path.getsize(train_path) // 2
        n_va = os.path.getsize(val_path) // 2
        if n_tr >= train_tokens and n_va >= val_tokens:
            print(f"[data] Reusing cached shards: train={n_tr:,} tok, val={n_va:,} tok")
            return train_path, val_path

    from datasets import load_dataset

    encode, _ = _get_tokenizer()
    print(f"[data] Streaming {dataset_name} ({dataset_config}) -> {val_tokens:,} val + {train_tokens:,} train tokens...")
    ds = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)

    # First fill val_tokens, then train_tokens (guaranteed disjoint!)
    val_buf = np.empty(val_tokens, dtype=np.uint16)
    train_buf = np.empty(train_tokens, dtype=np.uint16)
    val_pos = 0
    train_pos = 0

    for doc in ds:
        ids = encode(doc["text"])
        arr = np.asarray(ids, dtype=np.uint16)
        idx = 0

        if val_pos < val_tokens:
            take = min(len(arr), val_tokens - val_pos)
            val_buf[val_pos : val_pos + take] = arr[:take]
            val_pos += take
            idx += take

        if idx < len(arr) and train_pos < train_tokens:
            rem = arr[idx:]
            take = min(len(rem), train_tokens - train_pos)
            train_buf[train_pos : train_pos + take] = rem[:take]
            train_pos += take
            if train_pos % 5_000_000 < take:
                print(f"  tokenized {train_pos:,} / {train_tokens:,} train tokens...")

        if val_pos >= val_tokens and train_pos >= train_tokens:
            break

    val_buf.tofile(val_path)
    train_buf.tofile(train_path)
    print(f"[data] Saved {val_path} ({val_pos:,} tok) and {train_path} ({train_pos:,} tok)")
    return train_path, val_path


class BinTokenLoader:
    """Fast deterministic memmap batch sampler for uint16 token files."""

    def __init__(self, bin_path: str | Path, seq_len: int, batch_size: int, seed: int = 42):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.data) - seq_len - 1
        assert self.max_start > 0, f"Dataset too small ({len(self.data)}) for seq_len={seq_len}"

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start, size=self.batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


# ---------------------------------------------------------------------------
# MQAR: Multi-Query Associative Recall (Zoology-style synthetic memory probe)
# ---------------------------------------------------------------------------

def generate_mqar_batch(
    batch_size: int,
    seq_len: int = 256,
    vocab_size: int = 512,
    num_kv_pairs: int = 16,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a batch of Multi-Query Associative Recall sequences.
      - Token 0 is filler/noise.
      - Keys are sampled without replacement from [1, vocab_size // 2).
      - Values are sampled from [vocab_size // 2, vocab_size).
      - First 2 * num_kv_pairs tokens store (k_1, v_1, k_2, v_2, ...).
      - Remaining tokens contain filler plus num_kv_pairs randomly placed
        query-value pairs (k_i, v_i); targets are -100 everywhere except at
        the query key position, where the target is the associated v_i.
    """
    assert seq_len >= 4 * num_kv_pairs + 4
    key_max = vocab_size // 2
    val_min = vocab_size // 2

    x = torch.zeros((batch_size, seq_len), dtype=torch.long)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    # Query region starts after KV context
    kv_len = 2 * num_kv_pairs
    # Available non-overlapping 2-token slots in the query region
    n_slots = (seq_len - kv_len) // 2

    for b in range(batch_size):
        keys = torch.randperm(key_max - 1, generator=generator)[:num_kv_pairs] + 1
        vals = torch.randint(val_min, vocab_size, (num_kv_pairs,), generator=generator)

        # Write KV pairs at the start
        x[b, 0:kv_len:2] = keys
        x[b, 1:kv_len:2] = vals

        # Randomly choose query order and positions in the remaining sequence
        q_order = torch.randperm(num_kv_pairs, generator=generator)
        slot_idx = torch.randperm(n_slots, generator=generator)[:num_kv_pairs]
        slot_idx, _ = torch.sort(slot_idx)

        for j in range(num_kv_pairs):
            pos = kv_len + int(slot_idx[j].item()) * 2
            qi = int(q_order[j].item())
            x[b, pos] = keys[qi]
            x[b, pos + 1] = vals[qi]
            # Next-token prediction: given x[b, pos] == key, predict y[b, pos] == val
            y[b, pos] = vals[qi]

    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
