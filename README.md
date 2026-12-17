# Sparse Shared Basis DeltaNet

Small-scale controlled ablation (4-layer, ~3h T4 GPU budget) testing **Sparse Shared Basis** projections inside **Gated DeltaNet** against Standard Attention, Dense Gated DeltaNet, and an iso-active-parameter Dense Shared Basis baseline.

## Variants Tested
1. **`attn`**: Standard Multi-Head Causal Attention (RoPE + SwiGLU).
2. **`deltanet`**: Standard Gated DeltaNet (exact chunkwise parallel WY formulation, dense $Q, K, V, g, O$).
3. **`dense_basis`**: Dense low-rank shared basis $z = x B \in \mathbb{R}^{64}$ feeding $Q, K, V, g$ (iso-active-parameter baseline for `sparse_all`).
4. **`sparse_all`**: Overcomplete shared basis ($M=768$, top-$k=64$ per token) feeding $Q, K, V, g$ ($O$ dense).
5. **`sparse_vgo`**: Keeps $Q, K$ dense to preserve DeltaNet's recurrent memory addressing, while applying sparse shared basis ($M=768$, top-$k=64$) to $V, g$ and a sparse basis to $O$.
6. **`distill_sparse_vgo`**: Distills `2_deltanet` (dense teacher) into `sparse_vgo` via KL + final hidden-state MSE + CE.

## Evaluations
- **FineWeb-Edu Language Modeling** (~33M tokens/run, 2000 steps $\times$ 32 $\times$ 512, identical memmapped token stream across all models).
- **MQAR (Multi-Query Associative Recall)** synthetic probe (16 KV pairs, `seq_len=256`) to directly measure whether sparse $Q, K$ disrupts DeltaNet's recurrent addressing.

## Usage
```bash
# Unit tests (chunkwise == recurrent equivalence + all 5 variants)
python test_models.py

# Full 6-model LM + 5-model MQAR suite (~2.5-3h on a single T4)
python train.py --suite --steps 2000 --batch_size 32 --train_tokens 40000000
```
