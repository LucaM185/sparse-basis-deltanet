"""
Core model architectures for the Sparse Shared Basis DeltaNet experiment.

Variants:
  1. attn        - Standard multi-head causal attention (RoPE + SwiGLU)
  2. deltanet    - Standard Gated DeltaNet (dense Q, K, V, g, O)
  3. dense_basis - Dense low-rank shared basis for Q, K, V, g (iso-active baseline)
  4. sparse_all  - Sparse overcomplete shared basis for Q, K, V, g (O dense)
  5. sparse_vgo  - Dense Q, K (preserving DeltaNet addressing) + Sparse shared basis for V, g + Sparse basis for O
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    variant: str = "deltanet"  # attn | deltanet | dense_basis | sparse_all | sparse_vgo | block_sparse_vg | block_sparse_qkvg | hybrid_core_qkvg | hybrid_core_vg
    vocab_size: int = 50304    # padded GPT-2 vocab (50257 -> 50304 multiple of 64)
    n_layer: int = 4
    d_model: int = 384
    n_head: int = 6
    d_ff: int = 1024
    max_seq_len: int = 512
    # Shared basis hyperparameters
    basis_dim: int = 768       # overcomplete basis size M (for element-wise sparse variants)
    active_k: int = 64         # active basis components k (also bottleneck rank r for dense_basis)
    core_dim: int = 64         # always-on dense shared core dim (for hybrid_core variants)
    num_blocks: int = 16       # number of contiguous blocks (for block_sparse / hybrid_core variants)
    block_size: int = 32       # dims per block (total routed M = num_blocks * block_size)
    top_k_blocks: int = 2      # active routed blocks per token (routed active dims = top_k_blocks * block_size)
    aux_loss_coef: float = 0.01
    # DeltaNet hyperparameters
    chunk_size: int = 32
    use_short_conv: bool = True
    conv_kernel: int = 4
    dropout: float = 0.0

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_head == 0
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (for Standard Attention)
# ---------------------------------------------------------------------------

def precompute_rope(d_head: int, max_seq_len: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_head = cfg.d_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        cos, sin = precompute_rope(cfg.d_head, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), {}


# ---------------------------------------------------------------------------
# Sparse Shared Basis Module
# ---------------------------------------------------------------------------

class SparseSharedBasis(nn.Module):
    """
    Overcomplete shared basis B in R^{d_in x M} with per-token top-k routing.
    Computes sparse latent z = mask_topk(sigmoid(router(x))) * (x B),
    then expands z into one or more named output projections A_name in R^{M x d_out}.

    Mathematically identical to gathering only the k active columns of B and
    k active rows of each A_name, while using dense Tensor Core matmuls for
    fast prototyping on T4.
    """

    def __init__(
        self,
        d_in: int,
        basis_dim: int,
        active_k: int,
        out_dims: Dict[str, int],
    ):
        super().__init__()
        self.d_in = d_in
        self.basis_dim = basis_dim
        self.active_k = active_k
        self.out_dims = dict(out_dims)

        self.router = nn.Linear(d_in, basis_dim, bias=False)
        self.B = nn.Linear(d_in, basis_dim, bias=False)
        self.A = nn.ModuleDict(
            {name: nn.Linear(basis_dim, d_out, bias=False) for name, d_out in out_dims.items()}
        )

        # Scale initialization so sparse sum over active_k components has O(1) variance
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.B.weight, mean=0.0, std=1.0 / math.sqrt(d_in))
        for proj in self.A.values():
            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(active_k))

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        # x: [B, T, d_in]
        logits = self.router(x)  # [B, T, M]
        scores = torch.sigmoid(logits)

        # Top-k selection per token
        topk_vals, topk_idx = torch.topk(scores, self.active_k, dim=-1)
        # Straight-through / gated sparse mask: only active_k components are non-zero
        gate = torch.zeros_like(scores)
        gate.scatter_(-1, topk_idx, topk_vals)

        # Shared basis projection (only active_k components survive)
        z = self.B(x) * gate  # [B, T, M]

        outs = {name: proj(z) for name, proj in self.A.items()}

        # Load-balancing auxiliary loss (Switch-style, normalized to ~1.0 at uniform)
        with torch.no_grad():
            hard_mask = torch.zeros_like(scores)
            hard_mask.scatter_(-1, topk_idx, 1.0)
            # Fraction of tokens routing to each basis component (sums to active_k)
            frac = hard_mask.float().mean(dim=(0, 1)) / self.active_k  # sums to 1.0
            # Track effective usage (fraction of basis components used at least once)
            active_frac = (hard_mask.sum(dim=(0, 1)) > 0).float().mean()
            # Normalized entropy of routing distribution
            p_emp = frac.clamp(min=1e-9)
            norm_entropy = -(p_emp * p_emp.log()).sum() / math.log(self.basis_dim)

        probs = F.softmax(logits.float(), dim=-1).mean(dim=(0, 1))  # sums to 1.0
        aux_loss = self.basis_dim * torch.sum(frac * probs)

        stats = {
            "aux_loss": aux_loss,
            "active_basis_frac": active_frac,
            "router_entropy": norm_entropy,
        }
        return outs, stats


class HybridCoreBlockSparseBasis(nn.Module):
    """
    DeepSeekMoE-style Always-On Shared Core + HBM-Coalesced Block-Sparse Routed Basis.
      - Always-on dense core: z_core = x B_core in R^{core_dim} (anchors DeltaNet addressing)
      - Routed residual blocks: top_k_blocks of num_blocks contiguous tiles of size block_size
      - Output: y_m = z_core A_{m,core} + z_routed A_{m,routed}
    """

    def __init__(
        self,
        d_in: int,
        core_dim: int,
        num_blocks: int,
        block_size: int,
        top_k_blocks: int,
        out_dims: Dict[str, int],
    ):
        super().__init__()
        self.d_in = d_in
        self.core_dim = core_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.routed_basis_dim = num_blocks * block_size
        self.routed_active_k = top_k_blocks * block_size
        self.total_active_k = core_dim + self.routed_active_k
        self.out_dims = dict(out_dims)

        # Always-on dense core
        self.core = DenseSharedBasis(d_in=d_in, rank=core_dim, out_dims=out_dims)
        # Routed block-sparse residual
        self.routed = BlockSparseSharedBasis(
            d_in=d_in,
            num_blocks=num_blocks,
            block_size=block_size,
            top_k_blocks=top_k_blocks,
            out_dims=out_dims,
        )

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        core_outs, _ = self.core(x)
        routed_outs, stats = self.routed(x)
        outs = {name: core_outs[name] + routed_outs[name] for name in self.out_dims}
        return outs, stats


class DenseSharedBasis(nn.Module):
    """Idea 1: Dense low-rank shared basis z = x B, y_i = z A_i."""

    def __init__(self, d_in: int, rank: int, out_dims: Dict[str, int]):
        super().__init__()
        self.d_in = d_in
        self.rank = rank
        self.out_dims = dict(out_dims)
        self.B = nn.Linear(d_in, rank, bias=False)
        self.A = nn.ModuleDict(
            {name: nn.Linear(rank, d_out, bias=False) for name, d_out in out_dims.items()}
        )
        nn.init.normal_(self.B.weight, mean=0.0, std=1.0 / math.sqrt(d_in))
        for proj in self.A.values():
            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(rank))

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        z = self.B(x)
        outs = {name: proj(z) for name, proj in self.A.items()}
        return outs, {}


class BlockSparseSharedBasis(nn.Module):
    """
    HBM-coalesced Block-Sparse Shared Basis.
    Groups the shared basis into `num_blocks` contiguous tiles of `block_size` dims
    (M = num_blocks * block_size) and routes each token to `top_k_blocks` blocks.

    Advantages over element-wise top-k:
      - Contiguous [d_in, block_size] and [block_size, d_out] HBM burst reads
      - Router is `block_size`x smaller (d_in x num_blocks instead of d_in x M)
      - Faster per-block convergence
    """

    def __init__(
        self,
        d_in: int,
        num_blocks: int,
        block_size: int,
        top_k_blocks: int,
        out_dims: Dict[str, int],
    ):
        super().__init__()
        self.d_in = d_in
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.basis_dim = num_blocks * block_size
        self.active_k = top_k_blocks * block_size
        self.out_dims = dict(out_dims)

        self.router = nn.Linear(d_in, num_blocks, bias=False)
        self.B = nn.Linear(d_in, self.basis_dim, bias=False)
        self.A = nn.ModuleDict(
            {name: nn.Linear(self.basis_dim, d_out, bias=False) for name, d_out in out_dims.items()}
        )

        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.B.weight, mean=0.0, std=1.0 / math.sqrt(d_in))
        for proj in self.A.values():
            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(self.active_k))

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B_sz, T, _ = x.shape
        logits = self.router(x)  # [B, T, num_blocks]
        scores = torch.sigmoid(logits)

        topk_vals, topk_idx = torch.topk(scores, self.top_k_blocks, dim=-1)
        block_gate = torch.zeros_like(scores)
        block_gate.scatter_(-1, topk_idx, topk_vals)

        # Broadcast block gate to contiguous slices of size block_size
        gate = block_gate.unsqueeze(-1).expand(-1, -1, -1, self.block_size).reshape(B_sz, T, self.basis_dim)
        z = self.B(x) * gate

        outs = {name: proj(z) for name, proj in self.A.items()}

        with torch.no_grad():
            hard_mask = torch.zeros_like(scores)
            hard_mask.scatter_(-1, topk_idx, 1.0)
            frac = hard_mask.float().mean(dim=(0, 1)) / self.top_k_blocks  # sums to 1.0
            active_frac = (hard_mask.sum(dim=(0, 1)) > 0).float().mean()
            p_emp = frac.clamp(min=1e-9)
            norm_entropy = -(p_emp * p_emp.log()).sum() / math.log(self.num_blocks)

        probs = F.softmax(logits.float(), dim=-1).mean(dim=(0, 1))
        aux_loss = self.num_blocks * torch.sum(frac * probs)

        stats = {
            "aux_loss": aux_loss,
            "active_basis_frac": active_frac,
            "router_entropy": norm_entropy,
        }
        return outs, stats


class HybridCoreBlockSparseBasis(nn.Module):
    """
    DeepSeekMoE-style Always-On Shared Core + HBM-Coalesced Block-Sparse Routed Basis.
      - Always-on dense core: z_core = x B_core in R^{core_dim} (anchors DeltaNet addressing)
      - Routed residual blocks: top_k_blocks of num_blocks contiguous tiles of size block_size
      - Output: y_m = z_core A_{m,core} + z_routed A_{m,routed}
    """

    def __init__(
        self,
        d_in: int,
        core_dim: int,
        num_blocks: int,
        block_size: int,
        top_k_blocks: int,
        out_dims: Dict[str, int],
    ):
        super().__init__()
        self.d_in = d_in
        self.core_dim = core_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.routed_basis_dim = num_blocks * block_size
        self.routed_active_k = top_k_blocks * block_size
        self.total_active_k = core_dim + self.routed_active_k
        self.out_dims = dict(out_dims)

        # Always-on dense core
        self.core = DenseSharedBasis(d_in=d_in, rank=core_dim, out_dims=out_dims)
        # Routed block-sparse residual
        self.routed = BlockSparseSharedBasis(
            d_in=d_in,
            num_blocks=num_blocks,
            block_size=block_size,
            top_k_blocks=top_k_blocks,
            out_dims=out_dims,
        )

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        core_outs, _ = self.core(x)
        routed_outs, stats = self.routed(x)
        outs = {name: core_outs[name] + routed_outs[name] for name in self.out_dims}
        return outs, stats


# ---------------------------------------------------------------------------
# Exact Chunkwise Parallel Gated DeltaNet
# ---------------------------------------------------------------------------

def gated_deltanet_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """
    Reference step-by-step Gated DeltaNet recurrence (used for unit testing).
    q, k, v:   [B, H, T, D]
    log_alpha: [B, H, T]  (<= 0)
    beta:      [B, H, T]  in (0, 1)
    Returns o: [B, H, T, D]
    """
    B, H, T, D = q.shape
    dtype = q.dtype
    q, k, v = q.float(), k.float(), v.float()
    alpha = log_alpha.float().exp()
    beta = beta.float()

    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        q_t = q[:, :, t]           # [B, H, D]
        k_t = k[:, :, t]           # [B, H, D]
        v_t = v[:, :, t]           # [B, H, D]
        a_t = alpha[:, :, t, None, None]  # [B, H, 1, 1]
        b_t = beta[:, :, t, None]         # [B, H, 1]

        # S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        Sk = torch.einsum("bhij,bhj->bhi", S, k_t)  # [B, H, D]
        u_t = b_t * (v_t - a_t.squeeze(-1) * Sk)    # [B, H, D]
        S = a_t * S + torch.einsum("bhi,bhj->bhij", u_t, k_t)
        o_t = torch.einsum("bhij,bhj->bhi", S, q_t)
        outs.append(o_t)

    return torch.stack(outs, dim=2).to(dtype)


def gated_deltanet_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """
    Exact chunkwise parallel Gated DeltaNet (WY representation).
    Mathematically identical to gated_deltanet_recurrent, with O(T / C) sequential
    steps instead of O(T).

    q, k, v:   [B, H, T, D]
    log_alpha: [B, H, T] (<= 0)
    beta:      [B, H, T] in (0, 1)
    """
    B, H, T, D = q.shape
    orig_dtype = q.dtype

    # Pad T to a multiple of chunk_size if needed
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_alpha = F.pad(log_alpha, (0, pad))
        beta = F.pad(beta, (0, pad))

    T_pad = q.shape[2]
    N = T_pad // chunk_size
    C = chunk_size

    # Reshape into chunks in float32 for numerical stability of state recurrence
    qc = q.float().view(B, H, N, C, D)
    kc = k.float().view(B, H, N, C, D)
    vc = v.float().view(B, H, N, C, D)
    lac = log_alpha.float().view(B, H, N, C)
    bc = beta.float().view(B, H, N, C)

    # Cumulative log-decay within each chunk: gamma[i] = sum_{j=0..i} log_alpha[j]
    gamma = lac.cumsum(dim=-1)          # [B, H, N, C]
    Gamma = gamma.exp()                 # [B, H, N, C]

    # Pairwise decay ratio matrix: exp(gamma_i - gamma_j) for i >= j, 0 for i < j
    causal_mask = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
    strict_lower = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)

    diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # [B, H, N, C, C]
    # Clamp strictly-upper entries to 0 before exp to avoid overflow/NaN in unused entries
    decay_causal = torch.where(causal_mask, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))
    decay_strict = torch.where(strict_lower, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))

    # Build unit lower-triangular system L:
    # L_{i,j} = 1 if i==j, else beta_i * exp(gamma_i - gamma_j) * (k_i^T k_j) for i > j
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, N, C, C]
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    L = eye + bc.unsqueeze(-1) * decay_strict * kk  # [B, H, N, C, C]

    # Pre-solve both RHS matrices in parallel across all chunks:
    # W = L^{-1} (diag(beta * Gamma) K),  U_tilde = L^{-1} (diag(beta) V)
    rhs_k = (bc * Gamma).unsqueeze(-1) * kc  # [B, H, N, C, D]
    rhs_v = bc.unsqueeze(-1) * vc            # [B, H, N, C, D]
    rhs = torch.cat([rhs_k, rhs_v], dim=-1)  # [B, H, N, C, 2D]
    sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    W_all, U_tilde_all = sol.split(D, dim=-1)  # each [B, H, N, C, D]

    # Precompute intra-chunk attention weights: (Q_c K_c^T) * decay_causal
    qk_causal = torch.matmul(qc, kc.transpose(-1, -2)) * decay_causal  # [B, H, N, C, C]

    # Precompute end-of-chunk decay weights for state update: Gamma_{C-1} / Gamma_j
    gamma_end = gamma[..., -1:]  # [B, H, N, 1]
    Gamma_end = gamma_end.exp()  # [B, H, N, 1]
    k_decay_end = (gamma_end - gamma).clamp(max=0.0).exp().unsqueeze(-1) * kc  # [B, H, N, C, D]
    q_Gamma = Gamma.unsqueeze(-1) * qc  # [B, H, N, C, D]

    # Sequential loop over N chunks (e.g., 512 / 32 = 16 steps)
    # State S_T = S^T of shape [B, H, D, D] (keys as rows, values as cols)
    S_T = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    out_chunks = []

    for c in range(N):
        W_c = W_all[:, :, c]              # [B, H, C, D]
        U_tilde_c = U_tilde_all[:, :, c]  # [B, H, C, D]
        # U_c = U_tilde_c - W_c @ S^T
        U_c = U_tilde_c - torch.matmul(W_c, S_T)  # [B, H, C, D]
        # O_c = (Gamma_c * Q_c) @ S^T + qk_causal_c @ U_c
        O_c = torch.matmul(q_Gamma[:, :, c], S_T) + torch.matmul(qk_causal[:, :, c], U_c)
        out_chunks.append(O_c)
        # S_T = Gamma_end * S_T + k_decay_end^T @ U_c
        S_T = Gamma_end[:, :, c].unsqueeze(-1) * S_T + torch.matmul(
            k_decay_end[:, :, c].transpose(-1, -2), U_c
        )

    out = torch.cat(out_chunks, dim=2)  # [B, H, T_pad, D]
    if pad > 0:
        out = out[:, :, :T, :]
    return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# Gated DeltaNet Layer (supporting dense / dense_basis / sparse_all / sparse_vgo)
# ---------------------------------------------------------------------------

class ShortCausalConv1d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, padding=kernel_size - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        T = x.shape[1]
        y = self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2)
        return F.silu(y)


class GatedDeltaNetLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.variant
        self.d_model = cfg.d_model
        self.n_head = cfg.n_head
        self.d_head = cfg.d_head
        self.chunk_size = cfg.chunk_size

        # Always-dense tiny per-head scalar gates (alpha decay & beta step size)
        self.ab_proj = nn.Linear(cfg.d_model, 2 * cfg.n_head, bias=True)
        # Initialize decay bias so initial alpha is close to ~0.9-0.98 (good long memory)
        nn.init.zeros_(self.ab_proj.weight)
        with torch.no_grad():
            self.ab_proj.bias[: cfg.n_head].fill_(-2.0)   # softplus(-2) ~ 0.127 -> alpha ~ 0.88
            self.ab_proj.bias[cfg.n_head :].fill_(-1.0)   # sigmoid(-1) ~ 0.27
        self.A_log = nn.Parameter(torch.zeros(cfg.n_head))

        # Short causal conv1d on Q, K, V (standard in Gated DeltaNet)
        if cfg.use_short_conv:
            self.q_conv = ShortCausalConv1d(cfg.d_model, cfg.conv_kernel)
            self.k_conv = ShortCausalConv1d(cfg.d_model, cfg.conv_kernel)
            self.v_conv = ShortCausalConv1d(cfg.d_model, cfg.conv_kernel)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        self.o_norm = RMSNorm(cfg.d_head)

        # Projection parameterization depends on variant
        if cfg.variant == "deltanet":
            self.qkvg_proj = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "dense_basis":
            self.qkvg_basis = DenseSharedBasis(
                d_in=cfg.d_model,
                rank=cfg.active_k,
                out_dims={"q": cfg.d_model, "k": cfg.d_model, "v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "sparse_all":
            self.qkvg_basis = SparseSharedBasis(
                d_in=cfg.d_model,
                basis_dim=cfg.basis_dim,
                active_k=cfg.active_k,
                out_dims={"q": cfg.d_model, "k": cfg.d_model, "v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "sparse_vgo":
            # Keep Q and K in a consistent dense addressing space
            self.qk_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
            # Sparse shared basis for V and output gate g
            self.vg_basis = SparseSharedBasis(
                d_in=cfg.d_model,
                basis_dim=cfg.basis_dim,
                active_k=cfg.active_k,
                out_dims={"v": cfg.d_model, "g": cfg.d_model},
            )
            # Sparse basis for output projection O
            self.o_basis = SparseSharedBasis(
                d_in=cfg.d_model,
                basis_dim=cfg.basis_dim,
                active_k=cfg.active_k,
                out_dims={"o": cfg.d_model},
            )

        elif cfg.variant == "block_sparse_vg":
            # Dense Q, K (addressing) and dense O (head recombination); block-sparse shared V, g
            self.qk_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
            self.vg_basis = BlockSparseSharedBasis(
                d_in=cfg.d_model,
                num_blocks=cfg.num_blocks,
                block_size=cfg.block_size,
                top_k_blocks=cfg.top_k_blocks,
                out_dims={"v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "block_sparse_qkvg":
            # Block-sparse shared basis for Q, K, V, g; dense O
            self.qkvg_basis = BlockSparseSharedBasis(
                d_in=cfg.d_model,
                num_blocks=cfg.num_blocks,
                block_size=cfg.block_size,
                top_k_blocks=cfg.top_k_blocks,
                out_dims={"q": cfg.d_model, "k": cfg.d_model, "v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "hybrid_core_qkvg":
            # Always-on dense shared core + block-sparse routed blocks for Q, K, V, g; dense O
            self.qkvg_basis = HybridCoreBlockSparseBasis(
                d_in=cfg.d_model,
                core_dim=cfg.core_dim,
                num_blocks=cfg.num_blocks,
                block_size=cfg.block_size,
                top_k_blocks=cfg.top_k_blocks,
                out_dims={"q": cfg.d_model, "k": cfg.d_model, "v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        elif cfg.variant == "hybrid_core_vg":
            # Dense Q, K, O + always-on core + block-sparse routed blocks for V, g
            self.qk_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
            self.vg_basis = HybridCoreBlockSparseBasis(
                d_in=cfg.d_model,
                core_dim=cfg.core_dim,
                num_blocks=cfg.num_blocks,
                block_size=cfg.block_size,
                top_k_blocks=cfg.top_k_blocks,
                out_dims={"v": cfg.d_model, "g": cfg.d_model},
            )
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        else:
            raise ValueError(f"Unknown GatedDeltaNet variant: {cfg.variant}")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, C = x.shape
        stats: Dict[str, torch.Tensor] = {}

        if self.variant == "deltanet":
            q, k, v, g = self.qkvg_proj(x).chunk(4, dim=-1)
        elif self.variant in ("dense_basis", "sparse_all", "block_sparse_qkvg", "hybrid_core_qkvg"):
            outs, s1 = self.qkvg_basis(x)
            q, k, v, g = outs["q"], outs["k"], outs["v"], outs["g"]
            stats.update(s1)
        elif self.variant in ("sparse_vgo", "block_sparse_vg", "hybrid_core_vg"):
            q, k = self.qk_proj(x).chunk(2, dim=-1)
            outs, s1 = self.vg_basis(x)
            v, g = outs["v"], outs["g"]
            stats.update(s1)

        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)

        # Reshape to [B, H, T, D]
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        # L2-normalize Q and K (essential for DeltaNet Householder stability)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        # Per-head scalar gates
        ab = self.ab_proj(x)  # [B, T, 2H]
        a_raw, b_raw = ab.chunk(2, dim=-1)
        # log_alpha <= 0
        log_alpha = -self.A_log.float().exp().view(1, 1, -1) * F.softplus(a_raw.float())
        log_alpha = log_alpha.transpose(1, 2)  # [B, H, T]
        beta = torch.sigmoid(b_raw.float()).transpose(1, 2)  # [B, H, T]

        # Chunkwise parallel Gated DeltaNet
        y = gated_deltanet_chunkwise(q, k, v, log_alpha, beta, chunk_size=self.chunk_size)

        # Per-head RMSNorm + SiLU output gate
        y = self.o_norm(y)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = y * F.silu(g)

        if self.variant == "sparse_vgo":
            o_outs, s2 = self.o_basis(y)
            y = o_outs["o"]
            if "aux_loss" in stats and "aux_loss" in s2:
                stats["aux_loss"] = 0.5 * (stats["aux_loss"] + s2["aux_loss"])
                stats["active_basis_frac"] = 0.5 * (stats["active_basis_frac"] + s2["active_basis_frac"])
                stats["router_entropy"] = 0.5 * (stats["router_entropy"] + s2["router_entropy"])
        else:
            y = self.o_proj(y)

        return y, stats


# ---------------------------------------------------------------------------
# Full Language Model
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        if cfg.variant == "attn":
            self.mixer = CausalSelfAttention(cfg)
        else:
            self.mixer = GatedDeltaNetLayer(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor, return_mixer: bool = False):
        h, stats = self.mixer(self.norm1(x))
        x = x + h
        x = x + self.mlp(self.norm2(x))
        if return_mixer:
            return x, stats, h
        return x, stats


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Re-apply specialized initializations for Sparse/Dense basis and DeltaNet gates
        self._post_init()

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _post_init(self):
        for block in self.blocks:
            mixer = block.mixer
            if isinstance(mixer, GatedDeltaNetLayer):
                nn.init.zeros_(mixer.ab_proj.weight)
                with torch.no_grad():
                    mixer.ab_proj.bias[: self.cfg.n_head].fill_(-2.0)
                    mixer.ab_proj.bias[self.cfg.n_head :].fill_(-1.0)
                for m in mixer.modules():
                    if isinstance(m, (SparseSharedBasis, BlockSparseSharedBasis)):
                        nn.init.normal_(m.router.weight, mean=0.0, std=0.02)
                        nn.init.normal_(m.B.weight, mean=0.0, std=1.0 / math.sqrt(m.d_in))
                        for proj in m.A.values():
                            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(m.active_k))
                    elif isinstance(m, DenseSharedBasis):
                        nn.init.normal_(m.B.weight, mean=0.0, std=1.0 / math.sqrt(m.d_in))
                        for proj in m.A.values():
                            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(m.rank))

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        return_mixer_outputs: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x = self.tok_emb(input_ids)
        aux_losses = []
        active_fracs = []
        entropies = []
        mixer_outs = []

        for block in self.blocks:
            if return_mixer_outputs:
                x, stats, h_mix = block(x, return_mixer=True)
                mixer_outs.append(h_mix)
            else:
                x, stats = block(x)
            if "aux_loss" in stats:
                aux_losses.append(stats["aux_loss"])
            if "active_basis_frac" in stats:
                active_fracs.append(stats["active_basis_frac"])
            if "router_entropy" in stats:
                entropies.append(stats["router_entropy"])

        x = self.norm_f(x)
        logits = self.lm_head(x)

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_hidden:
            out["hidden"] = x
        if return_mixer_outputs:
            out["mixer_outputs"] = mixer_outs

        aux_loss = (
            torch.stack(aux_losses).mean()
            if aux_losses
            else torch.zeros((), device=input_ids.device, dtype=torch.float32)
        )
        out["aux_loss"] = aux_loss

        if active_fracs:
            out["active_basis_frac"] = torch.stack(active_fracs).mean()
            out["router_entropy"] = torch.stack(entropies).mean()

        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
            out["ce_loss"] = ce_loss
            out["loss"] = ce_loss + self.cfg.aux_loss_coef * aux_loss

        return out

    def param_summary(self) -> Dict[str, int]:
        """
        Compute total parameters, non-embedding parameters, and active mixer
        projection parameters per token (counting only the active_k slices of
        SparseSharedBasis weights, excluding router).
        """
        total_params = sum(p.numel() for p in self.parameters())
        emb_params = self.tok_emb.weight.numel()
        non_emb_params = total_params - emb_params

        # Count inactive parameters in SparseSharedBasis modules
        inactive_params = 0
        mixer_total_proj = 0
        mixer_active_proj = 0

        for block in self.blocks:
            mixer = block.mixer
            if isinstance(mixer, CausalSelfAttention):
                p = mixer.qkv.weight.numel() + mixer.o_proj.weight.numel()
                mixer_total_proj += p
                mixer_active_proj += p
            elif isinstance(mixer, GatedDeltaNetLayer):
                for name, m in mixer.named_modules():
                    if isinstance(m, (SparseSharedBasis, BlockSparseSharedBasis)):
                        # Total B + A weights
                        b_tot = m.B.weight.numel()
                        a_tot = sum(proj.weight.numel() for proj in m.A.values())
                        r_tot = m.router.weight.numel()
                        # Active B + A weights (only active_k of basis_dim)
                        ratio = m.active_k / m.basis_dim
                        b_act = int(round(b_tot * ratio))
                        a_act = int(round(a_tot * ratio))
                        inactive_params += (b_tot - b_act) + (a_tot - a_act)
                        mixer_total_proj += b_tot + a_tot + r_tot
                        mixer_active_proj += b_act + a_act  # excludes router, matching user's accounting
                    elif isinstance(m, DenseSharedBasis):
                        p = m.B.weight.numel() + sum(proj.weight.numel() for proj in m.A.values())
                        mixer_total_proj += p
                        mixer_active_proj += p
                for attr in ("qkvg_proj", "qk_proj", "o_proj"):
                    if hasattr(mixer, attr):
                        p = getattr(mixer, attr).weight.numel()
                        mixer_total_proj += p
                        mixer_active_proj += p

        active_non_emb = non_emb_params - inactive_params
        return {
            "total_params": total_params,
            "non_emb_params": non_emb_params,
            "active_non_emb_params": active_non_emb,
            "mixer_proj_total": mixer_total_proj,
            "mixer_proj_active": mixer_active_proj,
            "mixer_proj_active_per_layer": mixer_active_proj // self.cfg.n_layer,
        }
