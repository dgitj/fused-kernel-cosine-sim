"""
Fused Cosine Similarity Kernel
================================
A Triton kernel that computes pairwise cosine similarity between embeddings
and returns only pairs above a given threshold — without ever materializing
the full n×n similarity matrix in GPU memory.

Why this exists
---------------
Naive PyTorch computes pairwise cosine similarity in 3 separate kernel launches:
    1. normalize(x)           → writes [n, D] to HBM
    2. normed @ normed.T      → writes [n, n] to HBM   ← the expensive one
    3. sim > threshold        → reads [n, n], writes [n, n] mask

For n=4096, D=768 in float16:
    - Full sim matrix: 4096² × 2 bytes = 33 MB per cluster
    - If 90% of pairs are below threshold, 90% of that write is wasted

This kernel fuses all three steps and only writes surviving pairs.
Memory usage scales with output size M, not n².

Use cases
---------
- Hard negative mining in contrastive learning (runs every training step)
- Result deduplication in retrieval pipelines (runs per query)
- SemDeDup-style dataset deduplication (memory saving enables large clusters)
- Active Learning query strategies

Kernel design
-------------
- Tile over (i, j) pairs in the upper triangle (sim is symmetric)
- Load tiles into SRAM, compute dot product and norms there
- Never write the full similarity matrix to HBM
- Use atomic counter to write surviving pairs to pre-allocated output buffer

Stages in this file
-------------------
Stage 1: Dense fused kernel (normalize + pairwise dot, writes full matrix)
         → Teaches 2D tiling, establishes correctness baseline
Stage 2: Sparse output (threshold + atomic counter, no full matrix)  [TODO]
Stage 3: Top-k variant                                                [TODO]
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stage 1 — Dense fused cosine similarity
# ---------------------------------------------------------------------------
# What it does:
#   - Normalizes embeddings (L2 norm along D dimension)
#   - Computes the full [n, n] cosine similarity matrix
#   - All in one kernel — no intermediate tensors written to HBM
#
# Why start here:
#   - Simpler than sparse output (no atomics needed)
#   - Lets us verify correctness against PyTorch before adding complexity
#   - Already an improvement: normalize + matmul fused into one pass
# ---------------------------------------------------------------------------

@triton.jit
def _cosine_sim_dense_kernel(
    # --- Pointers ---
    X_ptr,          # Input embeddings [n, D], row-major
    Out_ptr,        # Output similarity matrix [n, n]
    # --- Strides (how many elements to skip per row) ---
    stride_xn,      # = D  (one row of X is D elements)
    stride_on,      # = n  (one row of Out is n elements)
    # --- Dimensions ---
    n,              # Number of embeddings
    D,              # Embedding dimension
    # --- Tile sizes (must be powers of 2, set at compile time) ---
    BLOCK_N: tl.constexpr,   # Tile size along n dimension
    BLOCK_D: tl.constexpr,   # Tile size along D dimension
):
    """
    Each program instance handles one (BLOCK_N × BLOCK_N) tile of the output.

    Grid: (ceil(n/BLOCK_N), ceil(n/BLOCK_N))
    So program (pid_i, pid_j) computes similarity between
    embeddings [i*BLOCK_N : (i+1)*BLOCK_N] and [j*BLOCK_N : (j+1)*BLOCK_N]
    """
    # Which tile are we computing?
    pid_i = tl.program_id(0)   # row tile index
    pid_j = tl.program_id(1)   # col tile index

    # Row indices for this tile (which embeddings we're computing sim for)
    row_i = pid_i * BLOCK_N + tl.arange(0, BLOCK_N)   # [BLOCK_N]
    row_j = pid_j * BLOCK_N + tl.arange(0, BLOCK_N)   # [BLOCK_N]

    # Masks to handle edges (when n is not divisible by BLOCK_N)
    mask_i = row_i < n   # [BLOCK_N]
    mask_j = row_j < n   # [BLOCK_N]

    # Accumulators — we accumulate dot product and squared norms
    # across D-dimension tiles
    acc   = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)  # dot(xi, xj)
    norm_i = tl.zeros((BLOCK_N,),        dtype=tl.float32)  # ||xi||²
    norm_j = tl.zeros((BLOCK_N,),        dtype=tl.float32)  # ||xj||²

    # --- Accumulate over D-dimension tiles ---
    for d_start in range(0, D, BLOCK_D):
        d_offsets = d_start + tl.arange(0, BLOCK_D)   # [BLOCK_D]
        mask_d = d_offsets < D

        # Load tile of X for rows i: shape [BLOCK_N, BLOCK_D]
        # Pointer arithmetic: X_ptr + row * stride_xn + col
        xi_ptrs = X_ptr + row_i[:, None] * stride_xn + d_offsets[None, :]
        xi = tl.load(xi_ptrs, mask=mask_i[:, None] & mask_d[None, :], other=0.0)

        # Load tile of X for rows j: shape [BLOCK_N, BLOCK_D]
        xj_ptrs = X_ptr + row_j[:, None] * stride_xn + d_offsets[None, :]
        xj = tl.load(xj_ptrs, mask=mask_j[:, None] & mask_d[None, :], other=0.0)

        # Accumulate dot product: acc[i,j] += sum_d xi[i,d] * xj[j,d]
        acc  += tl.dot(xi, tl.trans(xj))   # [BLOCK_N, BLOCK_N]

        # Accumulate squared norms
        norm_i += tl.sum(xi * xi, axis=1)  # [BLOCK_N]
        norm_j += tl.sum(xj * xj, axis=1)  # [BLOCK_N]

    # --- Compute cosine similarity ---
    # cos(xi, xj) = dot(xi, xj) / (||xi|| * ||xj||)
    norm_i = tl.sqrt(norm_i)  # [BLOCK_N]
    norm_j = tl.sqrt(norm_j)  # [BLOCK_N]

    # Outer product of norms: denom[i,j] = ||xi|| * ||xj||
    denom = norm_i[:, None] * norm_j[None, :]  # [BLOCK_N, BLOCK_N]

    # Avoid division by zero for zero vectors
    denom = tl.where(denom > 1e-8, denom, 1.0)

    cos_sim = acc / denom   # [BLOCK_N, BLOCK_N]

    # --- Write output tile ---
    out_ptrs = Out_ptr + row_i[:, None] * stride_on + row_j[None, :]
    out_mask = mask_i[:, None] & mask_j[None, :]
    tl.store(out_ptrs, cos_sim, mask=out_mask)


def cosine_sim_dense(x: torch.Tensor) -> torch.Tensor:
    """
    Compute full pairwise cosine similarity matrix using fused Triton kernel.

    Args:
        x: Embeddings tensor of shape [n, D], float16 or float32

    Returns:
        sim: Similarity matrix of shape [n, n], float32

    Memory: O(n²) — same as naive PyTorch, but fewer HBM round trips
    """
    assert x.ndim == 2, "Input must be 2D: [n, D]"
    assert x.is_cuda,   "Input must be on CUDA device"

    n, D = x.shape
    x = x.contiguous()

    # Pre-allocate output
    out = torch.empty((n, n), dtype=torch.float32, device=x.device)

    # Tile size — 32 is a safe default for most GPUs
    # Larger = more SRAM reuse but less parallelism for small n
    BLOCK_N = 32
    BLOCK_D = 32

    # Grid: one program per output tile
    grid = (triton.cdiv(n, BLOCK_N), triton.cdiv(n, BLOCK_N))

    _cosine_sim_dense_kernel[grid](
        x, out,
        x.stride(0),    # stride_xn = D
        out.stride(0),  # stride_on = n
        n, D,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
    )

    return out


# ---------------------------------------------------------------------------
# PyTorch reference implementation (for correctness checking)
# ---------------------------------------------------------------------------

def cosine_sim_pytorch(x: torch.Tensor) -> torch.Tensor:
    """Naive PyTorch baseline — 3 separate kernel launches."""
    x = x.float()
    normed = torch.nn.functional.normalize(x, dim=-1)
    return normed @ normed.T


@torch.compile
def cosine_sim_compiled(x: torch.Tensor) -> torch.Tensor:
    """torch.compile baseline — let the compiler fuse what it can."""
    x = x.float()
    normed = torch.nn.functional.normalize(x, dim=-1)
    return normed @ normed.T
