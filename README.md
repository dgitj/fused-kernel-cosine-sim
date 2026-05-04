# Fused Cosine Similarity — Triton Kernel

A Triton kernel for pairwise cosine similarity that avoids materializing the full `n×n` matrix in GPU memory.

## The Problem

Naive PyTorch pairwise cosine similarity launches 3 separate kernels:

```python
normed = F.normalize(x, dim=-1)   # kernel 1 — writes [n, D] to HBM
sim    = normed @ normed.T         # kernel 2 — writes [n, n] to HBM
pairs  = (sim > threshold).nonzero()  # kernel 3 — reads [n, n]
```

For `n=4096, D=768` in float16, the similarity matrix alone is **33 MB per cluster**.
If 90% of pairs fall below threshold, 90% of that write is wasted.

## The Solution

One fused Triton kernel that:
1. Tiles embeddings into SRAM (never writes intermediate normalized vectors)
2. Computes dot products and norms within SRAM
3. Applies threshold comparison before writing anything
4. Writes only surviving pair indices to output

Memory scales with **M** (surviving pairs), not **n²**.

## Use Cases

| Use case | Why it matters |
|---|---|
| Hard negative mining | Runs every training step in contrastive learning |
| Retrieval reranking | Runs per query — latency sensitive |
| Dataset deduplication | Memory saving enables clusters too large for naive approach |
| k-NN graph construction | Exact similarity at scale |

## Stages

- ✅ **Stage 1** — Dense fused kernel (normalize + pairwise dot, correctness baseline)
- 🔲 **Stage 2** — Sparse output (threshold + atomic counter, no `n×n` materialization)
- 🔲 **Stage 3** — Top-k variant

## Usage

```python
from kernels.cosine_sim import cosine_sim_dense

x = torch.randn(1024, 128, device='cuda')
sim = cosine_sim_dense(x)  # [1024, 1024], never writes intermediate tensors
```


## Requirements

```
torch >= 2.0
triton >= 2.1
```
