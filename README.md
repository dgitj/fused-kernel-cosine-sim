# Fused Cosine Similarity Top-K

One fused Triton kernel that:
1. Tiles embeddings into SRAM
2. Computes dot products and norms within SRAM
3. Applies threshold comparison before writing anything
4. Writes only surviving pair indices to output

Memory scales with **M** (surviving pairs), not **n²**.

## Use Cases

| Use case | Why it matters |
|---|---|
| Hard negative mining | Runs every training step in contrastive learning |
| Retrieval reranking | Runs per query — latency sensitive |
| Dataset deduplication i.e. https://github.com/facebookresearch/SemDeDup/ | Memory saving enables clusters too large for naive approach |
| k-NN graph construction | Exact similarity at scale |
