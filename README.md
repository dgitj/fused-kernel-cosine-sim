# Fused Cosine Similarity Top-K

One fused Triton kernel that:
1. Tiles embeddings into SRAM
2. Computes dot products and norms within SRAM
3. Applies threshold comparison before writing anything
4. Writes only surviving pair indices to output

