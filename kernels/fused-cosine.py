import torch
import triton
import triton.language as tl

@triton.jit
def fused_cosine_top1_kernel(
    A_ptr, B_ptr, Out_Val_ptr, Out_Idx_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr
):
    """
    Fused Kernel: Performs Cosine Similarity + Online Top-1 Reduction.
    Eliminates the O(N^2) memory bottleneck by keeping intermediate results in registers.
    """
    # -----------------------------------------------------------
    # 1. SETUP PROGRAM IDs & MASKS
    # -----------------------------------------------------------
    pid = tl.program_id(0)
    # This program handles a block of rows (queries) from matrix A
    rm = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_mask = rm < M
    
    # Initialize trackers in registers
    # - max_sim: stores the highest cosine similarity found so far for each row
    # - max_idx: stores the index of the gallery vector (in B) that produced max_sim
    max_sim = tl.full([BLOCK_SIZE_M], -float('inf'), dtype=tl.float32)
    max_idx = tl.zeros([BLOCK_SIZE_M], dtype=tl.int32)

    # -----------------------------------------------------------
    # 2. MAIN LOOP (Iterate over columns of B / Gallery Vectors)
    # -----------------------------------------------------------
    for n_start in range(0, N, BLOCK_SIZE_N):
        rn = n_start + tl.arange(0, BLOCK_SIZE_N)
        col_mask = rn < N
        
        # Accumulator for the Dot Product (must be float32 for Tensor Cores)
        acc = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_N], dtype=tl.float32)
        
        # Inner loop to calculate Dot Product for the current tiles
        for k_start in range(0, K, BLOCK_SIZE_K):
            rk = k_start + tl.arange(0, BLOCK_SIZE_K)
            k_mask = rk < K
            
            # Load tiles from A and B with boundary masking
            a = tl.load(A_ptr + (rm[:, None] * stride_am + rk[None, :] * stride_ak), 
                        mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(B_ptr + (rk[:, None] * stride_bk + rn[None, :] * stride_bn), 
                        mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            
            # Matrix multiplication using hardware Tensor Cores
            acc += tl.dot(a, b)

        # -----------------------------------------------------------
        # 3. THE FUSION STEP: ONLINE TOP-1 REDUCTION
        # -----------------------------------------------------------
        # We find the best similarity score within this specific tile (acc)
        # and update our global max_sim/max_idx registers.
        cur_sim = tl.max(acc, axis=1)
        cur_idx = tl.argmax(acc, axis=1)
        
        # Update trackers only where current tile beats previous best
        update_mask = (cur_sim > max_sim) & row_mask
        max_sim = tl.where(update_mask, cur_sim, max_sim)
        
        # Map local tile index to global index in B
        max_idx = tl.where(update_mask, n_start + cur_idx.to(tl.int32), max_idx)

    # -----------------------------------------------------------
    # 4. FINAL STORE (Memory-Efficient Write)
    # -----------------------------------------------------------
    # Instead of writing M*N values to VRAM, we only write M values (the winners).
    tl.store(Out_Val_ptr + rm, max_sim, mask=row_mask)
    tl.store(Out_Idx_ptr + rm, max_idx, mask=row_mask)

def fused_cosine_top1(a: torch.Tensor, b: torch.Tensor):
    """
    Python wrapper for the Triton kernel.
    Assumes vectors in A and B are already L2-normalized.
    """
    assert a.is_cuda and b.is_cuda, "Tensors must be on CUDA"
    M, K = a.shape
    K_ref, N = b.shape
    assert K == K_ref, "Incompatible embedding dimensions"

    # Pre-allocate output tensors (Only size M, not M*N!)
    out_val = torch.empty((M,), device=a.device, dtype=torch.float32)
    out_idx = torch.empty((M,), device=a.device, dtype=torch.int32)
    
    # Launch Grid: Each program handles 128 rows of A
    grid = (triton.cdiv(M, 128),)
    
    fused_cosine_top1_kernel[grid](
        a, b, out_val, out_idx,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32
    )
    
    return out_val, out_idx