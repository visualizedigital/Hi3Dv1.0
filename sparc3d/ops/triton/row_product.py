"""HIP large convolution's per-offset matrix product."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _row_product(X, W, Y, M: tl.int32, N: tl.constexpr, K: tl.constexpr, STRIDE_W: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc_type: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    acc = tl.full((BM, BN), 0, acc_type)
    # Every output tile visits the same K blocks in the same order. Row position
    # only addresses X and Y. A tail uses the same product with masked loads.
    for block in range(triton.cdiv(K, BK)):
        ci = block * BK + k
        x = tl.load(X + m[:, None] * K + ci[None, :], (m[:, None] < M) & (ci[None, :] < K), 0)
        w = tl.load(W + n[:, None] * STRIDE_W + ci[None, :], (n[:, None] < N) & (ci[None, :] < K), 0)
        acc = tl.dot(x.to(acc_type), tl.trans(w.to(acc_type)), acc, input_precision="ieee", out_dtype=acc_type)
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


class RowProduct(torch.autograd.Function):
    """rows @ weight.T for contiguous feature rows and a (possibly strided) kernel-offset weight."""

    @staticmethod
    def forward(ctx, rows, weight):
        ctx.save_for_backward(rows, weight)
        m, k = rows.shape
        n = weight.shape[0]
        out = rows.new_empty((m, n))
        if m and n:
            rows = rows.contiguous()
            if weight.stride(1) != 1:
                weight = weight.contiguous()
            with torch.cuda.device_of(rows):
                _row_product[(triton.cdiv(m, 32), triton.cdiv(n, 32))](
                    rows, weight, out, m, n, k, weight.stride(0), 32, 32, 16, num_warps=4, num_stages=1)
        return out

    @staticmethod
    def backward(ctx, grad):
        rows, weight = ctx.saved_tensors
        return (grad @ weight if ctx.needs_input_grad[0] else None,
                grad.T @ rows if ctx.needs_input_grad[1] else None)


@torch.no_grad()
def warm_row_products(device: torch.device | str) -> int:
    """Launch the shipped Hi3D sparse products on one tile each. Return the calibration call count."""
    if not torch.version.hip or torch.device(device).type != "cuda":
        return 0
    from sparc3d.ops.spconv_tuning import shapes

    calls = 0
    for cin, cout, dtype in shapes():
        rows = torch.ones((32, cin), device=device, dtype=dtype)
        # Runtime passes weight[:, offset, :] from the 27 offsets of its 3x3x3 convolution.
        weight = torch.empty_strided((cout, cin), (27 * cin, 1), device=device, dtype=dtype).fill_(1)
        RowProduct.apply(rows, weight)
        # On AMD, Triton asks ptr_range() (or the backing storage size) whether it can
        # use 32-bit buffer addressing. A center slice can belong to a >2 GiB level.
        # Compile and launch that variant using the same real tile and a conservative range.
        rows.ptr_range = lambda: 2**31
        RowProduct.apply(rows, weight)
        calls += 2
    return calls
