"""Int8 Q.K^T, fp16 P.V attention for head size 96 (Triton), for ``sparc3d.nn.accel.self_attention`` and
``accel.cross_attention``.

Written for Spellcast3D. The transformer's self-attention over all tokens of a prop is the largest part of a
sampling step at the finer passes, and flash-attn already runs it at the card's fp16 tensor peak (fp32
accumulation); the blocks' cross-attention to the picture's 2917 context rows is a tenth of that and runs the same
kernel (the queries are the tokens, the keys the context; k and v may have another row count than q). This kernel follows SageAttention's recipe at the transformer's own head size, 96, without padding
it to 128 (SageAttention's kernels take 64 or 128): q and k quantised to int8 with one scale per token and head
(k's mean over the tokens subtracted first, which leaves every softmax row unchanged; q carrying the softmax scale
and log2(e)), the logits from int8 tensor-core products summed exactly in int32, the softmax in exp2, P rounded to
fp16 and multiplied by fp16 v. CUDA sums each 64-key block in fp16 and adds it to an fp32 accumulator
("fp16+fp32", as in SageAttention's sm_8x kernel). On gfx1201 the 32-key blocks accumulate in fp32
(``pv_f16=False``). The 96 channels run as a 64- and a
32-wide piece (Triton's tiles are powers of two). A block's fp16 sum overflows only past |v| ~ 1000; the knight's
passes 1 and 3 peak at |v| 61 and 43 (17x and 24x below), their block sums at 281 and 233 (230x below fp16's max).
The full key blocks run without masks (the block past the end alone is masked) and q's scale is folded into the
softmax's max and exp2 argument instead of multiplying every logit: 3-9 % off a call, the answer within one fp16
ulp of the straight form's.

It changes the numbers (the int8 logits, the fp16 partial sums): a different rounding, judged end to end against
the samplers' rounding-only control before an engine turns it on. Targets CUDA sm_80+ and HIP gfx1201 with Triton
installed. ``install`` runs ``self_check`` first and leaves the hook unset when it fails.

    install(pv_f16=DEFAULT_PV_F16, device=None) -> bool    the hooks set (True) or not (False, the reason in ``state()``)
    attention(q, k, v, pv_f16=DEFAULT_PV_F16)     q [N, H, 96], k and v [L, H, 96] (or with a leading 1; the last
                                                  dimension contiguous): softmax(q k^T / sqrt(96)) v
"""

from __future__ import annotations

import warnings

import torch

from ... import accel

HEAD_DIM = 96
MIN_TOKENS = 64
LOG2E = 1.4426950408889634
if torch.version.hip:
    # gfx1201: fastest relative to interleaved SDPA at 11,918 and 26,086 queries, for self and cross attention.
    BLOCK_M, BLOCK_N, WARPS, STAGES = 64, 32, 4, 1
    DEFAULT_PV_F16 = False
else:
    BLOCK_M, BLOCK_N, WARPS, STAGES = 128, 64, 4, 3   # fastest on RTX 3060 (1.8x flash-attn)
    DEFAULT_PV_F16 = True
QUANT_ROWS = 64

_kernels: dict | None = None
_state: dict = {"ok": None, "why": ""}


def _build() -> dict:
    global _kernels
    if _kernels is not None:
        return _kernels
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    if torch.version.hip:
        @triton.jit
        def rint(x):
            return libdevice.nearbyint(x)
    else:
        @triton.jit
        def rint(x):
            return libdevice.rint(x)

    @triton.jit
    def quant_kernel(X, Q, S, M, n_rows, stride_xn, stride_xh, mult,
                     SUB_MEAN: tl.constexpr, BLOCK_R: tl.constexpr):
        # one head's rows: (x * mult [- mean]) -> int8 [H, N, 96] + one fp32 scale per token
        pid = tl.program_id(0)
        h = tl.program_id(1)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < n_rows
        ca = tl.arange(0, 64)
        cb = 64 + tl.arange(0, 32)
        base = X + rows[:, None].to(tl.int64) * stride_xn + h * stride_xh
        xa = tl.load(base + ca[None, :], mask=rmask[:, None], other=0.0).to(tl.float32) * mult
        xb = tl.load(base + cb[None, :], mask=rmask[:, None], other=0.0).to(tl.float32) * mult
        if SUB_MEAN:
            xa = xa - tl.load(M + h * 96 + ca)[None, :]
            xb = xb - tl.load(M + h * 96 + cb)[None, :]
        amax = tl.maximum(tl.maximum(tl.max(tl.abs(xa), axis=1), tl.max(tl.abs(xb), axis=1)), 1e-30)
        inv = 127.0 / amax
        qa = rint(xa * inv[:, None])
        qb = rint(xb * inv[:, None])
        obase = Q + (h.to(tl.int64) * n_rows + rows[:, None]) * 96
        tl.store(obase + ca[None, :], qa.to(tl.int8), mask=rmask[:, None])
        tl.store(obase + cb[None, :], qb.to(tl.int8), mask=rmask[:, None])
        tl.store(S + h.to(tl.int64) * n_rows + rows, amax / 127.0, mask=rmask)

    @triton.jit
    def key_block(qa, qb, qs, m_i, l_i, acc_a, acc_b, K8, KS, V, h, nk, start, offs_n, ca, cb, stride_vn, stride_vh,
                  MASK: tl.constexpr, PV_F16: tl.constexpr):
        # one block of keys for the program's query rows: the int8 logits, the running softmax, P.V. MASK only for
        # the last block, where the keys run past nk; the full blocks load and compute without masks.
        kn = start + offs_n
        nmask = kn < nk
        kbase = K8 + (h * nk + kn[None, :]) * 96
        vbase = V + kn[:, None].to(tl.int64) * stride_vn + h * stride_vh
        if MASK:
            ka = tl.load(kbase + ca[:, None], mask=nmask[None, :], other=0)
            kb = tl.load(kbase + cb[:, None], mask=nmask[None, :], other=0)
            ks = tl.load(KS + h * nk + kn, mask=nmask, other=0.0)
            va = tl.load(vbase + ca[None, :], mask=nmask[:, None], other=0.0)
            vb = tl.load(vbase + cb[None, :], mask=nmask[:, None], other=0.0)
        else:
            ka = tl.load(kbase + ca[:, None])
            kb = tl.load(kbase + cb[:, None])
            ks = tl.load(KS + h * nk + kn)
            va = tl.load(vbase + ca[None, :])
            vb = tl.load(vbase + cb[None, :])
        s = tl.dot(qa, ka, out_dtype=tl.int32)
        s = tl.dot(qb, kb, s, out_dtype=tl.int32)
        # the logits with k's scale only; q's (one per row, positive) is folded into the max and exp2's argument
        t = s.to(tl.float32) * ks[None, :]
        if MASK:
            t = tl.where(nmask[None, :], t, float("-inf"))
        m_new = tl.maximum(m_i, qs * tl.max(t, 1))
        p = tl.math.exp2(t * qs[:, None] - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        p16 = p.to(tl.float16)
        if PV_F16:
            acc_a = acc_a * alpha[:, None] + tl.dot(p16, va, out_dtype=tl.float16).to(tl.float32)
            acc_b = acc_b * alpha[:, None] + tl.dot(p16, vb, out_dtype=tl.float16).to(tl.float32)
        else:
            acc_a = tl.dot(p16, va, acc_a * alpha[:, None])
            acc_b = tl.dot(p16, vb, acc_b * alpha[:, None])
        return m_new, l_i, acc_a, acc_b

    @triton.jit
    def attn_kernel(Q8, K8, QS, KS, V, O, nq, nk, stride_vn, stride_vh, stride_on, stride_oh,
                    PV_F16: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        # nq query rows attend to nk key rows (nq == nk for self-attention)
        pid_m = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        ca = tl.arange(0, 64)
        cb = 64 + tl.arange(0, 32)
        mmask = offs_m < nq
        qbase = Q8 + (h * nq + offs_m[:, None]) * 96
        qa = tl.load(qbase + ca[None, :], mask=mmask[:, None], other=0)
        qb = tl.load(qbase + cb[None, :], mask=mmask[:, None], other=0)
        qs = tl.load(QS + h * nq + offs_m, mask=mmask, other=0.0)
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_a = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
        acc_b = tl.zeros([BLOCK_M, 32], dtype=tl.float32)
        full = (nk // BLOCK_N) * BLOCK_N
        for start in range(0, full, BLOCK_N):
            m_i, l_i, acc_a, acc_b = key_block(qa, qb, qs, m_i, l_i, acc_a, acc_b, K8, KS, V, h, nk, start, offs_n,
                                               ca, cb, stride_vn, stride_vh, False, PV_F16)
        for start in range(full, nk, BLOCK_N):
            m_i, l_i, acc_a, acc_b = key_block(qa, qb, qs, m_i, l_i, acc_a, acc_b, K8, KS, V, h, nk, start, offs_n,
                                               ca, cb, stride_vn, stride_vh, True, PV_F16)
        acc_a = acc_a / l_i[:, None]
        acc_b = acc_b / l_i[:, None]
        obase = O + offs_m[:, None].to(tl.int64) * stride_on + h * stride_oh
        tl.store(obase + ca[None, :], acc_a.to(O.dtype.element_ty), mask=mmask[:, None])
        tl.store(obase + cb[None, :], acc_b.to(O.dtype.element_ty), mask=mmask[:, None])

    _kernels = {"quant": quant_kernel, "attn": attn_kernel, "cdiv": triton.cdiv}
    return _kernels


def _quantize(x: torch.Tensor, mult: float = 1.0, mean: torch.Tensor | None = None):
    k = _build()
    n, heads, _ = x.shape
    q = torch.empty((heads, n, HEAD_DIM), dtype=torch.int8, device=x.device)
    s = torch.empty((heads, n), dtype=torch.float32, device=x.device)
    k["quant"][(k["cdiv"](n, QUANT_ROWS), heads)](
        x, q, s, mean if mean is not None else s, n, x.stride(0), x.stride(1), float(mult),
        SUB_MEAN=mean is not None, BLOCK_R=QUANT_ROWS, num_warps=4)
    return q, s


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pv_f16: bool = DEFAULT_PV_F16) -> torch.Tensor:
    """softmax(q k^T / sqrt(96)) v over one sequence; q fp16 [N, H, 96], k and v [L, H, 96] (each with a leading 1
    allowed), the last dimension contiguous; the answer in q's shape and dtype."""
    batched = q.dim() == 4
    if batched:
        q, k, v = q[0], k[0], v[0]
    n, heads, d = q.shape
    keys = k.shape[0]
    kern = _build()
    km = k.mean(dim=0, dtype=torch.float32)        # summed in float32 inside the kernel, no float32 copy of k
    q8, qs = _quantize(q, mult=d ** -0.5 * LOG2E)
    k8, ks = _quantize(k, mean=km)
    o = torch.empty((n, heads, d), dtype=q.dtype, device=q.device)
    kern["attn"][(kern["cdiv"](n, BLOCK_M), heads)](
        q8, k8, qs, ks, v, o, n, keys, v.stride(0), v.stride(1), o.stride(0), o.stride(1),
        PV_F16=pv_f16, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=WARPS, num_stages=STAGES)
    return o[None] if batched else o


def _rows_fit(x: torch.Tensor, least: int) -> bool:
    return x.is_cuda and x.dtype == torch.float16 and x.shape[-1] == HEAD_DIM and x.shape[-3] >= least \
        and x.stride(-1) == 1


def usable(q: torch.Tensor, k: torch.Tensor | None = None) -> bool:
    """Whether ``attention`` takes this call (the self-check passed once on this process's card); ``k`` the keys
    when they are not the queries (cross-attention: any row count)."""
    return (
        _rows_fit(q, MIN_TOKENS)
        and (k is None or _rows_fit(k, 1))
        and not torch.is_grad_enabled()
        and bool(_state["ok"])
    )


def self_check(device: torch.device) -> tuple[bool, str]:
    """The kernels once on a random table (1000 tokens: a masked last block; v strided as in the packed qkv),
    against fp32 attention: finite, and within 3 % relative L2 (they measure well under 1 %)."""
    try:
        if torch.version.hip:
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            if arch != "gfx1201":
                return False, f"Hi3D's HIP int8 attention targets gfx1201, found {arch}"
        else:
            major, minor = torch.cuda.get_device_capability(device)
            if (major, minor) < (8, 0):
                return False, f"sm_{major}{minor}: Triton's int8 tensor-core products need sm_80"
        g = torch.Generator(device=device).manual_seed(0)
        qkv = torch.randn((1000, 3, 4, HEAD_DIM), device=device, dtype=torch.float16, generator=g)
        q, k, v = qkv.unbind(1)
        want = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1), k.float().transpose(0, 1), v.float().transpose(0, 1)).transpose(0, 1)
        for pv_f16 in (True, False):
            got = attention(q, k, v, pv_f16=pv_f16).float()
            torch.cuda.synchronize(device)
            rel = float((got - want).norm() / want.norm())
            if not bool(torch.isfinite(got).all()) or not rel <= 0.03:
                return False, f"answer {rel:.3g} from fp32 attention (pv_f16={pv_f16})"
        kv = torch.randn((300, 2, 4, HEAD_DIM), device=device, dtype=torch.float16, generator=g)
        kc, vc = kv.unbind(1)                       # the packed context's views, as the blocks hand them over
        want = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1), kc.float().transpose(0, 1), vc.float().transpose(0, 1)).transpose(0, 1)
        got = attention(q, kc, vc).float()
        torch.cuda.synchronize(device)
        rel = float((got - want).norm() / want.norm())
        if not bool(torch.isfinite(got).all()) or not rel <= 0.03:
            return False, f"cross-attention answer {rel:.3g} from fp32 attention"
    except Exception as exc:  # noqa: BLE001 - whatever Triton or the card raise: the hook stays unset
        return False, f"{type(exc).__name__}: {str(exc)[:300]}"
    return True, ""


def state() -> dict:
    """{"ok": None (not tried) / True / False, "why": the reason it is off}."""
    return dict(_state)


def install(pv_f16: bool = DEFAULT_PV_F16, device: torch.device | None = None) -> bool:
    """Set ``accel.self_attention`` and ``accel.cross_attention`` to this kernel after ``self_check`` on ``device``
    (default: the current card); calls it cannot take (``usable``) decline, and the transformer keeps flash-attn /
    SDPA for them. A call whose kernel fails (anything but the card's out-of-memory or CUDA errors, which
    propagate) uninstalls both hooks with a warning and declines."""
    if _state["ok"] is None:
        dev = device or torch.device("cuda", torch.cuda.current_device())
        _state["ok"], _state["why"] = self_check(dev)
    if not _state["ok"]:
        return False

    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        if not usable(q, None if k is q else k):
            return None
        try:
            return attention(q, k, v, pv_f16=pv_f16)
        except Exception as exc:
            if _card_failure(exc):
                raise
            # the kernel's own failure (a Triton compile or launch limit on a new shape): off for good
            _state["ok"], _state["why"] = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            uninstall()
            warnings.warn(f"the int8 attention failed and is off from now on (flash-attn / SDPA run): "
                          f"{_state['why']}", RuntimeWarning, stacklevel=2)
            return None

    accel.self_attention = run
    accel.cross_attention = run
    return True


def _card_failure(exc: BaseException) -> bool:
    """Whether ``exc`` comes from the card (out of memory, a CUDA error) rather than from the kernel itself."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if accelerator_error is not None and isinstance(exc, accelerator_error):
        return True
    text = str(exc)
    return "CUDA error" in text or "[CUDA]" in text or "out of memory" in text.lower()


def uninstall() -> None:
    """Back to flash-attn / SDPA."""
    accel.self_attention = None
    accel.cross_attention = None
