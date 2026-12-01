"""Fused fp16 kernels (Triton) for the transformer blocks' elementwise chains, behind ``sparc3d.nn.accel.FUSED``.

Written for Spellcast3D. A block runs a dozen elementwise PyTorch ops per sub-layer, each a full read and write of
the [tokens, 2112] features, many of them in float32: LayerNorm32's two casts, the adaLN modulation, and on q and k
the rotary embedding and the RMS norm. The kernels here do each chain in one read and one write:

    norm_modulate(x, eps, weight, bias, scale1, shift)   LayerNorm32(x) [* weight + bias] [* scale1 + shift]
    rope_rms_(qkv, phases, gamma_q, gamma_k, scale)      in place on the packed qkv [N, 3, H, 96]: q and k
                                                         rotated, then RMS-normalised and scaled
    gated_residual(x, h, gate)                           x + h * gate, the gate a row: the eager pair's two
                                                         fp16 roundings, so the same bits, in one read of each
    norm_modulate_quant(x, eps, ..., group)              norm_modulate's rows written as the int8 GEMMs' input
                                                         (int8 + one fp32 scale per row, or per `group` channels:
                                                         int8mm.quantize_rows' bits), the fp16 row never stored

Every value is rounded to fp16 where the eager chain rounds it (after LayerNorm32, after the modulation's product
and sum, after the rotation, after the RMS norm; by inline PTX, since Triton folds a plain round trip away), and the
rotation multiplies as PyTorch's complex product does, so only the two reductions (LayerNorm's mean and variance,
the norm of q / k) are summed in another order: a change of rounding, which the samplers amplify into a different
sample of the same quality - judged end to end before the switch is turned on. ``check`` runs every variant the blocks use once against the eager ops on a small table; a card
or a Triton that cannot run them turns the switch off with a warning.
"""

from __future__ import annotations

import torch

_kernels: dict | None = None
_state: dict = {"ok": None, "why": ""}
ROWS = 4            # LayerNorm rows per program
TOKENS = 32         # rope_rms tokens per program
FLAT_BLOCK = 2048   # elements per program of the flat elementwise kernels


def _build() -> dict:
    global _kernels
    if _kernels is not None:
        return _kernels
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    import torch

    if getattr(torch.version, "hip", None):
        # ROCm (Spellcast3D's AMD port): the same round trip in AMDGCN, round to nearest even as cvt.rn
        @triton.jit
        def r16(x):
            return tl.inline_asm_elementwise("v_cvt_f16_f32 $0, $1\n\tv_cvt_f32_f16 $0, $0", "=v,v", [x],
                                             dtype=tl.float32, is_pure=True, pack=1)
    else:
        @triton.jit
        def r16(x):
            # x rounded to fp16 and back, as the eager op stores it: inline PTX, since Triton folds a plain
            # .to(float16).to(float32) round trip away (measured: the products then match one rounding, not two)
            return tl.inline_asm_elementwise("{ .reg .b16 h; cvt.rn.f16.f32 h, $1; cvt.f32.f16 $0, h; }", "=f,f",
                                             [x], dtype=tl.float32, is_pure=True, pack=1)

    if getattr(torch.version, "hip", None):
        # ROCm: Triton's AMD libdevice has no rint; nearbyint is the same round-half-to-even (Spellcast3D's port)
        @triton.jit
        def rint(x):
            return libdevice.nearbyint(x)
    else:
        @triton.jit
        def rint(x):
            return libdevice.rint(x)

    @triton.jit
    def norm_mod_kernel(X, Y, W, B, S1, SH, n, C, stride_x, stride_y, eps,
                        AFFINE: tl.constexpr, MODULATE: tl.constexpr, BLOCK_C: tl.constexpr,
                        ROWS: tl.constexpr):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_C)
        cmask = cols < C
        if AFFINE:
            w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
            b = tl.load(B + cols, mask=cmask, other=0.0).to(tl.float32)
        if MODULATE:
            s1 = tl.load(S1 + cols, mask=cmask, other=0.0).to(tl.float32)
            sh = tl.load(SH + cols, mask=cmask, other=0.0).to(tl.float32)
        for r in range(ROWS):
            row = pid * ROWS + r
            if row < n:
                x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=cmask, other=0.0).to(tl.float32)
                mean = tl.sum(x, axis=0) / C
                xc = tl.where(cmask, x - mean, 0.0)
                var = tl.sum(xc * xc, axis=0) / C
                y = xc * tl.math.rsqrt(var + eps)
                if AFFINE:
                    y = y * w + b
                y = r16(y)
                if MODULATE:
                    y = r16(y * s1) + sh
                tl.store(Y + row.to(tl.int64) * stride_y + cols, y.to(tl.float16), mask=cmask)

    @triton.jit
    def norm_mod_quant_kernel(X, Q, S, W, B, S1, SH, n, C, stride_x, stride_q, stride_s, eps,
                              AFFINE: tl.constexpr, MODULATE: tl.constexpr, GROUP: tl.constexpr, NG: tl.constexpr,
                              BLOCK_C: tl.constexpr, ROWS: tl.constexpr):
        # norm_mod_kernel's rows, each quantised as int8mm's quantize_rows does from the fp16 row it would store:
        # q = rint(y * (127 / amax)) clamped, the scale amax / 127, per GROUP channels (NG groups)
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_C)
        cmask = cols < C
        if AFFINE:
            w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
            b = tl.load(B + cols, mask=cmask, other=0.0).to(tl.float32)
        if MODULATE:
            s1 = tl.load(S1 + cols, mask=cmask, other=0.0).to(tl.float32)
            sh = tl.load(SH + cols, mask=cmask, other=0.0).to(tl.float32)
        for r in range(ROWS):
            row = pid * ROWS + r
            if row < n:
                x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=cmask, other=0.0).to(tl.float32)
                mean = tl.sum(x, axis=0) / C
                xc = tl.where(cmask, x - mean, 0.0)
                var = tl.sum(xc * xc, axis=0) / C
                y = xc * tl.math.rsqrt(var + eps)
                if AFFINE:
                    y = y * w + b
                y = r16(y)
                if MODULATE:
                    y = r16(y * s1) + sh
                y = tl.where(cmask, r16(y), 0.0)
                # NG groups of GROUP channels (one group as wide as the block for a scale per row: the same
                # code, and with it the same bits as the separate kernels, which the row-wide reduction did not give)
                y2 = tl.reshape(y, (NG, GROUP))
                g = tl.arange(0, NG)
                gmask = g * GROUP < C
                amax = tl.maximum(tl.max(tl.abs(y2), axis=1), 1e-30)
                inv = tl.div_rn(tl.full([NG], 127.0, tl.float32), amax)
                q = tl.minimum(tl.maximum(rint(y2 * inv[:, None]), -127.0), 127.0)
                c2 = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
                tl.store(Q + row.to(tl.int64) * stride_q + c2, q.to(tl.int8), mask=c2 < C)
                tl.store(S + row.to(tl.int64) * stride_s + g, tl.div_rn(amax, tl.full([NG], 127.0, tl.float32)),
                         mask=gmask)

    @triton.jit
    def rope_rms_kernel(QKV, PH, GQ, GK, n, stride_n, stride_s, stride_h, scale, eps, TOKENS: tl.constexpr):
        # one head of q (axis 2 = 0) or k (1) for TOKENS tokens: the 96 channels loaded contiguously as 128 lanes,
        # split into the 48 (padded to 64) rotary pairs. The head runs fastest over the grid, so the 2 x H programs
        # of one token block read its phases while L2 still holds them (once from memory, not 2 x H times)
        hw = tl.program_id(0)
        pid = tl.program_id(1)
        h = hw // 2
        which = hw % 2
        t = pid * TOKENS + tl.arange(0, TOKENS)
        tmask = t < n
        cols = tl.arange(0, 128)
        m2 = tmask[:, None] & (cols < 96)[None, :]
        base = QKV + t[:, None].to(tl.int64) * stride_n + which * stride_s + h * stride_h + cols[None, :]
        x = tl.load(base, mask=m2, other=0.0).to(tl.float32)
        xe, xo = tl.split(tl.reshape(x, (TOKENS, 64, 2)))
        ph = tl.load(PH + t[:, None].to(tl.int64) * 96 + cols[None, :], mask=m2, other=0.0)
        c, s = tl.split(tl.reshape(ph, (TOKENS, 64, 2)))
        # c10::complex<float> a * b as nvcc contracts it: fma(a.re, b.re, -(a.im * b.im)), fma(a.re, b.im, a.im * b.re)
        re = tl.fma(xe, c, -(xo * s))
        im = tl.fma(xe, s, xo * c)
        re = r16(re)
        im = r16(im)
        nrm = tl.maximum(tl.sqrt_rn(tl.sum(re * re, axis=1) + tl.sum(im * im, axis=1)), eps)
        g = tl.load(tl.where(which == 0, GQ, GK) + h * 96 + cols, mask=cols < 96, other=0.0)
        ge, go = tl.split(tl.reshape(g, (64, 2)))
        ye = (tl.div_rn(re, nrm[:, None]) * ge[None, :]) * scale
        yo = (tl.div_rn(im, nrm[:, None]) * go[None, :]) * scale
        y = tl.reshape(tl.join(ye, yo), (TOKENS, 128))
        tl.store(base, y.to(tl.float16), mask=m2)

    @triton.jit
    def gated_residual_kernel(X, H, G, Y, numel, C, BLOCK: tl.constexpr):
        # y = x + r16(h * g) over the flat tables (every element once, no lane wasted on a row's padding): the
        # fp16 product rounded as the eager mul stores it, the sum rounded by the store
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(H + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + offs % C, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + offs, (x + r16(h * g)).to(tl.float16), mask=mask)

    _kernels = {"norm_mod": norm_mod_kernel, "norm_mod_quant": norm_mod_quant_kernel, "rope_rms": rope_rms_kernel,
                "gated_residual": gated_residual_kernel, "cdiv": triton.cdiv, "p2": triton.next_power_of_2}
    return _kernels


def norm_modulate(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None,
                  bias: torch.Tensor | None = None, scale1: torch.Tensor | None = None,
                  shift: torch.Tensor | None = None) -> torch.Tensor:
    """fp16 [N, C] -> fp16 [N, C]; ``scale1`` = (1 + scale) and ``shift`` as fp16 rows [C] (the values the eager
    broadcast uses), ``weight`` / ``bias`` float32 [C]."""
    k = _build()
    n, c = x.shape
    y = torch.empty_like(x)
    k["norm_mod"][(k["cdiv"](n, ROWS),)](
        x, y, weight if weight is not None else x, bias if bias is not None else x,
        scale1 if scale1 is not None else x, shift if shift is not None else x, n, c, x.stride(0), y.stride(0),
        float(eps), AFFINE=weight is not None, MODULATE=scale1 is not None, BLOCK_C=k["p2"](c), ROWS=ROWS,
        num_warps=8 if c > 2048 else 4)
    return y


def norm_modulate_quant(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None,
                        bias: torch.Tensor | None = None, scale1: torch.Tensor | None = None,
                        shift: torch.Tensor | None = None, group: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """norm_modulate's rows quantised for the int8 GEMMs: (int8 [N, C], fp32 scales [N] or [N, C // group]), the
    values int8mm.quantize_rows gives of the fp16 rows norm_modulate would store; ``group`` 0 = one scale per row,
    else a power of two dividing C."""
    k = _build()
    n, c = x.shape
    if group and (c % group or group & (group - 1)):
        raise ValueError(f"group {group} must be a power of two dividing C = {c}")
    q = torch.empty((n, c), dtype=torch.int8, device=x.device)
    s = torch.empty((n, c // group) if group else (n,), dtype=torch.float32, device=x.device)
    k["norm_mod_quant"][(k["cdiv"](n, ROWS),)](
        x, q, s, weight if weight is not None else x, bias if bias is not None else x,
        scale1 if scale1 is not None else x, shift if shift is not None else x, n, c, x.stride(0), q.stride(0),
        s.stride(0) if group else 1, float(eps), AFFINE=weight is not None, MODULATE=scale1 is not None,
        GROUP=group or k["p2"](c), NG=k["p2"](c // group) if group else 1, BLOCK_C=k["p2"](c), ROWS=ROWS,
        num_warps=8 if c > 2048 else 4)
    return q, s


def rope_rms_(qkv: torch.Tensor, phases: torch.Tensor, gamma_q: torch.Tensor, gamma_k: torch.Tensor,
              scale: float, eps: float = 1e-12) -> torch.Tensor:
    """In place: qkv fp16 [N, 3, H, 96] (contiguous), phases complex64 [N, 48], gammas float32 [H, 96]."""
    k = _build()
    n, _, heads, _ = qkv.shape
    ph = torch.view_as_real(phases.reshape(n, 48)).reshape(n, 96)
    k["rope_rms"][(heads * 2, k["cdiv"](n, TOKENS))](
        qkv, ph, gamma_q, gamma_k, n, qkv.stride(0), qkv.stride(1), qkv.stride(2), float(scale), float(eps),
        TOKENS=TOKENS, num_warps=4)
    return qkv


def gated_residual(x: torch.Tensor, h: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """fp16 [N, C] x + h * gate with ``gate`` an fp16 row [C] (x and h contiguous): the values of ``x + (h * gate)``
    on fp16 tensors (two roundings), one kernel instead of two."""
    k = _build()
    n, c = x.shape
    y = torch.empty_like(x)
    k["gated_residual"][(k["cdiv"](n * c, FLAT_BLOCK),)](x, h, gate, y, n * c, c, BLOCK=FLAT_BLOCK, num_warps=4)
    return y


def usable(x: torch.Tensor) -> bool:
    """Whether the fused kernels take this call (fp16 on the card, no autograd, the check passed)."""
    if not (x.is_cuda and x.dtype == torch.float16 and not torch.is_grad_enabled()):
        return False
    if _state["ok"] is None:
        _state["ok"], _state["why"] = check(x.device)
        if not _state["ok"]:
            print(f"[FUSED] the fused kernels are off on this card: {_state['why']}", flush=True)
    return bool(_state["ok"])


def check(device: torch.device) -> tuple[bool, str]:
    """Every kernel variant the blocks run, once on a random table against the eager ops: within two fp16
    rounding steps of them (``_close``), the gated residual bit for bit. norm_modulate without the affine and with
    the modulation (norm1, norm3), with the affine and without the modulation (norm2); rope_rms_ with q's and k's
    own gains."""
    try:
        import torch.nn.functional as F

        g = torch.Generator(device=device).manual_seed(0)
        x = torch.randn((37, 2112), device=device, dtype=torch.float16, generator=g)
        s1 = (1 + 0.1 * torch.randn((2112,), device=device, generator=g)).half()
        sh = (0.1 * torch.randn((2112,), device=device, generator=g)).half()
        w = 1 + 0.1 * torch.randn((2112,), device=device, generator=g)
        b = 0.1 * torch.randn((2112,), device=device, generator=g)
        scaled = F.layer_norm(x.float(), (2112,), eps=1e-6).half() * s1
        want = scaled + sh
        got = norm_modulate(x, 1e-6, scale1=s1, shift=sh)
        # steps of the larger addend: where scaled + shift cancels, one rounding step of the norm (a sum in another
        # order: Triton's tree vs the eager kernel's) is many steps of the tiny result (ROCm, gfx1201: 1 element
        # in 78,144 at 16 steps). Spellcast3D's ROCm port.
        if not _close(got, want, scaled.float().abs().maximum(sh.float().abs())):
            return False, "norm_modulate (modulated) differs from the eager ops by more than two rounding steps"
        want = F.layer_norm(x.float(), (2112,), w, b, eps=1e-6).half()
        got = norm_modulate(x, 1e-6, weight=w, bias=b)
        if not _close(got, want):
            return False, "norm_modulate (affine) differs from the eager ops by more than two rounding steps"
        for group, kw in ((0, dict(scale1=s1, shift=sh)), (64, dict(scale1=s1, shift=sh)), (0, dict(weight=w, bias=b))):
            if not _same_quant(norm_modulate_quant(x, 1e-6, group=group, **kw), norm_modulate(x, 1e-6, **kw), group):
                return False, f"norm_modulate_quant (group {group}) differs from norm_modulate then quantize_rows"
        qkv = torch.randn((37, 3, 2, 96), device=device, dtype=torch.float16, generator=g)
        ang = torch.rand((37, 48), device=device, generator=g) * 6.28
        phases = torch.polar(torch.ones_like(ang), ang)
        gam_q = 1 + 0.1 * torch.randn((2, 96), device=device, generator=g)
        gam_k = 1 + 0.1 * torch.randn((2, 96), device=device, generator=g)
        q, k, v = qkv.unbind(1)
        rot = []
        for t in (q, k):
            c = torch.view_as_complex(t.float().reshape(37, 2, 48, 2)) * phases[:, None]
            rot.append(torch.view_as_real(c).reshape(37, 2, 96).half())
        want_q = (F.normalize(rot[0].float(), dim=-1) * gam_q * 96 ** 0.5).half()
        want_k = (F.normalize(rot[1].float(), dim=-1) * gam_k * 96 ** 0.5).half()
        got = rope_rms_(qkv.clone(), phases, gam_q, gam_k, 96 ** 0.5)
        if not (_close(got[:, 0], want_q) and _close(got[:, 1], want_k) and torch.equal(got[:, 2], v)):
            return False, "rope_rms_ differs from the eager ops by more than two rounding steps"
        h = torch.randn((37, 2112), device=device, dtype=torch.float16, generator=g)
        gate = torch.randn((2112,), device=device, dtype=torch.float16, generator=g)
        if not torch.equal(gated_residual(x, h, gate), x + h * gate):
            return False, "gated_residual differs from the eager ops"
        torch.cuda.synchronize(device)
    except Exception as exc:  # noqa: BLE001 - whatever Triton or the card raise: the eager ops serve
        return False, f"{type(exc).__name__}: {str(exc)[:300]}"
    return True, ""


def _same_quant(got: tuple[torch.Tensor, torch.Tensor], row16: torch.Tensor, group: int) -> bool:
    """``got`` (int8, scales) equals int8mm.quantize_rows' answer on the fp16 rows bit for bit (as its torch
    reference: one IEEE division for 127 / amax, round half to even)."""
    n, c = row16.shape
    y = row16.float().reshape(n, c // group, group) if group else row16.float()
    amax = y.abs().amax(dim=-1).clamp_min(1e-30)
    inv = torch.div(torch.full_like(amax, 127.0), amax)
    q = torch.round(y * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(n, c)
    s = torch.div(amax, torch.full_like(amax, 127.0))
    return torch.equal(got[0], q) and torch.equal(got[1], s)


def _close(got: torch.Tensor, want: torch.Tensor, magnitude: torch.Tensor | None = None) -> bool:
    """Within two fp16 rounding steps of the eager value everywhere; steps of ``magnitude`` where it is given (a
    sum's larger addend: the rounding a sum can show), else of the value itself."""
    w = want.float()
    m = w.abs() if magnitude is None else torch.maximum(w.abs(), magnitude)
    step = torch.where(m == 0, torch.full_like(w, 2.0 ** -24), (m.log2().floor() - 10).exp2())
    return bool(((got.float() - w).abs() <= 2 * step + 1e-6).all())
