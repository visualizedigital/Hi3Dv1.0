"""CPU regressions for the streamed convolution and vendor selection."""

import os
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sparc3d.models.autoencoders import streamed
from sparc3d.nn import fused
from sparc3d.nn.sparse.attention import backend as attention
from sparc3d.ops import sparse_backend as sparse


def native_pairs(coords):
    """spconv native pair convention, from coordinate tuples independently of the HIP neighbour table."""
    locations = {tuple(row): i for i, row in enumerate(coords.tolist())}
    pairs = torch.zeros((2, 27, len(coords)), dtype=torch.int32)
    counts = torch.zeros(27, dtype=torch.int32)
    for k, (dx, dy, dz) in enumerate(product((-1, 0, 1), repeat=3)):
        for (x, y, z), target in locations.items():
            source = locations.get((x + dx, y + dy, z + dz))
            if source is not None:
                pairs[:, k, counts[k]] = torch.tensor([source, target])
                counts[k] += 1
    return None, pairs, counts


class GemmHeights(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default:
            self.rows.add(len(args[0]))
        return func(*args, **(kwargs or {}))


class StreamedConvolution(unittest.TestCase):
    @torch.no_grad()
    def test_cancellation_with_a_halo_below_the_whole_level_threshold(self):
        coords = torch.tensor(list(product(range(6), [1], range(3))), dtype=torch.int32)
        level = streamed.Level.build(coords, 6)
        feats = torch.ones((level.n, 1), dtype=torch.float32)
        limit = feats.numel() * feats.element_size()
        conv = sparse.FlexSubMConv3d(1, 1, bias=False)
        weights = conv.weight.view(-1)
        weights.zero_()
        big = 2 ** 26
        weights[4], weights[12], weights[13], weights[22] = 1, -big, big, 1
        # At an interior point the old ascending-offset reduction returns exactly 1.
        ascending = feats.new_zeros(())
        for weight in weights:
            ascending += weight
        self.assertEqual(ascending.item(), 1)

        indices = torch.cat([coords.new_zeros((level.n, 1)), coords], dim=1)
        tensor = sparse.FlexSparseTensor(feats, indices, [6] * 3, 1)
        pt = ModuleType("spconv.pytorch")
        pt.ops = SimpleNamespace(get_indice_pairs=lambda *args: native_pairs(coords))
        pt.ConvAlgo = SimpleNamespace(Native="native")
        with patch.dict(sys.modules, {"spconv.pytorch": pt}), patch.object(sparse, "_spconv", return_value=pt), \
                patch.object(streamed, "LARGE_MIN_GEMM_ROWS", 4):
            reference = streamed.large_conv(conv, tensor)
        self.assertEqual(reference[7].item(), 0)

        with patch.object(sparse, "_SPCONV_INT32_BYTE_LIMIT", limit), patch.object(sparse, "_BACKEND", "flex_gemm"), \
                patch.object(conv, "CHUNK_ROWS", 4), patch.object(conv, "_flex", side_effect=AssertionError):
            large = streamed.conv_takes_large_path(conv, level.n, feats.dtype)
            self.assertTrue(large)
            for max_rows, count in [(level.n, 1), (12, 2)]:
                pieces = streamed.plan_pieces(level, max_rows)
                self.assertEqual(len(pieces), count)
                outputs = []
                with GemmHeights() as gemms:
                    for piece in pieces:
                        window, (first, last), at = streamed.piece_rows(level, piece)
                        x = streamed.take(feats, window)
                        if count == 2:
                            self.assertLess(len(x) * x.element_size(), limit)
                            self.assertGreater(len(x), last - first)
                        out = streamed.sparse_conv(conv, x, streamed.take(coords, window), 6, large)
                        outputs.append(out[at:at + last - first])
                self.assertEqual(gemms.rows, {4})
                self.assertTrue(torch.equal(torch.cat(outputs), reference))
            self.assertTrue(torch.equal(conv(tensor).features, reference))

    @torch.no_grad()
    def test_pair_direction_bias_and_dtype(self):
        gen = torch.Generator().manual_seed(17)
        coords = torch.cartesian_prod(torch.arange(3), torch.arange(4), torch.arange(5)).int()
        coords = coords[torch.randperm(len(coords), generator=gen)[:37]]
        x, y, z = coords.long().T
        feats = torch.randint(-3, 4, (37, 2), generator=gen).half()
        conv = sparse.FlexSubMConv3d(2, 3)
        conv.weight.copy_(torch.randint(-5, 6, conv.weight.shape, generator=gen))
        conv.bias.copy_(torch.tensor([3, -7, 11]))
        dense = torch.zeros(1, 2, 3, 4, 5)
        dense[0, :, x, y, z] = feats.float().T
        ref = torch.nn.functional.conv3d(dense, conv.weight.permute(0, 4, 1, 2, 3), conv.bias, padding=1)
        with patch.object(sparse, "_BACKEND", "flex_gemm"), patch.object(conv, "CHUNK_ROWS", 8):
            out = streamed.sparse_conv(conv, feats, coords, 5, large=True)
        self.assertEqual(out.dtype, feats.dtype)
        self.assertTrue(torch.equal(out, ref[0, :, x, y, z].T.half()))


class HipRowProduct(unittest.TestCase):
    def setUp(self):
        from triton.runtime.interpreter import InterpretedFunction
        from sparc3d.ops.triton import row_product

        # Execute the actual tile program with CPU tensors, including its masked loads and stores.
        kernel = row_product._row_product
        interpreter = kernel if isinstance(kernel, InterpretedFunction) else InterpretedFunction(kernel.fn)
        patcher = patch.object(row_product, "_row_product", interpreter)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.multiply = row_product.RowProduct.apply

    def test_same_row_in_different_slots_chunks_and_masked_tail(self):
        gen = torch.Generator().manual_seed(42)
        # Slots 6408 and 8050 in the RX witness land in lanes 8 and 18 of a 32-row tile.
        x = torch.randn(89, 37, generator=gen)
        x[50] = x[8]
        w = torch.randn(41, 27, 37, generator=gen)[:, 13, :]
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                rows = x.to(dtype)
                weight = w if dtype == w.dtype else w.to(dtype)
                y = self.multiply(rows, weight)
                together = torch.cat([self.multiply(piece, weight) for piece in rows.split([9, 39, 1, 40])])
                self.assertTrue(torch.equal(y.view(torch.uint8), together.view(torch.uint8)))
                self.assertTrue(torch.equal(y[8].view(torch.uint8), y[50].view(torch.uint8)))
                ref = rows.double() @ weight.double().T
                scale = rows.double().abs() @ weight.double().abs().T
                accum = torch.float64 if dtype == torch.float64 else torch.float32
                bound = 37 * torch.finfo(accum).eps * scale + torch.finfo(dtype).eps * ref.abs()
                self.assertTrue(torch.all((y.double() - ref).abs() <= bound))

    def test_noncontiguous_operands_and_gradients(self):
        gen = torch.Generator().manual_seed(6)
        x = torch.randn(11, 23, dtype=torch.float64, generator=gen).T.requires_grad_()
        w = torch.randn(11, 7, dtype=torch.float64, generator=gen).T.requires_grad_()
        grad = torch.randn(23, 7, dtype=torch.float64, generator=gen)
        y = self.multiply(x, w)
        torch.testing.assert_close(y, x @ w.T)
        dx, dw = torch.autograd.grad(y, (x, w), grad)
        torch.testing.assert_close(dx, grad @ w)
        torch.testing.assert_close(dw, grad.T @ x)


class ChildProjection(unittest.TestCase):
    def test_projection_uses_same_gemm_rows_for_whole_level_halos_and_strips(self):
        coords = torch.tensor([p for p in product(range(6), range(6), (0, 2)) if sum(p) % 3], dtype=torch.int32)
        parent = streamed.Level.build(coords, 6)
        offsets = torch.tensor(list(product(range(2), repeat=3)), dtype=torch.int32)
        children = (2 * coords[:, None, :] + offsets).reshape(-1, 3)
        order = torch.argsort(streamed.lattice_key(children, 12))
        src = order[order % 5 != 0]  # occupancy prunes some children
        level = streamed.Level.build(children[src], 12)
        device = torch.device("cpu")
        store = streamed.Store(torch.arange(parent.n).view(-1, 1), streamed.Streams(device), device)

        def project(rows):
            # The first channel identifies every child. The second makes both GEMM
            # height and the parent's position observable without a vendor BLAS.
            ids = rows * 8 + torch.arange(8)
            position = len(rows) * 100 + torch.arange(len(rows))[:, None]
            return torch.stack((ids, position.expand_as(ids)), dim=-1).view(len(rows), 16)

        whole = (0, 12, 0, 12)
        boxes = [(0, 7, -1, 13), (5, 12, 0, 12), (3, 10, 3, 9), (7, 9, 9, 11), (2, 2, 0, 12)]
        tall = streamed.tall
        for max_parents in (21, 5):  # multi-layer tiles and a dense layer split along y
            with self.subTest(max_parents=max_parents), patch.object(streamed, "PROJ_CHUNK_BYTES", 32 * max_parents), \
                    patch.object(streamed, "tall", lambda fn, rows: tall(fn, rows, min_rows=4)):
                with patch.object(torch.version, "hip", None):
                    local = streamed.ChildSource(parent, store, src, project, 2)
                with patch.object(torch.version, "hip", "7.13"):
                    fixed = streamed.ChildSource(parent, store, src, project, 2)
                reference = local.get(local.fetch(level, whole))
                self.assertTrue(torch.equal(reference[:, 0], src))
                self.assertTrue(torch.equal(fixed.get(fixed.fetch(level, whole)), reference))
                old_differs = False
                for box in boxes:
                    want = streamed.take(reference, level.ranges(box))
                    self.assertTrue(torch.equal(fixed.get(fixed.fetch(level, box)), want))
                    old_differs |= not torch.equal(local.get(local.fetch(level, box)), want)
                self.assertTrue(old_differs)


class VendorSelection(unittest.TestCase):
    def test_importable_spconv_and_flash(self):
        spconv, pt, flash = (ModuleType(n) for n in ("spconv", "spconv.pytorch", "flash_attn"))
        spconv.pytorch = pt
        packages = {p.__name__: p for p in (spconv, pt, flash)}
        cases = [
            ("7.13", (12, 0), "", "flex_gemm", None),
            ("7.13", (12, 0), "spconv", "flex_gemm", None),
            (None, (8, 0), "", "spconv", flash),
            (None, (7, 5), "", "spconv", None),
            (None, (8, 0), "flex_gemm", "flex_gemm", flash),
        ]
        self.addCleanup(attention._flash_on.cache_clear)
        for hip, capability, wanted, backend, module in cases:
            attention._flash_on.cache_clear()
            with self.subTest(hip=hip, capability=capability, override=wanted), patch.dict(sys.modules, packages), \
                    patch.dict(os.environ, SPARC3D_SPARSE_BACKEND=wanted), patch.object(torch.version, "hip", hip), \
                    patch.object(torch.cuda, "get_device_capability", return_value=capability) as cap, \
                    patch.object(sparse, "_BACKEND", None):
                self.assertEqual(sparse.backend(), backend)
                self.assertIs(attention.flash_attn_for(torch.device("cuda:0")), module)
                if hip:
                    cap.assert_not_called()

    def test_modulated_rounding_at_cancellation(self):
        scaled = torch.tensor([1], dtype=torch.float16)
        shift = torch.tensor([-1 + 2 ** -10], dtype=torch.float16)
        want = scaled + shift
        got = want + 2 ** -10  # one rounding step at the larger addend
        self.assertFalse(fused._close(got, want))
        for hip in (None, "7.13"):
            with self.subTest(hip=hip), patch.object(torch.version, "hip", hip):
                self.assertEqual(fused._close_modulated(got, scaled, shift), bool(hip))
                self.assertTrue(fused._close_modulated(want, scaled, shift))
                self.assertFalse(fused._close_modulated(want + 2 ** -8, scaled, shift))


if __name__ == "__main__":
    unittest.main()
