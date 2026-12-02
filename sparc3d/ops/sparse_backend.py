"""Sparse-convolution primitives built on spconv.

Modified for Spellcast3D: a tensor's grid, batch size and index pairs kept for reuse over the same coordinates
(``geometry_of``, ``sparse_tensor_from``, ``keep_index_pairs``).
"""

from __future__ import annotations

from itertools import islice, product
from math import prod
from typing import Any, Optional, Tuple

import torch
from torch import nn

_SPARSE_CONV_FLAG = "_sparc3d_sparse_conv"
"""Instance attribute marking a module that consumes and returns a sparse tensor."""

_SPCONV_INT32_BYTE_LIMIT = 2**31 - 1
"""Largest input matrix spconv's implicit-GEMM indexing can address."""

_spconv_conv_class: Optional[type] = None

_BACKEND: Optional[str] = None


def backend() -> str:
    """Use flex_gemm on HIP. Else respect the override or prefer an importable spconv."""
    global _BACKEND
    if _BACKEND is None:
        import os

        wanted = os.environ.get("SPARC3D_SPARSE_BACKEND", "").strip().lower()
        if torch.version.hip:
            _BACKEND = "flex_gemm"
        elif wanted in ("spconv", "flex_gemm"):
            _BACKEND = wanted
        else:
            try:
                import spconv.pytorch  # noqa: F401

                _BACKEND = "spconv"
            except Exception:  # noqa: BLE001 - absent, or a CUDA build that does not load
                _BACKEND = "flex_gemm"
        print(f"[SPARC3D] sparse convolutions: {_BACKEND}", flush=True)
    return _BACKEND


def _spconv():
    """Import spconv's PyTorch namespace, with an actionable error if it is absent."""
    try:
        import spconv.pytorch as spconv
    except ImportError as error:
        raise ImportError(
            "the sparse autoencoder needs spconv; install sparc3d[inference]"
        ) from error
    return spconv


def _submanifold_conv_class() -> type:
    """Build (once) a submanifold convolution that ignores autocast and preserves dtype.

    The released weights require a convolution that returns whatever precision its input
    features carry and casts its kernel to match, regardless of any enclosing autocast
    context. Stock spconv does the opposite: it downcasts under autocast, and outside one
    it has no kernel for half features at all. The subclass restores the required
    behaviour, at the cost of running the GEMM in the weight's precision.
    """
    global _spconv_conv_class
    if _spconv_conv_class is not None:
        return _spconv_conv_class

    spconv = _spconv()

    class SubMConv3d(spconv.SubMConv3d):
        def _large_forward(self, input: Any) -> Any:
            """Evaluate a submanifold convolution without cumm's int32 GEMM limit."""
            from spconv.pytorch import ops
            from spconv.pytorch.core import IndiceData

            indice_key = (
                f"{self.indice_key}_large" if self.indice_key is not None else None
            )
            data = input.find_indice_pair(indice_key)
            if data is None:
                out_indices, pairs, pair_counts = ops.get_indice_pairs(
                    input.indices,
                    input.batch_size,
                    input.spatial_shape,
                    spconv.ConvAlgo.Native,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.output_padding,
                    True,
                    False,
                )
                data = IndiceData(
                    out_indices,
                    input.indices,
                    pairs,
                    pair_counts,
                    input.spatial_shape,
                    input.spatial_shape,
                    is_subm=True,
                    algo=spconv.ConvAlgo.Native,
                    ksize=self.kernel_size,
                    stride=self.stride,
                    padding=self.padding,
                    dilation=self.dilation,
                )
            else:
                out_indices = data.out_indices
                pairs = data.indice_pairs
                pair_counts = data.indice_pair_num

            features = input.features
            kernel_volume = prod(self.kernel_size)
            weights = self.weight.reshape(
                self.out_channels, kernel_volume, self.in_channels
            )
            center = kernel_volume // 2
            output = torch.empty(
                (features.shape[0], self.out_channels),
                dtype=features.dtype,
                device=features.device,
            )
            chunk_rows = 250_000
            for start in range(0, len(features), chunk_rows):
                stop = min(start + chunk_rows, len(features))
                output[start:stop] = features[start:stop] @ weights[:, center, :].T

            def accumulate(
                source: torch.Tensor,
                target: torch.Tensor,
                weight: torch.Tensor,
            ) -> None:
                for start in range(0, len(source), chunk_rows):
                    stop = min(start + chunk_rows, len(source))
                    contribution = features[source[start:stop]] @ weight.T
                    output.index_add_(0, target[start:stop], contribution)

            for offset in range(center):
                count = int(pair_counts[offset])
                source = pairs[0, offset, :count].long()
                target = pairs[1, offset, :count].long()
                accumulate(source, target, weights[:, offset, :])
                accumulate(target, source, weights[:, kernel_volume - 1 - offset, :])
            if self.bias is not None:
                output.add_(self.bias)

            result = input.replace_feature(output)
            if indice_key is not None:
                result.indice_dict[indice_key] = data
            result.indices = out_indices
            return result

        def forward(self, input: Any) -> Any:
            feats_dtype = input.features.dtype
            matrix_element_size = max(
                input.features.element_size(), self.weight.element_size()
            )
            input_bytes = input.features.numel() * matrix_element_size
            with torch.autocast("cuda", enabled=False):
                if feats_dtype != self.weight.dtype:
                    input = input.replace_feature(input.features.to(self.weight.dtype))
                if input_bytes >= _SPCONV_INT32_BYTE_LIMIT:
                    # Both cumm convolution algorithms flatten the feature matrix
                    # with int32 indices. Chunked PyTorch GEMMs retain the exact
                    # native pair traversal for final 1536-scale decoding.
                    out = self._large_forward(input)
                else:
                    out = super().forward(input)
                if out.features.dtype != feats_dtype:
                    out = out.replace_feature(out.features.to(feats_dtype))
            return out

    _spconv_conv_class = SubMConv3d
    return _spconv_conv_class


def Conv3d(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
    bias: bool = True,
) -> nn.Module:
    """Build a submanifold sparse convolution.

    A submanifold convolution keeps the input's occupied coordinates and their row
    order, which is what lets the surrounding code index features positionally.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Cubic kernel extent; must be odd.
        stride: Only ``1`` is supported; a strided convolution would change the
            occupied set and is not part of this architecture.
        padding: Only the submanifold value ``kernel_size // 2`` (or ``None``, which
            means the same) is supported.
        bias: Whether to add a per-output-channel bias.

    Returns:
        A module taking and returning an spconv sparse tensor.

    Raises:
        ValueError: ``kernel_size`` is even, or ``stride``/``padding`` are not the
            submanifold configuration.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    if stride != 1:
        raise ValueError(f"only stride 1 is supported, got {stride}")
    if padding is not None and padding != kernel_size // 2:
        raise ValueError(
            f"only submanifold padding {kernel_size // 2} is supported, got {padding}"
        )

    conv_class = FlexSubMConv3d if backend() == "flex_gemm" else _submanifold_conv_class()
    conv = conv_class(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        bias=bias,
        # Submanifold output coordinates always equal the input's, so every
        # convolution over one tensor lineage can share the cached index pairs.
        indice_key=f"subm{kernel_size}",
    )
    setattr(conv, _SPARSE_CONV_FLAG, True)
    return conv


def is_sparse_conv(module: nn.Module) -> bool:
    """Return whether ``module`` was built by :func:`Conv3d`."""
    return getattr(module, _SPARSE_CONV_FLAG, False)


def sparse_tensor(
    feats: torch.Tensor,
    coords: torch.Tensor,
    spatial_shape: Optional[Tuple[int, int, int]] = None,
) -> Any:
    """Wrap features and coordinates in an spconv sparse tensor.

    Args:
        feats: Features ``[N, C]``.
        coords: Integer coordinates ``[N, 4]`` laid out as ``[batch, x, y, z]``.
        spatial_shape: Grid extent per axis; derived from ``coords`` when ``None``.

    Returns:
        The spconv sparse tensor.

    Raises:
        ValueError: ``coords`` is not ``[N, 4]``, holds negative entries, or exceeds
            ``spatial_shape``.
    """
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(f"expected coords [N, 4], got {tuple(coords.shape)}")
    coords = coords.int().contiguous()

    grid = coords[:, 1:]
    if int(grid.min()) < 0:
        raise ValueError("grid coordinates must be non-negative")
    extent = (grid.max(dim=0).values + 1).tolist()
    if spatial_shape is None:
        spatial_shape = tuple(extent)
    elif any(bound < size for bound, size in zip(spatial_shape, extent)):
        raise ValueError(
            f"grid coordinates reach {extent}, outside spatial_shape {spatial_shape}"
        )
    tensor_class = FlexSparseTensor if backend() == "flex_gemm" else _spconv().SparseConvTensor
    return tensor_class(
        features=feats,
        indices=coords,
        spatial_shape=list(spatial_shape),
        batch_size=int(coords[:, 0].max()) + 1,
    )


def geometry_of(tensor: Any) -> dict[str, Any]:
    """The coordinates-only state of an spconv tensor: grid, batch size, and an index-pair
    dictionary that ``keep_index_pairs`` fills and ``sparse_tensor_from`` hands to spconv."""
    return {
        "spatial_shape": list(tensor.spatial_shape),
        "batch_size": int(tensor.batch_size),
        "indice_dict": {},
    }


def sparse_tensor_from(
    feats: torch.Tensor, coords: torch.Tensor, geometry: dict[str, Any]
) -> Any:
    """``sparse_tensor`` over coordinates already checked once (``geometry_of``): no host
    synchronisation, and the convolutions find the index pairs computed before."""
    tensor_class = FlexSparseTensor if backend() == "flex_gemm" else _spconv().SparseConvTensor
    return tensor_class(
        features=feats,
        indices=coords.int().contiguous(),
        spatial_shape=geometry["spatial_shape"],
        batch_size=geometry["batch_size"],
        indice_dict=dict(geometry["indice_dict"]),
    )


def keep_index_pairs(geometry: dict[str, Any], tensor: Any) -> None:
    """Record the index pairs a convolution left in ``tensor`` for later tensors over the
    same coordinates (submanifold pairs only: their output coordinates are the input's)."""
    for key, value in tensor.indice_dict.items():
        if key not in geometry["indice_dict"] and getattr(value, "is_subm", False):
            geometry["indice_dict"][key] = value


def get_feats(tensor: Any) -> torch.Tensor:
    """Return the feature matrix of a sparse tensor."""
    return tensor.features


def replace_feats(tensor: Any, feats: torch.Tensor) -> Any:
    """Return a sparse tensor with the same coordinates and new features.

    spconv rejects assignment to ``features``, so the result may be a different
    object than ``tensor``; callers must use the returned value.

    Args:
        tensor: Sparse tensor.
        feats: Replacement features ``[N, C]``, one row per coordinate.

    Returns:
        The updated sparse tensor.

    Raises:
        ValueError: ``feats`` has a different number of rows than the tensor holds.
    """
    current = get_feats(tensor)
    if feats.shape[0] != current.shape[0]:
        raise ValueError(
            f"expected {current.shape[0]} rows to match the coordinates, "
            f"got {feats.shape[0]}"
        )
    return tensor.replace_feature(feats)


# ---- flex_gemm backend (Spellcast3D's ROCm port: spconv has no AMD build) ----------------------------------------
# The same submanifold convolution on flex_gemm's kernels. Weights keep spconv's layout and names,
# (out, k0, k1, k2, in) as `weight` and `bias`, so the released checkpoints load unchanged: flex_gemm takes that
# layout as is (checked against torch's dense conv3d: rocm-tests/tools/flexgemm_axis_check.py in the port).


class _NeighbourData:
    """A tensor lineage's cached neighbour map, kept in ``indice_dict`` like spconv's submanifold IndiceData."""

    is_subm = True

    def __init__(self, cache: Any = None, table: Any = None):
        self.cache = cache          # flex_gemm's neighbour cache
        self.table = table          # target-to-source rows per offset (HIP stores only the first half)


class FlexSparseTensor:
    """The parts of spconv's SparseConvTensor this package uses: features, indices [N, 4] (batch, x, y, z),
    spatial_shape, batch_size, indice_dict, replace_feature."""

    def __init__(self, features: torch.Tensor, indices: torch.Tensor, spatial_shape: Any, batch_size: int,
                 indice_dict: Optional[dict] = None):
        self.features = features
        self.indices = indices
        self.spatial_shape = list(spatial_shape)
        self.batch_size = int(batch_size)
        self.indice_dict = {} if indice_dict is None else indice_dict

    def replace_feature(self, features: torch.Tensor) -> "FlexSparseTensor":
        return FlexSparseTensor(features, self.indices, self.spatial_shape, self.batch_size, self.indice_dict)

    def find_indice_pair(self, key: Optional[str]) -> Any:
        return None if key is None else self.indice_dict.get(key)


def _neighbour_table(indices: torch.Tensor, spatial_shape: Any, kernel_size: tuple, columns: int) -> torch.Tensor:
    """The first `columns` offsets in weight order, mapping target to source (-1 if absent)."""
    dims = [int(d) for d in spatial_shape]
    idx = indices.long()
    def key(c):     # batch, x, y, z -> one int64
        return ((c[:, 0] * dims[0] + c[:, 1]) * dims[1] + c[:, 2]) * dims[2] + c[:, 3]
    keys = key(idx)
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    r = [k // 2 for k in kernel_size]
    table = torch.empty((len(idx), columns), dtype=torch.long, device=idx.device)
    offsets = product(*(range(-radius, radius + 1) for radius in r))
    for col, (a, b, c) in enumerate(islice(offsets, columns)):
        n = idx.clone()
        n[:, 1] += a
        n[:, 2] += b
        n[:, 3] += c
        inside = ((n[:, 1] >= 0) & (n[:, 1] < dims[0]) & (n[:, 2] >= 0) & (n[:, 2] < dims[1])
                  & (n[:, 3] >= 0) & (n[:, 3] < dims[2]))
        nk = key(n.clamp(min=0))
        pos = torch.searchsorted(sorted_keys, nk).clamp(max=len(sorted_keys) - 1)
        table[:, col] = torch.where(inside & (sorted_keys[pos] == nk), order[pos], -1)
    return table


class FlexSubMConv3d(nn.Module):
    """spconv.SubMConv3d's contract on flex_gemm: same parameters, returns a FlexSparseTensor over the input's
    coordinates in their order, ignores autocast and returns the input's dtype (as the spconv subclass above)."""

    CHUNK_ROWS = 250_000
    HIP_CHUNK_ROWS = 65_536

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, bias: bool = True,
                 indice_key: Optional[str] = None, **_unused: Any):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size,) * 3 if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride = (1, 1, 1)
        self.padding = tuple(k // 2 for k in self.kernel_size)
        self.dilation = (1, 1, 1)
        self.output_padding = (0, 0, 0)
        self.indice_key = indice_key
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _data(self, x: FlexSparseTensor) -> _NeighbourData:
        data = x.find_indice_pair(self.indice_key)
        if data is None:
            data = _NeighbourData()
            if self.indice_key is not None:
                x.indice_dict[self.indice_key] = data
        return data

    def _flex(self, x: FlexSparseTensor, data: _NeighbourData) -> torch.Tensor:
        from flex_gemm.ops.spconv import sparse_submanifold_conv3d

        shape = torch.Size([x.batch_size, self.in_channels, *x.spatial_shape])
        out, cache = sparse_submanifold_conv3d(x.features.contiguous(), x.indices, shape, self.weight, self.bias,
                                               data.cache, self.dilation)
        if data.cache is None and not torch.is_grad_enabled():
            for name in ("valid_signal_i", "valid_signal_o", "valid_signal_seg"):    # backward only
                if hasattr(cache, name):
                    delattr(cache, name)
        data.cache = cache
        return out

    def _chunked(self, x: FlexSparseTensor, data: _NeighbourData) -> torch.Tensor:
        """Use the original flex reduction on CUDA and the budget-invariant reduction on HIP."""
        volume = prod(self.kernel_size)
        if data.table is None:
            columns = volume // 2 if torch.version.hip else volume
            data.table = _neighbour_table(x.indices, x.spatial_shape, self.kernel_size, columns)
        feats = x.features
        weights = self.weight.reshape(self.out_channels, volume, self.in_channels)
        if torch.version.hip:
            out = self._hip_chunked(feats, weights, data.table)
        else:
            out = feats.new_zeros((len(feats), self.out_channels))
            for start in range(0, len(feats), self.CHUNK_ROWS):
                stop = min(start + self.CHUNK_ROWS, len(feats))
                rows = data.table[start:stop]
                for k in range(volume):
                    nb = rows[:, k]
                    hit = nb >= 0
                    if bool(hit.any()):
                        out[start:stop][hit] += feats[nb[hit]] @ weights[:, k, :].T
        if self.bias is not None:
            out.add_(self.bias)
        return out

    def _hip_chunked(self, feats, weights, table) -> torch.Tensor:
        """Match streamed spconv's center product followed by each offset and its mirror."""
        center = weights.shape[1] // 2
        out = feats.new_empty((len(feats), self.out_channels))
        chunk = self.HIP_CHUNK_ROWS
        if feats.is_cuda:
            from .triton.row_product import RowProduct

        def multiply(rows, offset):
            if feats.is_cuda:
                return RowProduct.apply(rows, weights[:, offset, :])
            count = len(rows)
            if count < chunk:
                padded = rows.new_zeros((chunk, self.in_channels))
                padded[:count] = rows
                rows = padded
            return (rows @ weights[:, offset, :].T)[:count]

        for start in range(0, len(feats), chunk):
            out[start:start + chunk] = multiply(feats[start:start + chunk], center)

        def accumulate(source, target, offset):
            for start in range(0, len(source), chunk):
                rows = slice(start, start + chunk)
                out.index_add_(0, target[rows], multiply(feats[source[rows]], offset))

        for offset in range(center):
            neighbours = table[:, offset]
            targets = (neighbours >= 0).nonzero().flatten()
            sources = neighbours[targets]
            accumulate(sources, targets, offset)
            accumulate(targets, sources, weights.shape[1] - 1 - offset)
        return out

    def forward(self, x: FlexSparseTensor, *, large: bool | None = None) -> FlexSparseTensor:
        feats_dtype = x.features.dtype
        if large is None or not torch.version.hip:
            element = max(x.features.element_size(), self.weight.element_size())
            large = x.features.numel() * element >= _SPCONV_INT32_BYTE_LIMIT
        with torch.autocast("cuda", enabled=False):
            if feats_dtype != self.weight.dtype:
                x = x.replace_feature(x.features.to(self.weight.dtype))
            data = self._data(x)
            if large:
                out = self._chunked(x, data)
            else:
                out = self._flex(x, data)
            if out.dtype != feats_dtype:
                out = out.to(feats_dtype)
        return x.replace_feature(out)
