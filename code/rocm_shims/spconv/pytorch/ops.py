# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""spconv.pytorch.ops stand-in: only get_indice_pairs for submanifold convolutions (Hi3D's large_conv)."""
import itertools
import torch


class _Tv:           # (spconv's `tv.gemm.Activation.None_`, looked up by code that runs a fused activation)
    class gemm:
        class Activation:
            None_ = 0


tv = _Tv


def indice_conv(*args, **kwargs):          # (replaced by callers that want torch.mm products; unused here)
    raise NotImplementedError


def get_indice_pairs(indices, batch_size, spatial_shape, algo, ksize, stride, padding, dilation, out_padding,
                     subm, transpose):
    """(out_indices, pairs [2, K, N] int32, pair_counts [K] int32) of a submanifold convolution: pairs[0, o] the input
    row, pairs[1, o] the output row, for every row whose neighbour at offset o is there."""
    if not subm:
        raise NotImplementedError("spconv stand-in: only submanifold convolutions")
    from . import _neighbor_map
    nbr = _neighbor_map(indices, spatial_shape, tuple(ksize), tuple(dilation))      # [N, K], input row or -1
    n, k = nbr.shape
    pairs = torch.zeros((2, k, n), dtype=torch.int32, device=indices.device)
    counts = torch.zeros(k, dtype=torch.int32, device=indices.device)
    rows = torch.arange(n, device=indices.device)
    for o in range(k):
        m = nbr[:, o] >= 0
        c = int(m.sum())
        pairs[0, o, :c] = nbr[m, o].int()
        pairs[1, o, :c] = rows[m].int()
        counts[o] = c
    return indices, pairs, counts
