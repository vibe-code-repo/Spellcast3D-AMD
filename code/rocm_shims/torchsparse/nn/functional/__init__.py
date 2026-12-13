# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
import enum

import torch

from . import conv  # noqa: F401
from ...utils import make_ntuple


class Dataflow(enum.Enum):
    GatherScatter = 0
    ImplicitGEMM = 1
    FetchOnDemand = 2
    CodedCSR = 3


def _offsets(kernel_size, dilation):
    ks, dl = make_ntuple(kernel_size, 3), make_ntuple(dilation, 3)
    rng = [[(i - k // 2) * d for i in range(k)] for k, d in zip(ks, dl)]
    # Minkowski order for odd kernels: x fastest, z slowest
    return [(x, y, z) for z in rng[2] for y in rng[1] for x in rng[0]]


def _neighbor_map(coords, kernel_size, dilation):
    """[N, K] row of the neighbour per offset, -1 where empty."""
    c = coords.long()
    top = int(c[:, 1:].max()) + 1
    pad = max(k // 2 * d for k, d in zip(make_ntuple(kernel_size, 3), make_ntuple(dilation, 3)))
    S = top + 2 * pad + 2

    def enc(q):
        return ((q[:, 0] * S + q[:, 1] + pad) * S + q[:, 2] + pad) * S + q[:, 3] + pad

    keys = enc(c)
    skeys, order = torch.sort(keys)
    cols = []
    for off in _offsets(kernel_size, dilation):
        d = torch.tensor((0, *off), device=c.device, dtype=torch.long)
        q = c + d
        ok = (q[:, 1:] >= -pad).all(1) & (q[:, 1:] < top + pad).all(1)
        qk = enc(q)
        pos = torch.searchsorted(skeys, qk).clamp_(max=skeys.numel() - 1)
        hit = ok & (skeys[pos] == qk)
        cols.append(torch.where(hit, order[pos], torch.full_like(pos, -1)))
    return torch.stack(cols, 1)


def conv3d(input, weight, kernel_size=3, stride=1, padding=0, dilation=1, bias=None, transposed=False,
           training=False, config=None):
    from ... import SparseTensor
    ks, st = make_ntuple(kernel_size, 3), make_ntuple(stride, 3)
    if transposed or any(s != 1 for s in st):
        raise NotImplementedError("torchsparse stand-in: only stride-1 convolutions")
    feats = input.feats
    w = weight.to(feats.dtype)
    kv = ks[0] * ks[1] * ks[2]
    if kv == 1:
        out = feats @ w.reshape(w.shape[-2], w.shape[-1])
    else:
        key = (ks, make_ntuple(dilation, 3))
        hit = input._caches.nbr.get(key)
        if hit is None or hit[0].shape != input.coords.shape or not (hit[0] is input.coords or torch.equal(hit[0], input.coords)):
            hit = (input.coords, _neighbor_map(input.coords, ks, dilation))
            input._caches.nbr[key] = hit
        nbr = hit[1]
        padded = torch.cat([feats, feats.new_zeros(1, feats.shape[1])], 0)
        nbr = torch.where(nbr < 0, torch.full_like(nbr, feats.shape[0]), nbr)
        out = feats.new_zeros((feats.shape[0], w.shape[-1]))
        for k in range(kv):
            out += padded[nbr[:, k]] @ w[k]
    if bias is not None:
        out = out + bias.to(out.dtype)
    res = SparseTensor(out, input.coords, input.stride, input.spatial_range)
    res._caches = input._caches
    return res
