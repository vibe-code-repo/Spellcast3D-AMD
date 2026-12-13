# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Pure-PyTorch stand-in for pytorch3d.ops.knn_points / ball_query (per batch, in chunks)."""
from collections import namedtuple
import torch

_KNN = namedtuple("KNN", "dists idx knn")


def _sqdist_chunks(p1, p2, chunk=4096):
    for s in range(0, p1.shape[0], chunk):
        yield s, torch.cdist(p1[s:s + chunk].float(), p2.float()).pow_(2)


def knn_points(p1, p2, lengths1=None, lengths2=None, norm=2, K=1, version=-1,
               return_nn=False, return_sorted=True):
    B, P1, D = p1.shape
    dists = p1.new_zeros(B, P1, K, dtype=torch.float32)
    idx = torch.full((B, P1, K), -1, dtype=torch.long, device=p1.device)
    for b in range(B):
        n2 = p2.shape[1] if lengths2 is None else int(lengths2[b])
        kk = min(K, n2)
        for s, d in _sqdist_chunks(p1[b], p2[b, :n2]):
            if norm == 1:
                d = torch.cdist(p1[b, s:s + d.shape[0]].float(), p2[b, :n2].float(), p=1)
            v, i = torch.topk(d, kk, dim=1, largest=False, sorted=True)
            dists[b, s:s + d.shape[0], :kk] = v
            idx[b, s:s + d.shape[0], :kk] = i
    nn_ = knn_gather(p2, idx) if return_nn else None
    return _KNN(dists=dists, idx=idx, knn=nn_)


def knn_gather(x, idx, lengths=None):
    safe = idx.clamp(min=0)
    out = torch.stack([x[b][safe[b]] for b in range(idx.shape[0])])
    out[idx < 0] = 0
    return out


def ball_query(p1, p2, lengths1=None, lengths2=None, K=500, radius=0.2, return_nn=True):
    """As pytorch3d: the first K points (in index order) within radius, the rest -1."""
    B, P1, D = p1.shape
    dists = p1.new_zeros(B, P1, K, dtype=torch.float32)
    idx = torch.full((B, P1, K), -1, dtype=torch.long, device=p1.device)
    r2 = radius * radius
    for b in range(B):
        n2 = p2.shape[1] if lengths2 is None else int(lengths2[b])
        for s, d in _sqdist_chunks(p1[b], p2[b, :n2]):
            inside = d <= r2
            # rank within the radius, in index order
            rank = inside.long().cumsum(1) - 1
            sel = inside & (rank < K)
            r, c = sel.nonzero(as_tuple=True)
            slot = rank[r, c]
            idx[b, s + r, slot] = c
            dists[b, s + r, slot] = d[r, c]
    nn_ = knn_gather(p2, idx) if return_nn else None
    return _KNN(dists=dists, idx=idx, knn=nn_)
