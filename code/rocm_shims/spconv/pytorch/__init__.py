# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Pure-PyTorch stand-in for spconv (only what inference needs here).

spconv exists for CUDA only. Only submanifold convolutions (stride 1) are implemented, as a gather over a
coordinate hash table. Weight layout as in spconv 2.x: [out, k0, k1, k2, in]; the neighbour for kernel index k is
p + (k - center) (correlation, like torch.nn.Conv3d).
"""
import enum
import itertools
import torch
import torch.nn as nn


class ConvAlgo(enum.Enum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None,
                 voxel_num=None, indice_dict=None, benchmark=False, **kwargs):
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = None
        self.int8_scale = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def find_indice_pair(self, key):
        return self.indice_dict.get(key) if key is not None else None

    def replace_feature(self, feature):
        new = SparseConvTensor(feature, self.indices, self.spatial_shape, self.batch_size,
                               self.grid, self.voxel_num, self.indice_dict)
        return new

    def dense(self, channels_first=True):
        f = self._features.reshape(self._features.shape[0], -1)
        out = f.new_zeros([self.batch_size, *self.spatial_shape, f.shape[1]])
        idx = self.indices.long()
        out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = f
        if channels_first:
            out = out.permute(0, 4, 1, 2, 3).contiguous()
        return out


def _neighbor_map(indices, spatial_shape, kernel_size, dilation):
    """[N, K] index of the neighbour per kernel offset, -1 where there is none."""
    idx = indices.long()
    S = torch.tensor([int(s) for s in spatial_shape], device=idx.device, dtype=torch.long)
    # generous bounds, so that offsets outside the grid are safe
    S = S + 2 * max(kernel_size) * max(dilation)
    def encode(c):
        return ((c[:, 0] * S[0] + c[:, 1]) * S[1] + c[:, 2]) * S[2] + c[:, 3]
    keys = encode(idx)
    sorted_keys, order = torch.sort(keys)
    centers = [k // 2 for k in kernel_size]
    cols = []
    for off in itertools.product(*[range(k) for k in kernel_size]):
        d = torch.tensor([0] + [(o - c) * dl for o, c, dl in zip(off, centers, dilation)],
                         device=idx.device, dtype=torch.long)
        q = idx + d
        valid = ((q[:, 1:] >= 0).all(1)) & ((q[:, 1:] < S).all(1))
        qk = encode(q)
        pos = torch.searchsorted(sorted_keys, qk).clamp_(max=sorted_keys.numel() - 1)
        hit = valid & (sorted_keys[pos] == qk)
        cols.append(torch.where(hit, order[pos], torch.full_like(pos, -1)))
    return torch.stack(cols, 1)


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, bias=True, indice_key=None, algo=None, **kwargs):
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * 3
        dl = dilation if isinstance(dilation, (list, tuple)) else (dilation,) * 3
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(ks)
        self.dilation = tuple(dl)
        self.indice_key = indice_key
        self.stride = (1, 1, 1)
        self.padding = tuple(k // 2 * d for k, d in zip(ks, dl))
        self.output_padding = (0, 0, 0)
        self.algo = algo
        self.weight = nn.Parameter(torch.empty(out_channels, *ks, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight.view(out_channels, -1), a=5 ** 0.5)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats = x.features
        N = feats.shape[0]
        W = self.weight.to(feats.dtype).reshape(self.out_channels, -1, self.in_channels)
        K = W.shape[1]
        if K == 1:
            # spconv 2.x quirk (conv.py, FILTER_HWIO=False): the [out,1,1,1,in] buffer is reinterpreted
            # as (in, out), NOT transposed. Trained weights expect exactly that.
            out = feats @ self.weight.to(feats.dtype).reshape(self.in_channels, self.out_channels)
        else:
            key = ('submap', self.indice_key, self.kernel_size, self.dilation)
            nbr = x.indice_dict.get(key) if self.indice_key is not None else None
            if nbr is None or nbr.shape[0] != N:
                nbr = _neighbor_map(x.indices, x.spatial_shape, self.kernel_size, self.dilation)
                if self.indice_key is not None:
                    x.indice_dict[key] = nbr
            out = feats.new_zeros(N, self.out_channels)
            for k in range(K):
                col = nbr[:, k]
                m = col >= 0
                if not bool(m.any()):
                    continue
                if bool(m.all()):
                    out += feats[col] @ W[:, k].t()
                else:
                    rows = m.nonzero(as_tuple=True)[0]
                    out.index_add_(0, rows, (feats[col[rows]] @ W[:, k].t()).to(out.dtype))
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return x.replace_feature(out)


class SparseConv3d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("spconv stand-in: strided SparseConv3d is not implemented (only submanifold convolutions)")


class SparseInverseConv3d(SparseConv3d):
    pass
