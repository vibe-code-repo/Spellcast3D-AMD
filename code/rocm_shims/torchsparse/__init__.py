# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Pure-PyTorch stand-in for torchsparse (only what Direct3D-S2 / TriFlow inference needs): stride-1 convolutions
(= submanifold, output coordinates equal the input's) and 1x1x1 convolutions. No downsampling / transposed ones.

Weight layout as in torchsparse 2.1: kernel [K^3, Cin, Cout] (K^3 == 1: [Cin, Cout]); offsets of an odd kernel
in Minkowski order (x fastest, z slowest); coordinates [N, 4] = (batch, x, y, z).
"""
from types import SimpleNamespace

import torch

from . import nn, utils  # noqa: F401

__version__ = "2.1.0+rocm-torch-stand-in"


class SparseTensor:
    def __init__(self, feats, coords, stride=1, spatial_range=None):
        self.feats = feats
        self.coords = coords
        s = stride if isinstance(stride, (tuple, list)) else (stride,) * 3
        self.stride = tuple(s)
        self.spatial_range = spatial_range
        self._caches = SimpleNamespace(cmaps={}, kmaps={}, hashmaps={}, nbr={})

    # torchsparse calls the features F and the coordinates C
    F = property(lambda self: self.feats, lambda self, v: setattr(self, "feats", v))
    C = property(lambda self: self.coords, lambda self, v: setattr(self, "coords", v))

    def dense(self):
        c = self.coords.long()
        top = c[:, 1:].max(0)[0] + 1
        batch = int(c[:, 0].max()) + 1
        out = self.feats.new_zeros((batch, *[int(t) for t in top], self.feats.shape[1]))
        out[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = self.feats
        return out

    def to(self, device):
        self.feats, self.coords = self.feats.to(device), self.coords.to(device)
        return self
