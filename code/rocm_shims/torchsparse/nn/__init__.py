# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
import torch
import torch.nn as nn

from . import functional  # noqa: F401
from .functional import conv3d
from ..utils import make_ntuple


class Conv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, bias=False,
                 transposed=False, generative=False):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size = make_ntuple(kernel_size, 3)
        self.stride = make_ntuple(stride, 3)
        self.padding = make_ntuple(padding, 3)
        self.dilation = make_ntuple(dilation, 3)
        self.transposed = transposed
        if transposed or any(s != 1 for s in self.stride):
            raise NotImplementedError("torchsparse stand-in: only stride-1 convolutions")
        kv = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
        self.kernel = nn.Parameter(torch.zeros(kv, in_channels, out_channels) if kv > 1
                                   else torch.zeros(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.kernel.view(-1, out_channels), a=5 ** 0.5)

    def forward(self, x):
        return conv3d(x, self.kernel, self.kernel_size, self.stride, self.dilation, self.padding, self.bias)
