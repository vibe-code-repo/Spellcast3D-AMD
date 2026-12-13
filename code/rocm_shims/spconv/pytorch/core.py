# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""spconv.pytorch.core stand-in."""


class IndiceData:
    def __init__(self, out_indices, indices, indice_pairs, indice_pair_num, spatial_shape, out_spatial_shape,
                 is_subm=False, algo=None, ksize=None, stride=None, padding=None, dilation=None, **kwargs):
        self.out_indices, self.indices = out_indices, indices
        self.indice_pairs, self.indice_pair_num = indice_pairs, indice_pair_num
        self.spatial_shape, self.out_spatial_shape = spatial_shape, out_spatial_shape
        self.is_subm, self.algo, self.ksize = is_subm, algo, ksize
        self.stride, self.padding, self.dilation = stride, padding, dilation
