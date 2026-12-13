# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
def make_ntuple(x, ndim):
    if isinstance(x, int):
        return (x,) * ndim
    x = tuple(x)
    assert len(x) == ndim
    return x
