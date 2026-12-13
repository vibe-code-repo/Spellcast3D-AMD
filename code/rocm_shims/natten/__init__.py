# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""natten stand-in on ROCm: importable, but with no kernels. Pixal3D's NAF runs its neighborhood attention in plain torch
(naf_torch.na2d) when PIXAL3D_NAF_ATTENTION=torch; this module only has to exist for NAF's `from natten import na2d`."""
__version__ = "0.21.6+rocm-shim"
HAS_LIBNATTEN = False


def na2d(*args, **kwargs):
    raise RuntimeError("natten has no ROCm kernels; set PIXAL3D_NAF_ATTENTION=torch")
