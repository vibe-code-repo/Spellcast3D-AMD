# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Stand-in for spconv's CompileInfo: this stand-in has no GEMM kernels of its own, products always run on torch.mm."""


class CompileInfo:
    @staticmethod
    def arch_is_compiled_gemm(arch):
        return True        # (True: callers that look for "needs the torch.mm workaround" leave things as they are)

    @staticmethod
    def arch_is_compatible_gemm(arch):
        return False       # (False: Pixal3D's conv_spconv then takes its torch.mm "products" path)
