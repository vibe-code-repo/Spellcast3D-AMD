# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
import sys,re
p=sys.argv[1]; s=open(p).read()
if 'SC3D_HIP' in s: print('already'); raise SystemExit
hook="\n# SC3D_HIP: ROCm build -> only flags hipcc/clang know; the arch comes from PYTORCH_ROCM_ARCH\nimport torch as _t\nif getattr(_t.version,'hip',None):\n    nvcc_flags = ['-O3','-std=c++17','-ffast-math','-Wno-unused-result']\n    cxx_flags = ['-O3','-std=c++17']\n"
m=re.search(r"^(nvcc_flags\.extend\(arch_flags\)\n)",s,re.M)
if m: s=s[:m.end()]+hook+s[m.end():]
else:
    m=re.search(r"^setup\(",s,re.M); s=s[:m.start()]+hook+"\n"+s[m.start():]
open(p,'w').write(s); print('patched',p)
