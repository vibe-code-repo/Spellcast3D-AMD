# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Container build helper (Dockerfile, stage "app"): the steps of Spellcast3D's own installer that the ROCm image
needs, done with the installer's own code (code/spellcast/install), so that the hub's background installer later
finds everything as it would have made it itself.

    prepare     the GPU tools' sources: Pixal3D's (with Hi3D's checkout and the link of its models folder) and
                TriFlow's nested checkouts and checkpoint link - what their install would have prepared
    qwen-venv   Qwen-Image's small venv (fastapi, uvicorn, pillow: requirements-qwen.txt), as its install makes it
    mark        record Pixal3D, LATO.2, TriFlow and Qwen-Image as installed, with the fingerprints the installer
                computes in this very image

Why "mark": the installer would install NVIDIA's CUDA PyTorch into those venvs. In the image they are the shared ROCm
venv code/venvs/rocm72 (Dockerfile) and Qwen-Image's engine is the HIP build in /opt/sdcpp-hip
(install/sdcpp.py, SPELLCAST_ROCM=1). With matching fingerprints the hub's background installer only runs their
repair() at the first start: it downloads their AI models and nothing else. Run from the code folder with
Spellcast3D's own Python: ../tools/python/bin/python3 ../docker/rocm_setup.py <step>.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
os.environ.setdefault("SPELLCAST_ROCM", "1")

from spellcast import paths  # noqa: E402
from spellcast.install import components as C  # noqa: E402
from spellcast.install import state, venvs  # noqa: E402
from spellcast.install.runner import Ctx, Output  # noqa: E402


def _ctx() -> Ctx:
    paths.INSTALL_TMP.mkdir(parents=True, exist_ok=True)
    return Ctx(Output(transient=False), dry_run=False, base_python=paths.ROOT / "tools" / "python" / "bin" / "python3")


def prepare() -> None:
    ctx = _ctx()
    for component in (C.Pixal3D(), C.Triflow()):
        print(f"== preparing {component.title}", flush=True)
        component.prepare(ctx)


def qwen_venv() -> None:
    ctx = _ctx()
    qwen = C.Qwen()
    venvs.ensure(ctx, qwen.id, qwen.title, fresh=False)
    ctx.pip(qwen.id, "-r", str(C.requirements_here(ctx, qwen.requirements_file())),
            fail="Could not install Qwen-Image's packages.")


def mark() -> None:
    for component in (C.Pixal3D(), C.Lato2(), C.Triflow(), C.Qwen()):
        fingerprint = component.fingerprint()
        state.record(component.id, state.INSTALLED, "", fingerprint)
        print(f"{component.id}: recorded as installed ({fingerprint[:12]})", flush=True)


STEPS = {"prepare": prepare, "qwen-venv": qwen_venv, "mark": mark}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        raise SystemExit(f"usage: rocm_setup.py {{{'|'.join(STEPS)}}}")
    STEPS[sys.argv[1]]()
