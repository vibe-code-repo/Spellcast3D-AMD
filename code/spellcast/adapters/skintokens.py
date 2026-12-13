# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""SkinTokens adapter: a prop's model -> the same model with a skeleton and skin weights (stage "rig").

SkinTokens / TokenRig (skin-tokens.cpp, a C++/GGML port) predicts a skeleton for a static mesh and how strongly each
vertex follows each bone, on the graphics card (Vulkan) or the CPU. Its program and models are not installed by
Spellcast3D's installer: the container image builds the program (/opt/skin-tokens/bin/skintokens-cli) and its start
script fetches the models into models/skintokens/F16 (skintokens_files: the defaults and the variables that override
them, e.g. a skin-tokens.cpp checkout of your own). The tool process is launchers/skintokens_server.py in Instant Meshes' venv (numpy): a small
server that starts `skintokens-cli rig` once per prop, says how far it is, stops it on a cancel (its own child, by its
PID), and lays the skeleton and weights into a copy of the source model - so its UVs, materials and textures stay
(the rigging program writes the mesh with a plain material of its own; it keeps every vertex in its order).

The prop's settings (rig.settings): device ("vulkan" | "cpu"), postprocess (SkinTokens' surface-locality clean-up of
the weights) and source ("auto" | "low" | "high": projects.rig_source). The result: rig/r_NNN/rig.glb; the two newest
r_NNN folders are kept.

The program takes the graphics card only while a prop is rigged: the tool starts beside the GPU tool on it
(gpu_at_start False) and a job claims the card (procman.claim_gpu stops Qwen-Image / Pixal3D / ... first), also for a
CPU run (the job runner claims it for every job of a GPU tool; the CPU run then simply leaves it unused).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path
from typing import Any

import httpx

from .. import paths
from ..install import state as install_state
from ..projects import ProjectError, check_rig_settings, rig_source
from .base import LaunchSpec, StageContext, StageError, ToolAdapter, ToolNeedsRestart

READY_TIMEOUT = 60.0
RIG_TIMEOUT = 90 * 60.0            # ~10 min on an RX 7900 XT (Vulkan), ~25 min on the CPU for 200k triangles
POLL_INTERVAL = 1.0
KEEP_RIGS = 2                      # rig/r_NNN folders kept per prop: the newest and the one before it
RIG_FOLDER = "rig"
RIG_FILE = "rig.glb"
_RUN_DIR = re.compile(r"^r_(\d+)$")
MODEL_FILES = ("mesh-encoder.gguf", "skin-vae.gguf", "tokenrig.gguf")

LICENSE = {"name": "SkinTokens (VAST-AI-Research) / skin-tokens.cpp",
           "url": "https://github.com/VAST-AI-Research/SkinTokens",
           "noncommercial": False,
           "note": "Check the licence of the SkinTokens models before you use rigged models commercially."}


IMAGE_BIN = Path("/opt/skin-tokens/bin/skintokens-cli")      # where the container image builds it (Dockerfile)
MODELS_SUBDIR = Path("skintokens") / "F16"                   # under models/: LocalAI-io/SkinTokens-GGUF's F16 folder


def skintokens_dir() -> Path | None:
    value = os.environ.get(paths.SKINTOKENS_DIR_ENV, "").strip()
    return Path(value) if value else None


def skintokens_files() -> dict[str, Path] | None:
    """{"bin", "models", "dir"}: the program and its models. By default the program the container image built
    (IMAGE_BIN, else skintokens-cli on the PATH) and models/skintokens/F16; SPELLCAST_SKINTOKENS_DIR names a
    skin-tokens.cpp checkout instead (its build/release/bin and models/SkinTokens-GGUF/F16), and
    SPELLCAST_SKINTOKENS_BIN / SPELLCAST_SKINTOKENS_MODELS override either. None when no program is found."""
    root = skintokens_dir()
    if root is not None:
        binary = root / "build" / "release" / "bin" / "skintokens-cli"
        models = root / "models" / "SkinTokens-GGUF" / "F16"
    else:
        found = shutil.which("skintokens-cli")
        binary = IMAGE_BIN if IMAGE_BIN.is_file() or not found else Path(found)
        models = paths.MODELS / MODELS_SUBDIR
    value = os.environ.get(paths.SKINTOKENS_BIN_ENV, "").strip()
    if value:
        binary = Path(value)
    value = os.environ.get(paths.SKINTOKENS_MODELS_ENV, "").strip()
    if value:
        models = Path(value)
    return {"dir": root or binary.parent, "bin": binary, "models": models}


class SkinTokensAdapter(ToolAdapter):
    tool_id = paths.SKINTOKENS
    display_name = "SkinTokens"
    role = "rigging tool"
    stage = "rig"
    uses_gpu = True
    gpu_at_start = False               # the server holds nothing; the program takes the card per prop
    ui_path = "/spellcast/health"      # no page of its own
    license = LICENSE

    # ---- installation ---------------------------------------------------
    def install_status(self) -> dict[str, Any]:
        """Not the installer's: there when the configured checkout has its program and models, and Instant Meshes'
        venv (the launcher's Python, with numpy) is there."""
        files = skintokens_files()
        if files is None:
            return {"status": install_state.NOT_INSTALLED,
                    "reason": f"SkinTokens is not set up: no skintokens-cli program was found "
                              f"({paths.SKINTOKENS_BIN_ENV} / {paths.SKINTOKENS_DIR_ENV})."}
        if not files["bin"].is_file():
            return {"status": install_state.NOT_INSTALLED,
                    "reason": f"SkinTokens' program is missing ({files['bin']}). Build the container image again, or "
                              f"set {paths.SKINTOKENS_BIN_ENV}."}
        missing = [name for name in MODEL_FILES if not (files["models"] / name).is_file()]
        if missing:
            return {"status": install_state.NOT_INSTALLED,
                    "reason": f"SkinTokens' models are missing in {files['models']} ({', '.join(missing)}). The container "
                              f"fetches them at its start (docker/fetch_skintokens.py)."}
        if not paths.venv_python(paths.IMESH).exists():
            return {"status": install_state.NOT_INSTALLED,
                    "reason": "SkinTokens runs with Instant Meshes' Python, which is not installed."}
        loader = os.environ.get(paths.SKINTOKENS_LOADER_ENV, "").strip()
        if loader and not Path(loader).is_file():
            return {"status": install_state.NOT_INSTALLED,
                    "reason": f"The loader SkinTokens is started with is missing ({loader}): check the start script."}
        return {"status": install_state.INSTALLED, "reason": ""}

    # ---- process lifecycle ----------------------------------------------
    def launch_spec(self, port: int, settings: dict[str, Any]) -> LaunchSpec:
        files = skintokens_files()
        if files is None:
            raise StageError("SkinTokens is not set up (no skintokens-cli program was found).")
        argv = [str(paths.venv_python(paths.IMESH)), str(paths.LAUNCHERS / "skintokens_server.py"),
                "--port", str(port), "--bin", str(files["bin"]), "--models", str(files["models"]),
                "--projects-root", str(paths.PROJECTS)]
        loader = os.environ.get(paths.SKINTOKENS_LOADER_ENV, "").strip()
        if loader:
            argv += ["--loader", loader]
        libs = os.environ.get(paths.SKINTOKENS_LIBS_ENV, "").strip()
        if libs:
            argv += ["--libs", libs]
        icd = os.environ.get(paths.SKINTOKENS_ICD_ENV, "").strip()
        if icd:
            argv += ["--vulkan-icd", icd]
        return LaunchSpec(argv=argv, cwd=paths.LAUNCHERS, env=paths.clean_env(paths.IMESH),
                          ready_timeout=READY_TIMEOUT)

    async def health(self, client: httpx.AsyncClient, base_url: str) -> bool:
        try:
            r = await client.get(f"{base_url}/spellcast/health", timeout=5.0)
            return r.status_code == 200 and r.json().get("ready") is True
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def on_stop(self, client: httpx.AsyncClient, base_url: str) -> None:
        try:
            await client.post(f"{base_url}/spellcast/shutdown", json={}, timeout=5.0)
        except httpx.HTTPError:
            pass

    # ---- work -------------------------------------------------------------
    def check_settings(self, stage: str, settings: dict[str, Any]) -> None:
        try:
            check_rig_settings({k: v for k, v in settings.items() if k in ("device", "postprocess", "source")})
        except ProjectError as e:
            raise StageError(str(e)) from e

    async def run_stage(self, ctx: StageContext, prop: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """The prop's source model (projects.rig_source) -> rig/r_NNN/rig.glb with a skeleton and skin weights."""
        self.check_settings(ctx.stage, params)
        device = params.get("device", "vulkan")
        source_rel, source_stage = rig_source(prop, params.get("source", "auto"))
        if source_rel is None:
            if params.get("source") == "low":
                raise StageError("This prop has no baked low poly yet. Bake it in the Projection stage, or rig its "
                                 "3D model instead (Model: Auto or 3D model).")
            raise StageError("Make a 3D model in the 3D stage first: rigging needs a model.")
        src = ctx.abs(source_rel)
        if src is None or not src.is_file():
            raise StageError(f"The model to rig ({source_rel}) is missing. Make it again, then rig the prop.")
        folder = self._new_run(ctx.prop_dir)
        body = {"mesh_path": str(src.resolve()), "out_dir": str(folder.resolve()), "device": device,
                "postprocess": bool(params.get("postprocess", False))}
        ctx.report(0.0, "Sending the model to SkinTokens…")
        try:
            result = await self._rig(ctx, body)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        glb = folder / RIG_FILE
        if not glb.is_file():
            shutil.rmtree(folder, ignore_errors=True)
            raise StageError("SkinTokens reported success but no rigged model appeared. Check its log (Settings > "
                             "Debugging) and try again.")
        self._tidy(ctx.prop_dir)
        warning = result.get("warning") if isinstance(result.get("warning"), str) else None
        if warning and ctx.warn is not None:
            ctx.warn(warning)
        ctx.report(1.0, "Rigged model saved.")
        ctx.completed = True
        stats = {key: result.get(key) for key in ("bones", "vertices", "triangles", "textured", "seconds", "roots")}
        stats.update({"device": device, "postprocess": body["postprocess"], "warning": warning})
        return {"glb": ctx.rel(glb), "source": source_rel, "source_stage": source_stage, "stale": False,
                "stats": stats}

    @staticmethod
    def _new_run(prop_dir: Path) -> Path:
        root = prop_dir / RIG_FOLDER
        root.mkdir(parents=True, exist_ok=True)
        numbers = [int(m.group(1)) for p in root.iterdir() if p.is_dir() and (m := _RUN_DIR.match(p.name))]
        folder = root / f"r_{(max(numbers) + 1 if numbers else 1):03d}"
        folder.mkdir()
        return folder

    @staticmethod
    def _tidy(prop_dir: Path) -> None:
        """Only the KEEP_RIGS newest rig/r_NNN folders stay (each made by this adapter)."""
        root = prop_dir / RIG_FOLDER
        runs = sorted((int(m.group(1)), p) for p in root.iterdir() if p.is_dir() and (m := _RUN_DIR.match(p.name)))
        for _number, folder in runs[:-KEEP_RIGS]:
            shutil.rmtree(folder, ignore_errors=True)

    async def _rig(self, ctx: StageContext, body: dict[str, Any]) -> dict[str, Any]:
        """POST /spellcast/rig and report its progress until it answers; a cancelled job asks the server to stop
        its program (again at every poll until it says it stops)."""
        post = asyncio.create_task(ctx.client.post(f"{ctx.base_url}/spellcast/rig", json=body,
                                                   timeout=httpx.Timeout(RIG_TIMEOUT, connect=10.0)))
        stopping = False
        try:
            while not (await asyncio.wait({post}, timeout=POLL_INTERVAL))[0]:
                if ctx.cancelled() and not stopping:
                    stopping = await self._ask_to_stop(ctx)
                await self._report_progress(ctx)
            response = post.result()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise StageError("SkinTokens is not reachable (it may have stopped; Settings > Debugging shows its log). "
                             "Rig the prop again: SkinTokens starts by itself.") from None
        except httpx.TimeoutException:
            await self._ask_to_stop(ctx)
            raise ToolNeedsRestart(f"SkinTokens did not finish within {RIG_TIMEOUT / 60:.0f} minutes, so it was "
                                   "stopped. Try a smaller model (the baked low poly) or the other device.") from None
        except httpx.HTTPError:
            raise StageError("SkinTokens stopped responding while rigging (it may have crashed or run out of "
                             "memory). Check its log in Settings > Debugging and try again.") from None
        finally:
            post.cancel()
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            data = {}
        if response.status_code == 200 and data.get("glb"):
            return data
        kind = data.get("kind")
        detail = data.get("detail") if isinstance(data.get("detail"), str) else ""
        if kind == "cancelled":
            raise StageError("Cancelled.")
        if kind == "busy":
            raise ToolNeedsRestart(detail or "SkinTokens was still busy with another model. Rig this prop again.")
        if kind == "vulkan":
            raise StageError(detail or "SkinTokens could not use the graphics card (Vulkan). Pick Device: CPU and "
                             "rig the prop again, or close other programs that use the graphics card.")
        if kind == "oom":
            raise StageError(detail or "SkinTokens ran out of memory. Close other programs and try again, or rig the "
                             "baked low poly (fewer vertices).")
        if detail:
            raise StageError(detail)
        raise StageError(f"SkinTokens failed (HTTP {response.status_code}). Check its log (Settings > Debugging) and "
                         "try again.")

    @staticmethod
    async def _ask_to_stop(ctx: StageContext) -> bool:
        try:
            r = await ctx.client.post(f"{ctx.base_url}/spellcast/cancel", json={}, timeout=5.0)
            return r.json().get("cancelling") is True
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def _report_progress(self, ctx: StageContext) -> None:
        try:
            r = await ctx.client.get(f"{ctx.base_url}/spellcast/progress", timeout=5.0)
            p = r.json()
            fraction = float(p.get("fraction") or 0.0)
            message = str(p.get("message") or "Rigging")
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return
        ctx.report(fraction, "Stopping…" if ctx.cancelled() else message)
