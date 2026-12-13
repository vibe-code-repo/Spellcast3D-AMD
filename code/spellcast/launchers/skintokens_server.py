# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""SkinTokens' tool server for Spellcast3D (adapters/skintokens.py): rigs one prop's model at a time.

Runs in Instant Meshes' venv (numpy), on 127.0.0.1 only. Per prop it starts the skin-tokens.cpp program

    skintokens-cli rig MODEL_DIR in.glb raw.glb --device vulkan|cpu [--postprocess]

as a child of its own (a session of its own; a cancel ends that child's process group, found by the PID this server
keeps - nothing else), then lays the skeleton and the skin weights the program wrote into a copy of the source model,
so its UVs, materials and textures stay (the program keeps every vertex, in its order, but writes a plain material).

    GET  /spellcast/health     {"ready": true}
    GET  /spellcast/progress   {"fraction", "message", "busy"}
    POST /spellcast/rig        {"mesh_path", "out_dir", "device", "postprocess"} -> {"glb", "bones", ...}
                               or an error {"kind": "cancelled"|"busy"|"vulkan"|"oom"|"failed", "detail"}
    POST /spellcast/cancel     {"cancelling": bool}
    POST /spellcast/shutdown   stops the running program and the server

The program says nothing while it works; with SKINTOKENS_PROFILE=1 it prints a line as each part ends
("[skintokens-profile] model.load.total ms=..."), which, with the time it has taken so far, gives the progress.

Optional fallback: a program built on a newer system than the one this runs on (a container) can be started with that
system's own dynamic loader (--loader, --libs: its library folder); its Vulkan driver is then named explicitly
(--vulkan-icd: the driver's .so, written into an ICD file for the Vulkan loader). The container image builds the
program itself (Dockerfile), so none of this is needed there.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

LOG_TAIL = 60
# Seconds a rig takes, roughly, per device (for the progress bar): measured on an RX 7900 XT (Vulkan ~9-25 min) and a
# Ryzen 7 2700X (~24 min). The time goes into generating the skeleton's tokens, which depends little on the model's
# size (a 2k-vertex low poly is not quicker than a 160k-vertex model).
EXPECTED = {"vulkan": 900.0, "cpu": 1500.0}
REFERENCE_VERTICES = 150_000


def log(message: str) -> None:
    print(f"[spellcast] {message}", flush=True)


# ---- GLB reading and writing ---------------------------------------------------------------------------------------
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class GlbError(Exception):
    pass


def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise GlbError(f"{path.name} is not a GLB file")
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + length])
    rest = 20 + length
    binary = b""
    if rest + 8 <= len(data):
        blen, kind = struct.unpack_from("<II", data, rest)
        if kind == 0x004E4942:
            binary = data[rest + 8:rest + 8 + blen]
    return doc, binary


def write_glb(path: Path, doc: dict[str, Any], binary: bytes) -> None:
    text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(text), 0x4E4F534A))
        f.write(text)
        f.write(struct.pack("<II", len(binary), 0x004E4942))
        f.write(binary)
    os.replace(tmp, path)


def accessor(doc: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    """An accessor's values as a (count, components) array (normalized integers as 0..1 floats)."""
    a = doc["accessors"][index]
    if "bufferView" not in a:
        raise GlbError("sparse or empty accessors are not supported")
    view = doc["bufferViews"][a["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise GlbError("only single-buffer GLB files are supported")
    dtype = np.dtype(_CT[a["componentType"]])
    comps = _NC[a["type"]]
    stride = view.get("byteStride") or dtype.itemsize * comps
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    count = a["count"]
    if count == 0:
        return np.zeros((0, comps), dtype)
    need = stride * (count - 1) + dtype.itemsize * comps
    raw = np.frombuffer(binary, np.uint8, count=need, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * comps), strides=(stride, 1))
    out = np.ascontiguousarray(rows).view(dtype).reshape(count, comps)
    if a.get("normalized") and dtype.kind in "iu":
        out = out.astype(np.float32) / float(np.iinfo(dtype).max)
    return out


class Builder:
    """Appends arrays to a GLB's buffer as new buffer views and accessors."""

    def __init__(self, doc: dict[str, Any], binary: bytes):
        self.doc = doc
        self.bin = bytearray(binary)

    def add(self, array: np.ndarray, kind: str, component: int, target: int | None = None,
            minmax: bool = False) -> int:
        self.bin += b"\0" * (-len(self.bin) % 4)
        data = np.ascontiguousarray(array).tobytes()
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.bin += data
        self.doc.setdefault("bufferViews", []).append(view)
        acc = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": component,
               "count": int(array.shape[0]), "type": kind}
        if minmax:
            acc["min"] = [float(v) for v in array.min(0)]
            acc["max"] = [float(v) for v in array.max(0)]
        self.doc.setdefault("accessors", []).append(acc)
        return len(self.doc["accessors"]) - 1


def mesh_primitives(doc: dict[str, Any]) -> list[tuple[int, int, int, dict[str, Any]]]:
    """(node, mesh, primitive index, primitive) of every mesh node in scene order (depth first), each mesh once."""
    nodes = doc.get("nodes") or []
    scene = (doc.get("scenes") or [{}])[doc.get("scene", 0)] if doc.get("scenes") else {"nodes": list(range(len(nodes)))}
    out: list[tuple[int, int, int, dict[str, Any]]] = []
    seen: set[int] = set()

    def walk(i: int) -> None:
        node = nodes[i]
        if "mesh" in node and node["mesh"] not in seen:
            seen.add(node["mesh"])
            for j, prim in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
                out.append((i, node["mesh"], j, prim))
        for child in node.get("children") or []:
            walk(child)

    for root in scene.get("nodes") or []:
        walk(root)
    return out


def _keys(points: np.ndarray, cell: float) -> np.ndarray:
    q = np.round(points / cell).astype(np.int64)
    return np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()


def map_vertices(src: np.ndarray, out: np.ndarray, diag: float) -> np.ndarray | None:
    """For each source vertex, the index of the rigged vertex at the same place, or None when too many have none."""
    if len(src) == len(out) and np.abs(src - out).max(initial=0.0) <= 1e-5 * max(diag, 1e-9):
        return np.arange(len(src))
    cell = 1e-5 * max(diag, 1e-9)
    okeys = _keys(out, cell)
    uniq, first = np.unique(okeys, return_index=True)
    skeys = _keys(src, cell)
    pos = np.searchsorted(uniq, skeys)
    pos = np.clip(pos, 0, len(uniq) - 1)
    found = uniq[pos] == skeys
    if found.mean() < 0.995:
        return None
    index = first[pos]
    missing = np.nonzero(~found)[0]
    for start in range(0, len(missing), 256):          # the few left: the nearest rigged vertex
        chunk = missing[start:start + 256]
        d = ((src[chunk, None, :] - out[None, ::max(1, len(out) // 20000), :]) ** 2).sum(-1)
        index[chunk] = d.argmin(1) * max(1, len(out) // 20000)
    return index


def merge(source: Path, raw: Path, target: Path) -> dict[str, Any]:
    """The source model with the raw result's skeleton and weights -> stats. Raises GlbError when it cannot."""
    sdoc, sbin = read_glb(source)
    rdoc, rbin = read_glb(raw)
    if len(sdoc.get("buffers") or []) != 1 or "uri" in sdoc["buffers"][0]:
        raise GlbError("the source model keeps its data outside the GLB")
    if sdoc.get("skins"):
        raise GlbError("the source model is skinned already")
    rprims = mesh_primitives(rdoc)
    if len(rprims) != 1 or not rdoc.get("skins"):
        raise GlbError("the rigging program wrote an unexpected file")
    rnode_i, _rmesh, _rj, rprim = rprims[0]
    rattr = rprim["attributes"]
    rpos = accessor(rdoc, rbin, rattr["POSITION"]).astype(np.float64)
    joints = accessor(rdoc, rbin, rattr["JOINTS_0"]).astype(np.uint16)
    weights = accessor(rdoc, rbin, rattr["WEIGHTS_0"]).astype(np.float32)
    sprims = mesh_primitives(sdoc)
    if not sprims:
        raise GlbError("the source model has no mesh")
    if len({node for node, _m, _j, _p in sprims}) != 1:
        raise GlbError("the source model has several mesh nodes")
    positions = [accessor(sdoc, sbin, prim["attributes"]["POSITION"]).astype(np.float64) for _n, _m, _j, prim in sprims]
    allpos = np.concatenate(positions)
    diag = float(np.linalg.norm(allpos.max(0) - allpos.min(0)))
    index = map_vertices(allpos, rpos, diag)
    if index is None:
        raise GlbError("the rigged vertices do not match the source model's")

    doc = copy.deepcopy(sdoc)
    b = Builder(doc, sbin)
    offset = 0
    for (_node_i, mesh_i, j, _prim), pos in zip(sprims, positions):
        part = index[offset:offset + len(pos)]
        offset += len(pos)
        prim = doc["meshes"][mesh_i]["primitives"][j]
        prim["attributes"]["JOINTS_0"] = b.add(joints[part], "VEC4", 5123, 34962)
        prim["attributes"]["WEIGHTS_0"] = b.add(weights[part], "VEC4", 5126, 34962)
    # The bones: the raw file's nodes other than its mesh node, appended; the skin points at them.
    base = len(doc.get("nodes") or [])
    rnodes = rdoc["nodes"]
    remap = {}
    for i, _node in enumerate(rnodes):
        if i != rnode_i:
            remap[i] = base + len(remap)
    for i, node in enumerate(rnodes):
        if i == rnode_i:
            continue
        new = {k: v for k, v in node.items() if k not in ("mesh", "skin", "children")}
        kids = [remap[c] for c in node.get("children") or [] if c in remap]
        if kids:
            new["children"] = kids
        doc.setdefault("nodes", []).append(new)
    rskin = rdoc["skins"][rnodes[rnode_i].get("skin", 0)]
    ibm = accessor(rdoc, rbin, rskin["inverseBindMatrices"]).astype(np.float32)
    skin = {"name": "Armature", "joints": [remap[j] for j in rskin["joints"]],
            "inverseBindMatrices": b.add(ibm, "MAT4", 5126)}
    roots = [remap[n] for n in ((rdoc.get("scenes") or [{}])[rdoc.get("scene", 0)].get("nodes") or []) if n in remap]
    if "skeleton" in rskin and rskin["skeleton"] in remap:
        skin["skeleton"] = remap[rskin["skeleton"]]
    doc["skins"] = [skin]
    mesh_node = sprims[0][0]
    doc["nodes"][mesh_node]["skin"] = 0
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["nodes"] = [*scene.get("nodes", []), *roots]
    doc.setdefault("asset", {})["generator"] = "Spellcast3D rigging (SkinTokens)"
    doc["buffers"][0]["byteLength"] = len(b.bin) + (-len(b.bin) % 4)
    write_glb(target, doc, bytes(b.bin))
    triangles = sum(int(doc["accessors"][p["indices"]]["count"]) // 3 if "indices" in p else 0
                    for _n, _m, _j, p in sprims)
    return {"bones": len(skin["joints"]), "vertices": int(len(allpos)), "triangles": triangles,
            "textured": bool(sdoc.get("textures") or sdoc.get("images")), "roots": len(roots)}


def raw_stats(raw: Path) -> dict[str, Any]:
    doc, binary = read_glb(raw)
    prims = mesh_primitives(doc)
    verts = sum(int(doc["accessors"][p["attributes"]["POSITION"]]["count"]) for _n, _m, _j, p in prims)
    skins = doc.get("skins") or [{}]
    return {"bones": len(skins[0].get("joints") or []), "vertices": verts, "textured": False, "triangles": None}


def source_vertices(path: Path) -> int:
    try:
        doc, _b = read_glb(path)
        return sum(int(doc["accessors"][p["attributes"]["POSITION"]]["count"]) for _n, _m, _j, p in mesh_primitives(doc))
    except Exception:
        return REFERENCE_VERTICES


# ---- the server ------------------------------------------------------------------------------------------------------
class Rigger:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[bytes] | None = None
        self.cancel = threading.Event()
        self.started = 0.0
        self.expected = EXPECTED["vulkan"]
        self.phase = "idle"
        self.tail: list[str] = []
        self.busy = False
        self.icd_file: str | None = None
        if args.vulkan_icd:
            folder = tempfile.mkdtemp(prefix="sc3d-skintokens-icd-")
            self.icd_file = os.path.join(folder, "radeon_icd.json")
            with open(self.icd_file, "w", encoding="utf-8") as f:
                json.dump({"file_format_version": "1.0.1",
                           "ICD": {"library_path": args.vulkan_icd, "api_version": "1.3.0"}}, f)

    # progress ----------------------------------------------------------------------------------------------------
    def progress(self) -> dict[str, Any]:
        if not self.busy:
            return {"fraction": 0.0, "message": "Ready", "busy": False}
        took = time.monotonic() - self.started
        clock = f"{int(took // 60)}:{int(took % 60):02d}"
        if self.phase == "start":
            return {"fraction": 0.01, "message": f"Starting SkinTokens… {clock}", "busy": True}
        if self.phase == "load":
            return {"fraction": 0.02, "message": f"Loading the rigging models… {clock}", "busy": True}
        if self.phase in ("rig", "skin", "decode"):
            # The skeleton's tokens take most of the time; the skin codes and their decoding follow. The bar moves
            # with the time the whole rig usually takes, held inside its part's share.
            low, high, words = {"rig": (0.04, 0.70, "Finding the skeleton"),
                                "skin": (0.70, 0.88, "Working out the skin weights"),
                                "decode": (0.88, 0.94, "Decoding the skin weights")}[self.phase]
            share = min(high, max(low, 0.04 + 0.90 * took / max(self.expected, 1.0)))
            # (How long the skeleton takes depends on how many bones it finds: a minute to half an hour.)
            return {"fraction": share, "message": f"{words}… {clock}", "busy": True}
        if self.phase == "merge":
            return {"fraction": 0.95, "message": "Putting the skeleton into the textured model…", "busy": True}
        return {"fraction": 0.0, "message": "Working…", "busy": True}

    def _read(self, stream: Any) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if not line:
                continue
            print(line, flush=True)
            self.tail = (self.tail + [line])[-LOG_TAIL:]
            if line.startswith("ggml_vulkan") or line.startswith("load_backend"):
                self.phase = "load" if self.phase == "start" else self.phase
            if "[skintokens-profile] model.load.total" in line:
                self.phase = "rig"
            elif "qwen.generate_rig_tokens" in line:
                self.phase = "skin"
            elif "model.rig.token_generation" in line or "qwen.generate_skin_codes" in line:
                self.phase = "decode"

    # work ---------------------------------------------------------------------------------------------------------
    def rig(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.lock.acquire(blocking=False):
            return 409, {"kind": "busy", "detail": "SkinTokens is busy with another model."}
        try:
            return self._rig(body)
        finally:
            self.busy = False
            self.proc = None
            self.phase = "idle"
            self.lock.release()

    def _inside_projects(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(Path(self.args.projects_root).resolve())
            return True
        except ValueError:
            return False

    def _rig(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mesh = Path(str(body.get("mesh_path") or ""))
        out_dir = Path(str(body.get("out_dir") or ""))
        device = body.get("device") if body.get("device") in ("vulkan", "cpu") else "vulkan"
        if not mesh.is_file() or not self._inside_projects(mesh):
            return 400, {"kind": "failed", "detail": "The model to rig is missing."}
        if not out_dir.is_dir() or not self._inside_projects(out_dir):
            return 400, {"kind": "failed", "detail": "The rig's folder is missing."}
        raw = out_dir / "skintokens.raw.glb"
        target = out_dir / "rig.glb"
        argv = [self.args.bin, "rig", self.args.models, str(mesh), str(raw), "--device", device]
        if body.get("postprocess"):
            argv.append("--postprocess")
        if self.args.loader:
            argv = [self.args.loader, *(["--library-path", self.args.libs] if self.args.libs else []), *argv]
        env = dict(os.environ)
        env["SKINTOKENS_PROFILE"] = "1"
        if self.icd_file:
            env["VK_ICD_FILENAMES"] = self.icd_file
            env["VK_DRIVER_FILES"] = self.icd_file
        self.cancel.clear()
        self.tail = []
        self.busy = True
        self.phase = "start"
        self.started = time.monotonic()
        self.expected = EXPECTED[device]
        log(f"rigging {mesh} on {device}: {' '.join(argv)}")
        try:
            self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, start_new_session=True,
                                         # ggml finds its backends (Vulkan, the CPU's) beside the program or in the
                                         # working folder; started through a loader, only the latter is the
                                         # program's folder
                                         cwd=str(Path(self.args.bin).parent))
        except OSError as e:
            return 500, {"kind": "failed", "detail": f"SkinTokens could not be started ({e})."}
        log(f"SkinTokens pid {self.proc.pid}")
        reader = threading.Thread(target=self._read, args=(self.proc.stdout,), daemon=True)
        reader.start()
        code = self.proc.wait()
        reader.join(timeout=5)
        took = time.monotonic() - self.started
        if self.cancel.is_set():
            raw.unlink(missing_ok=True)
            return 499, {"kind": "cancelled", "detail": "Cancelled."}
        if code != 0 or not raw.is_file():
            raw.unlink(missing_ok=True)
            text = "\n".join(self.tail[-12:])
            low = text.lower()
            if code == -signal.SIGKILL or "out of memory" in low or "outofdevicememory" in low or "bad_alloc" in low:
                return 500, {"kind": "oom", "detail": "SkinTokens ran out of memory (graphics card or RAM). Close "
                                                      "other programs, or rig the baked low poly, and try again."}
            if device == "vulkan" and ("vulkan" in low or "vk_" in low or "no device" in low):
                return 500, {"kind": "vulkan", "detail": "SkinTokens could not use the graphics card (Vulkan): "
                             + (self.tail[-1] if self.tail else f"exit code {code}") + ". Pick Device: CPU and try "
                             "again."}
            last = " | ".join(line for line in self.tail[-3:] if line)
            return 500, {"kind": "failed", "detail": f"SkinTokens stopped with exit code {code}."
                         + (f" Its last words: {last}" if last else "")}
        self.phase = "merge"
        warning = None
        try:
            stats = merge(mesh, raw, target)
            raw.unlink(missing_ok=True)
        except Exception as e:      # the rig stays usable, only without the source's textures
            log(f"could not lay the rig into the source model ({e}); keeping SkinTokens' own file")
            os.replace(raw, target)
            stats = raw_stats(target)
            warning = (f"The rig could not be laid into the textured model ({e}), so the rigged model has "
                       "SkinTokens' plain material instead of the textures.")
        if stats.get("bones", 0) < 5:
            warning = ((warning + " ") if warning else "") + ("SkinTokens found only "
                       f"{stats.get('bones', 0)} bone(s): this model may not suit automatic rigging (it rigs "
                       "characters and animals best).")
        log(f"rigged in {took:.0f} s: {stats}")
        return 200, {"glb": str(target), "seconds": round(took, 1), "warning": warning, **stats}

    def stop(self) -> bool:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        self.cancel.set()
        try:
            os.killpg(proc.pid, signal.SIGTERM)     # its own session: the program this server started, nothing else
        except ProcessLookupError:
            return True
        def later() -> None:
            time.sleep(5)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        threading.Thread(target=later, daemon=True).start()
        return True


def make_handler(rigger: Rigger, server_box: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return {}
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            if self.path == "/spellcast/health":
                self._send(200, {"ready": True})
            elif self.path == "/spellcast/progress":
                self._send(200, rigger.progress())
            else:
                self._send(404, {"detail": "not found"})

        def do_POST(self) -> None:
            body = self._body()
            if self.path == "/spellcast/rig":
                status, data = rigger.rig(body)
                self._send(status, data)
            elif self.path == "/spellcast/cancel":
                self._send(200, {"cancelling": rigger.stop()})
            elif self.path == "/spellcast/shutdown":
                rigger.stop()
                self._send(200, {"stopping": True})
                threading.Thread(target=server_box["server"].shutdown, daemon=True).start()
            else:
                self._send(404, {"detail": "not found"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--projects-root", required=True)
    parser.add_argument("--loader", default="")
    parser.add_argument("--libs", default="")
    parser.add_argument("--vulkan-icd", default="")
    args = parser.parse_args()
    rigger = Rigger(args)
    box: dict[str, Any] = {}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(rigger, box))
    server.daemon_threads = True
    box["server"] = server

    def on_signal(_sig: int, _frame: Any) -> None:
        rigger.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    log(f"SkinTokens server ready on 127.0.0.1:{args.port} (program {args.bin})")
    server.serve_forever()
    rigger.stop()
    log("SkinTokens server stopped")


if __name__ == "__main__":
    sys.exit(main())
