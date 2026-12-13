# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""SkinTokens' models (the Rig stage) into models/skintokens/F16, once: the converted F16 GGUF bundle of
skin-tokens.cpp (huggingface.co/LocalAI-io/SkinTokens-GGUF, pinned revision, SHA-256 checked; about 1.2 GB).
Spellcast3D's own installer does not know this tool, so the container's entrypoint runs this before the hub.
Files that are there and were checked once (a note beside them) are not read again."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = "LocalAI-io/SkinTokens-GGUF"
REVISION = "2c55d38ffe01871c6956103926cc4a40bd7acc8a"
FILES = {
    "F16/mesh-encoder.gguf": "532710809e3db6c54389dd6489c2aa3c768244868b9c197198d06fa664214527",
    "F16/skin-vae.gguf": "dcd5859ac89bae62bcfd6b7823f9d0e2393b22364bcb19f84c1109af8e07455e",
    "F16/tokenrig.gguf": "933529dc0e550fd499e2e1ae1c574c6d5852047c04832e7207304e184901ed82",
}
NOTE = ".verified.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(dest: Path) -> int:
    note_file = dest / NOTE
    try:
        note = json.loads(note_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        note = {}
    changed = False
    for rel, digest in FILES.items():
        path = dest / rel
        stamp = f"{path.stat().st_size}:{path.stat().st_mtime_ns}" if path.is_file() else None
        if stamp and note.get(rel) == stamp:
            continue
        if not path.is_file() or sha256(path) != digest:
            from huggingface_hub import hf_hub_download
            print(f"[skintokens] downloading {rel} from {REPO} ...", flush=True)
            hf_hub_download(REPO, rel, revision=REVISION, local_dir=str(dest))
            if sha256(path) != digest:
                print(f"[skintokens] {rel}: SHA-256 differs from the pinned file; removed", flush=True)
                path.unlink(missing_ok=True)
                return 1
        note[rel] = f"{path.stat().st_size}:{path.stat().st_mtime_ns}"
        changed = True
    if changed:
        note_file.write_text(json.dumps(note, indent=1), encoding="utf-8")
    print(f"[skintokens] models ready in {dest / 'F16'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/opt/spellcast3d/models/skintokens")))
