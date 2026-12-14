#!/usr/bin/env bash
# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
#
# build_ext.sh <flex_gemm|cumesh|o_voxel>: builds one of Pixal3D's CUDA extensions for ROCm with PyTorch's hipify
# and installs it into the shared GPU venv (code/venvs/$SC_VENV, default rocm72). Pinned to the commits Spellcast3D's
# own Linux wheels are built from. Used by the Dockerfile; BUILD_DIR (default /tmp/sc3d-ext) holds the checkouts.
set -euo pipefail
NAME="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SPELLCAST_ROOT:-$(dirname "$HERE")}"
PY="$ROOT/code/venvs/${SC_VENV:-rocm72}/bin/python"
W="${BUILD_DIR:-/tmp/sc3d-ext}"; mkdir -p "$W"
ARCH="${GPU_TARGETS:-gfx1100}"
export GPU_ARCHS="$ARCH" PYTORCH_ROCM_ARCH="$ARCH" BUILD_TARGET=rocm ROCM_HOME=/opt/rocm HIP_PLATFORM=amd \
       MAX_JOBS="${MAX_JOBS:-8}" FORCE_CUDA=1 CC=gcc CXX=g++ PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH"
"$PY" -m pip install -q setuptools wheel ninja packaging
case "$NAME" in
flex_gemm)
  git clone -q https://github.com/JeffreyXiang/FlexGEMM.git "$W/flex_gemm"
  git -C "$W/flex_gemm" checkout -q -f 6f4147d7a22017f491167d2b6b37ce673566e8ee
  # ROCm's Triton has no TF32 (tl.dot(..., input_precision='tf32') fails to compile): use IEEE precision.
  sed -i 's/^allow_tf32 = True/allow_tf32 = False  # ROCm triton: tf32 not supported/' \
      "$W/flex_gemm/flex_gemm/kernels/triton/spconv/config.py"
  grep -q '^allow_tf32 = False' "$W/flex_gemm/flex_gemm/kernels/triton/spconv/config.py"
  D="$W/flex_gemm" ;;
cumesh)
  git clone -q https://github.com/IgorAherne/CuMesh.git "$W/cumesh"
  git -C "$W/cumesh" checkout -q -f 189950a5f7b8024a1bd7db8870c07c2fb5f2fa2d
  git -C "$W/cumesh" submodule update -q --init --recursive
  D="$W/cumesh"
  bash "$HERE/prep_cumesh.sh" "$D" ;;
o_voxel)
  git clone -q --filter=blob:none --no-checkout https://github.com/IgorAherne/TRELLIS.2-stableprojectorz.git "$W/ovsrc"
  git -C "$W/ovsrc" sparse-checkout set o-voxel
  git -C "$W/ovsrc" checkout -q -f ac2616fe85d2fe93abf51dfb1e1283a20be92b96
  git -C "$W/ovsrc" submodule update -q --init --recursive
  D="$W/ovsrc/o-voxel" ;;
*) echo "unknown extension: $NAME" >&2; exit 2 ;;
esac
[ -f "$D/setup.py" ] && "$PY" "$HERE/patch_setup_hip.py" "$D/setup.py"
cd "$D"
if "$PY" -m pip install --no-deps --no-build-isolation -v . > "$W/$NAME.log" 2>&1; then
  echo "BUILD-OK $NAME"
else
  echo "BUILD-FAIL $NAME"; grep -nE 'error' "$W/$NAME.log" | head -30; tail -30 "$W/$NAME.log"; exit 1
fi
