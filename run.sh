#!/usr/bin/env bash
# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
#
# ./run.sh [docker compose arguments]   (default: up -d)
# Finds this PC's GPU groups (video, render) and your user id for docker-compose.yml, then runs docker compose.
#   ./run.sh build      build the image (an hour or more; about 40 GB of disk while building)
#   ./run.sh            start it in the background; open http://127.0.0.1:7770
#   ./run.sh logs -f    follow its output          ./run.sh down    stop it
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
gid() { getent group "$1" | cut -d: -f3; }
export VIDEO_GID="${VIDEO_GID:-$(gid video)}" RENDER_GID="${RENDER_GID:-$(gid render)}"
export SPELLCAST_UID="${SPELLCAST_UID:-$(id -u)}" SPELLCAST_GID="${SPELLCAST_GID:-$(id -g)}"
if [ -z "$VIDEO_GID" ] || [ -z "$RENDER_GID" ]; then
    echo "The groups 'video' and 'render' were not found. Is the amdgpu driver installed? Set VIDEO_GID / RENDER_GID." >&2
    exit 1
fi
[ -e /dev/kfd ] || echo "Warning: /dev/kfd is missing - the ROCm kernel driver (amdgpu) is not loaded." >&2
[ $# -eq 0 ] && set -- up -d
exec docker compose "$@"
