#!/usr/bin/env bash
# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
#
# The container's start: SkinTokens' models (once), then Spellcast3D's own start script. The hub listens on
# 127.0.0.1:$SPELLCAST_PORT only (the container uses the host's network, see docker-compose.yml) and installs what is
# missing in the background - for this image: the AI models of the tools (about 113 GB at the first start).
#   SPELLCAST_PORT                 the hub's port (7770)
#   SPELLCAST_NO_INSTALL=1         start without the background installer (no model downloads; for tests)
#   SPELLCAST_SKINTOKENS_DOWNLOAD  0: do not fetch SkinTokens' models (the Rig stage then says they are missing)
set -uo pipefail
cd /opt/spellcast3d || exit 1
mkdir -p "$HOME/.cache" models/skintokens

if [ "${SPELLCAST_SKINTOKENS_DOWNLOAD:-1}" = "1" ] && [ "${SPELLCAST_NO_INSTALL:-0}" != "1" ]; then
    code/venvs/rocm72/bin/python docker/fetch_skintokens.py models/skintokens \
        || echo "[skintokens] the models could not be fetched now; the Rig stage stays unavailable until the next start"
fi

args=(--port "${SPELLCAST_PORT:-7770}")
[ "${SPELLCAST_NO_INSTALL:-0}" = "1" ] && args+=(--no-install)
exec ./run-browser/run-spellcast3d.sh "${args[@]}" "$@"
