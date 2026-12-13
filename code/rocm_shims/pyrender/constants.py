# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
import enum


class RenderFlags(enum.IntFlag):
    NONE = 0
    DEPTH_ONLY = 1
    OFFSCREEN = 2
    FLIP_WIREFRAME = 4
    ALL_WIREFRAME = 8
    ALL_SOLID = 16
    SHADOWS_DIRECTIONAL = 32
    SHADOWS_POINT = 64
    SHADOWS_SPOT = 128
    SHADOWS_ALL = 224
    VERTEX_NORMALS = 256
    FACE_NORMALS = 512
    SKIP_CULL_FACES = 1024
    RGBA = 2048
    SEG = 4096
    FLAT = 8192
    SKIP_CULL_FACES_ = 16384
