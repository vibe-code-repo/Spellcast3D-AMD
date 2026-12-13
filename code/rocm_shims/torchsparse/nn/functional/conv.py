# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""conv_config stand-in (only what TriFlow's gather-scatter switch touches; it has no effect here)."""
from types import SimpleNamespace


class _Config(SimpleNamespace):
    def __init__(self, other=None):
        super().__init__(**(vars(other) if other is not None else {"dataflow": None}))


class conv_config:
    _default = _Config()
    _global = None

    @classmethod
    def get_default_conv_config(cls):
        return cls._default

    @classmethod
    def set_global_conv_config(cls, config):
        cls._global = config
