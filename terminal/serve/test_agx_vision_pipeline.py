"""Unit tests for opt-in ViT CUDA Graph, zero-copy output, pipeline depth, and FP8 TC propagation."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve.agx import vision_lazy  # noqa: E402

_PIPELINE_ENV_KEYS = (
    "STRATA_VIT_CUDA_GRAPH",
    "STRATA_VISION_ZERO_COPY_OUT",
    "STRATA_VISION_PIPELINE_DEPTH",
    "STRATA_VIT_FP8_TC",
    "STRATA_VIT_FP8_PROTECT_ENDS",
    "STRATA_VIT_FA2_HD72",
    "STRATA_VIT_FP8_FA2",
    "STRATA_VIT_FP8_FA2_PROTECT_ENDS",
    "STRATA_VIT_INT8_TC",
    "STRATA_VIT_INT8_PROTECT_ENDS",
    "STRATA_VISION_LOW_PRIO_STREAM",
    "STRATA_VIT_FP8_FAST_ACCUM",
    "STRATA_VIT_FP8_F16_OUT",
    "STRATA_VIT_FP8_OUT_F16",
    "STRATA_VIT_ROWS",
    "STRATA_VISION_ZERO_DOWNSCALE",
    "STRATA_VISION_SHM_IPC",
    "STRATA_VISION_CUDA_IPC",
    "STRATA_VISION_TEX_HW",
)


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _PIPELINE_ENV_KEYS}


def test_pipeline_defaults_strictly_off() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        assert vision_lazy.vit_cuda_graph_enabled() is False
        assert vision_lazy.vision_zero_copy_out_enabled() is False
        assert vision_lazy.vision_pipeline_depth() == 1
        assert vision_lazy.vit_fp8_tc_mode() == 0
        assert vision_lazy.vit_fp8_protect_ends_level() == 0
        assert vision_lazy.vit_fa2_hd72_enabled() is False
        assert vision_lazy.vit_fp8_fa2_enabled() is False
        assert vision_lazy.vit_int8_tc_enabled() is False
        assert vision_lazy.vision_low_prio_stream_enabled() is False
        assert vision_lazy.vit_fp8_fast_accum_enabled() is True
        assert vision_lazy.vit_fp8_fast_accum_enabled(cfg_env={"STRATA_VIT_FP8_FAST_ACCUM": "0"}) is False
        assert vision_lazy.vit_fp8_f16_out_enabled() is False
        assert vision_lazy.vit_fp8_out_f16_enabled() is False
        assert vision_lazy.vision_tex_hw_mode_env() == 0
        assert vision_lazy.vit_rows_env() == 0

        cfg = {"vision": {"gpu": True}, "env": {}}
        out = vision_lazy.apply_vision_max_tokens_cfg(cfg)
        assert out is cfg
        assert "env" not in out["vision"]


def test_pipeline_propagates_from_cfg_env_and_clamps() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        cfg = {
            "vision": {"gpu": True},
            "env": {
                "STRATA_VIT_CUDA_GRAPH": "1",
                "STRATA_VISION_ZERO_COPY_OUT": "true",
                "STRATA_VISION_PIPELINE_DEPTH": "9",
                "STRATA_VIT_FP8_TC": "3",
                "STRATA_VIT_FP8_PROTECT_ENDS": "2",
            },
        }
        out = vision_lazy.apply_vision_max_tokens_cfg(cfg)
        v_env = out["vision"]["env"]
        assert v_env["STRATA_VIT_CUDA_GRAPH"] == "1"
        assert v_env["STRATA_VISION_ZERO_COPY_OUT"] == "1"
        assert v_env["STRATA_VISION_PIPELINE_DEPTH"] == "2"
        assert v_env["STRATA_VIT_FP8_TC"] == "3"
        assert v_env["STRATA_VIT_FP8_PROTECT_ENDS"] == "2"


def test_pipeline_propagates_from_os_environ_and_preserves_explicit_vision_env() -> None:
    patched = _clean_env()
    patched.update(
        {
            "STRATA_VIT_CUDA_GRAPH": "1",
            "STRATA_VISION_ZERO_COPY_OUT": "1",
            "STRATA_VISION_PIPELINE_DEPTH": "2",
            "STRATA_VIT_FP8_TC": "3",
            "STRATA_VIT_FP8_PROTECT_ENDS": "3",
        }
    )
    with mock.patch.dict(os.environ, patched, clear=True):
        cfg = {
            "vision": {
                "gpu": True,
                "env": {
                    "STRATA_VIT_CUDA_GRAPH": "0",
                    "STRATA_VISION_PIPELINE_DEPTH": "1",
                    "STRATA_VIT_FP8_TC": "0",
                },
            },
            "env": {},
        }
        out = vision_lazy.apply_vision_max_tokens_cfg(cfg)
        v_env = out["vision"]["env"]
        # Explicit worker overrides MUST NOT be clobbered.
        assert v_env["STRATA_VIT_CUDA_GRAPH"] == "0"
        assert v_env["STRATA_VISION_PIPELINE_DEPTH"] == "1"
        assert v_env["STRATA_VIT_FP8_TC"] == "0"
        # Unspecified keys still propagate cleanly.
        assert v_env["STRATA_VISION_ZERO_COPY_OUT"] == "1"
        assert v_env["STRATA_VIT_FP8_PROTECT_ENDS"] == "3"


def test_pipeline_coexists_with_zero_downscale_shm_and_tex_hw() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        cfg = {
            "vision": {"gpu": True},
            "env": {
                "STRATA_VISION_ZERO_DOWNSCALE": "1",
                "STRATA_VISION_SHM_IPC": "1",
                "STRATA_VISION_CUDA_IPC": "1",
                "STRATA_VISION_TEX_HW": "1",
                "STRATA_VIT_CUDA_GRAPH": "1",
                "STRATA_VISION_ZERO_COPY_OUT": "1",
                "STRATA_VISION_PIPELINE_DEPTH": "2",
            },
        }
        out = vision_lazy.apply_vision_max_tokens_cfg(cfg)
        v_env = out["vision"]["env"]
        assert out["vision"]["max_tokens"] >= 8192
        assert v_env["STRATA_VISION_ZERO_DOWNSCALE"] == "1"
        assert v_env["STRATA_VISION_SHM_IPC"] == "1"
        assert v_env["STRATA_VISION_CUDA_IPC"] == "1"
        assert v_env["STRATA_VISION_TEX_HW"] == "1"
        assert v_env["STRATA_VIT_CUDA_GRAPH"] == "1"
        assert v_env["STRATA_VISION_ZERO_COPY_OUT"] == "1"
        assert v_env["STRATA_VISION_PIPELINE_DEPTH"] == "2"


def test_pipeline_clamping_low_and_invalid_values() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        assert vision_lazy.vision_pipeline_depth(cfg_env={"STRATA_VISION_PIPELINE_DEPTH": "0"}) == 1
        assert vision_lazy.vision_pipeline_depth(cfg_env={"STRATA_VISION_PIPELINE_DEPTH": "-4"}) == 1
        assert vision_lazy.vision_pipeline_depth(cfg_env={"STRATA_VISION_PIPELINE_DEPTH": "bogus"}) == 1
        assert vision_lazy.vit_fp8_tc_mode(cfg_env={"STRATA_VIT_FP8_TC": "-1"}) == 0
        assert vision_lazy.vit_fp8_tc_mode(cfg_env={"STRATA_VIT_FP8_TC": "99"}) == 3
        assert vision_lazy.vit_fp8_protect_ends_level(cfg_env={"STRATA_VIT_FP8_PROTECT_ENDS": "99"}) == 3


def test_pipeline_propagates_fa2_fp8_int8_rows_and_fast_accum_non_clobbering() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        nv: dict[str, object] = {
            "gpu": True,
            "env": {"STRATA_VIT_ROWS": "1024", "STRATA_VIT_FA2_HD72": "0"},
        }
        cfg_env = {
            "STRATA_VIT_FA2_HD72": "1",
            "STRATA_VIT_FP8_FA2": "1",
            "STRATA_VIT_FP8_FA2_PROTECT_ENDS": "2",
            "STRATA_VIT_INT8_TC": "1",
            "STRATA_VIT_INT8_PROTECT_ENDS": "2",
            "STRATA_VISION_LOW_PRIO_STREAM": "1",
            "STRATA_VIT_FP8_FAST_ACCUM": "1",
            "STRATA_VIT_FP8_F16_OUT": "1",
            "STRATA_VIT_FP8_OUT_F16": "1",
            "STRATA_VISION_TEX_HW": "2",
            "STRATA_VIT_ROWS": "2048",
        }
        assert vision_lazy.propagate_vision_pipeline_env(nv, cfg_env=cfg_env) is True
        v_env = nv["env"]
        assert isinstance(v_env, dict)
        # Explicit worker overrides preserved (non-clobbering!).
        assert v_env["STRATA_VIT_ROWS"] == "1024"
        assert v_env["STRATA_VIT_FA2_HD72"] == "0"
        # Missing keys propagated cleanly!
        assert v_env["STRATA_VIT_FP8_FA2"] == "1"
        assert v_env["STRATA_VIT_FP8_FA2_PROTECT_ENDS"] == "2"
        assert v_env["STRATA_VIT_INT8_TC"] == "1"
        assert v_env["STRATA_VIT_INT8_PROTECT_ENDS"] == "2"
        assert v_env["STRATA_VISION_LOW_PRIO_STREAM"] == "1"
        assert v_env["STRATA_VIT_FP8_FAST_ACCUM"] == "1"
        assert v_env["STRATA_VIT_FP8_OUT_F16"] == "1"
        assert v_env["STRATA_VISION_TEX_HW"] == "2"


def test_pipeline_propagates_explicit_fast_accum_zero_and_legacy_f16_out_alias() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        nv: dict[str, object] = {"gpu": True}
        changed = vision_lazy.propagate_vision_pipeline_env(
            nv,
            cfg_env={
                "STRATA_VIT_FP8_FAST_ACCUM": "0",
                "STRATA_VIT_FP8_F16_OUT": "1",
            },
        )
        assert changed is True
        v_env = nv["env"]
        assert isinstance(v_env, dict)
        assert v_env["STRATA_VIT_FP8_FAST_ACCUM"] == "0"
        assert v_env["STRATA_VIT_FP8_OUT_F16"] == "1"
        assert "STRATA_VIT_FP8_F16_OUT" not in v_env


def test_apply_vision_lazy_env_propagates_agx_backend_for_hip() -> None:
    with mock.patch.dict(os.environ, _clean_env(), clear=True):
        cfg = {"backend": "hip", "vision": {"gpu": True, "cuda_devices": [0, 1]}, "env": {}}
        out = vision_lazy.apply_vision_lazy_env(cfg)
        assert out["vision"]["_agx_backend"] == "hip"
