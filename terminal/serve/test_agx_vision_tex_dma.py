"""Unit tests for `serve.agx.vision_tex_dma` (`STRATA_VISION_TEX_HW` & `STRATA_VISION_DMA_CE`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.agx import vision_tex_dma as vtex  # noqa: E402


class TestVisionTexDmaEnv(unittest.TestCase):
    def test_defaults_strictly_off(self) -> None:
        empty: dict[str, str] = {}
        self.assertEqual(vtex.vision_tex_hw_mode(env=empty), 0)
        self.assertFalse(vtex.vision_tex_hw_enabled(env=empty))
        self.assertFalse(vtex.dma_ce_enabled(env=empty))
        self.assertEqual(vtex.dma_ce_min_kib(env=empty), 64)

        nv = {"gpu": True}
        changed = vtex.propagate_vision_tex_hw_env(nv, env=empty, cfg_env={})
        self.assertFalse(changed)
        self.assertEqual(nv, {"gpu": True})

    def test_tex_hw_modes_and_aliases(self) -> None:
        for val in ("1", "true", "ON", "yes", "point"):
            self.assertEqual(vtex.vision_tex_hw_mode(env={"STRATA_VISION_TEX_HW": val}), 1)
            self.assertTrue(vtex.vision_tex_hw_enabled(env={"STRATA_VISION_TEX_HW": val}))
        for val in ("2", "linear"):
            self.assertEqual(vtex.vision_tex_hw_mode(env={"STRATA_VISION_TEX_HW": val}), 2)
            self.assertTrue(vtex.vision_tex_hw_enabled(env={"STRATA_VISION_TEX_HW": val}))
        for val in ("0", "false", "off", "no", "", "invalid"):
            self.assertEqual(vtex.vision_tex_hw_mode(env={"STRATA_VISION_TEX_HW": val}), 0)
            self.assertFalse(vtex.vision_tex_hw_enabled(env={"STRATA_VISION_TEX_HW": val}))

    def test_dma_ce_min_kib_clamping(self) -> None:
        self.assertEqual(vtex.dma_ce_min_kib(env={"STRATA_VISION_DMA_CE_MIN_KIB": "4"}), 16)
        self.assertEqual(vtex.dma_ce_min_kib(env={"STRATA_VISION_DMA_CE_MIN_KIB": "128"}), 128)
        self.assertEqual(vtex.dma_ce_min_kib(env={"STRATA_VISION_DMA_CE_MIN_KIB": "99999"}), 4096)
        self.assertEqual(vtex.dma_ce_min_kib(env={"STRATA_VISION_DMA_CE_MIN_KIB": "nan"}), 64)

    def test_propagation_preserves_existing_zero_downscale_and_overrides(self) -> None:
        nv = {"gpu": True, "env": {"STRATA_VISION_ZERO_DOWNSCALE": "1"}}
        changed = vtex.propagate_vision_tex_hw_env(
            nv,
            env={},
            cfg_env={
                "STRATA_VISION_TEX_HW": "1",
                "STRATA_VISION_DMA_CE": "1",
                "STRATA_VISION_DMA_CE_MIN_KIB": "256",
            },
        )
        self.assertTrue(changed)
        self.assertEqual(nv["env"]["STRATA_VISION_ZERO_DOWNSCALE"], "1")
        self.assertEqual(nv["env"]["STRATA_VISION_TEX_HW"], "1")
        self.assertEqual(nv["env"]["STRATA_VISION_DMA_CE"], "1")
        self.assertEqual(nv["env"]["STRATA_VISION_DMA_CE_MIN_KIB"], "256")

    def test_propagation_does_not_clobber_explicit_vision_env(self) -> None:
        nv = {"gpu": True, "env": {"STRATA_VISION_TEX_HW": "2"}}
        changed = vtex.propagate_vision_tex_hw_env(
            nv, env={"STRATA_VISION_TEX_HW": "1"}, cfg_env={}
        )
        self.assertFalse(changed)
        self.assertEqual(nv["env"]["STRATA_VISION_TEX_HW"], "2")

    def test_cfg_env_explicit_zero_beats_inherited_os_environ(self) -> None:
        import os
        old = os.environ.get("STRATA_VISION_TEX_HW")
        os.environ["STRATA_VISION_TEX_HW"] = "1"
        try:
            self.assertEqual(vtex.vision_tex_hw_mode(cfg_env={"STRATA_VISION_TEX_HW": "0"}), 0)
            nv = {"gpu": True}
            changed = vtex.propagate_vision_tex_hw_env(nv, cfg_env={"STRATA_VISION_TEX_HW": "0"})
            self.assertFalse(changed)
            self.assertNotIn("env", nv)
        finally:
            if old is None:
                os.environ.pop("STRATA_VISION_TEX_HW", None)
            else:
                os.environ["STRATA_VISION_TEX_HW"] = old

    def test_dma_ce_dual_read_legacy_alias_and_precedence(self) -> None:
        # Legacy alias behaves identically when canonical is unset
        self.assertTrue(vtex.dma_ce_enabled(env={"STRATA_VULCAN_DMA_CE": "1"}))
        self.assertEqual(vtex.dma_ce_min_kib(env={"STRATA_VULCAN_DMA_CE_MIN_KIB": "256"}), 256)
        # Canonical takes strict precedence over legacy (including explicit 0 disabling legacy 1)
        self.assertFalse(
            vtex.dma_ce_enabled(env={"STRATA_VISION_DMA_CE": "0", "STRATA_VULCAN_DMA_CE": "1"})
        )
        self.assertEqual(
            vtex.dma_ce_min_kib(env={"STRATA_VISION_DMA_CE_MIN_KIB": "32", "STRATA_VULCAN_DMA_CE_MIN_KIB": "512"}),
            32,
        )
        # Propagation emits canonical flag names even when triggered via legacy alias
        nv = {"gpu": True}
        changed = vtex.propagate_vision_tex_hw_env(
            nv,
            env={"STRATA_VULCAN_DMA_CE": "1", "STRATA_VULCAN_DMA_CE_MIN_KIB": "192"},
            cfg_env={},
        )
        self.assertTrue(changed)
        self.assertEqual(nv["env"]["STRATA_VISION_DMA_CE"], "1")
        self.assertEqual(nv["env"]["STRATA_VISION_DMA_CE_MIN_KIB"], "192")

    def test_install_exports_helpers(self) -> None:
        ns: dict[str, object] = {}
        vtex.install(ns)
        for key in (
            "vision_tex_hw_mode",
            "vision_tex_hw_enabled",
            "dma_ce_enabled",
            "dma_ce_min_kib",
            "propagate_vision_tex_hw_env",
        ):
            self.assertIn(key, ns)


if __name__ == "__main__":
    unittest.main()
