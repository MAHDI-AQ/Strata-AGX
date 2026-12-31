"""serve/test_agx_vision_lazy.py - opt-in lazy image reader and tool-image idle fix.

    python -m pytest terminal/serve/test_agx_vision_lazy.py
"""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    apply_vision_lazy_env,
)

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "serve" / "server.py"
VISION = ROOT / "serve" / "vision.py"


def _service() -> Service:
    tok = ByteTokenizer()
    eng = MockEngine(tok, "ok", max_context=4096)
    return Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))


def _reader(elastic=True, idle=300.0, alive=True):
    return SimpleNamespace(
        elastic=elastic,
        elastic_idle_s=idle,
        alive=lambda: alive,
        unload=mock.Mock(),
    )


class VisionLazyEnv(unittest.TestCase):
    """STRATA_VISION_LAZY default OFF: unset / 0 is the identity; 1 makes the reader elastic with a long idle."""

    def test_unset_is_identity(self):
        cfg = {"vision": {"elastic": False, "max_tokens": 1024}, "backend": "cuda"}
        with mock.patch.dict(os.environ, {}, clear=True):
            out = apply_vision_lazy_env(cfg)
        self.assertIs(out, cfg)
        self.assertEqual(cfg["vision"], {"elastic": False, "max_tokens": 1024})

    def test_zero_is_identity(self):
        cfg = {"vision": {"elastic": False}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "0"}, clear=True):
            out = apply_vision_lazy_env(cfg)
        self.assertIs(out, cfg)
        self.assertFalse(cfg["vision"]["elastic"])

    def test_one_elastic_default_idle(self):
        cfg = {"vision": {"max_tokens": 1024}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            out = apply_vision_lazy_env(cfg)
        self.assertIs(out, cfg)
        self.assertIs(cfg["vision"]["elastic"], True)
        self.assertEqual(cfg["vision"]["elastic_idle_s"], 300.0)
        self.assertEqual(cfg["vision"]["max_tokens"], 1024)

    def test_one_custom_idle(self):
        cfg = {"vision": {}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_IDLE_S": "45"}, clear=True):
            apply_vision_lazy_env(cfg)
        self.assertIs(cfg["vision"]["elastic"], True)
        self.assertEqual(cfg["vision"]["elastic_idle_s"], 45.0)

    def test_one_invalid_idle_falls_back_to_default(self):
        cfg = {"vision": {}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_IDLE_S": "abc"}, clear=True):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["elastic_idle_s"], 300.0)

    def test_one_does_not_create_vision_section_when_absent(self):
        cfg = {}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            out = apply_vision_lazy_env(cfg)
        self.assertIs(out, cfg)
        self.assertNotIn("vision", cfg)
        cfg_disabled = {"ui_vision_enabled": False, "vision": None}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            apply_vision_lazy_env(cfg_disabled)
        self.assertIsNone(cfg_disabled["vision"])

    def test_vision_gpu_dev_pins_explicit_device_with_lazy(self):
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_GPU_DEV": "0"}, clear=True):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 0)
        self.assertIs(cfg["vision"]["elastic"], True)

    def test_vision_gpu_dev_auto_picks_max_free_vram(self):
        cfg = {"vision": {"gpu": True}, "args": []}
        fake_smi = "0, 8220\n1, 1400\n2, 1950\n3, 2100\n"
        with mock.patch("serve.server.subprocess.check_output", return_value=fake_smi), mock.patch.dict(
            os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_GPU_DEV": "auto"}, clear=True
        ):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 0)

    def test_vision_gpu_dev_auto_fallback_when_smi_unavailable(self):
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch("serve.server.subprocess.check_output", side_effect=OSError("no nvidia-smi")), mock.patch.dict(
            os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_GPU_DEV": "auto"}, clear=True
        ):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 2)

    def test_vision_gpu_dev_without_lazy_pins_only_gpu_true(self):
        cfg_gpu = {"vision": {"gpu": True, "elastic": False}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_GPU_DEV": "0"}, clear=True):
            apply_vision_lazy_env(cfg_gpu)
        self.assertEqual(cfg_gpu["vision"]["cuda_device"], 0)
        self.assertIs(cfg_gpu["vision"]["elastic"], False)

        cfg_cpu = {"vision": {"gpu": False}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_GPU_DEV": "0"}, clear=True):
            apply_vision_lazy_env(cfg_cpu)
        self.assertNotIn("cuda_device", cfg_cpu["vision"])

    def test_vision_gpu_dev_invalid_falls_back(self):
        for bad in ("-1", "bogus"):
            cfg = {"vision": {"gpu": True}, "args": []}
            with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_GPU_DEV": bad}, clear=True):
                apply_vision_lazy_env(cfg)
            self.assertEqual(cfg["vision"]["cuda_device"], 2)

    def test_vision_gpu_dev_auto_respects_cuda_visible_devices_indices(self):
        cfg = {"vision": {"gpu": True}, "args": []}
        fake_smi = "0, 9999\n1, 1400\n2, 1950\n3, 4200\n"
        with mock.patch("serve.server.subprocess.check_output", return_value=fake_smi), mock.patch.dict(
            os.environ,
            {
                "STRATA_VISION_LAZY": "1",
                "STRATA_VISION_GPU_DEV": "auto",
                "CUDA_VISIBLE_DEVICES": "2,3",
            },
            clear=True,
        ):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 1)

    def test_vision_gpu_dev_auto_respects_cuda_visible_devices_empty(self):
        cfg = {"vision": {"gpu": True}, "args": []}
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_VISION_LAZY": "1",
                "STRATA_VISION_GPU_DEV": "auto",
                "CUDA_VISIBLE_DEVICES": "",
            },
            clear=True,
        ):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 2)


class VisionIdleDown(unittest.TestCase):
    """_vision_idle_down: a recent picture keeps the elastic reader up; a long idle stops it."""

    def test_recent_image_is_busy(self):
        svc = _service()
        svc.vision = _reader()
        svc.vision_held = True
        svc.last_image_at = time.time()
        self.assertEqual(svc._vision_idle_down(), "busy")
        svc.vision.unload.assert_not_called()

    def test_long_idle_is_down(self):
        svc = _service()
        svc.vision = _reader(idle=300.0)
        svc.vision_held = True
        svc.last_image_at = time.time() - 1000.0
        self.assertEqual(svc._vision_idle_down(), "down")
        svc.vision.unload.assert_called_once()
        self.assertFalse(svc.vision_held)

    def test_not_elastic_is_nothing(self):
        svc = _service()
        svc.vision = _reader(elastic=False)
        svc.vision_held = True
        svc.last_image_at = time.time() - 1000.0
        self.assertEqual(svc._vision_idle_down(), "nothing")
        svc.vision.unload.assert_not_called()

    def test_force_down_even_when_recent(self):
        svc = _service()
        svc.vision = _reader()
        svc.vision_held = True
        svc.last_image_at = time.time()
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        svc.vision.unload.assert_called_once()


class VisionLazySourceGuards(unittest.TestCase):
    """Structural guarantees read from source."""

    @classmethod
    def setUpClass(cls):
        cls.lines = SERVER.read_text(encoding="utf-8").splitlines()
        cls.vision_lines = VISION.read_text(encoding="utf-8").splitlines()

    def test_tool_image_refreshes_last_image_at(self):
        svc = _service()
        reader = _reader(elastic=True, alive=True)
        reader.lock = mock.MagicMock()
        reader.lock.__enter__ = mock.Mock(return_value=None)
        reader.lock.__exit__ = mock.Mock(return_value=False)
        reader.encode = mock.Mock(return_value=("emb.bin", 16))
        reader.all_cached = mock.Mock(return_value=True)
        svc.vision = reader
        svc.last_image_at = 0.0
        msgs = [{"role": "tool", "content": [{"type": "image", "source": "img://tool"}]}]
        svc._note_unreadable_tool_images(msgs)
        self.assertGreater(svc.last_image_at, 0.0)

    def test_elastic_init_spawns_no_subprocess(self):
        at = [i for i, l in enumerate(self.lines) if l.strip() == "if not lazy and not self.elastic:"]
        self.assertTrue(at, "the elastic no-spawn guard is present")
        self.assertTrue(
            any(
                any(self.lines[j].strip() == "self._start()" for j in range(i + 1, min(i + 4, len(self.lines))))
                for i in at
            ),
            "_start() runs only when not lazy and not elastic",
        )

    def test_health_reports_images_while_unloaded(self):
        self.assertTrue(
            any('"images": svc.has_vision()' in l for l in self.lines),
            "/health reports images via svc.has_vision()",
        )
        at = [i for i, l in enumerate(self.lines) if l.strip() == "def has_vision(self) -> bool:"]
        self.assertTrue(at, "has_vision() is present")
        body = "\n".join(self.lines[at[0] : at[0] + 28])
        self.assertIn("if self.vision is not None:", body)
        self.assertIn("return True", body)

    def test_lazy_env_is_wired_into_the_config(self):
        wired_inline = any("apply_vision_lazy_env(apply_vision_defaults(with_component_engine(" in l for l in self.lines)
        wired_staged = any("cfg = apply_vision_lazy_env(cfg)" in l for l in self.lines) and any(
            "apply_vision_defaults(with_component_engine(" in l for l in self.lines
        )
        self.assertTrue(
            wired_inline or wired_staged,
            "apply_vision_lazy_env is wired at the strata config site after apply_vision_defaults",
        )

    def test_shutdown_removes_the_encoder_directory(self):
        at = [i for i, l in enumerate(self.lines) if l.strip() == "def shutdown(self):"]
        self.assertTrue(at)
        body = "\n".join(self.lines[at[0] : at[0] + 6])
        self.assertIn("self.close()", body)
        self.assertIn("shutil.rmtree(self.dir", body)

    def test_vision_pool_shutdown_also_cleans_up_workers(self):
        self.assertTrue(any("def shutdown(self)" in l for l in self.vision_lines))


class IntEnvPrecedenceTests(unittest.TestCase):
    def test_cfg_env_takes_precedence_over_process_env(self):
        from serve.agx import vision_lazy as vl_mod

        self.assertEqual(
            vl_mod._int_env("STRATA_VIT_FP8_TC", 0, 0, 3, env={"STRATA_VIT_FP8_TC": "1"}, cfg_env={"STRATA_VIT_FP8_TC": "3"}),
            3,
        )
        self.assertEqual(
            vl_mod._int_env("STRATA_VIT_FP8_TC", 0, 0, 3, env={"STRATA_VIT_FP8_TC": "2"}, cfg_env={}),
            2,
        )
        self.assertEqual(
            vl_mod._int_env("STRATA_VIT_FP8_TC", 0, 0, 3, env={"STRATA_VIT_FP8_TC": "2"}, cfg_env={"STRATA_VIT_FP8_TC": 0}),
            0,
        )


if __name__ == "__main__":
    unittest.main()
