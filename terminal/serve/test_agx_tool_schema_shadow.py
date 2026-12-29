"""Unit tests for `serve.agx.tool_schema_shadow` (Tool-Schema Shadow-JSON/XML Seeder)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.agx import tool_schema_shadow as tss  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402


class ToolSpecialTokenizer(ByteTokenizer):
    """Tokenizer with dedicated special tokens for `<tool_call>` and `</tool_call>`."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<tool_call>", "</tool_call>"]
    ALWAYS = ()  # Only recognized when parse_special=True (catches parse_special=False bugs!)

    def __init__(self) -> None:
        super().__init__()
        self.last_parse_special: bool | None = None

    def encode(self, text, parse_special=False, plain=()):
        self.last_parse_special = bool(parse_special)
        return super().encode(text, parse_special=parse_special, plain=plain)

    @property
    def tool_open_id(self) -> int:
        return 256 + self.SPECIALS.index("<tool_call>")

    @property
    def tool_close_id(self) -> int:
        return 256 + self.SPECIALS.index("</tool_call>")


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace old_string with new_string in file_path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {"type": "string"},
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "line_count": {"type": "integer"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "1-arg tool.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

HERMES_TMPL = "{% if tools %}<tool_call>{\"name\": name, \"arguments\": args | tojson}</tool_call>{% endif %}"
QWEN4_TMPL = "{% if tools %}<tool_call>\n<function=edit_file>\n<parameter=path>\n</parameter>\n</function>\n</tool_call>{% endif %}"


class TestToolSchemaShadow(unittest.TestCase):
    def setUp(self) -> None:
        tss.clear_schema_cache()

    def test_hermes_json_extraction_required_first_and_1arg_tool(self) -> None:
        self.assertEqual(tss.detect_tool_dialect(HERMES_TMPL), "json")
        segs = tss.build_tool_schema_segments(SAMPLE_TOOLS, "json")
        # Required parameter `file_path` comes BEFORE optional `notes`.
        self.assertTrue(any('"name": "edit_file", "arguments": {"file_path": "' in s for s in segs))
        self.assertTrue(any('"name":"edit_file","arguments":{"file_path":"' in s for s in segs))
        self.assertTrue(any('", "old_string": "' in s for s in segs))
        self.assertTrue(any('", "new_string": "' in s for s in segs))
        # Integer field omits opening string quote.
        self.assertTrue(any('", "line_count": ' in s and not s.endswith('"') for s in segs))
        # 1-arg tool (`read_file`) MUST be included.
        self.assertTrue(any('"name": "read_file", "arguments": {"path": "' in s for s in segs))
        self.assertTrue(any('"}}\n</tool_call>' in s for s in segs))

    def test_qwen4_xml_extraction_and_dialect_aware_special_tokens(self) -> None:
        self.assertEqual(tss.detect_tool_dialect(QWEN4_TMPL), "xml")
        segs = tss.build_tool_schema_segments(SAMPLE_TOOLS, "xml")
        self.assertIn("<tool_call>\n<function=edit_file>\n<parameter=file_path>\n", segs)
        self.assertIn("\n</parameter>\n<parameter=old_string>\n", segs)
        self.assertIn("\n</parameter>\n<parameter=new_string>\n", segs)
        self.assertIn("\n</parameter>\n</function>\n</tool_call>", segs)
        self.assertIn("<tool_call>\n<function=read_file>\n<parameter=path>\n", segs)

        tok = ToolSpecialTokenizer()
        ids = tss.encode_tool_schema_ids(tok, SAMPLE_TOOLS, "xml")
        self.assertTrue(ids)
        self.assertTrue(tok.last_parse_special, "MUST use parse_special=True (never parse_special=False)")
        # First token MUST be the exact single `<tool_call>` special token ID (not byte '<').
        self.assertEqual(ids[0], tok.tool_open_id)
        self.assertIn(tok.tool_close_id, ids)
        self.assertIn(tss.SEGMENT_BREAK, ids)
        self.assertLessEqual(len(ids), tss.MAX_TOOL_SHADOW_TOKENS)

        # Hermes JSON also uses single special tokens.
        j_ids = tss.encode_tool_schema_ids(tok, SAMPLE_TOOLS, "json")
        self.assertEqual(j_ids[0], tok.tool_open_id)
        self.assertIn(tok.tool_close_id, j_ids)

    def test_raw_byte_hash_and_bounded_lru_256(self) -> None:
        tok = ToolSpecialTokenizer()
        for i in range(300):
            tools_i = [{
                "type": "function",
                "function": {
                    "name": f"tool_{i}",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
                },
            }]
            raw = f'{{"tool": {i}}}'.encode("utf-8")
            ids = tss.encode_tool_schema_ids(tok, tools_i, "json", raw_tools_bytes=raw)
            self.assertTrue(ids)
        self.assertLessEqual(tss.schema_cache_size(), tss.MAX_CACHE_ENTRIES)
        self.assertEqual(tss.schema_cache_size(), 256)

    def test_wire_format_and_service_run_hook_zero_logit_mutation(self) -> None:
        tok = ToolSpecialTokenizer()
        # Default OFF: wire returns empty.
        with mock.patch.dict(os.environ, {"STRATA_TOOL_SHADOW": "0"}, clear=False):
            tss._refresh_env_settings()
            self.assertFalse(tss.tool_shadow_enabled())
            self.assertEqual(tss.format_tool_ids_wire({"strata_tool_shadow": [10, 20, -1, 30]}), "")

        with mock.patch.dict(os.environ, {"STRATA_TOOL_SHADOW": "1"}, clear=False):
            tss._refresh_env_settings()
            self.assertTrue(tss.tool_shadow_enabled())
            wire = tss.format_tool_ids_wire({"strata_tool_shadow": [10, 20, -1, 30]})
            self.assertEqual(wire, " tool_ids=10,20,-1,30")
            # Reject invalid non-int / <-1 values cleanly.
            self.assertEqual(tss.format_tool_ids_wire({"strata_tool_shadow": [10, -2]}), "")
            self.assertEqual(tss.format_tool_ids_wire({"strata_tool_shadow": [True]}), "")

            # Verify Service.run hook populates `strata_tool_shadow` without mutating logit_bias/grammar on tool_choice=auto.
            captured: list[dict] = []

            class DummyService:
                def __init__(self) -> None:
                    self.tok = tok
                    self.template = type("T", (), {"source": HERMES_TMPL})()

                def run(self, ids, thinking, tools, max_new, sampling, cancel, *args, **kwargs):
                    captured.append(dict(sampling))
                    return iter(())

            tss.install({"Service": DummyService})
            svc = DummyService()
            req_auto = {"tool_choice": "auto", "temperature": 0.0}
            list(svc.run([1, 2, 3], False, SAMPLE_TOOLS, 64, req_auto, None))
            self.assertEqual(len(captured), 1)
            self.assertIn("strata_tool_shadow", captured[0])
            self.assertEqual(captured[0]["strata_tool_shadow"][0], tok.tool_open_id)
            self.assertNotIn("logit_bias", captured[0])
            self.assertNotIn("grammar", captured[0])

            # tool_choice="none" skips seeding completely.
            req_none = {"tool_choice": "none", "temperature": 0.0}
            list(svc.run([1, 2, 3], False, SAMPLE_TOOLS, 64, req_none, None))
            self.assertEqual(len(captured), 2)
            self.assertNotIn("strata_tool_shadow", captured[1])

            # Also verify `serve.server.Service` has the sidecar hook installed via `agx.install_agx_extensions`.
            self.assertTrue(getattr(Service, "_agx_tool_shadow_installed", False))


if __name__ == "__main__":
    unittest.main()
