"""Adversarial soundness gate for structured JSON output, LaTeX escape repair, <think> stripping,
finish_reason='length' preservation, and missing-jsonschema fail-loud behavior."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

try:
    from hypothesis import given, settings, strategies as st
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("hypothesis is not installed") from exc

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import structured  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


STRICT_SCHEMA = {
    "type": "object",
    "properties": {
        "formula": {"type": "string"},
        "steps": {"type": "integer", "minimum": 1, "maximum": 100},
        "verified": {"type": "boolean"},
    },
    "required": ["formula", "steps", "verified"],
    "additionalProperties": False,
}

STRICT_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "math_proof", "strict": True, "schema": STRICT_SCHEMA},
}


class TestStructuredGrammarSoundness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = ByteTokenizer()
        cls.valid_payload = {"formula": "a + b = c", "steps": 3, "verified": True}
        cls.engine = MockEngine(cls.tok, json.dumps(cls.valid_payload), max_context=16384)
        cls.svc = Service(
            cls.engine,
            cls.tok,
            ChatTemplate(TERMINAL_DIR / "serve" / "chat_template.jinja"),
        )
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path: str, body: dict) -> tuple[int, str | dict]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as err:
            resp = err
        with resp:
            raw = resp.read().decode("utf-8")
            if "event-stream" in resp.headers.get("Content-Type", ""):
                return resp.status, raw
            return resp.status, json.loads(raw)

    def _chat(self, script: str, *, response_format: dict | None = None, **kwargs) -> tuple[int, str | dict]:
        self.engine = self.svc.engine = MockEngine(self.tok, script, max_context=16384)
        body = {
            "messages": [{"role": "user", "content": "Produce structured proof."}],
            "response_format": STRICT_FORMAT if response_format is None else response_format,
            "reasoning_effort": "none",
            **kwargs,
        }
        return self._post("/v1/chat/completions", body)

    def test_malformed_and_schema_violating_generations_never_pass_or_stream_deltas(self) -> None:
        adversarial = [
            "",
            "Plain prose with no JSON braces at all.",
            "[]",
            "[1, 2, 3]",
            '"just a string"',
            "null",
            '{"formula": "x", "steps": 1, "verified": true',  # truncated brace
            '{"formula": "x", "steps": 1, "verified": true,}',  # trailing comma
            '{"formula": "x", "formula": "y", "steps": 1, "verified": true}',  # duplicate key
            '{"formula": "x", "steps": NaN, "verified": true}',  # NaN constant
            '{"formula": "x", "steps": Infinity, "verified": true}',  # Infinity constant
            '{"formula": "x", "steps": 1e999, "verified": true}',  # float overflow -> Inf
            '{"formula": "x", "steps": 0, "verified": true}',  # minimum violation
            '{"formula": "x", "steps": "3", "verified": true}',  # wrong type
            '{"formula": "x", "steps": 3}',  # missing required
            '{"formula": "x", "steps": 3, "verified": true, "extra": 1}',  # additionalProperties
        ]
        for script in adversarial:
            with self.subTest(script=script):
                code, reply = self._chat(script)
                self.assertEqual(code, 502)
                self.assertEqual(reply["error"]["code"], "structured_output_failed")
                _, raw_sse = self._chat(script, stream=True)
                self.assertIn('"structured_output_failed"', raw_sse)
                self.assertNotIn('"delta"', raw_sse)
                self.assertIn("data: [DONE]", raw_sse)

    def test_missing_jsonschema_fails_loud_before_engine_load_on_chat_and_responses(self) -> None:
        with mock.patch.object(structured, "_jsonschema", False), mock.patch.object(self.svc, "load") as load_mock:
            code, reply = self._chat(json.dumps(self.valid_payload))
            self.assertEqual(code, 502)
            self.assertEqual(reply["error"]["code"], "structured_output_failed")
            self.assertIn("jsonschema", reply["error"]["message"])

            code_r, reply_r = self._post(
                "/v1/responses",
                {
                    "input": "Produce structured proof.",
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "math_proof",
                            "strict": True,
                            "schema": STRICT_SCHEMA,
                        }
                    },
                },
            )
            self.assertEqual(code_r, 502)
            self.assertIn("jsonschema", json.dumps(reply_r))
            load_mock.assert_not_called()

        # json_object remains stdlib-only even without jsonschema
        with mock.patch.object(structured, "_jsonschema", False):
            code_obj, reply_obj = self._chat('{"ok": true}', response_format={"type": "json_object"})
            self.assertEqual(code_obj, 200)
            self.assertEqual(json.loads(reply_obj["choices"][0]["message"]["content"]), {"ok": True})

    def test_thinking_traces_and_unclosed_think_never_leak_into_structured_json(self) -> None:
        # Closed <think> containing decoy valid JSON must be ignored in favor of post-</think> answer
        decoy = json.dumps({"formula": "DECOY_WRONG", "steps": 99, "verified": False})
        real = json.dumps(self.valid_payload)

        for raw in (
            f"<think>{decoy}</think>\n{real}",
            f"<think>step 1 {decoy}</think>\n<think>step 2 \"unclosed quote</think>{real}",
            f"Prompt-opened thought with {decoy} and \"half quote.</think>\n{real}",
            f"{decoy}</think>\n{real}",
        ):
            with self.subTest(raw=raw[:40]):
                extracted = structured.extract_json(raw)
                self.assertEqual(json.loads(extracted), self.valid_payload)

        # Unclosed <think> must return empty and fail validation even if finish_reason == "stop"
        _, validator = structured.prepare_format(STRICT_FORMAT, [{"role": "user", "content": "x"}])
        for unclosed in (
            f"<think>{real}",
            f"Preface <think>still thinking {real}",
        ):
            self.assertEqual(structured.extract_json(unclosed), "")
            with self.assertRaises(structured.StructuredOutputError):
                structured.validated_json(unclosed, validator, "stop")

        # Literal <think> / </think> inside valid JSON string values must stay intact,
        # including after prompt-opened reasoning (`Consider.</think>\n{...}`) or leading prose (`Here it is: {...}`)
        literal_obj = {"formula": "Use <think> and </think> tags carefully", "steps": 2, "verified": True}
        for wrapped in (
            json.dumps(literal_obj),
            f"Consider.</think>\n{json.dumps(literal_obj)}",
            f"Here it is: {json.dumps(literal_obj)}",
        ):
            with self.subTest(wrapped=wrapped[:32]):
                out = structured.validated_json(wrapped, validator, "stop")
                self.assertEqual(json.loads(out), literal_obj)

    def test_finish_reason_length_preserved_and_never_repaired_as_complete(self) -> None:
        fmt_repair = {**STRICT_FORMAT, "repair_latex_escapes": True}
        _, validator = structured.prepare_format(fmt_repair, [{"role": "user", "content": "x"}])

        # Even if text happens to contain a syntactically complete JSON prefix, finish="length" MUST fail loud
        with self.assertRaises(structured.StructuredOutputError) as ctx:
            structured.validated_json(json.dumps(self.valid_payload), validator, "length")
        self.assertEqual(ctx.exception.finish_reason, "length")
        self.assertIn("finish_reason=length", str(ctx.exception))

        # HTTP non-stream + stream truncation preserves finish_reason=length diagnostic
        code, reply = self._chat(json.dumps(self.valid_payload), max_tokens=6)
        self.assertEqual(code, 502)
        self.assertIn("finish_reason=length", reply["error"]["message"])

        _, raw_sse = self._chat(json.dumps(self.valid_payload), max_tokens=6, stream=True)
        self.assertIn("finish_reason=length", raw_sse)
        self.assertNotIn('"delta"', raw_sse)

    def test_latex_escape_repair_string_scoping_and_bf_macro_disambiguation(self) -> None:
        fmt_no_repair = STRICT_FORMAT
        fmt_repair = {**STRICT_FORMAT, "repair_latex_escapes": True}

        latex_raw = r'{"formula": "\beta + \frac{1}{2} + \alpha + \begin{matrix}1\end{matrix}\nline2\t\"ok\"", "steps": 4, "verified": true}'
        self.assertEqual(self._chat(latex_raw, response_format=fmt_no_repair)[0], 502)

        code, reply = self._chat(latex_raw, response_format=fmt_repair)
        self.assertEqual(code, 200, reply)
        parsed = json.loads(reply["choices"][0]["message"]["content"])
        self.assertEqual(
            parsed["formula"],
            "\\beta + \\frac{1}{2} + \\alpha + \\begin{matrix}1\\end{matrix}\nline2\t\"ok\"",
        )
        self.assertNotIn("\x08", parsed["formula"])
        self.assertNotIn("\x0c", parsed["formula"])

        # Pure \beta / \frac (which stdlib json.loads would silently turn into \x08 / \x0c!) are repaired cleanly
        only_bf = r'{"formula": "\beta \forall x \frac{a}{b}", "steps": 1, "verified": true}'
        code2, reply2 = self._chat(only_bf, response_format=fmt_repair)
        self.assertEqual(code2, 200, reply2)
        parsed2 = json.loads(reply2["choices"][0]["message"]["content"])
        self.assertEqual(parsed2["formula"], r"\beta \forall x \frac{a}{b}")

    @settings(max_examples=150, deadline=None, derandomize=True)
    @given(
        macro=st.sampled_from([r"\alpha", r"\beta", r"\frac{1}{2}", r"\forall", r"\begin{cases}", r"\gamma_0", r"\Omega", r"\u12"]),
        prefix=st.text(alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" +-=_"), max_size=20),
        steps=st.integers(min_value=1, max_value=100),
        verified=st.booleans(),
    )
    def test_property_latex_macros_roundtrip_without_control_char_corruption(
        self, macro: str, prefix: str, steps: int, verified: bool
    ) -> None:
        _, validator = structured.prepare_format(
            {**STRICT_FORMAT, "repair_latex_escapes": True},
            [{"role": "user", "content": "x"}],
        )
        raw = (
            '{"formula":"' + prefix + " " + macro + r'\nnext_line' + '",'
            f'"steps":{steps},"verified":{"true" if verified else "false"}}}'
        )
        canonical = structured.validated_json(raw, validator, "stop")
        decoded = json.loads(canonical)
        expected_macro = macro if macro != r"\u12" else r"\u12"
        self.assertEqual(decoded["formula"], f"{prefix} {expected_macro}\nnext_line")
        self.assertEqual(decoded["steps"], steps)
        self.assertEqual(decoded["verified"], verified)


if __name__ == "__main__":
    unittest.main()
