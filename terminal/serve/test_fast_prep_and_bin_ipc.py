"""serve/test_fast_prep_and_bin_ipc.py - Unit & fuzz tests for STRATA_FAST_PROMPT_PREP and STRATA_BIN_TOKEN_IPC.

    python -m unittest serve.test_fast_prep_and_bin_ipc -v

Covers:
1. Bit-exact C strata_session_hash64 vs pure-Python _session_hash64_py across lengths,
   seeds, embedded NUL bytes, buffer types (bytes/bytearray/array/memoryview slices),
   and clean fallback when libnvme_streamer.so is unavailable.
2. Fail-closed O(1) hist_marks base-prefix slicing in extract_base_prefix() across
   system+user, tools+multi-turn, exact-boundary, <think> plain-span, and adversarial
   templates (asserting bit-exact parity and zero redundant re-tokenization).
3. Fork tokenizer worker pre-warm inheriting _PREFORK_TOK without disk reloads.
4. Single-pack array('i')/memoryview sharing across Merkle ladder, session_hash64,
   orjson/stdlib _json_loads_body, and binary BGENI/GENI/BGENB wire framing.
"""
from __future__ import annotations

import array
import hashlib
import json
import os
import random
import contextlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import serve.nvme_reaper as nvme_reaper  # noqa: E402
import serve.server as server  # noqa: E402
from serve.session_router import (  # noqa: E402
    MERKLE_CHUNK_TOKENS,
    _fast_cut_root_ids_from_hint,
    clear_router_caches,
    compute_merkle_h0,
    compute_merkle_ladder,
    extract_base_prefix,
)
from serve.test_batch_admit import _make_engine  # noqa: E402


class _SpecialAwareTok:
    """Minimal deterministic tokenizer supporting encode_marked, plain spans, and _special_re."""

    SPECIALS = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<think>": 151667,
        "</think>": 151668,
    }

    def __init__(self) -> None:
        self._special_re = re.compile(
            "|".join(re.escape(k) for k in sorted(self.SPECIALS, key=len, reverse=True))
        )
        self.max_special_len = max(len(k) for k in self.SPECIALS)
        self.encode_calls = 0
        self.encode_marked_calls = 0

    @staticmethod
    def _bpe_chunk(chunk: str) -> list[int]:
        if not chunk:
            return []
        # Deterministic multi-byte grouping sensitive to boundaries so any boundary bug fails parity.
        raw = chunk.encode("utf-8")
        out: list[int] = []
        i = 0
        while i < len(raw):
            if i + 1 < len(raw) and raw[i] >= 65 and raw[i + 1] >= 65:
                out.append(1000 + ((raw[i] * 31 + raw[i + 1]) % 50000))
                i += 2
            else:
                out.append(10 + raw[i])
                i += 1
        return out

    def encode_marked(self, text: str, parse_special: bool = True, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        self.encode_marked_calls += 1
        plain_spans = sorted(plain or ())
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        if not parse_special:
            return self._bpe_chunk(text), marks

        def _in_plain(pos: int) -> bool:
            for s, e in plain_spans:
                if s <= pos < e:
                    return True
            return False

        pos = 0
        for m in self._special_re.finditer(text):
            if _in_plain(m.start()):
                continue
            if m.start() > pos:
                ids.extend(self._bpe_chunk(text[pos : m.start()]))
            ids.append(self.SPECIALS[m.group(0)])
            pos = m.end()
            marks.append((pos, len(ids)))
        if pos < len(text):
            ids.extend(self._bpe_chunk(text[pos:]))
        return ids, marks

    def encode(self, text: str, parse_special: bool = True, plain=()) -> list[int]:
        self.encode_calls += 1
        ids, _ = self.encode_marked(text, parse_special=parse_special, plain=plain)
        return ids


class _QwenLikeTpl:
    source = "qwen-test-template-v1"

    def __init__(self, *, sep_newline: bool = True, emit_specials: bool = True) -> None:
        self.sep_newline = sep_newline
        self.emit_specials = emit_specials

    def render(self, messages, tools=None, add_generation_prompt: bool = False, **kwargs) -> str:
        parts: list[str] = []
        end_tok = "<|im_end|>\n" if self.sep_newline else "<|im_end|>"
        start_tok = "<|im_start|>" if self.emit_specials else "ROLE:"
        close_tok = end_tok if self.emit_specials else "\n---\n"
        for i, m in enumerate(messages):
            role = m.get("role", "user")
            content = m.get("content", "")
            if i == 0 and role == "system" and tools:
                content = f"{content}\n<tools>{json.dumps(tools, sort_keys=True)}</tools>"
            parts.append(f"{start_tok}{role}\n{content}{close_tok}")
        if add_generation_prompt:
            parts.append(f"{start_tok}assistant\n")
        return "".join(parts)


class _DummySvc:
    def __init__(self, tok: _SpecialAwareTok, tpl: _QwenLikeTpl, literals=()) -> None:
        self.tok = tok
        self.template = tpl
        self.model = "qwen4-test-model-fast-prep"
        self.literals = literals
        self.prompts = None


class TestCSessionHash64Parity(unittest.TestCase):
    @contextlib.contextmanager
    def _ensure_linux_c_hash64(self):
        if os.name == "nt":
            yield
            return
        if os.path.exists(nvme_reaper._NVME_STREAMER_SO):
            ptr_fn, bytes_fn = nvme_reaper._load_c_session_hash64()
            self.assertIsNotNone(ptr_fn, "libnvme_streamer.so must export strata_session_hash64 on Linux")
            self.assertIsNotNone(bytes_fn)
            yield
            return

        c_src = Path(__file__).with_name("nvme_streamer.c")
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        self.assertIsNotNone(cc, "A C compiler (cc/gcc/clang) is required to build nvme_streamer.c on Linux")
        orig_so = nvme_reaper._NVME_STREAMER_SO
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_so = os.path.join(tmpdir, "libnvme_streamer.so")
            subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", "-pthread", str(c_src), "-o", tmp_so],
                check=True,
                timeout=30,
            )
            nvme_reaper._NVME_STREAMER_SO = tmp_so
            nvme_reaper._C_HASH64_PTR_FN = nvme_reaper._C_HASH64_UNLOADED
            nvme_reaper._C_HASH64_BYTES_FN = nvme_reaper._C_HASH64_UNLOADED
            try:
                ptr_fn, bytes_fn = nvme_reaper._load_c_session_hash64()
                self.assertIsNotNone(ptr_fn, "compiled libnvme_streamer.so must export strata_session_hash64")
                self.assertIsNotNone(bytes_fn)
                yield
            finally:
                nvme_reaper._NVME_STREAMER_SO = orig_so
                nvme_reaper._C_HASH64_PTR_FN = nvme_reaper._C_HASH64_UNLOADED
                nvme_reaper._C_HASH64_BYTES_FN = nvme_reaper._C_HASH64_UNLOADED

    def test_c_session_hash64_fuzz_parity_all_lengths_and_buffers(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(self._ensure_linux_c_hash64())

        rng = random.Random(20261217)
        lengths = [0, 1, 2, 7, 8, 9, 15, 16, 31, 32, 33, 47, 63, 64, 65, 255, 1024, 4097, 172073]
        seeds = [0, 1, 0xDEADBEEFCAFEBABE, (1 << 64) - 1]

        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "1"}):
            for n in lengths:
                raw = rng.randbytes(n)
                for seed in seeds:
                    py_h = nvme_reaper._session_hash64_py(raw, seed)
                    c_h = nvme_reaper.session_hash64(raw, seed)
                    self.assertEqual(c_h, py_h, f"bytes mismatch len={n} seed={seed:#x}")

                ba = bytearray(raw)
                self.assertEqual(
                    nvme_reaper.session_hash64(ba, 0x123456789ABCDEF0),
                    nvme_reaper._session_hash64_py(ba, 0x123456789ABCDEF0),
                    f"bytearray mismatch len={n}",
                )
                mv_rw = memoryview(ba)
                mv_ro = memoryview(raw)
                self.assertEqual(nvme_reaper.session_hash64(mv_rw, 7), nvme_reaper._session_hash64_py(mv_rw, 7))
                self.assertEqual(nvme_reaper.session_hash64(mv_ro, 7), nvme_reaper._session_hash64_py(mv_ro, 7))

            # Embedded NUL bytes must never truncate.
            nul_payload = b"\x00\x00alpha\x00beta\x00\x00\xff\x00gamma" * 64
            self.assertEqual(
                nvme_reaper.session_hash64(nul_payload, 42),
                nvme_reaper._session_hash64_py(nul_payload, 42),
            )

            # Sliced non-zero-offset int32 array memoryview parity.
            arr = array.array("i", [rng.randint(0, 150000) for _ in range(512)])
            mv_slice = memoryview(arr).cast("B")[12:-8]
            self.assertEqual(
                nvme_reaper.session_hash64(mv_slice, 99),
                nvme_reaper._session_hash64_py(mv_slice, 99),
            )

            # tokens_hash64 parity across list, array, bytes, memoryview.
            toks = list(arr[:200])
            expected_th = nvme_reaper._session_hash64_py(struct.pack(f"<{len(toks)}i", *toks), 0)
            self.assertEqual(nvme_reaper.tokens_hash64(toks), expected_th)
            self.assertEqual(nvme_reaper.tokens_hash64(array.array("i", toks)), expected_th)
            self.assertEqual(nvme_reaper.tokens_hash64(memoryview(arr[:200]).cast("B")), expected_th)
            self.assertEqual(nvme_reaper.tokens_hash64(struct.pack(f"<{len(toks)}i", *toks)), expected_th)

    def test_c_session_hash64_fallback_when_so_missing(self) -> None:
        payload = b"fallback-payload-" * 30
        expected = nvme_reaper._session_hash64_py(payload, 123)
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "1"}):
            with mock.patch.object(nvme_reaper, "_load_c_session_hash64", return_value=(None, None)):
                self.assertEqual(nvme_reaper.session_hash64(payload, 123), expected)


class TestFastPromptPrepHistMarksCut(unittest.TestCase):
    def setUp(self) -> None:
        clear_router_caches()

    def _run_parity_case(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None,
        tpl: _QwenLikeTpl,
        literals=(),
        expect_fast_cut: bool,
        min_tokens: int = 8,
    ) -> None:
        clear_router_caches()
        tok = _SpecialAwareTok()
        svc = _DummySvc(tok, tpl, literals=literals)
        kw = {"add_generation_prompt": True}

        if literals:
            from serve.frontend import mark_think_literals, unmark_think_literals

            marked, marked_tools, changed = mark_think_literals(messages, tools, literals)
            hist_str = tpl.render(marked, tools=marked_tools, add_generation_prompt=False)
            full_str = tpl.render(marked, tools=marked_tools, add_generation_prompt=True)
            hist_plain = ()
            full_plain = ()
            if changed:
                hist_str, hp_list = unmark_think_literals(hist_str, literals)
                hist_plain = tuple(hp_list)
                full_str, fp_list = unmark_think_literals(full_str, literals)
                full_plain = tuple(fp_list)
        else:
            hist_str = tpl.render(messages, tools=tools, add_generation_prompt=False)
            full_str = tpl.render(messages, tools=tools, add_generation_prompt=True)
            hist_plain = ()
            full_plain = ()

        hist_ids, hist_marks = tok.encode_marked(hist_str, parse_special=True, plain=hist_plain)
        full_ids, _ = tok.encode_marked(full_str, parse_special=True, plain=full_plain)
        hint = (hist_str, hist_plain, tuple(hist_marks), len(full_ids))

        # Baseline (flag OFF -> full _encode_messages_no_gen_prompt).
        env_base = {
            "STRATA_BASE_PREFIX_CLONE": "1",
            "STRATA_BASE_MIN_TOKENS": str(min_tokens),
            "STRATA_FAST_PROMPT_PREP": "0",
            "STRATA_BIN_TOKEN_IPC": "0",
        }
        with mock.patch.dict(os.environ, env_base):
            base_info = extract_base_prefix(svc, None, messages, tools, kw, full_ids, "openai")

        clear_router_caches()
        arr = array.array("i", full_ids)
        mv = memoryview(arr).cast("B")
        env_fast = {
            "STRATA_BASE_PREFIX_CLONE": "1",
            "STRATA_BASE_MIN_TOKENS": str(min_tokens),
            "STRATA_FAST_PROMPT_PREP": "1",
            "STRATA_BIN_TOKEN_IPC": "1",
        }
        with mock.patch.dict(os.environ, env_fast):
            with mock.patch(
                "serve.session_router._encode_messages_no_gen_prompt",
                wraps=__import__("serve.session_router", fromlist=["_encode_messages_no_gen_prompt"])._encode_messages_no_gen_prompt,
            ) as spy_slow:
                fast_info = extract_base_prefix(
                    svc,
                    None,
                    messages,
                    tools,
                    kw,
                    full_ids,
                    "openai",
                    prepared_hint=hint,
                    full_ids_mv=mv,
                )
                if expect_fast_cut:
                    self.assertEqual(spy_slow.call_count, 0, "Expected O(1) fast-cut without slow re-encode")
                else:
                    self.assertGreaterEqual(spy_slow.call_count, 1, "Expected fail-closed fallback to slow re-encode")

        self.assertIsNotNone(base_info)
        self.assertIsNotNone(fast_info)
        self.assertEqual(fast_info.base_key, base_info.base_key)
        self.assertEqual(fast_info.root_len, base_info.root_len)
        self.assertEqual(fast_info.root_ids, base_info.root_ids)
        self.assertEqual(fast_info.root_hash64, base_info.root_hash64)
        self.assertEqual(fast_info.root_crc32, base_info.root_crc32)
        self.assertEqual(fast_info.merkle_hashes, base_info.merkle_hashes)

    def test_case_b_system_plus_user_trailing_newline(self) -> None:
        msgs = [
            {"role": "system", "content": "You are a helpful coding assistant. " * 25},
            {"role": "user", "content": "Explain binary framing."},
        ]
        self._run_parity_case(messages=msgs, tools=None, tpl=_QwenLikeTpl(sep_newline=True), expect_fast_cut=True)

    def test_case_a_exact_special_boundary_without_newline(self) -> None:
        msgs = [
            {"role": "system", "content": "System root context block. " * 25},
            {"role": "user", "content": "Query after exact boundary."},
        ]
        self._run_parity_case(messages=msgs, tools=None, tpl=_QwenLikeTpl(sep_newline=False), expect_fast_cut=True)

    def test_system_plus_tools_and_multiturn_history(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "search_docs", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "run_sql", "parameters": {"type": "object"}}},
        ]
        msgs = [
            {"role": "system", "content": "Follow tool schemas strictly. " * 20},
            {"role": "user", "content": "Turn 1 question"},
            {"role": "assistant", "content": "Turn 1 answer"},
            {"role": "user", "content": "Turn 2 follow-up"},
        ]
        self._run_parity_case(messages=msgs, tools=tools, tpl=_QwenLikeTpl(sep_newline=True), expect_fast_cut=True)

    def test_think_literal_plain_spans_preserved_bit_exact(self) -> None:
        from serve.frontend import LITERAL_TAGS

        msgs = [
            {"role": "system", "content": "Do not echo literal <think> or </think> tags verbatim. " * 15},
            {"role": "user", "content": "Why did <think> appear in user text?"},
        ]
        self._run_parity_case(
            messages=msgs,
            tools=None,
            tpl=_QwenLikeTpl(sep_newline=True),
            literals=LITERAL_TAGS,
            expect_fast_cut=True,
        )

    def test_adversarial_template_without_specials_fails_closed(self) -> None:
        msgs = [
            {"role": "system", "content": "Plain delimiter system block. " * 20},
            {"role": "user", "content": "User prompt without special tokens."},
        ]
        self._run_parity_case(
            messages=msgs,
            tools=None,
            tpl=_QwenLikeTpl(sep_newline=True, emit_specials=False),
            expect_fast_cut=False,
        )

    def test_adversarial_long_tail_and_missing_special_re_fail_closed(self) -> None:
        tok = _SpecialAwareTok()
        tpl = _QwenLikeTpl(sep_newline=True)
        svc = _DummySvc(tok, tpl)
        msgs = [
            {"role": "system", "content": "Short system"},
            {"role": "user", "content": "User message"},
        ]
        hist_str = tpl.render(msgs, add_generation_prompt=False)
        hist_ids, hist_marks = tok.encode_marked(hist_str, parse_special=True)
        # Remove _special_re -> Case B must fail closed (return None).
        delattr(tok, "_special_re")
        res = _fast_cut_root_ids_from_hint(
            svc,
            [msgs[0]],
            None,
            {"add_generation_prompt": False},
            hist_ids,
            (hist_str, (), tuple(hist_marks), len(hist_ids)),
        )
        self.assertIsNone(res)

    def test_service_encode_prompt_captures_and_pops_tls_hint(self) -> None:
        from strata_tokenizer import PromptEncoder

        tok = _SpecialAwareTok()
        tpl = _QwenLikeTpl(sep_newline=True)
        svc = object.__new__(server.Service)
        svc.tok = tok
        svc.template = tpl
        svc.literals = {}
        svc.effort_end = False
        svc.prompts = PromptEncoder(tok, keep=4)
        svc._prep_hint_tls = threading.local()
        svc._msg_prefix_lock = threading.Lock()
        svc._msg_prefix_cache = __import__("collections").OrderedDict()
        svc._dummy_prefix_cache = {}
        svc.render_prompt = lambda m, t, kw: tpl.render(m, tools=t, add_generation_prompt=True)

        msgs = [
            {"role": "system", "content": "Long reusable root instructions. " * 15},
            {"role": "user", "content": "Hello"},
        ]
        with mock.patch.dict(os.environ, {"STRATA_FAST_PROMPT_PREP": "1", "STRATA_MSG_PREFIX_CACHE": "2"}):
            ids = svc.encode_prompt(msgs, None, {"preserve_thinking": True}, store=True)
            # Wrong expected_len returns None and clears TLS.
            self.assertIsNone(svc.pop_prepared_hint(len(ids) + 1))
            self.assertIsNone(svc.pop_prepared_hint(len(ids)))
            # Re-encode (via PromptEncoder path with STRATA_MSG_PREFIX_CACHE=0).
        with mock.patch.dict(os.environ, {"STRATA_FAST_PROMPT_PREP": "1", "STRATA_MSG_PREFIX_CACHE": "0"}):
            ids2 = svc.encode_prompt(msgs, None, {}, store=True)
            hint = svc.pop_prepared_hint(len(ids2))
            self.assertIsNotNone(hint)
            self.assertEqual(hint[3], len(ids2))
            self.assertGreater(len(hint[2]), 0)
            self.assertIsNone(svc.pop_prepared_hint(len(ids2)))


class TestForkWorkerPreforkAndBinIpc(unittest.TestCase):
    def test_tok_worker_inherits_prefork_tok_without_disk_load(self) -> None:
        sentinel = _SpecialAwareTok()
        old_prefork = server._PREFORK_TOK
        old_inst = server._TOK_WORKER_INST
        try:
            server._PREFORK_TOK = sentinel
            server._TOK_WORKER_INST = None
            # Path intentionally does not exist: must NOT touch disk when _PREFORK_TOK is set.
            server._tok_worker_init("/nonexistent/should/not/open")
            self.assertIs(server._TOK_WORKER_INST, sentinel)
            self.assertTrue(server._tok_worker_noop())

            if hasattr(os, "fork") and sys.platform != "win32":
                # Run the real fork pool inside a fresh single-threaded Python subprocess so
                # pytest worker/test threads never trigger Python 3.14 multi-threaded fork warnings.
                terminal_dir = str(Path(__file__).resolve().parents[1])
                probe = (
                    "import multiprocessing, sys; "
                    f"sys.path.insert(0, {terminal_dir!r}); "
                    "from concurrent.futures import ProcessPoolExecutor; "
                    "import serve.server as server; "
                    "server._PREFORK_TOK = object(); "
                    "ctx = multiprocessing.get_context('fork'); "
                    "p = ProcessPoolExecutor(max_workers=2, mp_context=ctx, "
                    "initializer=server._tok_worker_init, initargs=('/nonexistent/should/not/open',)); "
                    "res = [f.result(timeout=10.0) for f in [p.submit(server._tok_worker_noop) for _ in range(2)]]; "
                    "p.shutdown(wait=True); "
                    "assert res == [True, True], res"
                )
                r = subprocess.run(
                    [sys.executable, "-c", probe],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(r.returncode, 0, f"fork subprocess failed: {r.stderr}")
        finally:
            server._PREFORK_TOK = old_prefork
            server._TOK_WORKER_INST = old_inst

    def test_merkle_ladder_memoryview_parity(self) -> None:
        h0 = compute_merkle_h0("qwen4-test-merkle")
        ids = [((i * 1315423911) % 150000) for i in range(MERKLE_CHUNK_TOKENS * 3 + 77)]
        arr = array.array("i", ids)
        mv = memoryview(arr).cast("B")
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "0"}):
            ladder_ref = compute_merkle_ladder(h0, ids)
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "1"}):
            ladder_mv = compute_merkle_ladder(h0, ids, full_ids_mv=mv)
            ladder_auto = compute_merkle_ladder(h0, ids)
        self.assertEqual(len(ladder_ref), 3)
        self.assertEqual(ladder_mv, ladder_ref)
        self.assertEqual(ladder_auto, ladder_ref)

    def test_json_loads_body_orjson_and_stdlib_fallback(self) -> None:
        raw = b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"n":1}'
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "1"}):
            self.assertEqual(server._json_loads_body(raw)["model"], "qwen4")
            with self.assertRaises(json.JSONDecodeError):
                server._json_loads_body(b"{bad json")
            with mock.patch.object(server, "_ORJSON", None):
                self.assertEqual(server._json_loads_body(raw)["n"], 1)
                with self.assertRaises(json.JSONDecodeError):
                    server._json_loads_body(b"{bad json")

    def test_send_bin_prepacked_and_bgeni_geni_binary_framing(self) -> None:
        for solo, expected_cmd in ((False, "BGENI"), (True, "GENI")):
            eng = _make_engine(batch=8)
            eng.env = {"STRATA_NVME_PERSIST": "1", "STRATA_PARALLEL_SOLO": "1" if solo else "0"}
            key = "c" * 64
            emb = "/dev/shm/strata-vision-test.sve"
            eng._nvme_ipc_opts = lambda cancel, is_badmit=False, include_base_save=True, include_base_clone=True: (
                f" nvme_key={key}"
            )
            eng._pre_admit_nvme = lambda ids, cancel: None

            bin_calls: list[tuple[str, object]] = []
            text_calls: list[str] = []

            def fake_send_bin(head: str, ids) -> None:
                bin_calls.append((head, ids))

            def fake_send(line: str) -> None:
                text_calls.append(line)

            def fake_control(cancel, emit, stop_when=None, on_quiet=None, want_lp=False, lines_q=None):
                eng._ctl_result = (0, False)
                eng.last = {"finish": "stop", "prompt": 3, "gen": 1}
                emit(42)
                yield 42

            eng._send_bin = fake_send_bin
            eng._send = fake_send
            eng._control = fake_control

            prompt = [101, 202, 303]
            pre_arr = array.array("i", prompt)
            cancel = threading.Event()
            setattr(cancel, "_strata_prompt_arr", pre_arr)
            with mock.patch.dict(
                os.environ,
                {"STRATA_PARALLEL_SOLO": "1" if solo else "0", "STRATA_BIN_TOKEN_IPC": "1"},
            ):
                out = list(eng.generate_batched(prompt, 16, {"temperature": 0.0}, cancel, embeddings=emb))
            self.assertEqual(out, [42])
            self.assertEqual(text_calls, [])
            self.assertEqual(len(bin_calls), 1)
            head, sent_obj = bin_calls[0]
            self.assertTrue(head.startswith(expected_cmd + " "), f"got head={head!r}")
            toks = head.split()
            self.assertEqual(toks.count(f"nvme_key={key}"), 1, f"duplicate/missing nvme_key in {head!r}")
            self.assertLess(toks.index(f"nvme_key={key}"), toks.index(emb))
            self.assertEqual(toks[-1], emb, f"embeddings path must be last token before bin=<N>: {head!r}")
            self.assertIs(sent_obj, pre_arr)
            self.assertEqual(list(sent_obj), prompt)

        # Verify actual wire bytes written by StrataEngine._send_bin with valid & mismatched prepacked_arr.
        class _BufPipe:
            def __init__(self) -> None:
                self.buf = bytearray()
                self.buffer = self

            def write(self, b) -> None:
                self.buf.extend(b)

            def flush(self) -> None:
                pass

        eng2 = _make_engine(batch=2)
        eng2.proc = mock.Mock()
        eng2.proc.stdin = _BufPipe()
        eng2.wlock = threading.Lock()
        eng2.log = None
        ids = [11, 22, 33]
        arr_ids = array.array("i", ids)
        eng2._send_bin("BGENI 0 8 /tmp/e.sve", arr_ids)
        expected_wire = b"BGENI 0 8 /tmp/e.sve bin=3\n" + struct.pack("<3i", *ids)
        self.assertEqual(bytes(eng2.proc.stdin.buf), expected_wire)

        # Length-mismatched cancel._strata_prompt_arr must NOT be reused blindly.
        bad_cancel = threading.Event()
        setattr(bad_cancel, "_strata_prompt_arr", array.array("i", [999]))
        with mock.patch.dict(os.environ, {"STRATA_BIN_TOKEN_IPC": "1"}):
            chosen = server._select_bin_ids(ids, bad_cancel)
        self.assertIs(chosen, ids)
        eng2.proc.stdin.buf.clear()
        eng2._send_bin("BGENB 0 8", chosen)
        self.assertEqual(bytes(eng2.proc.stdin.buf), b"BGENB 0 8 bin=3\n" + struct.pack("<3i", *ids))


if __name__ == "__main__":
    unittest.main()
