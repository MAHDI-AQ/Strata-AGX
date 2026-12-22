"""serve/test_vision_bgeni_nvme_order.py - Wire-format regression tests for GENI/BGENI + nvme_opts ordering.

    python -m unittest serve.test_vision_bgeni_nvme_order -v

Ensures `nvme_key=...` (and any other key=value NVMe IPC options) always precede the
`<embeddings>` path on both the batched `BGENI` path and the solo `GENI` path inside
`StrataEngine.generate_batched`, matching `engine/src/program/generate.cpp`'s parser
(which stops key=value scanning at the first token without `=` and treats everything
after `<embeddings>` as comma-separated int64 token IDs).
"""
from __future__ import annotations

import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.test_batch_admit import _make_engine  # noqa: E402


def _assert_geni_wire_order(tc: unittest.TestCase, sent_line: str, cmd: str, emb_path: str, nvme_key: str) -> None:
    tc.assertTrue(sent_line.startswith(cmd + " "), f"Expected {cmd!r} command, got: {sent_line!r}")
    tokens = sent_line.split()
    nvme_tok = f"nvme_key={nvme_key}"
    tc.assertIn(nvme_tok, tokens, f"Missing {nvme_tok} in {sent_line!r}")
    tc.assertIn(emb_path, tokens, f"Missing {emb_path} in {sent_line!r}")
    nvme_idx = tokens.index(nvme_tok)
    emb_idx = tokens.index(emb_path)
    tc.assertLess(
        nvme_idx,
        emb_idx,
        f"nvme_key must precede embeddings path in {cmd}; got: {sent_line!r}",
    )
    # Everything after <embeddings> must be the single comma-separated token-ID field (no key=value opts).
    tc.assertEqual(emb_idx, len(tokens) - 2, f"Unexpected trailing options after embeddings path: {sent_line!r}")
    ids_field = tokens[-1]
    for piece in ids_field.split(","):
        tc.assertTrue(piece.isdigit(), f"Non-integer token id {piece!r} after embeddings path in {sent_line!r}")


class TestVisionBgeniNvmeOrder(unittest.TestCase):
    def _run_generate_batched(self, *, solo: bool, emb_path: str, nvme_key: str) -> list[str]:
        eng = _make_engine(batch=8)
        eng.env = {"STRATA_NVME_PERSIST": "1", "STRATA_PARALLEL_SOLO": "1" if solo else "0"}
        eng._nvme_ipc_opts = lambda cancel, is_badmit=False, include_base_save=True, include_base_clone=True: (
            f" nvme_key={nvme_key}"
        )
        eng._pre_admit_nvme = lambda ids, cancel: None

        sent: list[str] = []

        def fake_send(line: str) -> None:
            sent.append(line)

        def fake_control(cancel, emit, stop_when=None, on_quiet=None, want_lp=False, lines_q=None):
            eng._ctl_result = (0, False)
            eng.last = {"finish": "stop", "prompt": 3, "gen": 1}
            emit(42)
            yield 42

        eng._send = fake_send
        eng._control = fake_control

        cancel = threading.Event()
        with mock.patch.dict(os.environ, {"STRATA_PARALLEL_SOLO": "1" if solo else "0", "STRATA_BINARY_IPC": "1"}):
            out = list(eng.generate_batched([101, 102, 103], 16, {"temperature": 0.7}, cancel, embeddings=emb_path))
        self.assertEqual(out, [42])
        return sent

    def test_bgeni_places_nvme_opts_before_embeddings_path(self):
        emb = "/dev/shm/strata-vision-1234-req-deadbeefcafe.sve"
        key = "a" * 64
        sent = self._run_generate_batched(solo=False, emb_path=emb, nvme_key=key)
        self.assertEqual(len(sent), 1)
        _assert_geni_wire_order(self, sent[0], "BGENI", emb, key)

    def test_solo_geni_in_generate_batched_places_nvme_opts_before_embeddings_path(self):
        emb = "/dev/shm/strata-vision-5678-req-0123456789ab.sve"
        key = "b" * 64
        sent = self._run_generate_batched(solo=True, emb_path=emb, nvme_key=key)
        self.assertEqual(len(sent), 1)
        _assert_geni_wire_order(self, sent[0], "GENI", emb, key)


if __name__ == "__main__":
    unittest.main()
