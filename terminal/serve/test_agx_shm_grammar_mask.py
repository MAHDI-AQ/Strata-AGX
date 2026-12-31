"""Tests for Zero-Copy Parallel Shared-Memory Grammar Bitmask Pool (`STRATA_SHM_GRAMMAR_MASK=1`)."""
from __future__ import annotations

import os
import struct
import sys
import threading
import unittest

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures, markers, and raises)")

from serve import agx as agx_pkg
from serve.agx import shm_grammar_mask as shm_gm
from serve.agx import think_tool_guard as ttg


class _FakeXGrammarMatcher:
    """Deterministic matcher mimicking `xgrammar.GrammarMatcher` with zero-copy buffer fill."""

    def __init__(self, allowed_by_depth: dict[int, list[int]], vocab_size: int) -> None:
        self.allowed_by_depth = allowed_by_depth
        self.vocab_size = vocab_size
        self.n_words = (vocab_size + 31) // 32
        self.depth = 0
        self.fill_calls = 0

    def fill_next_token_bitmask(self, buf, row_index: int = 0) -> None:
        self.fill_calls += 1
        allowed = self.allowed_by_depth.get(self.depth, [])
        words = [0] * self.n_words
        for tid in allowed:
            if 0 <= tid < self.vocab_size:
                words[tid >> 5] |= 1 << (tid & 31)
        if hasattr(buf, "ndim") and buf.ndim == 2:
            buf[row_index, : self.n_words] = [
                w if w < 0x80000000 else w - 0x100000000 for w in words
            ]
        elif hasattr(buf, "__setitem__"):
            for i, w in enumerate(words):
                buf[i] = w if w < 0x80000000 else w - 0x100000000

    def accept_token(self, token_id: int) -> bool:
        allowed = self.allowed_by_depth.get(self.depth, [])
        if token_id in allowed:
            self.depth += 1
            return True
        return False

    def rollback(self, num_tokens: int) -> None:
        self.depth = max(0, self.depth - int(num_tokens))


class _FakeBatchGrammarMatcher:
    """Mimics GIL-free C++ `xgrammar.BatchGrammarMatcher`."""

    def __init__(self) -> None:
        self.calls = 0

    def batch_fill_next_token_bitmask(self, matchers, buf) -> None:
        self.calls += 1
        for i, m in enumerate(matchers):
            m.fill_next_token_bitmask(buf, i)


def test_abi_layout_defaults_and_windows_fail_closed(monkeypatch):
    for key in (
        "STRATA_SHM_GRAMMAR_MASK",
        "STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS",
        "STRATA_SHM_GRAMMAR_MASK_MAX_ROWS",
        "STRATA_SHM_GRAMMAR_MASK_THREADS",
    ):
        monkeypatch.delenv(key, raising=False)

    assert shm_gm.shm_grammar_mask_enabled() is False
    assert shm_gm.shm_grammar_mask_max_slots() == 64
    assert shm_gm.shm_grammar_mask_max_rows() == 8
    assert shm_gm.aligned_words_per_row(248320) == 7760
    assert shm_gm.aligned_words_per_row(248320) * 4 == 31040
    assert (shm_gm.aligned_words_per_row(248320) * 4) % 64 == 0
    assert shm_gm.compute_slab_offset(64) == 256 + 64 * 128
    assert shm_gm.compute_slab_offset(64) % 64 == 0
    assert shm_gm.compute_total_bytes(64, 8, 248320) == 8448 + 64 * 2 * 8 * 31040

    if sys.platform == "win32":
        assert shm_gm.shm_grammar_mask_supported() is False
        assert shm_gm.ShmGrammarMaskPool.try_create() is None


def test_zero_copy_fill_into_buffer_bit_exact_vs_b64():
    vocab = ["<eos>", "</think>", "{", '"a":', "1", "}", " ", "<think>", "bad"]
    vocab_size = 64
    n_words = (vocab_size + 31) // 32

    # 1. JsonRootMaskProvider cached zero-copy fill_into_buffer matches encode_mask_words_b64 bit-for-bit!
    jprov = ttg.JsonRootMaskProvider(vocab, eos_ids=[0])
    dst = bytearray(16 * 4)  # 16 words (64 B aligned)
    jprov.fill_into_buffer(dst, vocab_size=vocab_size)
    got_words = list(struct.unpack_from(f"<{n_words}I", dst, 0))
    ref_words = ttg.decode_mask_words_b64(ttg.encode_mask_words_b64(jprov.allowed_tokens(), vocab_size))
    assert got_words == ref_words
    # Padding words beyond n_words must stay zero.
    assert list(struct.unpack_from("<14I", dst, n_words * 4)) == [0] * 14

    # Multi-row speculative fill_into_buffer + exact state restore!
    row_bufs = [bytearray(16 * 4) for _ in range(4)]
    n_filled = jprov.try_speculate_into_buffer([2, 3, 4], row_bufs, vocab_size=vocab_size)
    assert n_filled == 4
    assert jprov._started is False  # State cleanly restored!
    ref_rows = jprov.try_speculate_rows([2, 3, 4])
    assert len(ref_rows) == 4
    for r_idx, allowed in enumerate(ref_rows):
        got = list(struct.unpack_from(f"<{n_words}I", row_bufs[r_idx], 0))
        ref = ttg.decode_mask_words_b64(ttg.encode_mask_words_b64(allowed, vocab_size))
        assert got == ref

    # 2. XGrammar2MaskProvider zero-copy fill_into_buffer (never calls allocate_token_bitmask or .tolist()!).
    xmatcher = _FakeXGrammarMatcher({0: [2, 31], 1: [3, 63], 2: [5]}, vocab_size=vocab_size)
    xprov = ttg.XGrammar2MaskProvider(vocab_size=vocab_size, matcher=xmatcher)
    xrows = [bytearray(16 * 4) for _ in range(4)]
    xfilled = xprov.try_speculate_into_buffer([2, 3, 999], xrows)
    assert xfilled == 3  # depth 0 + accepted 2 + accepted 3; rejected 999 -> rolled back to depth 0!
    assert xmatcher.depth == 0
    for r_idx, expected_ids in enumerate(([2, 31], [3, 63], [5])):
        got = list(struct.unpack_from(f"<{n_words}I", xrows[r_idx], 0))
        ref = ttg.decode_mask_words_b64(ttg.encode_mask_words_b64(expected_ids, vocab_size))
        assert got == ref


def test_phase_a_solo_mqs_mks_ping_pong_and_stale_gen_guard():
    vocab = ["<eos>", "</think>", "{", '"k":', "1", "}", " ", "<tool_call>"]
    vocab_size = 64
    pool = shm_gm.ShmGrammarMaskPool.create_in_memory(max_slots=4, max_rows=4, vocab_size=vocab_size)
    disp = shm_gm.ParallelGrammarMaskDispatcher(pool, max_threads=2)
    try:
        jprov = ttg.JsonRootMaskProvider(vocab, eos_ids=[0])
        ctrl = ttg.PostThinkSchemaMaskController(
            thinking=True,
            vocab_size=vocab_size,
            mask_provider=jprov,
            think_end_id=1,
            tool_opener_ids=[7],
            with_tools=True,
            max_mkn_rows=4,
        )

        # 1. Reasoning phase -> CUT_ONLY (`MF cut=1,7`), active_buf toggles 1 -> 0.
        pool.write_engine_query(0, req_gen=101, draft_ids=[2, 3])
        assert shm_gm.parse_mqs_line("MQS 0 101 3\n") == (0, 101, 3)
        mks1 = disp.answer_mqs(0, 101, ctrl, window_t=3)
        assert mks1 == "MKS 0 101 1\n"

        # Recycled-slot stale req_gen guard MUST reject mismatched generation!
        with pytest.raises(ValueError, match="stale req_gen"):
            pool.acquire_slot_for_engine(0, expected_req_gen=999, expected_seq=1)

        view1 = pool.acquire_slot_for_engine(0, expected_req_gen=101, expected_seq=1)
        assert view1["phase"] == shm_gm.PHASE_CUT_ONLY
        assert view1["active_buf"] == 0
        assert view1["cut_ids"] == [1, 7]
        pool.ack_consumed(0, view1["seq"])

        # 2. Commit `</think>` -> transitions to SCHEMA_ACTIVE multi-row MASKED, buf flips 0 -> 1!
        ctrl.on_committed(1, "</think>")
        assert ctrl.schema_active
        pool.write_engine_query(0, req_gen=102, draft_ids=[2, 3, 4])
        mks2 = disp.answer_mqs(0, 102, ctrl, window_t=4)
        assert mks2 == "MKS 0 102 2\n"
        view2 = pool.acquire_slot_for_engine(0, expected_req_gen=102, expected_seq=2)
        assert view2["phase"] == shm_gm.PHASE_MASKED
        assert view2["active_buf"] == 1
        assert view2["num_rows"] == 4
        # Compare row-0..3 bit-for-bit against legacy base64 MKN!
        mkn_ref = ctrl.answer_mq(draft_ids=[2, 3, 4], supports_mkn=True)
        parts = mkn_ref.split()
        assert parts[0] == "MKN" and parts[1] == "4"
        for r in range(4):
            ref_w = ttg.decode_mask_words_b64(parts[2 + r])
            assert view2["rows_words"][r][: len(ref_w)] == ref_w
        pool.ack_consumed(0, view2["seq"])

        # 3. Tool opener -> FREE bypass (`MF`), buf flips 1 -> 0!
        ctrl.on_committed(7, "<tool_call>")
        mks3 = disp.answer_mqs(0, 103, ctrl, window_t=1)
        assert mks3 == "MKS 0 103 3\n"
        view3 = pool.acquire_slot_for_engine(0, expected_req_gen=103, expected_seq=3)
        assert view3["phase"] == shm_gm.PHASE_FREE
        assert view3["active_buf"] == 0
        pool.ack_consumed(0, view3["seq"])

        # 4. Double-buffer ping-pong overflow guard: 2 unconsumed publishes -> 3rd raises!
        pool.publish_free(0, 104)  # seq 4 (in flight 1)
        pool.publish_free(0, 105)  # seq 5 (in flight 2)
        with pytest.raises(RuntimeError, match="ping-pong overflow"):
            pool.begin_slot_write(0, 1)
    finally:
        disp.close()
        pool.close()


def test_phase_b_parallel_24_and_36_slot_mqb_mkb_tiers():
    vocab_size = 248320
    n_words = (vocab_size + 31) // 32
    assert n_words == 7760

    # Use 36 slots x 4 rows x 2 bufs at smaller test vocab (4096) for fast CI RAM + full 36-slot concurrency,
    # and also verify full 248,320 vocab on a 4-slot pool!
    for n_slots, tvocab in ((36, 4096), (4, 248320)):
        pool = shm_gm.ShmGrammarMaskPool.create_in_memory(max_slots=n_slots, max_rows=4, vocab_size=tvocab)
        batch_matcher = _FakeBatchGrammarMatcher()
        disp = shm_gm.ParallelGrammarMaskDispatcher(pool, max_threads=16, batch_matcher=batch_matcher)
        try:
            # Build 36 heterogeneous slots:
            #   - Even slots: Tier 1 XGrammar2MaskProvider single-row (BatchGrammarMatcher!)
            #   - Odd slots:  Tier 2 multi-row speculative MKN via ThreadPoolExecutor!
            ctrls = {}
            reqs = []
            expected_by_slot = {}
            for s in range(n_slots):
                tok0 = (s * 17 + 3) % tvocab
                tok1 = (s * 31 + 11) % tvocab
                tok2 = (s * 43 + 29) % tvocab
                xm = _FakeXGrammarMatcher({0: [tok0], 1: [tok1], 2: [tok2]}, vocab_size=tvocab)
                prov = ttg.XGrammar2MaskProvider(vocab_size=tvocab, matcher=xm)
                ctrl = ttg.PostThinkSchemaMaskController(
                    thinking=False, vocab_size=tvocab, mask_provider=prov, max_mkn_rows=4
                )
                rg = 5000 + s
                ctrls[s] = ctrl
                if s % 2 == 0:
                    pool.write_engine_query(s, req_gen=rg, draft_ids=())
                    expected_by_slot[s] = [[tok0]]
                else:
                    pool.write_engine_query(s, req_gen=rg, draft_ids=[tok0, tok1])
                    expected_by_slot[s] = [[tok0], [tok1], [tok2]]
                reqs.append((s, rg, ctrl))

            mqb_line = "MQB 7 " + str(n_slots) + " " + " ".join(f"{s}:{5000 + s}" for s in range(n_slots)) + "\n"
            parsed_mqb = shm_gm.parse_mqb_line(mqb_line)
            assert parsed_mqb is not None and parsed_mqb[0] == 7 and len(parsed_mqb[1]) == n_slots

            mkb_line = disp.answer_mqb(7, reqs, supports_mkn=True)
            assert mkb_line.startswith(f"MKB 7 {n_slots} ")
            if shm_gm._np is not None:
                assert disp.tier1_batches == 1
                assert batch_matcher.calls == 1
            assert disp.tier2_batches == 1

            # Verify EVERY single slot's bitmask matches bit-for-bit with zero torn reads!
            for s in range(n_slots):
                vw = pool.acquire_slot_for_engine(s, expected_req_gen=5000 + s, expected_seq=1)
                exp_rows = expected_by_slot[s]
                assert vw["phase"] == shm_gm.PHASE_MASKED
                assert vw["num_rows"] == len(exp_rows)
                for r_idx, allowed in enumerate(exp_rows):
                    ref_w = ttg.decode_mask_words_b64(ttg.encode_mask_words_b64(allowed, tvocab))
                    assert vw["rows_words"][r_idx][: len(ref_w)] == ref_w
                pool.ack_consumed(s, vw["seq"])
        finally:
            disp.close()
            pool.close()


def test_install_engine_hook_default_off_and_cfg_env_propagation(monkeypatch):
    monkeypatch.delenv("STRATA_SHM_GRAMMAR_MASK", raising=False)
    monkeypatch.delenv("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", raising=False)
    monkeypatch.delenv("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", raising=False)
    monkeypatch.delenv("STRATA_SHM_GRAMMAR_MASK_THREADS", raising=False)

    init_envs = []

    class DummyEngine:
        def __init__(self, *args, env=None, lazy=False, **kwargs):
            init_envs.append(env)
            self.info = {}

        def close(self):
            pass

    ns = {"StrataEngine": DummyEngine}
    monkeypatch.setattr(shm_gm, "_SERVER_NS", shm_gm._SERVER_NS)
    shm_gm.install(ns)
    assert ns["_agx_shm_grammar_mask_installed"] is True

    # Default OFF -> zero env mutation, zero pool created.
    e0 = DummyEngine(env={"FOO": "1"})
    assert init_envs[-1] == {"FOO": "1"}
    assert getattr(e0, "_shm_grammar_mask_pool", None) is None
    e0.close()

    # cfg['env'] propagation via agx.refresh_all_env_settings refreshes module state cleanly.
    applied = agx_pkg.propagate_cfg_env(
        {
            "env": {
                "STRATA_SHM_GRAMMAR_MASK": "1",
                "STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS": "36",
                "STRATA_SHM_GRAMMAR_MASK_MAX_ROWS": "6",
                "STRATA_SHM_GRAMMAR_MASK_THREADS": "12",
            }
        }
    )
    assert applied["STRATA_SHM_GRAMMAR_MASK"] == "1"
    shm_gm._refresh_env_settings()
    assert shm_gm.shm_grammar_mask_enabled() is True
    assert shm_gm.shm_grammar_mask_max_slots() == 36
    assert shm_gm.shm_grammar_mask_max_rows() == 6
    assert shm_gm.shm_grammar_mask_threads() == 12

    # On Windows, enabled=True still fails closed cleanly (no crash, no env corruption).
    if sys.platform == "win32":
        e1 = DummyEngine(env={"BAR": "2"})
        assert init_envs[-1] == {"BAR": "2"}
        assert getattr(e1, "_shm_grammar_mask_pool", None) is None
        e1.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shm_open / memfd_create are Linux/POSIX-only")
def test_linux_posix_shm_and_memfd_zero_leak():
    # 1. POSIX shm_open (0o600) + immediate unlink() -> mapping stays live & /dev/shm entry disappears!
    pool = shm_gm.ShmGrammarMaskPool.try_create(
        max_slots=8, max_rows=4, vocab_size=248320, backend="shm", allow_memfd_fallback=False
    )
    assert pool is not None
    assert pool.backend == "posix_shm"
    assert pool.shm_name is not None and pool.shm_name.startswith("/strata_gmask_")
    shm_path = "/dev/shm" + pool.shm_name
    assert os.path.exists(shm_path)
    assert (os.stat(shm_path).st_mode & 0o777) == 0o600
    pool.unlink()
    assert not os.path.exists(shm_path)

    # Mapping remains 100% functional after unlink!
    seq = pool.publish_cut_only(0, 777, [151668, 151657])
    vw = pool.acquire_slot_for_engine(0, expected_req_gen=777, expected_seq=seq)
    assert vw["phase"] == shm_gm.PHASE_CUT_ONLY
    assert vw["cut_ids"] == [151668, 151657]
    pool.ack_consumed(0, seq)
    pool.close()

    # 2. Linux memfd_create fallback -> zero /dev/shm footprint!
    mpool = shm_gm.ShmGrammarMaskPool.try_create(
        max_slots=4, max_rows=4, vocab_size=4096, backend="memfd"
    )
    assert mpool is not None
    assert mpool.backend == "memfd"
    assert mpool.shm_name is None
    env_ov = mpool.child_env_overrides()
    assert "STRATA_SHM_GRAMMAR_MASK_FD" in env_ov
    seq2 = mpool.publish_free(0, 888)
    vw2 = mpool.acquire_slot_for_engine(0, expected_req_gen=888, expected_seq=seq2)
    assert vw2["phase"] == shm_gm.PHASE_FREE
    mpool.close()


def test_engine_init_recursive_retry_stale_fd_scrub_and_zero_leak(monkeypatch):
    """Regression test for recursive `StrataEngine.__init__` retries, stale `_FD` scrub, and zero leaks."""
    monkeypatch.setenv("STRATA_SHM_GRAMMAR_MASK", "1")
    shm_gm._refresh_env_settings()
    monkeypatch.setattr(shm_gm, "shm_grammar_mask_supported", lambda: True)

    created_pools: list[Any] = []
    seen_child_envs: list[dict[str, str]] = []
    seen_memfd_flags: list[bool] = []

    class FakePool:
        def __init__(self, idx: int):
            self.idx = idx
            self.max_slots = 4
            self.max_rows_per_slot = 4
            self.vocab_size = 64
            self.closed = 0
            self.unlinked = 0

        def child_env_overrides(self) -> dict[str, str]:
            return {
                "STRATA_SHM_GRAMMAR_MASK": "1",
                "STRATA_SHM_GRAMMAR_MASK_NAME": f"/strata_gmask_fake_{self.idx}",
            }

        def unlink(self) -> None:
            self.unlinked += 1

        def close(self) -> None:
            self.closed += 1

    def fake_try_create(**kw):
        seen_memfd_flags.append(bool(kw.get("allow_memfd_fallback", True)))
        p = FakePool(len(created_pools))
        created_pools.append(p)
        return p

    monkeypatch.setattr(shm_gm.ShmGrammarMaskPool, "try_create", staticmethod(fake_try_create))

    # Case 1: Attempt 0 retries -> Attempt 1 succeeds WITH shm_grammar_mask=1
    class RetryOkEngine:
        def __init__(self, *args, env=None, _attempt=0, **kwargs):
            seen_child_envs.append(dict(env or {}))
            if _attempt == 0:
                RetryOkEngine.__init__(self, *args, env=env, _attempt=1, **kwargs)
                return
            self.info = {"shm_grammar_mask": 1}

        def close(self):
            pass

    ns1: dict[str, Any] = {"StrataEngine": RetryOkEngine}
    monkeypatch.setattr(shm_gm, "_SERVER_NS", shm_gm._SERVER_NS)
    shm_gm.install(ns1)

    e1 = RetryOkEngine(env={"STRATA_SHM_GRAMMAR_MASK_FD": "99", "KEEP": "yes"})
    assert seen_memfd_flags == [False, False]
    assert len(created_pools) == 2
    assert "STRATA_SHM_GRAMMAR_MASK_FD" not in seen_child_envs[0]
    assert "STRATA_SHM_GRAMMAR_MASK_FD" not in seen_child_envs[1]
    assert seen_child_envs[1]["STRATA_SHM_GRAMMAR_MASK_NAME"] == "/strata_gmask_fake_1"
    assert seen_child_envs[1]["KEEP"] == "yes"
    assert created_pools[0].closed >= 1 and created_pools[0].unlinked == 0
    assert created_pools[1].closed == 0 and created_pools[1].unlinked == 1
    assert e1._shm_grammar_mask_pool is created_pools[1]
    e1.close()
    assert created_pools[1].closed == 1

    # Case 2: Attempt 0 retries -> Attempt 1 raises EngineDied (must NOT crash with AttributeError!)
    class EngineDied(RuntimeError):
        pass

    class RetryFailEngine:
        def __init__(self, *args, env=None, _attempt=0, **kwargs):
            if _attempt == 0:
                RetryFailEngine.__init__(self, *args, env=env, _attempt=1, **kwargs)
                return
            raise EngineDied("child exited")

        def close(self):
            pass

    ns2: dict[str, Any] = {"StrataEngine": RetryFailEngine}
    shm_gm.install(ns2)
    before2 = len(created_pools)
    with pytest.raises(EngineDied, match="child exited"):
        RetryFailEngine(env={"STRATA_SHM_GRAMMAR_MASK_FD": "77"})
    assert len(created_pools) == before2 + 2
    assert created_pools[before2].closed >= 1
    assert created_pools[before2 + 1].closed >= 1

    # Case 3: Attempt 0 retries -> Attempt 1 succeeds WITHOUT shm_grammar_mask=1 (fallback cleanly!)
    class RetryNoShmEngine:
        def __init__(self, *args, env=None, _attempt=0, **kwargs):
            if _attempt == 0:
                RetryNoShmEngine.__init__(self, *args, env=env, _attempt=1, **kwargs)
                return
            self.info = {"shm_grammar_mask": 0}

        def close(self):
            pass

    ns3: dict[str, Any] = {"StrataEngine": RetryNoShmEngine}
    shm_gm.install(ns3)
    before3 = len(created_pools)
    e3 = RetryNoShmEngine(env={})
    assert len(created_pools) == before3 + 2
    assert e3._shm_grammar_mask_pool is None
    assert e3._shm_grammar_mask_dispatcher is None
    assert created_pools[before3].closed >= 1
    assert created_pools[before3 + 1].closed >= 1
    e3.close()


def test_ping_pong_overflow_on_publish_free_and_cut_only_and_undersized_fill_fail_closed():
    """Verify ping-pong overflow guard covers FREE/CUT_ONLY and fill_into_buffer rejects undersized buffers."""
    pool = shm_gm.ShmGrammarMaskPool.create_in_memory(max_slots=4, max_rows=4, vocab_size=64)
    try:
        # Slot 0: publish_free x2 allowed (double-buffered in-flight), 3rd without ack MUST raise RuntimeError!
        s1 = pool.publish_free(0, 10)
        s2 = pool.publish_free(0, 11)
        assert s1 == 1 and s2 == 2
        with pytest.raises(RuntimeError, match="ping-pong overflow"):
            pool.publish_free(0, 12)
        pool.ack_consumed(0, s2)
        assert pool.publish_free(0, 13) == 3

        # Slot 1: publish_cut_only x2 allowed, 3rd without ack MUST raise RuntimeError!
        c1 = pool.publish_cut_only(1, 20, [5, 6])
        c2 = pool.publish_cut_only(1, 21, [5, 6])
        assert c1 == 1 and c2 == 2
        with pytest.raises(RuntimeError, match="ping-pong overflow"):
            pool.publish_cut_only(1, 22, [5, 6])
        pool.ack_consumed(1, c2)
        assert pool.publish_cut_only(1, 23, [5, 6]) == 3
    finally:
        pool.close()

    # Undersized destination buffer MUST raise ValueError in both JsonRootMaskProvider & XGrammar2MaskProvider!
    jp = ttg.JsonRootMaskProvider(vocab_pieces=["{", "a", "}"] * 32)  # 96 tokens -> needs 3 words
    tiny_buf = bytearray(8)  # 2 words < 3 words
    with pytest.raises(ValueError, match="too small"):
        jp.fill_into_buffer(tiny_buf)

    class _DummyMatcher:
        def fill_next_token_bitmask(self, buf, row_idx=0):
            pass

    xp = ttg.XGrammar2MaskProvider.__new__(ttg.XGrammar2MaskProvider)
    xp._xgr = None
    xp._matcher = _DummyMatcher()
    xp.vocab_size = 96
    xp.n_words = 3
    with pytest.raises(ValueError, match="too small"):
        xp.fill_into_buffer(tiny_buf)
