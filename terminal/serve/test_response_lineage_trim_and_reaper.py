# -*- coding: utf-8 -*-
"""Deterministic unit tests for response_lineage.sqlite blob trimming, compression, RAM cap, and TTL reaper."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

_TERMINAL_DIR = Path(__file__).resolve().parent.parent
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve.nvme_reaper import NvmeReaper, normalize_nvme_key, prune_lineage_sqlite, session_path  # noqa: E402
from serve.session_router import (  # noqa: E402
    ResponseLineageStore,
    SessionResolution,
    _MSG_MAGIC_ZLIB,
    _MSG_MAGIC_ZSTD,
    clear_router_caches,
    record_turn_lineage,
    resolve_and_acquire_session,
)


class _DummySvc:
    model_name = "test-model"
    template_name = "chatml"

    def encode_prompt(self, messages, tools=None, kwargs=None):
        raw = json.dumps(messages, sort_keys=True)
        return [ord(c) for c in raw[:64]]


def _big_messages(tag: str, chars: int = 80_000) -> list[dict]:
    chunk = f"[{tag}] def compute_metrics(x): return x * 2 + 1\n"
    rep = max(1, chars // len(chunk))
    return [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": chunk * rep},
    ]


def test_chat_and_messages_endpoints_skip_messages_json_blobs() -> None:
    clear_router_caches()
    svc = _DummySvc()
    with tempfile.TemporaryDirectory() as tmp:
        store = ResponseLineageStore(root_dir=tmp)
        try:
            big_msgs = _big_messages("chat", 100_000)
            asst = {"role": "assistant", "content": "Done."}

            with mock.patch.dict(
                os.environ,
                {"STRATA_UNIFIED_SESSION_LEASE": "1", "STRATA_SESSION_HASH_V2": "0"},
                clear=False,
            ):
                # 1) /v1/chat/completions ('openai') MUST skip messages_json even if a response_id is passed.
                res_oai = resolve_and_acquire_session(
                    svc,
                    {"X-Strata-Session-Id": "oai-sess-1"},
                    {"messages": big_msgs},
                    "openai",
                    messages=big_msgs,
                    lineage_store=store,
                )
                assert res_oai.endpoint == "openai"
                record_turn_lineage(
                    svc,
                    {"X-Strata-Session-Id": "oai-sess-1"},
                    res_oai,
                    messages=big_msgs,
                    tools=None,
                    kwargs={},
                    prompt_tokens=[1, 2, 3, 4],
                    generated_tokens=[5, 6],
                    assistant_message=asst,
                    response_id="chatcmpl-001",
                    lineage_store=store,
                )

                # 2) /v1/messages ('anthropic') MUST skip messages_json.
                res_anth = resolve_and_acquire_session(
                    svc,
                    {"X-Strata-Session-Id": "anth-sess-1"},
                    {"messages": big_msgs},
                    "anthropic",
                    messages=big_msgs,
                    lineage_store=store,
                )
                assert res_anth.endpoint == "anthropic"
                record_turn_lineage(
                    svc,
                    {"X-Strata-Session-Id": "anth-sess-1"},
                    res_anth,
                    messages=big_msgs,
                    tools=None,
                    kwargs={},
                    prompt_tokens=[7, 8, 9],
                    generated_tokens=[10, 11],
                    assistant_message=asst,
                    response_id="msg_001",
                    lineage_store=store,
                )

                # 3) /v1/responses with store=False MUST also skip messages_json.
                res_nostore = resolve_and_acquire_session(
                    svc,
                    {},
                    {"input": "hi", "store": False},
                    "responses",
                    messages=big_msgs,
                    lineage_store=store,
                )
                assert res_nostore.endpoint == "responses"
                assert res_nostore.store_response is False
                record_turn_lineage(
                    svc,
                    {},
                    res_nostore,
                    messages=big_msgs,
                    tools=None,
                    kwargs={},
                    prompt_tokens=[12, 13],
                    generated_tokens=[14],
                    assistant_message=asst,
                    response_id="resp_nostore_001",
                    lineage_store=store,
                )

            assert store.flush(timeout=2.0)

            # Inspect SQLite directly: ALL three rows have NULL messages_json, metadata intact, tiny DB!
            conn = sqlite3.connect(store.db_path)
            try:
                rows = dict(conn.execute("SELECT response_id, messages_json FROM response_lineage").fetchall())
                assert rows["chatcmpl-001"] is None
                assert rows["msg_001"] is None
                assert rows["resp_nostore_001"] is None
            finally:
                conn.close()

            # Metadata still readable cleanly via get_response()
            meta = store.get_response("chatcmpl-001")
            assert meta is not None
            assert meta["session_key"] == res_oai.session_key
            assert meta["seq_len"] == 6
            assert meta["messages"] is None
        finally:
            store.close(timeout=2.0)


def test_responses_compressed_roundtrip_and_legacy_uncompressed_compat() -> None:
    clear_router_caches()
    svc = _DummySvc()
    with tempfile.TemporaryDirectory() as tmp:
        big_msgs = _big_messages("responses-replay", 120_000)
        asst = {"role": "assistant", "content": "Here is the patch."}
        expected_msgs = list(big_msgs) + [asst]
        raw_uncompressed_len = len(json.dumps(expected_msgs, separators=(",", ":")).encode("utf-8"))

        store = ResponseLineageStore(root_dir=tmp)
        try:
            with mock.patch.dict(
                os.environ,
                {"STRATA_UNIFIED_SESSION_LEASE": "1", "STRATA_SESSION_HASH_V2": "0"},
                clear=False,
            ):
                res1 = resolve_and_acquire_session(
                    svc,
                    {},
                    {"input": "write patch"},
                    "responses",
                    messages=big_msgs,
                    lineage_store=store,
                )
                assert res1.endpoint == "responses"
                assert res1.store_response is True
                record_turn_lineage(
                    svc,
                    {},
                    res1,
                    messages=big_msgs,
                    tools=None,
                    kwargs={},
                    prompt_tokens=[1, 2, 3],
                    generated_tokens=[4, 5],
                    assistant_message=asst,
                    response_id="resp_compressed_1",
                    lineage_store=store,
                )
            assert store.flush(timeout=2.0)

            # Verify raw SQLite cell is compressed BLOB with magic prefix and much smaller than raw JSON.
            conn = sqlite3.connect(store.db_path)
            try:
                typeof_val, raw_cell = conn.execute(
                    "SELECT typeof(messages_json), messages_json FROM response_lineage WHERE response_id=?",
                    ("resp_compressed_1",),
                ).fetchone()
                assert typeof_val == "blob"
                assert isinstance(raw_cell, bytes)
                assert raw_cell.startswith(_MSG_MAGIC_ZLIB)
                assert len(raw_cell) < raw_uncompressed_len * 0.15

                # Inject a legacy uncompressed TEXT row directly into SQLite to prove backward compatibility.
                legacy_msgs = [{"role": "user", "content": "legacy turn"}, {"role": "assistant", "content": "legacy reply"}]
                conn.execute(
                    "INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        "resp_legacy_text",
                        normalize_nvme_key("legacy-sess"),
                        "legacy-sess",
                        42,
                        999,
                        json.dumps(legacy_msgs),
                        time.time(),
                    ),
                )

                # If stdlib compression.zstd is available (Python 3.14+), also test ZSTD1 magic decoding.
                has_zstd = False
                try:
                    from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]
                    zstd_msgs = [{"role": "user", "content": "zstd hello"}]
                    zstd_blob = _MSG_MAGIC_ZSTD + _stdlib_zstd.compress(json.dumps(zstd_msgs).encode("utf-8"))
                    conn.execute(
                        "INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            "resp_zstd_compat",
                            normalize_nvme_key("zstd-sess"),
                            "zstd-sess",
                            11,
                            77,
                            zstd_blob,
                            time.time(),
                        ),
                    )
                    has_zstd = True
                except Exception:
                    pass
                conn.commit()
            finally:
                conn.close()
        finally:
            store.close(timeout=2.0)

        # Cold reopen from SQLite: verify transparent round-trip of compressed, legacy TEXT, and ZSTD rows.
        store2 = ResponseLineageStore(root_dir=tmp)
        try:
            row = store2.get_response("resp_compressed_1")
            assert row is not None
            assert row["messages"] == expected_msgs

            with mock.patch.dict(os.environ, {"STRATA_UNIFIED_SESSION_LEASE": "1"}, clear=False):
                res2 = resolve_and_acquire_session(
                    svc,
                    {},
                    {"previous_response_id": "resp_compressed_1"},
                    "responses",
                    lineage_store=store2,
                )
            assert res2.source == "previous_response_id"
            assert res2.session_key == res1.session_key
            assert res2.previous_messages == expected_msgs

            legacy_row = store2.get_response("resp_legacy_text")
            assert legacy_row is not None
            assert legacy_row["messages"] == legacy_msgs

            if has_zstd:
                zrow = store2.get_response("resp_zstd_compat")
                assert zrow is not None
                assert zrow["messages"] == [{"role": "user", "content": "zstd hello"}]
        finally:
            store2.close(timeout=2.0)


def test_mem_responses_64mib_default_and_strict_byte_cap_eviction() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Default cap is exactly 64 MiB.
        default_store = ResponseLineageStore(root_dir=tmp)
        try:
            assert default_store.max_mem_response_bytes == 64 * 1024 * 1024
        finally:
            default_store.close(timeout=2.0)

        # Env override works cleanly.
        with mock.patch.dict(os.environ, {"STRATA_LINEAGE_MEM_MAX_MIB": "16"}, clear=False):
            env_store = ResponseLineageStore(root_dir=tmp)
            try:
                assert env_store.max_mem_response_bytes == 16 * 1024 * 1024
            finally:
                env_store.close(timeout=2.0)

        # Strict byte cap (512 KiB) under 20 x ~100 KiB payloads: never exceeds cap, LRU evicts old, disk still serves all.
        cap_bytes = 512 * 1024
        store = ResponseLineageStore(root_dir=tmp, max_mem_response_bytes=cap_bytes)
        try:
            for i in range(20):
                skey = normalize_nvme_key(f"cap-sess-{i}")
                msgs = [{"role": "user", "content": ("a" * 100_000) + f"-{i}"}]
                store.put_response(f"resp_cap_{i}", skey, f"sid-{i}", 100 + i, messages=msgs, endpoint="responses")
                assert store.mem_response_bytes <= cap_bytes

            # Oldest items were evicted from RAM, newest remain cached.
            assert len(store._mem_responses) <= 5
            assert "resp_cap_0" not in store._mem_responses
            assert "resp_cap_19" in store._mem_responses

            # Single oversized entry (> cap_bytes) must NOT exceed cap_bytes in RAM, yet must still persist to SQLite.
            huge_msgs = [{"role": "user", "content": "z" * (cap_bytes + 50_000)}]
            store.put_response(
                "resp_oversized",
                normalize_nvme_key("oversized"),
                "sid-big",
                9999,
                messages=huge_msgs,
                endpoint="responses",
            )
            assert store.mem_response_bytes <= cap_bytes
            assert "resp_oversized" not in store._mem_responses

            # Read-your-writes regression: NO manual store.flush() before get_response()!
            rbig = store.get_response("resp_oversized")
            assert rbig is not None and len(rbig["messages"][0]["content"]) == cap_bytes + 50_000
            assert store.mem_response_bytes <= cap_bytes
            assert "resp_oversized" not in store._mem_responses

            # Evicted entries also read back losslessly from SQLite without manual flush.
            r0 = store.get_response("resp_cap_0")
            assert r0 is not None and r0["messages"][0]["content"].endswith("-0")
            assert store.mem_response_bytes <= cap_bytes
        finally:
            store.close(timeout=2.0)


def test_get_response_ram_miss_flushes_async_writes_and_respects_ttl() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Oversized + MEM_MAX_MIB=0 immediate read-your-writes under a delayed async writer (no manual flush()).
        store = ResponseLineageStore(root_dir=tmp, max_mem_response_bytes=0, ttl_sec=3600.0)
        try:
            orig_apply = store._apply_sql_batch

            def _slow_apply(batch: list[tuple]) -> None:
                time.sleep(0.05)
                orig_apply(batch)

            store._apply_sql_batch = _slow_apply  # type: ignore[method-assign]
            msgs = [{"role": "user", "content": "immediate turn-2 lineage"}]
            store.put_response(
                "resp_zero_ram",
                normalize_nvme_key("zero-ram-sess"),
                "sid-zero",
                321,
                messages=msgs,
                endpoint="responses",
            )
            assert "resp_zero_ram" not in store._mem_responses
            got = store.get_response("resp_zero_ram")
            assert got is not None
            assert got["session_id"] == "sid-zero"
            assert got["messages"] == msgs

            # 2. Expired SQLite row must NOT be returned or re-hydrated into _mem_responses.
            expired_ts = time.time() - 7200.0
            with store._lock:
                conn = store._ensure_conn()
                conn.execute(
                    "INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("resp_expired_db", normalize_nvme_key("exp-sess"), "sid-exp", 10, 0, None, expired_ts),
                )
                conn.commit()
            store.max_mem_response_bytes = 1024 * 1024
            assert store.get_response("resp_expired_db") is None
            assert "resp_expired_db" not in store._mem_responses
        finally:
            store.close(timeout=2.0)


def test_auto_vacuum_incremental_ttl_prune_orphan_aliases_and_reaper_integration() -> None:
    now = 1_800_000_000.0
    seven_days = 7 * 86400.0
    expired_ts = now - (8 * 86400.0)
    orphan_ts = now - (2 * 86400.0)
    fresh_ts = now - 600.0

    with tempfile.TemporaryDirectory() as tmp:
        reaper = NvmeReaper(root_dir=tmp, ttl_sec=seven_days, lineage_ttl_sec=seven_days, lineage_max_rows=50000)
        reaper.ensure_dirs()
        store = ResponseLineageStore(root_dir=tmp, ttl_sec=seven_days)
        try:
            # Ensure DB created with auto_vacuum = INCREMENTAL (2).
            store.put_response(
                "resp_fresh",
                normalize_nvme_key("fresh-sess"),
                "fresh-sess",
                128,
                messages=[{"role": "user", "content": "keep me"}],
                endpoint="responses",
            )
            assert store.flush(timeout=2.0)

            conn = sqlite3.connect(store.db_path)
            try:
                assert conn.execute("PRAGMA auto_vacuum;").fetchone()[0] == 2

                # Seed 40 expired responses (~20 KiB unique incompressible-ish text each to create real SQLite pages),
                # 1 pinned expired response, 1 expired conversation, 1 fresh conversation,
                # expired/orphan/reaped/fresh aliases.
                pinned_key = normalize_nvme_key("pinned-active-sess")
                reaped_sess_key = normalize_nvme_key("nvme-expired-sess")
                dangling_orphan_key = normalize_nvme_key("dead-orphan-sess")
                ram_only_fresh_key = normalize_nvme_key("ram-only-live-sess")

                for i in range(40):
                    sk = normalize_nvme_key(f"exp-sess-{i}")
                    # Deterministic high-entropy payload so pages are actually allocated on disk.
                    blob = os.urandom(8192)
                    conn.execute(
                        "INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (f"resp_exp_{i}", sk, f"exp-{i}", 500, i, blob, expired_ts - i),
                    )
                conn.execute(
                    "INSERT INTO response_lineage(response_id, session_key, session_id, seq_len, prompt_crc32, messages_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("resp_pinned_old", pinned_key, "pinned-active-sess", 200, 1, None, expired_ts),
                )
                conn.execute(
                    "INSERT INTO conversation_lineage(conversation_id, session_key, session_id, last_response_id, seq_len, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    ("conv_exp", normalize_nvme_key("conv-exp"), "conv-exp", "", 10, expired_ts),
                )
                conn.execute(
                    "INSERT INTO conversation_lineage(conversation_id, session_key, session_id, last_response_id, seq_len, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    ("conv_fresh", normalize_nvme_key("conv-fresh"), "conv-fresh", "", 10, fresh_ts),
                )
                # Aliases:
                # 1) expired > 7d
                conn.execute(
                    "INSERT INTO alias_lineage(alias_hash, session_key, session_id, seq_len, prefix_crc32, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    ("alias_exp", normalize_nvme_key("a-exp"), "a-exp", 10, 1, expired_ts),
                )
                # 2) alias linked to an expired NVMe session file (reaped by Pass 1)
                conn.execute(
                    "INSERT INTO alias_lineage(alias_hash, session_key, session_id, seq_len, prefix_crc32, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    ("alias_reaped_nvme", reaped_sess_key, "nvme-expired-sess", 10, 2, fresh_ts),
                )
                # 3) dangling orphan alias older than 24h grace window (no NVMe file, no response/conv row)
                conn.execute(
                    "INSERT INTO alias_lineage(alias_hash, session_key, session_id, seq_len, prefix_crc32, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    ("alias_dangling_orphan", dangling_orphan_key, "dead-orphan-sess", 10, 3, orphan_ts),
                )
                # 4) fresh RAM-only alias (< 24h grace window, no NVMe file yet) -> MUST SURVIVE!
                conn.execute(
                    "INSERT INTO alias_lineage(alias_hash, session_key, session_id, seq_len, prefix_crc32, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    ("alias_ram_fresh", ram_only_fresh_key, "ram-only-live-sess", 10, 4, fresh_ts),
                )
                conn.execute("UPDATE response_lineage SET updated_at=? WHERE response_id='resp_fresh'", (fresh_ts,))
                conn.commit()
                pages_before = conn.execute("PRAGMA page_count;").fetchone()[0]
            finally:
                conn.close()

            # Create an expired NVMe session file on disk for reaped_sess_key.
            sp = session_path(tmp, reaped_sess_key)
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            with open(sp, "wb") as f:
                f.write(b"expired-session-data")
            os.utime(sp, (expired_ts, expired_ts))

            # Concurrent reader thread while reaper runs to prove non-blocking WAL operation.
            reader_errors: list[Exception] = []

            def _concurrent_reader() -> None:
                try:
                    for _ in range(30):
                        r = store.get_response("resp_fresh")
                        assert r is not None
                except Exception as exc:
                    reader_errors.append(exc)

            rt = threading.Thread(target=_concurrent_reader)
            rt.start()
            reap_stats = reaper.run_reap_pass(now=now, active_keys={pinned_key})
            rt.join(timeout=5.0)
            assert not reader_errors, f"concurrent reader failed during reap: {reader_errors}"

            assert reap_stats["reaped_ttl"] == 1
            lp = reap_stats.get("lineage_pruned")
            assert lp is not None
            assert lp["deleted_responses"] == 40
            assert lp["deleted_conversations"] == 1
            assert lp["deleted_aliases"] == 1
            assert lp["deleted_orphan_aliases"] == 2  # alias_reaped_nvme + alias_dangling_orphan
            assert lp["auto_vacuum_mode"] == 2
            assert lp["vacuumed_pages"] > 0
            assert lp["freelist_after"] < lp["freelist_before"]

            conn = sqlite3.connect(store.db_path)
            try:
                resp_ids = {r[0] for r in conn.execute("SELECT response_id FROM response_lineage").fetchall()}
                conv_ids = {r[0] for r in conn.execute("SELECT conversation_id FROM conversation_lineage").fetchall()}
                alias_ids = {r[0] for r in conn.execute("SELECT alias_hash FROM alias_lineage").fetchall()}
                pages_after = conn.execute("PRAGMA page_count;").fetchone()[0]
            finally:
                conn.close()

            assert resp_ids == {"resp_fresh", "resp_pinned_old"}
            assert conv_ids == {"conv_fresh"}
            assert alias_ids == {"alias_ram_fresh"}
            assert pages_after < pages_before

            # Row-cap enforcement test via prune_lineage_sqlite directly.
            for i in range(12):
                store.put_response(
                    f"resp_rowcap_{i}",
                    normalize_nvme_key(f"rc-{i}"),
                    f"rc-{i}",
                    10,
                    endpoint="openai",
                )
            assert store.flush(timeout=2.0)
            rc_stats = prune_lineage_sqlite(
                store.db_path,
                ttl_sec=0,
                max_rows=5,
                now=now + 100.0,
                active_keys={pinned_key},
            )
            assert rc_stats["deleted_responses"] >= 8
        finally:
            store.close(timeout=2.0)
