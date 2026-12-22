"""Regression tests for compat-keyed 3-tier cache namespaces, corrupt-checkpoint MISS recovery,
idle-dirty shadow sync, daily TBW budget enforcement, 3-phase Anti-Xid shutdown flush,
and 2-GPU vision configuration/teardown safety.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nvme_session_streamer  # noqa: E402
from serve.nvme_reaper import (  # noqa: E402
    DailyTbwBudget,
    NvmeReaper,
    STRSESS_V2_FOOTER_BYTES,
    STRSESS_V2_HEADER_BYTES,
    STRSESS_V2_MAGIC,
    STRSESS_V2_VERSION,
    base_path,
    base_shard_lock,
    compute_cache_compat_key_hex16,
    compute_compat_config_fingerprint,
    normalize_compat_key,
    session_hash64,
    session_path,
    session_shard_lock,
    validate_or_quarantine_session_file,
)
from serve.server import Service, SessionLeaseRegistry, StrataEngine, apply_vision_lazy_env, vision_env  # noqa: E402
from serve.session_router import ResponseLineageStore  # noqa: E402

SERVER_PY = Path(__file__).resolve().parent / "server.py"
_GIB = 1024 ** 3


def _hex64(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _touch_file(path: str, size: int, mtime: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        if size > 0:
            f.truncate(size)
    os.utime(path, (mtime, mtime))


def _write_valid_strsess_v2(
    path: str,
    *,
    model_fp: int = 0x1122334455667788,
    config_fp: int = 0x99AABBCCDDEEFF00,
    seq_len: int = 4096,
    token_hash: int = 0xABCD,
    prefix64_hash: int = 0x1234,
) -> None:
    total = STRSESS_V2_HEADER_BYTES + STRSESS_V2_FOOTER_BYTES
    hdr = bytearray(STRSESS_V2_HEADER_BYTES)
    hdr[0:8] = STRSESS_V2_MAGIC
    struct.pack_into("<II", hdr, 8, STRSESS_V2_VERSION, STRSESS_V2_HEADER_BYTES)
    struct.pack_into("<Q", hdr, 24, model_fp)
    struct.pack_into("<Q", hdr, 32, config_fp)
    struct.pack_into("<Q", hdr, 40, seq_len)
    struct.pack_into("<Q", hdr, 64, total)
    struct.pack_into("<Q", hdr, 184, token_hash)
    struct.pack_into("<Q", hdr, 224, prefix64_hash)
    hval = session_hash64(hdr, 0)
    struct.pack_into("<Q", hdr, 248, hval)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(b"\x00" * STRSESS_V2_FOOTER_BYTES)


class TestCompatKeyNamespaces(unittest.TestCase):
    def test_cpp_golden_vector_compat01(self) -> None:
        fp = compute_compat_config_fingerprint(
            snapshot_format_version=2,
            engine_version="0.9.0",
            backend="cuda",
            kv="fp8",
            max_context=524288,
            kv_resident=0,
            mtp_window=3,
            kv_rot=False,
            qsa_idx_fp16=False,
            gdn_state_dtype=0,
            head_dim=128,
            n_layers=48,
            rope=(1, 1000000.0, 1.0, 1.0, 0.0, 0.0, 1.0, 32.0, 1.0),
            cvec=0,
            layer_split=(12, 24, 36),
            switches=[("native_gdn", 1), ("native_qsa", 1)],
            lora_stack=[("lora_hash_a", 0x3F800000)],
        )
        self.assertEqual(fp, 0x7FDBBC65EFBDFFDA)
        self.assertEqual(compute_cache_compat_key_hex16(0xAAAA111122223333, fp), "fbfe92c0b16be02b")
        self.assertEqual(
            compute_cache_compat_key_hex16(0x0123456789ABCDEF, 0xFEDCBA9876543210),
            "22015b79779e0e40",
        )
        # snapshot_format_version == 0 binds engine_version; > 0 decouples from it.
        fp_v2_other_ver = compute_compat_config_fingerprint(
            snapshot_format_version=2,
            engine_version="9.9.9",
            backend="cuda",
            kv="fp8",
            max_context=524288,
            kv_resident=0,
            mtp_window=3,
            kv_rot=False,
            qsa_idx_fp16=False,
            gdn_state_dtype=0,
            head_dim=128,
            n_layers=48,
            rope=(1, 1000000.0, 1.0, 1.0, 0.0, 0.0, 1.0, 32.0, 1.0),
            cvec=0,
            layer_split=(12, 24, 36),
            switches=[("native_gdn", 1), ("native_qsa", 1)],
            lora_stack=[("lora_hash_a", 0x3F800000)],
        )
        self.assertEqual(fp, fp_v2_other_ver)
        fp_v0_a = compute_compat_config_fingerprint(snapshot_format_version=0, engine_version="0.9.0", backend="cuda")
        fp_v0_b = compute_compat_config_fingerprint(snapshot_format_version=0, engine_version="0.9.1", backend="cuda")
        self.assertNotEqual(fp_v0_a, fp_v0_b)

    def test_class_a_sensitivity_and_class_b_canonical_stability(self) -> None:
        base_fp = compute_compat_config_fingerprint(
            snapshot_format_version=3,
            backend="cuda",
            kv="q8_0",
            max_context=524288,
            kv_resident=524288,
            mtp_window=16,
            kv_rot=1,
            qsa_idx_fp16=False,
            gdn_state_dtype=0,
            head_dim=128,
            n_layers=40,
            rope={"type": "yarn", "factor": 4.0},
            cvec=0,
            layer_split=[10, 20, 30],
            switches={"qsa_idx_fp8": 1, "no_ple": 0},
            lora_stack=[("bbbb", 0x3F800000), ("aaaa", 0x3F000000)],
        )
        # Reordered dicts / lora_stack produce identical fingerprint.
        reordered_fp = compute_compat_config_fingerprint(
            snapshot_format_version=3,
            backend="cuda",
            kv="q8_0",
            max_context=524288,
            kv_resident=524288,
            mtp_window=16,
            kv_rot=1,
            qsa_idx_fp16=False,
            gdn_state_dtype=0,
            head_dim=128,
            n_layers=40,
            rope={"factor": 4.0, "type": "yarn"},
            cvec="0",
            layer_split=[10, 20, 30],
            switches=[("no_ple", 0), ("qsa_idx_fp8", 1)],
            lora_stack=[("AAAA", 0x3F000000), ("BBBB", 0x3F800000)],
        )
        self.assertEqual(base_fp, reordered_fp)

        k_base = compute_cache_compat_key_hex16(0x1234, base_fp)
        self.assertEqual(len(k_base), 16)
        self.assertEqual(k_base, k_base.lower())

        # Every Class A field mutation changes compat_key.
        k_model = compute_cache_compat_key_hex16(0x1235, base_fp)
        self.assertNotEqual(k_base, k_model)
        mutations = [
            {"kv": "fp16"},
            {"max_context": 262144},
            {"layer_split": [14]},
            {"qsa_idx_fp16": True},
            {"head_dim": 256},
            {"n_layers": 48},
            {"snapshot_format_version": 2},
            {"rope": {"type": "linear", "factor": 1.0}},
            {"cvec": 42},
            {"switches": {"qsa_idx_fp8": 0, "no_ple": 0}},
            {"lora_stack": [("aaaa", 0x3F000000)]},
        ]
        for mut in mutations:
            kw = dict(
                snapshot_format_version=3,
                backend="cuda",
                kv="q8_0",
                max_context=524288,
                kv_resident=524288,
                mtp_window=16,
                kv_rot=1,
                qsa_idx_fp16=False,
                gdn_state_dtype=0,
                head_dim=128,
                n_layers=40,
                rope={"type": "yarn", "factor": 4.0},
                cvec=0,
                layer_split=[10, 20, 30],
                switches={"qsa_idx_fp8": 1, "no_ple": 0},
                lora_stack=[("bbbb", 0x3F800000), ("aaaa", 0x3F000000)],
            )
            kw.update(mut)
            self.assertNotEqual(
                k_base,
                compute_cache_compat_key_hex16(0x1234, compute_compat_config_fingerprint(**kw)),
                msg=f"mutation {mut} did not change compat_key",
            )

    def test_compat_key_validation_and_namespace_paths(self) -> None:
        self.assertEqual(normalize_compat_key("ABCDEF0123456789"), "abcdef0123456789")
        for bad in ("", "abc", "0" * 15, "0" * 17, "../1234567890abc", "g" * 16, "0123/56789abcdef"):
            self.assertEqual(normalize_compat_key(bad), "")
        sk = _hex64("k")
        ck = "0123456789abcdef"
        self.assertEqual(session_path("/r", sk), os.path.join("/r", "sessions", sk[:2], f"{sk}.strsess"))
        self.assertEqual(session_path("/r", sk, ck), os.path.join("/r", ck, "sessions", sk[:2], f"{sk}.strsess"))
        self.assertEqual(base_path("/r", sk, ck), os.path.join("/r", ck, "bases", f"b_{sk}.strsess"))
        self.assertEqual(session_shard_lock("/r", sk, ck), os.path.join("/r", ck, "sessions", sk[:2], ".shard.lock"))
        self.assertEqual(base_shard_lock("/r", ck), os.path.join("/r", ck, "bases", ".shard.lock"))

    def test_multi_namespace_reaper_non_destructive_ttl_and_pressure_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_750_000_000.0
            ck_a = "aaaa111122223333"
            ck_b = "bbbb444455556666"
            k_a_exp = _hex64("a-exp")
            k_a_hot = _hex64("a-hot")
            k_b_10d = _hex64("b-10d")
            k_b_old = _hex64("b-old")

            reaper = NvmeReaper(
                root_dir=tmp,
                compat_key=ck_a,
                ttl_sec=7 * 86400,
                inactive_ns_ttl_sec=30 * 86400,
                high_bytes=10000,
                low_bytes=5000,
                min_free_bytes=0,
                pid_alive_fn=lambda pid: False,
            )
            reaper.ensure_dirs()
            _touch_file(session_path(tmp, k_a_exp, ck_a), 400, now - 10 * 86400)
            _touch_file(session_path(tmp, k_a_hot, ck_a), 400, now - 60)
            _touch_file(session_path(tmp, k_b_10d, ck_b), 400, now - 10 * 86400)
            _touch_file(session_path(tmp, k_b_old, ck_b), 400, now - 35 * 86400)
            # Orphan tmp in inactive namespace must NOT be touched by active ck_a sweep.
            tmp_a = os.path.join(tmp, ck_a, "tmp", "99999_1_1.tmp")
            tmp_b = os.path.join(tmp, ck_b, "tmp", "99999_2_2.tmp")
            _touch_file(tmp_a, 64, now - 10)
            _touch_file(tmp_b, 64, now - 10)

            stats = reaper.run_reap_pass(now=now)
            self.assertEqual(stats["swept_tmp"], 1)
            self.assertFalse(os.path.exists(tmp_a))
            self.assertTrue(os.path.exists(tmp_b))
            self.assertFalse(os.path.exists(session_path(tmp, k_a_exp, ck_a)))  # active 7d TTL reaped
            self.assertTrue(os.path.exists(session_path(tmp, k_a_hot, ck_a)))   # active fresh kept
            self.assertTrue(os.path.exists(session_path(tmp, k_b_10d, ck_b)))   # inactive 10d kept (< 30d)
            self.assertFalse(os.path.exists(session_path(tmp, k_b_old, ck_b)))  # inactive 35d reaped (> 30d)

            # Under watermark pressure, inactive ck_b is evicted BEFORE active ck_a.
            k_a_older = _hex64("a-older")
            _touch_file(session_path(tmp, k_a_older, ck_a), 400, now - 5 * 86400)
            reaper.high_bytes = 900
            reaper.low_bytes = 800
            reaper.run_reap_pass(now=now)
            self.assertFalse(os.path.exists(session_path(tmp, k_b_10d, ck_b)))
            self.assertTrue(os.path.exists(session_path(tmp, k_a_older, ck_a)))
            self.assertTrue(os.path.exists(session_path(tmp, k_a_hot, ck_a)))

            # Switching back with all ck_b sessions gone lets empty ck_b dir (including lineage sqlite sidecars) be pruned.
            os.unlink(tmp_b)
            for sfn in ("compat_meta.json", "response_lineage.sqlite", "response_lineage.sqlite-wal", "response_lineage.sqlite-shm"):
                _touch_file(os.path.join(tmp, ck_b, sfn), 16, now)
            self.assertTrue(reaper._prune_empty_inactive_namespace(ck_b))
            self.assertFalse(os.path.exists(os.path.join(tmp, ck_b)))
            # Active namespace must never be pruned even when empty.
            self.assertFalse(reaper._prune_empty_inactive_namespace(ck_a))

    def test_prune_empty_inactive_namespace_removes_lineage_sqlite_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_750_000_000.0
            ck_a = "aaaa111122223333"
            ck_b = "bbbb444455556666"
            reaper = NvmeReaper(root_dir=tmp, compat_key=ck_a)
            reaper.ensure_dirs()
            for sub in ("sessions", "bases", "tmp"):
                os.makedirs(os.path.join(tmp, ck_b, sub), exist_ok=True)
            for sfn in (
                "compat_meta.json",
                "response_lineage.sqlite",
                "response_lineage.sqlite-wal",
                "response_lineage.sqlite-shm",
            ):
                _touch_file(os.path.join(tmp, ck_b, sfn), 16, now)
            # Refuses to prune if a session file is still present.
            sfile = session_path(tmp, _hex64("keep"), ck_b)
            _touch_file(sfile, 64, now)
            self.assertFalse(reaper._prune_empty_inactive_namespace(ck_b))
            self.assertTrue(os.path.exists(os.path.join(tmp, ck_b, "response_lineage.sqlite")))
            # Once sessions/bases are gone, removes metadata + SQLite sidecars + namespace dir.
            os.unlink(sfile)
            os.rmdir(os.path.dirname(sfile))
            self.assertTrue(reaper._prune_empty_inactive_namespace(ck_b))
            self.assertFalse(os.path.exists(os.path.join(tmp, ck_b)))
            # Never prunes active namespace.
            self.assertFalse(reaper._prune_empty_inactive_namespace(ck_a))

    def test_lineage_store_isolates_namespaces_prod_test_prod(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ck_a = "1111222233334444"
            ck_b = "5555666677778888"
            store = ResponseLineageStore(root_dir=tmp, compat_key=ck_a)
            try:
                store.put_response("resp-a", _hex64("sa"), "sid-a", 1024, messages=[{"role": "user", "content": "A"}])
                self.assertTrue(store.flush(timeout=2.0))
                store.set_compat_key(ck_b)
                self.assertIsNone(store.get_response("resp-a"))
                store.put_response("resp-b", _hex64("sb"), "sid-b", 2048, messages=[{"role": "user", "content": "B"}])
                self.assertTrue(store.flush(timeout=2.0))
                store.set_compat_key(ck_a)
                self.assertIsNone(store.get_response("resp-b"))
                row_a = store.get_response("resp-a")
                self.assertIsNotNone(row_a)
                self.assertEqual(row_a["seq_len"], 1024)
            finally:
                store.close(timeout=2.0)

    def test_nvme_cache_status_propagates_compat_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ck = "deadbeef01234567"
            eng = object.__new__(StrataEngine)
            eng.env = {"STRATA_NVME_PERSIST": "1"}
            eng.nvme_lines = mock.Mock()
            eng.alive = lambda: True
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            eng.nvme_reaper = NvmeReaper(root_dir=tmp)
            eng.lineage_store = ResponseLineageStore(root_dir=tmp)
            eng._nvme_ipc = mock.Mock(return_value=f"NVME_CACHE_STATUS compat_key={ck} evicted_keys=none")
            try:
                res = eng.nvme_cache_status(force=True)
                self.assertEqual(res["compat_key"], ck)
                self.assertEqual(eng.session_leases.compat_key, ck)
                self.assertEqual(eng.nvme_reaper.active_compat_key, ck)
                self.assertEqual(eng.lineage_store.compat_key, ck)
            finally:
                eng.lineage_store.close(timeout=2.0)


class TestCorruptAndMismatchRecovery(unittest.TestCase):
    def test_validate_or_quarantine_session_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ck = "0011223344556677"
            sk_ok = _hex64("ok")
            sk_corrupt = _hex64("corrupt")
            p_ok = session_path(tmp, sk_ok, ck)
            p_corrupt = session_path(tmp, sk_corrupt, ck)
            _write_valid_strsess_v2(p_ok, model_fp=11, config_fp=22)

            status, info = validate_or_quarantine_session_file(
                p_ok, root_dir=tmp, compat_key=ck, expected_model_fp=11, expected_config_fp=22
            )
            self.assertEqual(status, "ok")
            self.assertIsNotNone(info)

            # Compat mismatch returns MISS semantics and leaves valid file intact.
            status, info = validate_or_quarantine_session_file(
                p_ok, root_dir=tmp, compat_key=ck, expected_model_fp=11, expected_config_fp=99
            )
            self.assertEqual(status, "mismatch")
            self.assertTrue(os.path.exists(p_ok))

            # Corrupt checksum gets quarantined cleanly into <ns>/tmp/.
            _write_valid_strsess_v2(p_corrupt, model_fp=11, config_fp=22)
            with open(p_corrupt, "r+b") as f:
                f.seek(248)
                f.write(b"\xFF" * 8)
            status, info = validate_or_quarantine_session_file(p_corrupt, root_dir=tmp, compat_key=ck, now=12345)
            self.assertEqual(status, "corrupt")
            self.assertIsNone(info)
            self.assertFalse(os.path.exists(p_corrupt))
            quarantined = os.listdir(os.path.join(tmp, ck, "tmp"))
            self.assertTrue(any(name.startswith("corrupt_") for name in quarantined))

    def test_promote_from_nvme_refuses_legacy_or_mismatched_snapshot_without_mutating_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = SessionLeaseRegistry(cache_dir=tmp, compat_key="aabbccddeeff0011")
            eng = SimpleNamespace(slot_held=[[1, 2, 3]])
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "0", "STRATA_CACHE_COMPAT_NS": "1"}):
                with mock.patch.object(
                    nvme_session_streamer, "get_session_metadata", return_value={"tokens": 100}
                ):
                    self.assertFalse(reg.promote_from_nvme("s-legacy", 0, eng))
                    self.assertEqual(eng.slot_held[0], [1, 2, 3])

                with mock.patch.object(
                    nvme_session_streamer,
                    "get_session_metadata",
                    return_value={"compat_key": "0000000000000000", "has_real_kv_state": True},
                ):
                    self.assertFalse(reg.promote_from_nvme("s-mismatch", 0, eng))
                    self.assertEqual(eng.slot_held[0], [1, 2, 3])

                with mock.patch.object(
                    nvme_session_streamer,
                    "get_session_metadata",
                    return_value={"compat_key": "aabbccddeeff0011", "has_real_kv_state": True},
                ), mock.patch.object(
                    nvme_session_streamer,
                    "read_session_checkpoint",
                    return_value={
                        "metadata": {
                            "compat_key": "aabbccddeeff0011",
                            "has_real_kv_state": True,
                            "tokens": 2,
                            "token_ids": [10, 20],
                        },
                        "duration_s": 0.01,
                    },
                ):
                    self.assertTrue(reg.promote_from_nvme("s-ok", 0, eng))
                    self.assertEqual(eng.slot_held[0], [10, 20])

    def test_set_compat_key_clears_stale_leases_only_on_namespace_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = SessionLeaseRegistry(cache_dir=tmp)
            reg.acquire("s1", slot=0, held_count=100, session_key=_hex64("s1"))
            # Initial binding "" -> ck_a preserves boot leases.
            reg.set_compat_key("aaaa111122223333")
            self.assertIn("s1", reg.leases)
            reg.mark_hydrating(_hex64("h1"), True)
            # Switching ck_a -> ck_b clears stale in-memory leases, key map, and hydrating set.
            reg.set_compat_key("bbbb444455556666")
            self.assertEqual(reg.leases, {})
            self.assertEqual(reg._key_to_sid, {})
            self.assertEqual(reg._hydrating_keys, set())

    def test_get_session_tier_compat_ns_refuses_legacy_and_mismatched_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = SessionLeaseRegistry(cache_dir=tmp, compat_key="aabbccddeeff0011")
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "0", "STRATA_CACHE_COMPAT_NS": "1"}):
                with mock.patch.object(nvme_session_streamer, "has_session", return_value=True):
                    with mock.patch.object(nvme_session_streamer, "get_session_metadata", return_value={"tokens": 100}):
                        self.assertEqual(reg.get_session_tier(session_id="s-legacy"), ("not_cached", None))
                    with mock.patch.object(
                        nvme_session_streamer,
                        "get_session_metadata",
                        return_value={"compat_key": "0000000000000000", "has_real_kv_state": True},
                    ):
                        self.assertEqual(reg.get_session_tier(session_id="s-mismatch"), ("not_cached", None))
                    good = {"compat_key": "aabbccddeeff0011", "has_real_kv_state": True}
                    with mock.patch.object(nvme_session_streamer, "get_session_metadata", return_value=good):
                        self.assertEqual(reg.get_session_tier(session_id="s-ok"), ("nvme", good))

    def test_get_session_tier_detects_delta_v2_v3_sidecars_in_compat_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ck = "fedcba9876543210"
            sk = _hex64("delta-sess")
            slots_path = f"{session_path(tmp, sk, ck)}.gdn.slots"
            _touch_file(slots_path, 4096, time.time())
            reg = SessionLeaseRegistry(cache_dir=tmp, compat_key=ck)
            with mock.patch.dict(
                os.environ,
                {"STRATA_NVME_PERSIST": "1", "STRATA_NVME_PERSIST_DIR": tmp},
            ):
                tier, meta = reg.get_session_tier(session_id="sid-1", session_key=sk)
                self.assertEqual(tier, "nvme")
                self.assertEqual(meta["file_path"], slots_path)
                self.assertEqual(meta["compat_key"], ck)


class TestIdleShadowSyncAndTbwBudget(unittest.TestCase):
    def test_ram_ttl_defaults_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("STRATA_IDLE_SHADOW_SYNC", None)
                os.environ.pop("STRATA_RAM_TTL_SEC", None)
                self.assertEqual(SessionLeaseRegistry(cache_dir=tmp).ram_ttl, 1800.0)
            with mock.patch.dict(os.environ, {"STRATA_IDLE_SHADOW_SYNC": "1"}, clear=False):
                os.environ.pop("STRATA_RAM_TTL_SEC", None)
                self.assertEqual(SessionLeaseRegistry(cache_dir=tmp).ram_ttl, 604800.0)
            with mock.patch.dict(os.environ, {"STRATA_IDLE_SHADOW_SYNC": "1", "STRATA_RAM_TTL_SEC": "86400"}):
                self.assertEqual(SessionLeaseRegistry(cache_dir=tmp).ram_ttl, 86400.0)

    def test_idle_shadow_sync_gating_keeps_ram_hot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_750_000_000.0
            with mock.patch.dict(
                os.environ,
                {
                    "STRATA_IDLE_SHADOW_SYNC": "1",
                    "STRATA_NVME_SHADOW_IDLE_SEC": "1500",
                    "STRATA_NVME_SHADOW_MIN_DELTA_TOKENS": "16384",
                    "STRATA_NVME_DAILY_BUDGET_GIB": "180",
                },
            ):
                reg = SessionLeaseRegistry(cache_dir=tmp)
                reg.acquire("s-active", slot=0, held_count=32768)
                reg.demote_to_ram("s-active")
                reg.record_shadow_activity("s-active", 32768, now=now - 600)  # idle 10m < 25m

                reg.acquire("s-small", slot=1, held_count=8192)
                reg.demote_to_ram("s-small")
                reg.record_shadow_activity("s-small", 8192, now=now - 2400)  # delta 8K < 16K

                reg.acquire("s-ready", slot=2, held_count=20000)
                reg.demote_to_ram("s-ready")
                reg.record_shadow_activity("s-ready", 20000, now=now - 2000)  # idle 33m & delta 20K

                elig = reg.eligible_shadow_sync_sessions(now=now)
                self.assertEqual([e["session_id"] for e in elig], ["s-ready"])

                self.assertTrue(reg.mark_shadow_synced("s-ready", 20000, reserved_est=1024, actual_written=512, now=now))
                # Session MUST stay hot in RAM and must NOT be re-selected until +16K more tokens + idle.
                self.assertEqual(reg.leases["s-ready"]["tier"], "ram")
                self.assertEqual(reg.eligible_shadow_sync_sessions(now=now), [])
                self.assertEqual(reg.tbw_budget.rolling_used_bytes(now_s=now), 512)

    def test_daily_tbw_token_bucket_budget_bypass_refund_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_750_000_000.0
            budget = DailyTbwBudget(tmp, daily_budget_gib=180)
            # Fill to 179 GiB.
            budget.commit_reservation(0, 179 * _GIB, now_s=now)
            # Shadow sync needing 2 GiB pauses cleanly at 180 GiB cap.
            self.assertFalse(budget.try_reserve("idle_shadow", 2 * _GIB, now_s=now))
            self.assertFalse(budget.try_reserve("base", 2 * _GIB, now_s=now))
            # Urgent eviction and shutdown ALWAYS bypass pause gate and debit actual bytes.
            self.assertTrue(budget.try_reserve("eviction", 2 * _GIB, now_s=now))
            budget.commit_reservation(2 * _GIB, 1 * _GIB, now_s=now)
            # Cancelled write releases reservation cleanly.
            self.assertTrue(budget.try_reserve("shutdown", 5 * _GIB, now_s=now))
            budget.commit_reservation(5 * _GIB, 0, now_s=now)
            st = budget.status(now_s=now)
            self.assertEqual(st["used_bytes"], 180 * _GIB)
            self.assertEqual(st["reserved_bytes"], 0)
            self.assertEqual(st["paused_count"], 2)

            # Persists across restart in <base_root>/tbw_governor_py.json and expires after 24h.
            self.assertEqual(os.path.basename(budget.state_path), "tbw_governor_py.json")
            reloaded = DailyTbwBudget(tmp, daily_budget_gib=180)
            self.assertEqual(reloaded.rolling_used_bytes(now_s=now), 180 * _GIB)
            self.assertEqual(reloaded.rolling_used_bytes(now_s=now + 25 * 3600), 0)

            # Corrupt state file degrades gracefully without raising.
            with open(reloaded.state_path, "w", encoding="utf-8") as f:
                f.write("{not-valid-json")
            recovered = DailyTbwBudget(tmp, daily_budget_gib=180)
            self.assertEqual(recovered.rolling_used_bytes(now_s=now), 0)

    def test_tbw_separates_cpp_and_py_files_sums_both_and_shares_instance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_750_000_000.0
            cur_hr = int(now // 3600.0)
            cpp_path = os.path.join(tmp, "tbw_governor_state.json")
            cpp_payload = {
                "version": 1,
                "updated_unix_s": int(now),
                "buckets": [{"unix_hour": cur_hr, "bytes": 10 * _GIB, "hard_base_bytes": 0}],
            }
            with open(cpp_path, "w", encoding="utf-8") as f:
                json.dump(cpp_payload, f)
            cpp_before = Path(cpp_path).read_text(encoding="utf-8")

            budget = DailyTbwBudget(tmp, daily_budget_gib=50)
            self.assertEqual(budget.rolling_used_bytes(now_s=now), 10 * _GIB)
            budget.commit_reservation(0, 5 * _GIB, now_s=now)
            # C++ file must remain completely untouched by Python writes.
            self.assertEqual(Path(cpp_path).read_text(encoding="utf-8"), cpp_before)
            self.assertEqual(budget.rolling_used_bytes(now_s=now), 15 * _GIB)
            # Reloading does NOT double-count C++ bytes.
            reloaded = DailyTbwBudget(tmp, daily_budget_gib=50)
            self.assertEqual(reloaded.rolling_used_bytes(now_s=now), 15 * _GIB)

            # Evicted lease mid-sync must still release reserved_bytes and debit actual_written.
            reg = SessionLeaseRegistry(cache_dir=tmp, tbw_budget=budget)
            self.assertTrue(budget.try_reserve("idle_shadow", 2 * _GIB, now_s=now))
            self.assertFalse(reg.mark_shadow_synced("gone-session", 4096, reserved_est=2 * _GIB, actual_written=1 * _GIB, now=now))
            st = budget.status(now_s=now)
            self.assertEqual(st["reserved_bytes"], 0)
            self.assertEqual(st["used_bytes"], 16 * _GIB)

            # Save error unlinks tmp file cleanly.
            with mock.patch("serve.nvme_reaper.os.replace", side_effect=OSError("disk full")):
                self.assertFalse(budget.save_state())
            leftovers = [n for n in os.listdir(tmp) if n.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            # Fallback to STRATA_TBW_SOFT_GB_DAY when STRATA_NVME_DAILY_BUDGET_GIB is unset.
            with mock.patch.dict(os.environ, {"STRATA_TBW_SOFT_GB_DAY": "150"}, clear=True):
                soft_b = DailyTbwBudget(tmp)
                self.assertEqual(soft_b.daily_budget_bytes, 150 * 1_000_000_000)

            # Service shares ONE DailyTbwBudget instance between session_leases and nvme_reaper.
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST_DIR": tmp, "STRATA_NVME_REAPER": "0"}):
                fake_tok = SimpleNamespace(encode=lambda s, parse_special=False: [1], control_tokens=())
                svc = Service(engine=None, tokenizer=fake_tok, template=None, model_name="test-model")
                self.assertIs(svc.session_leases.tbw_budget, svc.nvme_reaper.tbw_budget)
                svc.lineage_store.close(timeout=2.0)


class TestShutdownFlushAndAntiXidOrdering(unittest.TestCase):
    def test_engine_close_uses_bounded_flush_timeout_and_quit_wait(self) -> None:
        events: list[str] = []
        wlock_state = {"held": False}

        class _TrackLock:
            def __enter__(self):
                wlock_state["held"] = True
                return self

            def __exit__(self, *args):
                wlock_state["held"] = False

        class _MockStdin:
            def write(self, data: str) -> int:
                assert wlock_state["held"], "stdin.write called without wlock!"
                events.append(f"stdin:{data.strip()}")
                return len(data)

            def flush(self) -> None:
                assert wlock_state["held"], "stdin.flush called without wlock!"

            def close(self) -> None:
                assert wlock_state["held"], "stdin.close called without wlock!"
                events.append("stdin:close")

        class _MockStdout:
            def close(self) -> None:
                pass

        eng = object.__new__(StrataEngine)
        eng.wlock = _TrackLock()
        eng.proc = SimpleNamespace(
            stdin=_MockStdin(),
            stdout=_MockStdout(),
            poll=lambda: None,
            wait=mock.Mock(return_value=0),
            terminate=mock.Mock(),
            kill=mock.Mock(),
            returncode=0,
        )
        eng.pump = None
        eng.log = None
        eng.nvme_lines = mock.Mock()
        eng._send = mock.Mock()
        eng.ended = False
        eng.closing = False
        eng.progress = None
        eng.last = {}
        eng.progress_ms = 0
        eng.reused = 0
        seen_ipc: list[tuple[str, float]] = []

        def _fake_ipc(cmd: str, timeout: float = 5.0) -> str:
            events.append(f"ipc:{cmd}")
            seen_ipc.append((cmd, timeout))
            return "NVME_FLUSH_ALL OK queued=2"

        eng._nvme_ipc = _fake_ipc
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_SHUTDOWN_FLUSH_TIMEOUT_S": "150",  # bounded inside 105s - quit(25) - term(5) = 75s
                "STRATA_ENGINE_QUIT_WAIT_S": "25",
            },
        ):
            wait_mock = eng.proc.wait
            eng.close()
        self.assertEqual(len(seen_ipc), 1)
        self.assertEqual(seen_ipc[0][0], "NVME_FLUSH_ALL")
        self.assertLessEqual(seen_ipc[0][1], 75.0)
        self.assertGreater(seen_ipc[0][1], 73.0)
        self.assertEqual(events, ["stdin:STOP", "ipc:NVME_FLUSH_ALL", "stdin:QUIT", "stdin:close"])
        wait_mock.assert_called_once()
        self.assertLessEqual(wait_mock.call_args.kwargs["timeout"], 25.0)

        # Defaults when persist=1 and explicit timeout vars are unset: flush + quit(30) + term(5) <= 105s.
        events.clear()
        seen_ipc.clear()
        wait_default = mock.Mock(return_value=0)
        eng.proc = SimpleNamespace(
            stdin=_MockStdin(),
            stdout=_MockStdout(),
            poll=lambda: None,
            wait=wait_default,
            terminate=mock.Mock(),
            kill=mock.Mock(),
            returncode=0,
        )
        eng.ended = False
        eng.closing = False
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}, clear=True):
            eng.close()
        self.assertEqual(len(seen_ipc), 1)
        self.assertEqual(seen_ipc[0][0], "NVME_FLUSH_ALL")
        self.assertLessEqual(seen_ipc[0][1], 70.0)
        self.assertGreater(seen_ipc[0][1], 68.0)
        self.assertEqual(events, ["stdin:STOP", "ipc:NVME_FLUSH_ALL", "stdin:QUIT", "stdin:close"])
        wait_default.assert_called_once()
        self.assertLessEqual(wait_default.call_args.kwargs["timeout"], 30.0)
        self.assertLessEqual(seen_ipc[0][1] + wait_default.call_args.kwargs["timeout"] + 5.0, 105.5)

    def test_main_closers_stop_vision_before_engine_close(self) -> None:
        server_src = SERVER_PY.read_text(encoding="utf-8")
        self.assertIn("agx_ext.build_closers(", server_src)
        agx_src = (SERVER_PY.parent / "agx" / "__init__.py").read_text(encoding="utf-8")
        idx = agx_src.find("return [")
        self.assertNotEqual(idx, -1)
        block = agx_src[idx:idx + 600]
        pos_httpd = block.find("httpd.shutdown")
        pos_reaper = block.find('"nvme_reaper"')
        pos_lineage = block.find('"lineage_store"')
        pos_vis_close = block.find("vision.close if vision else None")
        pos_engine = block.find("close_engine,")
        pos_vis_clean = block.find("vision.cleanup_dir if vision else None")
        self.assertTrue(
            0 <= pos_httpd < pos_reaper < pos_lineage < pos_vis_close < pos_engine < pos_vis_clean,
            f"Unexpected teardown order in closers:\n{block}",
        )


class TestVisionConfigAndTwoGpuSafety(unittest.TestCase):
    def test_two_gpu_defaults_to_zero_and_four_gpu_defaults_to_two(self) -> None:
        cfg_2gpu = {"vision": {"gpu": True}, "args": ["--layer-split", "14"]}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            apply_vision_lazy_env(cfg_2gpu)
        self.assertEqual(cfg_2gpu["vision"]["cuda_device"], 0)

        cfg_4gpu = {"vision": {"gpu": True}, "args": ["--layer-split", "10,20,30"]}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            apply_vision_lazy_env(cfg_4gpu)
        self.assertEqual(cfg_4gpu["vision"]["cuda_device"], 2)

    def test_two_gpu_clamps_out_of_range_and_respects_valid_explicit_device(self) -> None:
        cfg_oob = {"vision": {"gpu": True}, "args": ["--layer-split", "14"]}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1", "STRATA_VISION_GPU_DEV": "2"}, clear=True):
            apply_vision_lazy_env(cfg_oob)
        self.assertEqual(cfg_oob["vision"]["cuda_device"], 0)

        cfg_explicit = {"vision": {"gpu": True, "cuda_device": 1}, "args": ["--layer-split", "14"]}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            apply_vision_lazy_env(cfg_explicit)
        self.assertEqual(cfg_explicit["vision"]["cuda_device"], 1)

    def test_cfg_env_honored_and_os_environ_takes_precedence(self) -> None:
        cfg = {
            "vision": {"gpu": True},
            "args": ["--layer-split", "14"],
            "env": {
                "STRATA_VISION_LAZY": "1",
                "STRATA_VISION_IDLE_S": "120",
                "STRATA_VISION_GPU_DEV": "1",
            },
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            apply_vision_lazy_env(cfg)
        self.assertTrue(cfg["vision"]["elastic"])
        self.assertEqual(cfg["vision"]["elastic_idle_s"], 120.0)
        self.assertEqual(cfg["vision"]["cuda_device"], 1)

        with mock.patch.dict(os.environ, {"STRATA_VISION_GPU_DEV": "0"}, clear=True):
            apply_vision_lazy_env(cfg)
        self.assertEqual(cfg["vision"]["cuda_device"], 0)

    def test_vision_env_and_lazy_never_leak_literal_auto(self) -> None:
        import serve.server as server_mod
        with mock.patch.object(server_mod, "_pick_max_free_vram_gpu", return_value=None):
            env_out = vision_env({"vision": {"gpu": True, "cuda_device": "auto"}}, {"PATH": "x"})
            self.assertNotEqual(env_out.get("CUDA_VISIBLE_DEVICES"), "auto")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env_out)

            env_own = vision_env(
                {"vision": {"gpu": True, "env": {"CUDA_VISIBLE_DEVICES": "auto", "STRATA_TEST": "1"}}},
                {"PATH": "x"},
            )
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env_own)
            self.assertEqual(env_own["STRATA_TEST"], "1")

            cfg_lazy0 = {"vision": {"gpu": True, "cuda_device": "auto"}}
            with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "0"}, clear=True):
                apply_vision_lazy_env(cfg_lazy0)
            self.assertNotEqual(cfg_lazy0["vision"].get("cuda_device"), "auto")

        with mock.patch.object(server_mod, "_pick_max_free_vram_gpu", return_value=2):
            env_res = vision_env({"vision": {"gpu": True, "cuda_device": "auto"}}, {"PATH": "x"})
            self.assertEqual(env_res.get("CUDA_VISIBLE_DEVICES"), "2")


if __name__ == "__main__":
    unittest.main()
