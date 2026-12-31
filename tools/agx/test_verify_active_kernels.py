"""Cross-platform unit tests for `tools/agx/verify_active_kernels.py`.

Exercises both positive controls (full Ada 4-GPU, Ampere 2-GPU, and Marlin configs)
and negative controls for every fail-closed gate: dead/unknown/misspelled/unregistered/
unwired flags, conflicting L2 persistence policies, mutual exclusions, protected-GPU
wear violations, non-zero VmSwap, W8A8 under-caching/partial-miss, incomplete expert
residency, PLE EINVAL/fallback, missing lever banners, baseline-winner drops,
batch-graph capture storms, Suite A precision mismatches, and CRLF vs LF portability.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_active_kernels as vak  # noqa: E402


def _make_synthetic_reader_index() -> vak.ReaderIndex:
    cpp_flags = [
        "STRATA_PF_GEMM_W8A8",
        "STRATA_PF_W8A8_CACHE",
        "STRATA_PF_W8A8_RESERVE_MIB",
        "STRATA_PF_W16_RESERVE_MIB",
        "STRATA_PF_W8I8_KGRP",
        "STRATA_PF_W8I8_KGRP_CACHE_MIB",
        "STRATA_PF_W8I8_KGRP_RESERVE_MIB",
        "STRATA_PF_HANDOFF_BF16",
        "STRATA_DEC_HANDOFF_BF16",
        "STRATA_DEC_P2P_DIRECT",
        "STRATA_DEC_HANDOFF_FP32_FUSED",
        "STRATA_PF_P2P_DIRECT",
        "STRATA_PP4_MICRO_CHUNK",
        "STRATA_PF_ASYNC_CKPT",
        "STRATA_PF_FUSE_RMS_Q8",
        "STRATA_PF_QSA_GATE_EPILOGUE",
        "STRATA_PF_MOE_I8_2CTA",
        "STRATA_PF_MOE_HYBRID_DISPATCH",
        "STRATA_PF_MOE_KSCALAR_V3",
        "STRATA_MOE_SH9_W32",
        "STRATA_ROUTER_FUSED_WIDE",
        "STRATA_DENSE_Q6K_NOSPILL",
        "STRATA_T32_DENSE_2CTA",
        "STRATA_MARLIN_M1_SPLITK2",
        "STRATA_MOE_W64_TRIPLE_PIPE",
        "STRATA_SM86_WDDM_LOCKFREE_DEC",
        "STRATA_PF_SKIP_UNREAD_L39",
        "STRATA_PP4_RAMP_CHUNKS",
        "STRATA_PREFILL_TAIL_BALANCE",
        "STRATA_PF_E4M3_DM16",
        "STRATA_KQP_CUDA",
        "STRATA_KQP_CUDA_FAST",
        "STRATA_MARLIN_REPACK",
        "STRATA_SH9_MAX_N",
        "STRATA_MOE_RO_EVICT_FIRST",
        "STRATA_MOE_W64_TC",
        "STRATA_MOE_W64_TC_MIN_ENT",
        "STRATA_SM86_W64_EXACT_4CTA",
        "STRATA_SM86_L2_PERSIST_MIB",
        "STRATA_SM86_L2_EVICT_FIRST",
        "STRATA_SM86_GREEN_CTX",
        "STRATA_SM86_PF_HANDOFF_WC",
        "STRATA_L2_PERSIST_MIB",
        "STRATA_L2_EVICT_LAST_HOT",
        "STRATA_L2_MTP_DENSE_PIN",
        "STRATA_AGX_L2_PERSIST_SPLIT",
        "STRATA_AGX_DMA_CE",
        "STRATA_PF_P2P_PIECED_DMA_CE",
        "STRATA_AGX_TRIPLE_PIPE",
        "STRATA_DEC_P2P_DIRECT_W32",
        "STRATA_PLE_HISTORY_REWIND",
        "STRATA_PF_MHC_RMSNORM_REORDER",
        "STRATA_PF_HCDOWN",
        "STRATA_PF_FUSE_INJECT",
        "STRATA_GDN_Y_F16_NORM_I8",
        "STRATA_PF_PRODUCER_EPILOGUE_I8",
        "STRATA_QSA_DEC_Q4_VEC128",
        "STRATA_QSA_FUSE_POST_QKV",
        "STRATA_QSA_WORKSTEAL_T32",
        "STRATA_GDN_GROUPS_W64_CS",
        "STRATA_HC_SOA128_WIDE",
        "STRATA_HC_Q8_TC",
        "STRATA_DEC_FUSE_EPILOGUE_Q8",
        "STRATA_GDN_TC_TILES4_FUSE_NORM",
        "STRATA_Q6K_TC_EXACT",
        "STRATA_FUSE_COMMIT_MEGA",
        "STRATA_ROPE_TABLE",
        "STRATA_GDN_TC_FP16_CROSS",
        "STRATA_GDN_TC_BASE2_EX2",
        "STRATA_GPU_SAM_ARCTIC_SHARED",
        "STRATA_MTP_SAM_DIRECT_HANDOFF",
        "STRATA_MTP_FULL_CHAIN_GRAPH",
        "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS",
        "STRATA_JETSPEC_BUDGET",
        "STRATA_VERIFY_MOE_TRUNC_TAU",
        "STRATA_MTP_REUSE_QSA_INDEX",
        "STRATA_DEFERRED_GPU_EOS",
        "STRATA_TOKEN_TREE_ISO2",
        "STRATA_TOKEN_TREE_ISO2_FORK_THRESH",
        "STRATA_SPLIT_HEAD_PLANAR_Q6K",
        "STRATA_SPLIT_HEAD_TP2_WC_BRIDGE",
        "STRATA_SPLIT_HEAD_TP4_SYNC_MODE",
        "STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY",
        "STRATA_SHM_GRAMMAR_MASK",
        "STRATA_BADMIT_SUBCOHORT_STREAM",
        "STRATA_SLOT_READ_COLD",
        "STRATA_SLOT_READ_COLD_NODRAIN",
        "STRATA_BADMIT_MTP_RING_ASYNC",
        "STRATA_CONTIG_SNAPSHOT_MTP",
        "STRATA_BGENI_BINARY_IPC",
        "STRATA_BADMIT_VISION_PACK",
        "STRATA_MTP_CHAIN_WIDE",
        "STRATA_PIPED_MTP_WIDE",
        "STRATA_SPEC_ROW_BUDGET",
        "STRATA_T32_DENSE_EXACT",
        "STRATA_GRAPH_KEY_COLLAPSE",
        "STRATA_BATCH_GRAPH_CAP",
        "STRATA_DC_DIRECT_WRITE",
        "STRATA_GROUP_DIST_MTP",
        "STRATA_GPU_SAM_TRIE",
        "STRATA_MTP_MERGED_CATCHUP_DRAFT",
        "STRATA_SPLIT_HEAD_BM64_TOPK64",
        "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK",
        "STRATA_SPLIT_HEAD_TP4",
        "STRATA_SPLIT_HEAD_TP4_MASK",
        "STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB",
        "STRATA_SPLIT_HEAD_FLASH_SAMPLING",
        "STRATA_DEC_QSA_GATE_EPILOGUE",
        "STRATA_QSA_SPLITKV_WORKSTEAL",
        "STRATA_QIL",
        "STRATA_QSA_ZS_PF_TILED",
        "STRATA_QSA_INDEXER_TC_ZEROSHADOW",
        "STRATA_QSA_COARSE_S4",
        "STRATA_QSA_SPLIT_ATTN",
        "STRATA_SELECT_F16_EXACT",
        "STRATA_COMMIT_QSA_CHUNK16",
        "STRATA_GDN_FUSE_QK",
        "STRATA_PF_HC_DOWN_SILU_BF16",
        "STRATA_HC_WIDE_FUSED",
        "STRATA_HC_SOA128",
        "STRATA_GREEN_PREFILL_SMS",
        "STRATA_GREEN_PREFILL_MIN_TOKENS",
        "STRATA_PARK_PER_DEVICE_RING",
        "STRATA_PARK_RING_FLOOR_MIB_BY_DEV",
        "STRATA_PLE_HUGEPAGE_RAM",
        "STRATA_PLE_VRAM_DISTRIBUTED",
        "STRATA_PLE_VRAM_PER_GPU_MIB_LIST",
        "STRATA_PLE_VRAM_RESERVE_MIB",
        "STRATA_PLE_VRAM_COMPACT",
        "STRATA_PLE_EARLY_STAGE",
        "STRATA_MROPE_DECOUPLED_PREFILL",
        "STRATA_CONTIG_SNAPSHOT_CLONE",
        "STRATA_GDN_PARK_FP8",
        "STRATA_VRAM_INTEGRITY_CANARY",
        "STRATA_SHM_TOKEN_RING",
        "STRATA_MTP_24_SPARSE",
    ]
    vis_flags = [
        "STRATA_VISION_TEX_HW",
        "STRATA_VIT_FP8_TC",
        "STRATA_VIT_FP8_PROTECT_ENDS",
        "STRATA_VIT_FA2_HD72",
        "STRATA_VIT_ROWS",
        "STRATA_VIT_CUDA_GRAPH",
        "STRATA_VISION_PIPELINE_DEPTH",
        "STRATA_VISION_ZERO_COPY_OUT",
    ]
    py_flags = [
        "STRATA_BATCH_ADMIT",
        "STRATA_VISION_GPU_DEVS",
        "STRATA_VISION_FORBID_CPU",
        "STRATA_VISION_STREAM_WORKERS",
        "STRATA_VISION_PATCH_DELTA_CACHE",
        "STRATA_ADMIT_COHORT_AUTO_WIDTH",
        "STRATA_ASGI_ZERO_PARSE_ROUTE",
        "STRATA_CHBL_VISION_FAST_TIER",
        "STRATA_HTTP_KEEPALIVE_11",
    ]
    reg_active = set(cpp_flags) | set(vis_flags) | {"STRATA_STALE_NO_READER"}
    # Intentionally omit STRATA_UNREGISTERED_CPP_FLAG from register_active while adding to cpp_readers.
    cpp_readers = {k: ["engine/src/agx/env.cpp:1"] for k in cpp_flags}
    cpp_readers["STRATA_UNREGISTERED_CPP_FLAG"] = ["engine/src/agx/env.cpp:999"]
    return vak.ReaderIndex(
        register_active=reg_active,
        register_retired={"STRATA_OLD_RETIRED_FLAG"},
        register_launch_env={"STRATA_VISION_FORBID_CPU"},
        metadata_dead_aliases={"STRATA_META_DEAD_ALIAS": "Legacy metadata alias not read directly by env.cpp."},
        cpp_readers=cpp_readers,
        python_readers={k: ["terminal/serve/agx/badmit.py:1"] for k in py_flags},
        vision_readers={k: ["terminal/tools/vision/own/vit_gpu.cu:1"] for k in vis_flags},
        scanned_cpp_files=120,
        scanned_py_files=24,
    )


def _good_ada_config() -> dict:
    return {
        "gpu": [0, 1, 2, 3],
        "args": ["--serve", "--layer-split", "10,21,32", "--mtp", "rt", "--mtp-draft-vocab"],
        "vision": {"gpu": True, "env": {"STRATA_VISION_TEX_HW": "1"}},
        "env": {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "STRATA_PF_GEMM_W8A8": "1",
            "STRATA_PF_W8A8_RESERVE_MIB": "1024",
            "STRATA_PF_HANDOFF_BF16": "0",
            "STRATA_DEC_HANDOFF_BF16": "0",
            "STRATA_DEC_P2P_DIRECT": "1",
            "STRATA_PP4_MICRO_CHUNK": "1",
            "STRATA_PF_ASYNC_CKPT": "1",
            "STRATA_PF_MOE_HYBRID_DISPATCH": "1",
            "STRATA_KQP_CUDA": "1",
            "STRATA_KQP_CUDA_FAST": "1",
            "STRATA_MOE_RO_EVICT_FIRST": "1",
            "STRATA_MOE_W64_TC": "10",
            "STRATA_SM86_W64_EXACT_4CTA": "2",
            "STRATA_MOE_W64_TC_MIN_ENT": "256",
            "STRATA_L2_PERSIST_MIB": "48",
            "STRATA_L2_EVICT_LAST_HOT": "1",
            "STRATA_MTP_CHAIN_WIDE": "1",
            "STRATA_PIPED_MTP_WIDE": "32",
            "STRATA_T32_DENSE_EXACT": "1",
            "STRATA_GRAPH_KEY_COLLAPSE": "1",
            "STRATA_BATCH_GRAPH_CAP": "128",
            "STRATA_DC_DIRECT_WRITE": "1",
            "STRATA_GROUP_DIST_MTP": "2",
            "STRATA_GPU_SAM_TRIE": "1",
            "STRATA_SPLIT_HEAD_BM64_TOPK64": "1",
            "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK": "1",
            "STRATA_SPLIT_HEAD_TP4": "1",
            "STRATA_SPLIT_HEAD_TP4_MASK": "0xD",
            "STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB": "1200",
            "STRATA_SPLIT_HEAD_FLASH_SAMPLING": "1",
            "STRATA_DEC_QSA_GATE_EPILOGUE": "1",
            "STRATA_QSA_ZS_PF_TILED": "1",
            "STRATA_QSA_INDEXER_TC_ZEROSHADOW": "1",
            "STRATA_COMMIT_QSA_CHUNK16": "1",
            "STRATA_GDN_FUSE_QK": "1",
            "STRATA_GREEN_PREFILL_SMS": "32",
            "STRATA_PARK_PER_DEVICE_RING": "1",
            "STRATA_PARK_RING_FLOOR_MIB_BY_DEV": "1200,1200,1200,1200",
            "STRATA_PLE_HUGEPAGE_RAM": "1",
            "STRATA_PLE_VRAM_DISTRIBUTED": "1",
            "STRATA_PLE_VRAM_PER_GPU_MIB_LIST": "1792,1024,0,0",
            "STRATA_PLE_VRAM_RESERVE_MIB": "1200",
            "STRATA_PLE_EARLY_STAGE": "1",
            "STRATA_VISION_TEX_HW": "1",
            "STRATA_VISION_GPU_DEVS": "0,3",
            "STRATA_VISION_FORBID_CPU": "1",
        },
    }


def _good_ada_engine_log() -> str:
    return "\n".join(
        [
            "strata generate: layer split across 4 GPUs: CUDA0, then CUDA1,2,3 (split 10,21,32)",
            "strata-agx ple_ram: loaded 38.15 GiB via 2 MiB THP (uva_rw=1, subpage=0)",
            "strata-agx ple_vram: 2 shards [GPU0=1792,GPU1=1024], total=2816.0 MiB, promoted=2048, misses=0",
            "strata generate: layer split: CUDA0 runs layers 0-9, expert cache 2560 slots (14.10 GiB), 2560 of its 2560 profiled pairs; slot 0 verified",
            "strata generate: layer split: CUDA1 runs layers 10-20, expert cache 2816 slots (15.51 GiB), 2816 of its 2816 profiled pairs; slot 0 verified",
            "strata generate: layer split: CUDA2 runs layers 21-31, expert cache 2816 slots (15.51 GiB), 2816 of its 2816 profiled pairs; slot 0 verified",
            "strata generate: layer split: CUDA3 runs layers 32-39, expert cache 2048 slots (11.28 GiB), 2048 of its 2048 profiled pairs; slot 0 verified",
            "strata serve: layer split: 100% of the experts resident, the prompt path's streamed ring 0 slots",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=1, per-row symmetric INT8, cached weights + shared X_i8)",
            "strata-agx prefill: PP4 micro-chunk active (STRATA_PP4_MICRO_CHUNK=1, stages=4, n=4096: chunk 4096 -> 2048)",
            "strata-agx prefill: async stage checkpoints active (STRATA_PF_ASYNC_CKPT=1, shadow=32.0 MiB/stage, floor=600 MiB)",
            "[strata-agx] moe_kscalar_v2: active (dev=0, hybrid=1, tr=128, kqp_fast=1, ro_ef=1)",
            "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=256, l2_ef=1)",
            "[strata-agx] ad102_l2: armed on dev=0 (set_aside=49.50 MiB, req=48 MiB, max=49.50 MiB)",
            "[strata-agx] l2_evict_last_hot: active",
            "[strata-agx] dec_p2p_direct: active",
            "[strata-agx] ple_early_stage: active",
            "[strata-agx] graph_key_collapse: active (cap=128)",
            "[strata-agx] dc_direct_write: active",
            "strata-agx mtp: 2-pool group-distributed MTP active (4 groups x 6 slots): even groups -> CUDA3, odd groups -> CUDA0 (peer post-load est free 4200 MiB >= 600 MiB)",
            "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 active on CUDA3 (zero-D2H mapped outputs, arena=26.003 MiB, post-alloc free=3800 MiB >= 750 MiB floor)",
            "strata-agx: STRATA_SPLIT_HEAD_TP4=1: 3-way vocab-sharded head (mask=0xd, mode=FlashSample-16B, flash=1): GPU0[0..96000 96000 rows 153.8 MiB] GPU2[96000..152320 56320 rows 90.2 MiB] GPU3[152320..248320 96000 rows 153.8 MiB master]",
            "[strata-agx] qsa_dec_gate_epilogue: active",
            "[strata-agx] qsa_zs_pf_tiled: active (mode=1)",
            "[strata-agx] commit_qsa_chunk16: active",
            "[strata-agx] gdn_fuse_qk: active",
            "strata-agx batch: multi-stage disjoint CUDA Green Contexts active (4 stages: 0:32+96,1:32+96,2:32+96,3:32+96, G3 chunk gate>=512 tokens)",
            "[strata-agx] park_ring: armed (devs=4, total_mib=256.0)",
            "strata verify: captured the batch window over slots 0,1,2,3,4,5",
            "VmSwap: 0 kB",
        ]
    )


def _good_ada_server_log() -> str:
    return "\n".join(
        [
            "[strata] vision pool: 2 GPU worker(s) on devices [0, 3]",
            "strata-vision: own tower (qwen4-vit, 27 layers, width 1152) loaded in 0.8 s, on the GPU",
            "[strata-agx] vision_tex_hw: active (mode=1, jpeg=nvjpeg)",
            "[strata-agx] server-env: active=[STRATA_VISION_TEX_HW]",
        ]
    )


def _good_ampere_config() -> dict:
    return {
        "gpu": [0, 1],
        "args": ["--serve", "--layer-split", "20"],
        "env": {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "STRATA_PF_GEMM_W8A8": "1",
            "STRATA_PF_W8A8_RESERVE_MIB": "1024",
            "STRATA_PF_W8I8_KGRP": "1",
            "STRATA_PF_W8I8_KGRP_CACHE_MIB": "768",
            "STRATA_PF_W8I8_KGRP_RESERVE_MIB": "1024",
            "STRATA_PF_HANDOFF_BF16": "0",
            "STRATA_DEC_HANDOFF_BF16": "0",
            "STRATA_DEC_HANDOFF_FP32_FUSED": "1",
            "STRATA_SM86_L2_PERSIST_MIB": "3.0",
            "STRATA_SM86_L2_EVICT_FIRST": "1",
            "STRATA_MOE_W64_TC": "10",
            "STRATA_SM86_W64_EXACT_4CTA": "2",
            "STRATA_MOE_W64_TC_MIN_ENT": "160",
            "STRATA_GRAPH_KEY_COLLAPSE": "1",
            "STRATA_SPEC_ROW_BUDGET": "24",
            "STRATA_T32_DENSE_EXACT": "1",
            "STRATA_GPU_SAM_TRIE": "1",
            "STRATA_SPLIT_HEAD_BM64_TOPK64": "1",
            "STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK": "1",
        },
    }


def _good_ampere_engine_log() -> str:
    return "\n".join(
        [
            "strata generate: layer split across 2 GPUs: CUDA0, then CUDA1 (split 20)",
            "strata generate: layer split: CUDA0 runs layers 0-19, expert cache 5120 slots (16.0 GiB), 5120 of its 5120 profiled pairs; slot 0 verified",
            "strata generate: layer split: CUDA1 runs layers 20-39, expert cache 5120 slots (16.0 GiB), 5120 of its 5120 profiled pairs; slot 0 verified",
            "strata serve: layer split: 100% of the experts resident, the prompt path's streamed ring 0 slots",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
            "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=1, per-row symmetric INT8, cached weights + shared X_i8)",
            "strata-agx prefill: persistent W8I8 K_GRP=32 dense weight cache active (dev=0, budget=768 MiB, reserve=1024 MiB)",
            "strata-agx l2: persisting L2 armed on dev=0 (sm_86, L2=6.0 MiB, set_aside=3.00 MiB, clamped_small_l2=1)",
            "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=160, l2_ef=1)",
            "[strata-agx] dec_handoff_fp32_fused: active",
            "[strata-agx] graph_key_collapse: active (cap=128)",
            "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 active on CUDA1 (zero-D2H mapped outputs, arena=26.003 MiB, post-alloc free=2400 MiB >= 750 MiB floor)",
            "strata-agx: split_head_bm64: active (mode=single, dev=1, vocab=248320, max_t=32, gmask=1)",
            "strata verify: captured the batch window over slots 0,1,2,3,4,5",
            "VmSwap: 0 kB",
        ]
    )


class TestVerifyActiveKernels(unittest.TestCase):
    def setUp(self) -> None:
        self.idx = _make_synthetic_reader_index()

    # ------------------------------------------------------------------
    # Positive controls (Ada 4-GPU, Ampere 2-GPU, Marlin arm, CRLF == LF)
    # ------------------------------------------------------------------

    def test_ada_full_stack_passes_with_exact_counts(self) -> None:
        suite_ref = {
            "schema": "strata_kl_suite_a_v2",
            "ground_truth_fp32": True,
            "pf_handoff_bf16": 0,
            "dec_handoff_bf16": 0,
            "rows": [],
        }
        rep = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            suite_a_ref=suite_ref,
            protected_gpu_mask=0x2,
        )
        self.assertTrue(rep.ok, f"Expected PASS, got findings: {rep.findings}")
        self.assertEqual(rep.counts["w8a8_active_gpus"], 4)
        self.assertEqual(rep.counts["experts_resident"], 10240)
        self.assertEqual(rep.counts["max_vmswap_kb"], 0)
        self.assertGreaterEqual(rep.counts["levers_activated"], 18)
        self.assertEqual(rep.missing_levers, [])

    def test_ampere_full_stack_passes(self) -> None:
        rep = vak.verify_active_kernels(
            config=_good_ampere_config(),
            engine_log=_good_ampere_engine_log(),
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertTrue(rep.ok, f"Expected PASS, got findings: {rep.findings}")
        self.assertEqual(rep.counts["w8a8_active_gpus"], 2)
        self.assertEqual(rep.counts["experts_resident"], 10240)
        self.assertIn("W64_TC_4CTA", rep.activated_levers)
        self.assertIn("L2_PERSIST_SM86", rep.activated_levers)
        self.assertIn("PF_W8I8_KGRP_CACHE", rep.activated_levers)

    def test_marlin_arm_passes_when_raw_moe_flags_absent(self) -> None:
        cfg = _good_ampere_config()
        cfg["env"].pop("STRATA_SM86_W64_EXACT_4CTA")
        cfg["env"]["STRATA_MARLIN_REPACK"] = "1"
        log = _good_ampere_engine_log() + "\n" + "\n".join(
            [
                "strata generate: STRATA_MARLIN_REPACK=1: 35 of 40 layers planned for in-slot Marlin repack (IQ4_XS/Q4_K), +420.0 MiB total VRAM (+48 KiB/expert), adapt_swaps=0, no_prefill_borrow=1",
                "strata generate: STRATA_MARLIN_REPACK: CUDA0: repacked 4608 slots across 18 layers in 312.4 ms (bit-exact CPU round-trip verified; cache sealed)",
            ]
        )
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=log,
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertTrue(rep.ok, f"Expected Marlin PASS, got: {rep.findings}")
        self.assertIn("MARLIN_REPACK", rep.activated_levers)

    def test_crlf_and_lf_logs_produce_identical_verdict_and_semantic_mutation_fails(self) -> None:
        lf_log = _good_ampere_engine_log()
        crlf_log = lf_log.replace("\n", "\r\n")
        rep_lf = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=lf_log, host_profile="ampere", reader_index=self.idx
        )
        rep_crlf = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=crlf_log, host_profile="ampere", reader_index=self.idx
        )
        self.assertTrue(rep_lf.ok)
        self.assertTrue(rep_crlf.ok)
        self.assertEqual(rep_lf.counts, rep_crlf.counts)
        self.assertEqual(rep_lf.activated_levers, rep_crlf.activated_levers)

        # Negative control on CRLF fixture: drop 1 expert from residency -> must FAIL.
        mutated_crlf = crlf_log.replace("5120 of its 5120 profiled pairs", "5119 of its 5120 profiled pairs", 1)
        rep_bad = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=mutated_crlf, host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep_bad.ok)
        self.assertTrue(any(f.code == "EXPERTS_INCOMPLETE_STAGE" for f in rep_bad.findings))

    # ------------------------------------------------------------------
    # Negative controls: input integrity & fail-closed refusals
    # ------------------------------------------------------------------

    def test_empty_or_garbage_engine_log_fails_closed(self) -> None:
        rep_empty = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log="   \n\t\n", host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep_empty.ok)
        self.assertTrue(any(f.code == "EMPTY_ENGINE_LOG" for f in rep_empty.findings))

        rep_garbage = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log="hello world\nno engine lines here\n", host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep_garbage.ok)
        self.assertTrue(any(f.code == "UNRECOGNIZED_ENGINE_LOG" for f in rep_garbage.findings))

    def test_empty_reader_index_fails_closed(self) -> None:
        empty_idx = vak.ReaderIndex(set(), set(), set(), {}, {}, {}, {}, 0, 0)
        rep = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=empty_idx
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "EMPTY_READER_INDEX" for f in rep.findings))

    # ------------------------------------------------------------------
    # Negative controls: unknown, misspelled, dead, retired, banned, unwired flags
    # ------------------------------------------------------------------

    def test_misspelled_flag_fails_with_did_you_mean_suggestion(self) -> None:
        cfg = _good_ampere_config()
        cfg["env"]["STRATA_SPLIT_HEAD_BM64_TOP64"] = "1"  # typo missing 'K'
        rep = vak.verify_active_kernels(
            config=cfg, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep.ok)
        hits = [f for f in rep.findings if f.code == "UNKNOWN_FLAG"]
        self.assertEqual(len(hits), 1)
        self.assertIn("STRATA_SPLIT_HEAD_BM64_TOPK64", hits[0].message)

    def test_dead_aliases_retired_unregistered_and_banned_flags_fail(self) -> None:
        for bad_key, bad_val, expected_code in (
            ("STRATA_SPLIT_HEAD_ZERO_DRAM", "1", "DEAD_ALIAS"),
            ("STRATA_ZERO_DRAM_TOP64", "1", "DEAD_ALIAS"),
            ("STRATA_META_DEAD_ALIAS", "1", "DEAD_ALIAS"),
            ("STRATA_OLD_RETIRED_FLAG", "1", "RETIRED_FLAG"),
            ("STRATA_STALE_NO_READER", "1", "DEAD_FLAG_NO_READER"),
            ("STRATA_UNREGISTERED_CPP_FLAG", "1", "UNREGISTERED_ENGINE_FLAG"),
            ("STRATA_GDN_PARK_FP8", "1", "BANNED_FLAG"),
            ("CUDA_LAUNCH_BLOCKING", "1", "BANNED_FLAG"),
        ):
            with self.subTest(flag=bad_key):
                cfg = _good_ampere_config()
                cfg["env"][bad_key] = bad_val
                rep = vak.verify_active_kernels(
                    config=cfg, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
                )
                self.assertFalse(rep.ok)
                self.assertTrue(
                    any(f.code == expected_code for f in rep.findings),
                    f"Expected {expected_code} for {bad_key}, got {[f.code for f in rep.findings]}",
                )

    def test_unwired_standalone_flags_fail_by_default_and_pass_with_allow_unwired(self) -> None:
        # Legacy standalone unwired flags still fail closed by default.
        for flag, extra_banner in (
            ("STRATA_AGX_TRIPLE_PIPE", ""),
            ("STRATA_AGX_L2_PERSIST_SPLIT", "strata-agx split-l2: armed on dev=0 (set_aside=2.80 MiB)"),
        ):
            with self.subTest(flag=flag):
                cfg = _good_ampere_config()
                if flag == "STRATA_AGX_L2_PERSIST_SPLIT":
                    cfg["env"].pop("STRATA_SM86_L2_PERSIST_MIB", None)
                cfg["env"][flag] = "1"
                log = _good_ampere_engine_log() + ("\n" + extra_banner if extra_banner else "")
                rep = vak.verify_active_kernels(
                    config=cfg, engine_log=log, host_profile="ampere", reader_index=self.idx
                )
                self.assertFalse(rep.ok)
                self.assertTrue(any(f.code == "UNWIRED_STANDALONE" for f in rep.findings))

                rep_allowed = vak.verify_active_kernels(
                    config=cfg,
                    engine_log=log,
                    host_profile="ampere",
                    reader_index=self.idx,
                    allow_unwired=True,
                )
                self.assertTrue(rep_allowed.ok, f"Expected pass with allow_unwired for {flag}: {rep_allowed.findings}")

    def test_vision_env_contradiction_fails(self) -> None:
        cfg = _good_ada_config()
        cfg["vision"]["env"]["STRATA_VISION_TEX_HW"] = "0"
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "VISION_ENV_CONTRADICTION" for f in rep.findings))

    # ------------------------------------------------------------------
    # Negative controls: L2 conflicts, mutual exclusions, hardware & VmSwap
    # ------------------------------------------------------------------

    def test_conflicting_l2_persistence_policies_fail(self) -> None:
        cfg = _good_ada_config()
        cfg["env"]["STRATA_AGX_L2_PERSIST_SPLIT"] = "1"
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
            allow_unwired=True,
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "CONFLICTING_L2_PERSIST" for f in rep.findings))

        cfg2 = _good_ampere_config()
        cfg2["env"]["STRATA_L2_PERSIST_MIB"] = "48"
        rep2 = vak.verify_active_kernels(
            config=cfg2, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep2.ok)
        self.assertTrue(any(f.code == "CONFLICTING_L2_PERSIST" for f in rep2.findings))

    def test_ampere_l2_cap_above_3_5_mib_fails(self) -> None:
        cfg = _good_ampere_config()
        cfg["env"]["STRATA_SM86_L2_PERSIST_MIB"] = "4.0"
        rep = vak.verify_active_kernels(
            config=cfg, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "ILLEGAL_L2_CAP" for f in rep.findings))

    def test_mutual_exclusions_and_silent_noop_pairings_fail(self) -> None:
        cases: list[tuple[str, dict[str, str], str]] = [
            (
                "flash_sampling_without_tp4_or_bm64",
                {"STRATA_SPLIT_HEAD_BM64_TOPK64": "0", "STRATA_SPLIT_HEAD_FLASH_SAMPLING": "1"},
                "SILENT_NOOP_PAIRING",
            ),
            ("marlin_plus_4cta", {"STRATA_MARLIN_REPACK": "1"}, "MUTUAL_EXCLUSION"),
            ("zeroshadow_plus_s4", {"STRATA_QSA_INDEXER_TC_ZEROSHADOW": "1", "STRATA_QSA_COARSE_S4": "1"}, "MUTUAL_EXCLUSION"),
            ("zeroshadow_plus_f16", {"STRATA_QSA_INDEXER_TC_ZEROSHADOW": "1", "STRATA_SELECT_F16_EXACT": "2"}, "MUTUAL_EXCLUSION"),
            ("qsa_gate_plus_split", {"STRATA_DEC_QSA_GATE_EPILOGUE": "1", "STRATA_QSA_SPLIT_ATTN": "1"}, "MUTUAL_EXCLUSION"),
            ("hc_wide_plus_soa128", {"STRATA_HC_WIDE_FUSED": "1", "STRATA_HC_SOA128": "1"}, "MUTUAL_EXCLUSION"),
            ("dec_bf16_plus_fp32_fused", {"STRATA_DEC_HANDOFF_BF16": "1"}, "MUTUAL_EXCLUSION"),
            ("pf_p2p_plus_dma_ce", {"STRATA_PF_P2P_DIRECT": "1", "STRATA_AGX_DMA_CE": "1"}, "MUTUAL_EXCLUSION"),
            ("hybrid_without_kqp_fast", {"STRATA_PF_MOE_HYBRID_DISPATCH": "1", "STRATA_KQP_CUDA": "1"}, "INCOMPLETE_DEPENDENCY"),
            ("dm16_e4m3_hijack", {"STRATA_KQP_CUDA": "1", "STRATA_PF_E4M3_DM16": "1"}, "PF_DM16_E4M3_HIJACK"),
            ("wt32_without_t32_dense", {"STRATA_PIPED_MTP_WIDE": "32", "STRATA_T32_DENSE_EXACT": "0"}, "WT32_CLIFF_UNPAIRED"),
        ]
        for label, extra_env, expected_code in cases:
            with self.subTest(case=label):
                cfg = _good_ampere_config()
                cfg["env"].update(extra_env)
                rep = vak.verify_active_kernels(
                    config=cfg, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
                )
                self.assertFalse(rep.ok)
                self.assertTrue(
                    any(f.code == expected_code for f in rep.findings),
                    f"{label}: expected {expected_code}, got {[f.code for f in rep.findings]}",
                )

    def test_protected_gpu_wear_and_vmswap_violations_fail(self) -> None:
        # 1. Config TP4 mask overlaps protected GPU bit 0x2.
        cfg = _good_ada_config()
        cfg["env"]["STRATA_SPLIT_HEAD_TP4_MASK"] = "0xF"
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "PROTECTED_GPU_WEAR" for f in rep.findings))

        # 2. Runtime engine.log places a TP shard on protected GPU1 even if mask was hidden.
        bad_log = _good_ada_engine_log().replace("GPU2[96000..152320", "GPU1[96000..152320")
        rep_rt = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=bad_log,
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_rt.ok)
        self.assertTrue(any(f.code == "PROTECTED_GPU_WEAR_RUNTIME" for f in rep_rt.findings))

        # 3. Vision worker placed on protected GPU1.
        cfg_vis = _good_ada_config()
        cfg_vis["env"]["STRATA_VISION_GPU_DEVS"] = "0,1"
        rep_vis = vak.verify_active_kernels(
            config=cfg_vis,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_vis.ok)
        self.assertTrue(any(f.code == "PROTECTED_GPU_WEAR" for f in rep_vis.findings))

        # 4. Park ring floor below 350 MiB hard minimum.
        cfg_pr = _good_ada_config()
        cfg_pr["env"]["STRATA_PARK_RING_FLOOR_MIB_BY_DEV"] = "600,256,600,600"
        rep_pr = vak.verify_active_kernels(
            config=cfg_pr,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_pr.ok)
        self.assertTrue(any(f.code == "VRAM_FLOOR_VIOLATION" for f in rep_pr.findings))

        # 5. Non-zero VmSwap in proc_status fails closed.
        rep_swap = vak.verify_active_kernels(
            config=_good_ampere_config(),
            engine_log=_good_ampere_engine_log(),
            proc_status="Name:\tstrata\nVmRSS:\t50000000 kB\nVmSwap:\t4096 kB\n",
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_swap.ok)
        self.assertTrue(any(f.code == "VMSWAP_NONZERO" for f in rep_swap.findings))
        self.assertEqual(rep_swap.counts["max_vmswap_kb"], 4096)

    # ------------------------------------------------------------------
    # Negative controls: W8A8, Experts 10240, PLE, Levers, Capture Storm, Suite A, Baseline Drop
    # ------------------------------------------------------------------

    def test_w8a8_under_cached_and_partial_miss_fail(self) -> None:
        # Remove one GPU's W8A8 cache banner on Ada -> 3/4 < 4/4 -> FAIL.
        log_3 = _good_ada_engine_log().replace(
            "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)\n",
            "",
            1,
        )
        rep = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=log_3,
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep.ok)
        self.assertEqual(rep.counts["w8a8_active_gpus"], 3)
        self.assertTrue(any(f.code == "W8A8_UNDER_CACHED" for f in rep.findings))

        # Partial miss warning -> FAIL.
        log_pm = (
            _good_ampere_engine_log()
            + "\nstrata-agx prefill gemm: WARNING: W8A8 dense weight cache partial-miss on dev=1 (reason=reserve_floor, entry_mib=24.0, free_mib=900.0, reserve_mib=1024.0, cached_entries=12, cached_mib=280.0)"
        )
        rep_pm = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=log_pm, host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep_pm.ok)
        self.assertTrue(any(f.code == "W8A8_PARTIAL_MISS" for f in rep_pm.findings))

    def test_ple_einval_and_fallback_fail(self) -> None:
        log_einval = _good_ada_engine_log() + "\nstrata-agx ple_ram: cudaHostRegister returned EINVAL; falling back to CPU"
        rep = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=log_einval,
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code == "PLE_EINVAL" for f in rep.findings))

        log_inact = _good_ada_engine_log().replace(
            "strata-agx ple_vram: 2 shards [GPU0=1792,GPU1=1024], total=2816.0 MiB, promoted=2048, misses=0",
            "strata-agx ple_vram: inactive (insufficient free VRAM)",
        )
        rep2 = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=log_inact,
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep2.ok)
        self.assertTrue(any(f.code == "PLE_VRAM_INACTIVE" for f in rep2.findings))

    def test_missing_lever_banners_and_silent_fallbacks_fail(self) -> None:
        # Remove GreenCtx, GDN_FUSE_QK, and VISION_TEX_HW activation banners -> all 3 flagged.
        eng = (
            _good_ada_engine_log()
            .replace("strata-agx batch: multi-stage disjoint CUDA Green Contexts active (4 stages: 0:32+96,1:32+96,2:32+96,3:32+96, G3 chunk gate>=512 tokens)\n", "")
            .replace("[strata-agx] gdn_fuse_qk: active\n", "")
        )
        srv = _good_ada_server_log().replace("[strata-agx] vision_tex_hw: active (mode=1, jpeg=nvjpeg)\n", "")
        rep = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=eng,
            server_log=srv,
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep.ok)
        self.assertIn("GREEN_CTX", rep.missing_levers)
        self.assertIn("GDN_FUSE_QK", rep.missing_levers)
        self.assertIn("VISION_TEX_HW", rep.missing_levers)

        # Vision GPU -> CPU fallback in server.log must fail.
        srv_cpu = _good_ada_server_log().replace("on the GPU", "on the CPU, 16 threads")
        rep_cpu = vak.verify_active_kernels(
            config=_good_ada_config(),
            engine_log=_good_ada_engine_log(),
            server_log=srv_cpu,
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_cpu.ok)
        self.assertTrue(any(f.code == "VISION_CPU_FALLBACK" for f in rep_cpu.findings))

        # BM64 must fail if upstream bitplane LM head was still allocated.
        log_bp = _good_ampere_engine_log() + "\nstrata: exact bit-plane LM head enabled (Q6_K, +277.6 MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)"
        rep_bp = vak.verify_active_kernels(
            config=_good_ampere_config(), engine_log=log_bp, host_profile="ampere", reader_index=self.idx
        )
        self.assertFalse(rep_bp.ok)
        self.assertTrue(any(f.code == "BM64_BITPLANE_NOT_SKIPPED" for f in rep_bp.findings))

    def test_baseline_drop_capture_storm_and_suite_a_mismatch_fail(self) -> None:
        # (a) Baseline winner drop.
        cfg_drop = _good_ada_config()
        cfg_drop["env"]["STRATA_MTP_CHAIN_WIDE"] = "0"
        rep_drop = vak.verify_active_kernels(
            config=cfg_drop,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_drop.ok)
        self.assertTrue(any(f.code == "BASELINE_WINNER_DROPPED" and f.subject == "STRATA_MTP_CHAIN_WIDE" for f in rep_drop.findings))

        # Explicitly allowing drop clears it.
        rep_allow = vak.verify_active_kernels(
            config=cfg_drop,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
            allow_drop=("STRATA_MTP_CHAIN_WIDE",),
        )
        self.assertTrue(rep_allow.ok, f"Unexpected findings after allow_drop: {rep_allow.findings}")

        # (b) Batch graph capture storm (> 200 on Ampere).
        storm_lines = "\n".join(f"strata verify: captured the batch window over slots 0,1,2,3,4,5" for _ in range(205))
        rep_storm = vak.verify_active_kernels(
            config=_good_ampere_config(),
            engine_log=_good_ampere_engine_log() + "\n" + storm_lines,
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_storm.ok)
        self.assertTrue(any(f.code == "GRAPH_CAPTURE_STORM" for f in rep_storm.findings))
        self.assertEqual(rep_storm.counts["batch_window_captures"], 206)

        # (c) Suite A precision mismatch (BF16 config vs FP32 ground-truth reference).
        cfg_bf16 = copy.deepcopy(_good_ampere_config())
        cfg_bf16["env"].pop("STRATA_DEC_HANDOFF_FP32_FUSED")
        cfg_bf16["env"]["STRATA_PF_HANDOFF_BF16"] = "1"
        cfg_bf16["env"]["STRATA_DEC_HANDOFF_BF16"] = "1"
        fp32_ref = {"schema": "strata_kl_suite_a_v2", "ground_truth_fp32": True, "pf_handoff_bf16": 0, "dec_handoff_bf16": 0, "rows": []}
        rep_sa = vak.verify_active_kernels(
            config=cfg_bf16,
            engine_log=_good_ampere_engine_log(),
            host_profile="ampere",
            reader_index=self.idx,
            suite_a_ref=fp32_ref,
        )
        self.assertFalse(rep_sa.ok)
        self.assertTrue(any(f.code == "SUITE_A_HANDOFF_MISMATCH" for f in rep_sa.findings))

        # Bare list reference without provenance must fail closed.
        rep_bare = vak.verify_active_kernels(
            config=_good_ampere_config(),
            engine_log=_good_ampere_engine_log(),
            host_profile="ampere",
            reader_index=self.idx,
            suite_a_ref=[{"prompt": "p0"}],
        )
        self.assertFalse(rep_bare.ok)
        self.assertTrue(any(f.code == "SUITE_A_REF_UNPROVENANCED" for f in rep_bare.findings))

    def test_cli_end_to_end_exit_codes_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Minimal repo layout so CLI scans real files & settings register.
            (root / "engine" / "src" / "agx").mkdir(parents=True)
            (root / "engine" / "src" / "agx" / "env.cpp").write_text(
                '\n'.join(
                    [
                        'bool a = env_flag("STRATA_PF_GEMM_W8A8", false);',
                        'bool b = env_flag("STRATA_GRAPH_KEY_COLLAPSE", false);',
                        'bool c = env_flag("STRATA_SPLIT_HEAD_BM64_TOPK64", false);',
                        'bool d = env_flag("STRATA_GPU_SAM_TRIE", false);',
                        'int e = env_int("STRATA_SPEC_ROW_BUDGET", 0);',
                    ]
                ),
                encoding="utf-8",
            )
            (root / "terminal" / "data").mkdir(parents=True)
            (root / "terminal" / "data" / "settings-register.json").write_text(
                json.dumps(
                    {
                        "settings": [
                            {"name": n, "status": "opt-in"}
                            for n in (
                                "STRATA_PF_GEMM_W8A8",
                                "STRATA_GRAPH_KEY_COLLAPSE",
                                "STRATA_SPLIT_HEAD_BM64_TOPK64",
                                "STRATA_GPU_SAM_TRIE",
                                "STRATA_SPEC_ROW_BUDGET",
                            )
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cfg_p = root / "config.json"
            eng_p = root / "engine.log"
            out_p = root / "report.json"

            cfg_p.write_text(
                json.dumps(
                    {
                        "env": {
                            "STRATA_PF_GEMM_W8A8": "1",
                            "STRATA_GRAPH_KEY_COLLAPSE": "1",
                            "STRATA_SPLIT_HEAD_BM64_TOPK64": "1",
                            "STRATA_GPU_SAM_TRIE": "1",
                            "STRATA_SPEC_ROW_BUDGET": "16",
                        }
                    }
                ),
                encoding="utf-8",
            )
            eng_p.write_text(
                "\n".join(
                    [
                        "strata generate: layer split: CUDA0 runs layers 0-19, expert cache 5120 slots (16.0 GiB), 5120 of its 5120 profiled pairs; slot 0 verified",
                        "strata generate: layer split: CUDA1 runs layers 20-39, expert cache 5120 slots (16.0 GiB), 5120 of its 5120 profiled pairs; slot 0 verified",
                        "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
                        "prefill gemm: persistent row-scaled W8A8 dense weight cache active (budget 3072 MiB, reserve 1024 MiB)",
                        "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=1, per-row symmetric INT8, cached weights + shared X_i8)",
                        "[strata-agx] graph_key_collapse: active (cap=128)",
                        "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 active on CUDA1 (zero-D2H mapped outputs, arena=26.003 MiB, post-alloc free=2400 MiB >= 750 MiB floor)",
                        "strata-agx: split_head_bm64: active (mode=single, dev=1, vocab=248320, max_t=16, gmask=0)",
                        "VmSwap: 0 kB",
                    ]
                ),
                encoding="utf-8",
            )

            script = Path(vak.__file__).resolve()
            res_ok = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--config",
                    str(cfg_p),
                    "--engine-log",
                    str(eng_p),
                    "--host-profile",
                    "ampere",
                    "--repo-root",
                    str(root),
                    "--json",
                    str(out_p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, f"stderr={res_ok.stderr}\nstdout={res_ok.stdout}")
            self.assertIn("[verify-active-kernels] PASS", res_ok.stdout)
            saved = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertTrue(saved["ok"])
            self.assertEqual(saved["counts"]["experts_resident"], 10240)

            # Mutate config with dead alias -> CLI must exit 1.
            bad_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            bad_cfg["env"]["STRATA_SPLIT_HEAD_ZERO_DRAM"] = "1"
            cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
            res_bad = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--config",
                    str(cfg_p),
                    "--engine-log",
                    str(eng_p),
                    "--host-profile",
                    "ampere",
                    "--repo-root",
                    str(root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1)
            self.assertIn("DEAD_ALIAS", res_bad.stderr)

    def test_ampere_sm86_l2_persist_and_w8i8_kgrp_telemetry(self) -> None:
        cfg = copy.deepcopy(_good_ampere_config())
        cfg["env"]["STRATA_SM86_L2_PERSIST_MIB"] = "3.0"
        cfg["env"]["STRATA_PF_W8I8_KGRP"] = "1"
        cfg["env"]["STRATA_PF_W8I8_KGRP_CACHE_MIB"] = "768"
        cfg["env"]["STRATA_PF_W8I8_KGRP_RESERVE_MIB"] = "1024"
        idx = copy.deepcopy(self.idx)
        for k in ("STRATA_PF_W8I8_KGRP", "STRATA_PF_W8I8_KGRP_CACHE_MIB", "STRATA_PF_W8I8_KGRP_RESERVE_MIB"):
            idx.cpp_readers[k] = ["engine/src/agx/env.cpp:206"]
            idx.register_active.add(k)
        log = (
            _good_ampere_engine_log()
            + "\nstrata-agx prefill: persistent W8I8 K_GRP=32 dense weight cache active (dev=0, budget=768 MiB, reserve=1024 MiB)"
        )
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=log,
            host_profile="ampere",
            reader_index=idx,
        )
        self.assertTrue(rep.ok, f"Unexpected failures: {rep.findings}")
        self.assertIn("L2_PERSIST_SM86", rep.activated_levers)
        self.assertIn("PF_W8I8_KGRP_CACHE", rep.activated_levers)
        self.assertNotIn("L2_PERSIST_SPLIT", rep.activated_levers)

        # Reserve floor < 600 MiB must fail closed.
        cfg_low = copy.deepcopy(cfg)
        cfg_low["env"]["STRATA_PF_W8I8_KGRP_RESERVE_MIB"] = "400"
        rep_low = vak.verify_active_kernels(
            config=cfg_low,
            engine_log=log,
            host_profile="ampere",
            reader_index=idx,
        )
        self.assertFalse(rep_low.ok)
        self.assertTrue(any(f.code == "VRAM_FLOOR_VIOLATION" for f in rep_low.findings))

    def test_dec_qsa_batch_append_l2_evict_last_hot_and_bm64_gmask(self) -> None:
        idx = copy.deepcopy(self.idx)
        idx.cpp_readers["STRATA_DEC_QSA_BATCH_APPEND"] = ["engine/src/agx/core/verify_agx.cpp:1700"]
        idx.register_active.add("STRATA_DEC_QSA_BATCH_APPEND")
        idx.cpp_readers["STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK"] = ["engine/src/agx/core/split_head_bm64_agx.cpp:408"]
        idx.register_active.add("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK")

        cfg = copy.deepcopy(_good_ada_config())
        cfg["env"]["STRATA_DEC_QSA_BATCH_APPEND"] = "1"
        # Replace standalone l2_evict_last_hot line with real combined ad102_l2 banner containing evict_last_hot=1.
        log = _good_ada_engine_log().replace(
            "[strata-agx] l2_evict_last_hot: active",
            "[strata-agx] dec_qsa_batch_append: active",
        ).replace(
            "[strata-agx] ad102_l2: armed on dev=0 (set_aside=49.50 MiB, req=48 MiB, max=49.50 MiB)",
            "[strata-agx] ad102_l2: armed on dev=0 (set_aside=49.50 MiB, req=48 MiB, max=49.50 MiB, evict_last_hot=1)",
        )
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=log,
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=idx,
            protected_gpu_mask=0x2,
        )
        self.assertTrue(rep.ok, f"Unexpected failures: {rep.findings}")
        self.assertIn("DEC_QSA_BATCH_APPEND", rep.activated_levers)
        self.assertIn("L2_EVICT_LAST_HOT", rep.activated_levers)

        # Missing dec_qsa_batch_append banner must fail closed.
        rep_miss = vak.verify_active_kernels(
            config=cfg,
            engine_log=log.replace("[strata-agx] dec_qsa_batch_append: active", ""),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_miss.ok)
        self.assertTrue(any(f.code == "LEVER_BANNER_MISSING" and f.subject == "DEC_QSA_BATCH_APPEND" for f in rep_miss.findings))

        # BM64 grammar mask requested ON but banner shows gmask=0 must fail closed.
        cfg_gm = copy.deepcopy(_good_ampere_config())
        cfg_gm["env"]["STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK"] = "1"
        log_gm0 = _good_ampere_engine_log().replace("gmask=1", "gmask=0")
        rep_gm0 = vak.verify_active_kernels(
            config=cfg_gm,
            engine_log=log_gm0,
            host_profile="ampere",
            reader_index=idx,
        )
        self.assertFalse(rep_gm0.ok)
        self.assertTrue(any(f.code == "BM64_GRAMMAR_MASK_INACTIVE" for f in rep_gm0.findings))

    def test_qsa_gate_epilogue_worksteal_qil_and_ampere_vit_fp8_fail(self) -> None:
        # WORKSTEAL=1 silently disables DEC_QSA_GATE_EPILOGUE=1.
        cfg_ws = copy.deepcopy(_good_ada_config())
        cfg_ws["env"]["STRATA_QSA_SPLITKV_WORKSTEAL"] = "1"
        rep_ws = vak.verify_active_kernels(
            config=cfg_ws,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_ws.ok)
        self.assertTrue(any(f.code == "MUTUAL_EXCLUSION" and f.subject == "STRATA_DEC_QSA_GATE_EPILOGUE" for f in rep_ws.findings))

        # Even STRATA_QIL="0" disables DEC_QSA_GATE_EPILOGUE=1 (getenv != nullptr).
        cfg_qil = copy.deepcopy(_good_ada_config())
        cfg_qil["env"]["STRATA_QIL"] = "0"
        rep_qil = vak.verify_active_kernels(
            config=cfg_qil,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_qil.ok)
        self.assertTrue(any(f.code == "MUTUAL_EXCLUSION" and f.subject == "STRATA_QIL" for f in rep_qil.findings))

        # STRATA_VIT_FP8_TC > 0 is illegal on Ampere sm_86.
        cfg_fp8 = copy.deepcopy(_good_ampere_config())
        cfg_fp8["env"]["STRATA_VIT_FP8_TC"] = "2"
        rep_fp8 = vak.verify_active_kernels(
            config=cfg_fp8,
            engine_log=_good_ampere_engine_log() + "\n[strata-agx] vit_fp8_tc: active (mode=2)",
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_fp8.ok)
        self.assertTrue(any(f.code == "WRONG_ARCH_FP8_FLAG" and f.subject == "STRATA_VIT_FP8_TC" for f in rep_fp8.findings))

    def test_next_gen_ada_full_stack_all_levers_pass(self) -> None:
        cfg = copy.deepcopy(_good_ada_config())
        cfg["env"].update(
            {
                "STRATA_PF_MOE_KSCALAR_V3": "1",
                "STRATA_MOE_SH9_W32": "1",
                "STRATA_ROUTER_FUSED_WIDE": "1",
                "STRATA_DENSE_Q6K_NOSPILL": "1",
                "STRATA_T32_DENSE_2CTA": "1",
                "STRATA_MOE_W64_TRIPLE_PIPE": "1",
                "STRATA_PF_SKIP_UNREAD_L39": "1",
                "STRATA_PP4_MICRO_CHUNK": "0",
                "STRATA_PP4_RAMP_CHUNKS": "1",
                "STRATA_PREFILL_TAIL_BALANCE": "1",
                "STRATA_DEC_P2P_DIRECT_W32": "1",
                "STRATA_PLE_HISTORY_REWIND": "1",
                "STRATA_PF_MHC_RMSNORM_REORDER": "1",
                "STRATA_GDN_Y_F16_NORM_I8": "1",
                "STRATA_PF_PRODUCER_EPILOGUE_I8": "1",
                "STRATA_QSA_DEC_Q4_VEC128": "1",
                "STRATA_QSA_FUSE_POST_QKV": "1",
                "STRATA_GDN_GROUPS_W64_CS": "1",
                "STRATA_HC_SOA128": "1",
                "STRATA_HC_SOA128_WIDE": "1",
                "STRATA_GDN_TC_FP16_CROSS": "1",
                "STRATA_GDN_TC_BASE2_EX2": "1",
                "STRATA_PF_P2P_PIECED_DMA_CE": "1",
                "STRATA_L2_MTP_DENSE_PIN": "1",
                "STRATA_SPLIT_HEAD_PLANAR_Q6K": "1",
                "STRATA_SPLIT_HEAD_TP4_SYNC_MODE": "ll",
                "STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY": "1",
                "STRATA_GRAPH_KEY_COLLAPSE": "2",
                "STRATA_GROUP_DIST_MTP": "3",
                "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS": "1",
                "STRATA_MTP_FULL_CHAIN_GRAPH": "1",
                "STRATA_GPU_SAM_ARCTIC_SHARED": "1",
                "STRATA_MTP_SAM_DIRECT_HANDOFF": "1",
                "STRATA_JETSPEC_BUDGET": "1",
                "STRATA_VERIFY_MOE_TRUNC_TAU": "0.12",
                "STRATA_MTP_REUSE_QSA_INDEX": "1",
                "STRATA_DEFERRED_GPU_EOS": "1",
                "STRATA_CONTIG_SNAPSHOT_CLONE": "1",
                "STRATA_CONTIG_SNAPSHOT_MTP": "1",
                "STRATA_MROPE_DECOUPLED_PREFILL": "1",
                "STRATA_BADMIT_VISION_PACK": "1",
                "STRATA_BGENI_BINARY_IPC": "1",
                "STRATA_SHM_GRAMMAR_MASK": "1",
                "STRATA_BADMIT_SUBCOHORT_STREAM": "1",
                "STRATA_SLOT_READ_COLD": "1",
                "STRATA_SLOT_READ_COLD_NODRAIN": "1",
                "STRATA_BADMIT_MTP_RING_ASYNC": "1",
                "STRATA_ADMIT_COHORT_AUTO_WIDTH": "1",
                "STRATA_ASGI_ZERO_PARSE_ROUTE": "1",
                "STRATA_CHBL_VISION_FAST_TIER": "1",
                "STRATA_HTTP_KEEPALIVE_11": "1",
            }
        )
        cfg["vision"]["env"].update(
            {
                "STRATA_VIT_CUDA_GRAPH": "1",
                "STRATA_VISION_PIPELINE_DEPTH": "2",
                "STRATA_VISION_ZERO_COPY_OUT": "1",
                "STRATA_VIT_FP8_TC": "3",
                "STRATA_VIT_FP8_PROTECT_ENDS": "2",
            }
        )
        # Swap TP4 banner to include planar=1, wc=0, sync=ll and kscalar_v2 -> kscalar_v3.
        eng_log = (
            _good_ada_engine_log()
            .replace(
                "[strata-agx] moe_kscalar_v2: active (dev=0, hybrid=1, tr=128, kqp_fast=1, ro_ef=1)",
                "[strata-agx] moe_kscalar_v3: active (dev=0, gu=12, d=12, dm16=1, ro_ef=1, sms=128, occ_iq4=2, occ_q4k=2)",
            )
            .replace(
                "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=256, l2_ef=1)",
                "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=256, l2_ef=1, tp=1)",
            )
            .replace(
                "[strata-agx] graph_key_collapse: active (cap=128)",
                "[strata-agx] graph_key_collapse: active (mode=2 canonical-uniform, cap=128)",
            )
            .replace(
                "strata-agx: STRATA_SPLIT_HEAD_TP4=1: 3-way vocab-sharded head (mask=0xd, mode=FlashSample-16B, flash=1):",
                "strata-agx: STRATA_SPLIT_HEAD_TP4=1: 3-way vocab-sharded head (mask=0xd, mode=FlashSample-16B, flash=1, planar=1, wc=0, sync=ll):",
            )
            + "\n"
            + "\n".join(
                [
                    "[strata-agx] mtp_full_chain_graph: active",
                    "[strata-agx] moe_sh9_w32: active (dev=0, mode=1, n=24)",
                    "[strata-agx] router_fused_wide: active (dev=0, n=24, plan=1, fm=0)",
                    "strata-agx: dense_q6k_exact_nospill: active (0-spill 0-ULP Q6_K T=9..32 & Q8_0 2-CTA/SM)",
                    "[strata-agx] t32_dense_2cta: active (dev=0, type=8, T=24)",
                    "[strata-agx] pf_skip_unread_l39: active (p0=0, T=4096, first_needed=8191)",
                    "[strata-agx] pp4_ramp_chunks: active (mode=1, n=32768, cap=4096, stages=4, chunks=10, first=1024)",
                    "[strata-agx] prefill_tail_balance: active (n=131072, cap=4096 -> C=4096, stages=4)",
                    "[strata-agx] ple_history_rewind: active (dev=0)",
                    "[strata-agx] pf_mhc_rmsnorm_reorder: active",
                    "[strata-agx] gdn_y_f16_norm_i8: active",
                    "[strata-agx] pf_producer_epilogue_i8: active",
                    "[strata-agx] qsa_dec_q4_vec128: active",
                    "[strata-agx] qsa_fuse_post_qkv: active",
                    "[strata-agx] gdn_groups_w64_cs: active",
                    "[strata-agx] hc_soa128_wide: active",
                    "[strata-agx] gdn_tc_fp16_cross: active (fused-norm, 2x-rate FP16-acc cross-terms, np=4, bf16=0, base2=1)",
                    "strata-agx prefill: pieced P2P DMA CE handoff active (STRATA_PF_P2P_PIECED_DMA_CE=1 [fp32-0ulp], pieces=4, 32.00 MiB/chunk)",
                    "strata-agx l2-arbiter: armed on dev=3 (Ada sm_89, owner=l2_persist_mib, L2=72.0 MiB, set_aside=48.00 MiB, missProp=Normal)",
                    "[strata-agx] l2_mtp_dense_pin: active (dev=3, dense=39.31 MiB, set_aside=48.00 MiB, missProp=Normal)",
                    "[strata-agx] gpu_sam_arctic_shared: active",
                    "[strata-agx] mtp_sam_direct_handoff: active",
                    "[strata-agx] jetspec_budget: active",
                    "[strata-agx] verify_moe_trunc: active (tau=0.12)",
                    "[strata-agx] mtp_reuse_qsa_index: active",
                    "[strata-agx] deferred_gpu_eos: active",
                    "[strata-agx] contig_snapshot_clone: active (regions=16)",
                    "[strata-agx] mrope_decoupled: active (dev=0)",
                    "INFO bgeni_bin=1",
                    "INFO badmit_vision_pack=1",
                ]
            )
        )
        srv_log = (
            _good_ada_server_log()
            + "\n"
            + "\n".join(
                [
                    "[strata-agx] vision_graph_pipeline: active (dev=0, graph=1, zero_copy_out=1, depth=2, fp8_mode=3, fa2=1)",
                    "[strata-agx] vit_fp8_tc: active (mode=3, dev=0, protect_ends=2, kgrp=128)",
                    "[strata-agx] server-env: active=[STRATA_SHM_GRAMMAR_MASK=1,STRATA_BADMIT_SUBCOHORT_STREAM=1,STRATA_SLOT_READ_COLD_NODRAIN=1,STRATA_BADMIT_MTP_RING_ASYNC=1,STRATA_CONTIG_SNAPSHOT_MTP=1,STRATA_ADMIT_COHORT_AUTO_WIDTH=1,STRATA_ASGI_ZERO_PARSE_ROUTE=1,STRATA_CHBL_VISION_FAST_TIER=1,STRATA_HTTP_KEEPALIVE_11=1]",
                ]
            )
        )
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=eng_log,
            server_log=srv_log,
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertTrue(rep.ok, f"Expected full next-gen Ada stack PASS, got: {rep.findings}")
        for expected in (
            "KSCALAR_V3_PREFILL",
            "KSCALAR_V2_PREFILL",
            "MOE_SH9_W32",
            "ROUTER_FUSED_WIDE",
            "DENSE_Q6K_NOSPILL",
            "T32_DENSE_2CTA",
            "MOE_W64_PIPE_OVERLAP",
            "PF_SKIP_UNREAD_L39",
            "PP4_RAMP_CHUNKS",
            "PREFILL_TAIL_BALANCE",
            "DEC_P2P_DIRECT_W32",
            "PLE_HISTORY_REWIND",
            "GDN_TC_FP16_CROSS",
            "GDN_TC_BASE2_EX2",
            "PF_P2P_PIECED_DMA_CE",
            "L2_MTP_DENSE_PIN",
            "SPLIT_HEAD_PLANAR_Q6K",
            "SPLIT_HEAD_FLASH_SPEC_VERIFY",
            "VIT_CUDA_GRAPH",
            "VISION_PIPELINE_DEPTH",
            "VISION_ZERO_COPY_OUT",
            "VIT_FP8_TC",
        ):
            self.assertIn(expected, rep.activated_levers)

    def test_next_gen_ampere_live_wired_stack_passes(self) -> None:
        cfg = copy.deepcopy(_good_ampere_config())
        cfg["env"].pop("STRATA_DEC_HANDOFF_FP32_FUSED", None)
        cfg["env"].update(
            {
                "STRATA_SM86_PF_HANDOFF_WC": "2",
                "STRATA_SM86_GREEN_CTX": "auto",
                "STRATA_SM86_WDDM_LOCKFREE_DEC": "1",
                "STRATA_MOE_W64_TRIPLE_PIPE": "1",
                "STRATA_SPLIT_HEAD_TP4": "1",
                "STRATA_SPLIT_HEAD_TP4_MASK": "0x3",
                "STRATA_SPLIT_HEAD_TP2_WC_BRIDGE": "1",
                "STRATA_SPLIT_HEAD_PLANAR_Q6K": "1",
            }
        )
        log = (
            _good_ampere_engine_log()
            .replace(
                "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=160, l2_ef=1)",
                "[strata-agx] moe_w64_4cta: active (mode=2, dev=0, min_ent=160, l2_ef=1, tp=1)",
            )
            + "\n"
            + "\n".join(
                [
                    "strata-agx prefill: STRATA_SM86_PF_HANDOFF_WC=2 active (mode=fp32-0ulp, transport=pipelined-dma, slices=4, GPU0 -> GPU1, 32.00 MiB/chunk)",
                    "strata-agx green_ctx: STRATA_SM86_GREEN_CTX=auto resolved on CUDA0 (sm_86, 82 SMs) -> decode=70 SMs + prefill=12 SMs",
                    "strata-agx verify: WDDM lock-free decode handoff active (STRATA_SM86_WDDM_LOCKFREE_DEC=1, 1-CTA wait+unpack + streaming publish)",
                    "strata-agx: STRATA_SPLIT_HEAD_TP4=1: 2-way vocab-sharded head (mask=0x3, mode=Topk64-576B, flash=0, planar=1, wc=1, sync=events): GPU0[0..124160 124160 rows 198.9 MiB] GPU1[124160..248320 124160 rows 198.9 MiB master]",
                ]
            )
        )
        rep = vak.verify_active_kernels(
            config=cfg,
            engine_log=log,
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertTrue(rep.ok, f"Expected Ampere live-wired stack PASS, got: {rep.findings}")
        for expected in (
            "SM86_PF_HANDOFF_WC",
            "SM86_GREEN_CTX",
            "SM86_WDDM_LOCKFREE_DEC",
            "MOE_W64_PIPE_OVERLAP",
            "SPLIT_HEAD_TP2_WC_BRIDGE",
            "SPLIT_HEAD_PLANAR_Q6K",
        ):
            self.assertIn(expected, rep.activated_levers)

    def test_next_gen_mutual_exclusions_dependencies_and_arch_guards_fail(self) -> None:
        ampere_cases: list[tuple[str, dict[str, str], list[str] | None, str]] = [
            ("marlin_m1_without_marlin", {"STRATA_MARLIN_M1_SPLITK2": "1"}, None, "SILENT_NOOP_PAIRING"),
            ("t32_2cta_without_exact", {"STRATA_T32_DENSE_2CTA": "1", "STRATA_T32_DENSE_EXACT": "0"}, None, "INCOMPLETE_DEPENDENCY"),
            ("triple_pipe_without_4cta", {"STRATA_SM86_W64_EXACT_4CTA": "0", "STRATA_MOE_W64_TRIPLE_PIPE": "1"}, None, "SILENT_NOOP_PAIRING"),
            ("marlin_plus_kscalar_v3", {"STRATA_MARLIN_REPACK": "1", "STRATA_PF_MOE_KSCALAR_V3": "1"}, None, "MUTUAL_EXCLUSION"),
            ("green_sms_shadows_sm86_green", {"STRATA_GREEN_PREFILL_SMS": "12", "STRATA_SM86_GREEN_CTX": "auto"}, None, "MUTUAL_EXCLUSION"),
            ("pp4_ramp_on_ampere", {"STRATA_PP4_RAMP_CHUNKS": "1"}, None, "WRONG_ARCH_PIPELINE_FLAG"),
            ("pieced_p2p_on_ampere", {"STRATA_PF_P2P_PIECED_DMA_CE": "1"}, None, "WRONG_ARCH_PIPELINE_FLAG"),
            ("mtp_dense_pin_on_ampere", {"STRATA_L2_MTP_DENSE_PIN": "1"}, None, "WRONG_ARCH_L2_FLAG"),
            ("commit_mega_plus_ple_rewind", {"STRATA_FUSE_COMMIT_MEGA": "1", "STRATA_PLE_HISTORY_REWIND": "1"}, None, "MUTUAL_EXCLUSION"),
            ("hc_soa128_wide_without_soa128", {"STRATA_HC_SOA128_WIDE": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("hc_soa128_wide_plus_dec_epilogue", {"STRATA_HC_SOA128": "1", "STRATA_HC_SOA128_WIDE": "1", "STRATA_DEC_FUSE_EPILOGUE_Q8": "1"}, None, "MUTUAL_EXCLUSION"),
            ("tiles4_fuse_norm_shadows_gdn_norm_i8", {"STRATA_GDN_TC_TILES4_FUSE_NORM": "1", "STRATA_GDN_Y_F16_NORM_I8": "1"}, None, "MUTUAL_EXCLUSION"),
            ("q6k_tc_exact_shadows_nospill", {"STRATA_DENSE_Q6K_NOSPILL": "1", "STRATA_Q6K_TC_EXACT": "1"}, None, "MUTUAL_EXCLUSION"),
            ("triple_pipe_without_w64_tc_10", {"STRATA_MOE_W64_TC": "0", "STRATA_MOE_W64_TRIPLE_PIPE": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("mtp_full_chain_without_chain_wide", {"STRATA_MTP_FULL_CHAIN_GRAPH": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("iso2_fork_thresh_out_of_range", {"STRATA_TOKEN_TREE_ISO2_FORK_THRESH": "0.99"}, None, "INVALID_FLAG_VALUE"),
            ("mhc_reorder_plus_hc_bf16", {"STRATA_PF_MHC_RMSNORM_REORDER": "1", "STRATA_PF_HC_DOWN_SILU_BF16": "1"}, None, "MUTUAL_EXCLUSION"),
            ("worksteal_t32_plus_qsa_gate", {"STRATA_DEC_QSA_GATE_EPILOGUE": "1", "STRATA_QSA_WORKSTEAL_T32": "1"}, None, "MUTUAL_EXCLUSION"),
            ("gdn_norm_i8_without_w8a8", {"STRATA_PF_GEMM_W8A8": "0", "STRATA_GDN_Y_F16_NORM_I8": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("wddm_lockfree_plus_fp32_fused", {"STRATA_SM86_WDDM_LOCKFREE_DEC": "1"}, None, "MUTUAL_EXCLUSION"),
            ("tp2_wc_bridge_without_tp4", {"STRATA_SPLIT_HEAD_TP2_WC_BRIDGE": "1"}, None, "SILENT_NOOP_PAIRING"),
            ("tp4_sync_invalid_value", {"STRATA_SPLIT_HEAD_TP4": "1", "STRATA_SPLIT_HEAD_TP4_SYNC_MODE": "bogus"}, None, "INVALID_FLAG_VALUE"),
            ("tp4_sync_ll_on_ampere", {"STRATA_SPLIT_HEAD_TP4": "1", "STRATA_SPLIT_HEAD_TP4_SYNC_MODE": "ll"}, None, "MUTUAL_EXCLUSION"),
            ("contig_mtp_without_clone", {"STRATA_CONTIG_SNAPSHOT_MTP": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("cold_nodrain_without_cold", {"STRATA_SLOT_READ_COLD_NODRAIN": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("vision_pack_without_mrope", {"STRATA_BADMIT_VISION_PACK": "1"}, None, "INCOMPLETE_DEPENDENCY"),
            ("qsa_q4_vec128_with_kv_fp8", {"STRATA_QSA_DEC_Q4_VEC128": "1"}, ["--serve", "--kv-fp8"], "MUTUAL_EXCLUSION"),
            ("vit_fp8_out_of_range", {"STRATA_VIT_FP8_TC": "4"}, None, "INVALID_FLAG_VALUE"),
            ("vision_depth_out_of_range", {"STRATA_VISION_PIPELINE_DEPTH": "3"}, None, "INVALID_FLAG_VALUE"),
            ("graph_collapse_out_of_range", {"STRATA_GRAPH_KEY_COLLAPSE": "3"}, None, "INVALID_FLAG_VALUE"),
        ]
        for label, extra_env, extra_args, expected_code in ampere_cases:
            with self.subTest(case=label):
                cfg = copy.deepcopy(_good_ampere_config())
                cfg["env"].update(extra_env)
                if extra_args is not None:
                    cfg["args"] = extra_args
                rep = vak.verify_active_kernels(
                    config=cfg, engine_log=_good_ampere_engine_log(), host_profile="ampere", reader_index=self.idx
                )
                self.assertFalse(rep.ok)
                self.assertTrue(
                    any(f.code == expected_code for f in rep.findings),
                    f"{label}: expected {expected_code}, got {[f.code for f in rep.findings]}",
                )

        # Ada-specific cross-checks: VIT_FP8_TC=3 missing kgrp=128 & TP4 sync=ll mismatch.
        cfg_fp8_3 = copy.deepcopy(_good_ada_config())
        cfg_fp8_3["vision"]["env"]["STRATA_VIT_FP8_TC"] = "3"
        rep_fp8_3 = vak.verify_active_kernels(
            config=cfg_fp8_3,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log() + "\n[strata-agx] vit_fp8_tc: active (mode=2, protect_ends=1)",
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_fp8_3.ok)
        self.assertTrue(any(f.code == "VIT_FP8_MODE_MISMATCH" for f in rep_fp8_3.findings))

        cfg_sync = copy.deepcopy(_good_ada_config())
        cfg_sync["env"]["STRATA_SPLIT_HEAD_TP4_SYNC_MODE"] = "ll"
        rep_sync = vak.verify_active_kernels(
            config=cfg_sync,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_sync.ok)
        self.assertTrue(any(f.code == "TP_SYNC_MODE_MISMATCH" for f in rep_sync.findings))

        # Ada 3-Pool MTP without excluding protected GPU1 must fail closed.
        cfg_3pool = copy.deepcopy(_good_ada_config())
        cfg_3pool["env"]["STRATA_GROUP_DIST_MTP"] = "3"
        rep_3pool = vak.verify_active_kernels(
            config=cfg_3pool,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_3pool.ok)
        self.assertTrue(any(f.code == "PROTECTED_GPU_WEAR" and f.subject == "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS" for f in rep_3pool.findings))

        # Ada L2_PERSIST_MIB=16 caps L2_MTP_DENSE_PIN (~39.3 MiB) and must fail closed.
        cfg_l2low = copy.deepcopy(_good_ada_config())
        cfg_l2low["env"]["STRATA_L2_PERSIST_MIB"] = "16"
        cfg_l2low["env"]["STRATA_L2_MTP_DENSE_PIN"] = "1"
        rep_l2low = vak.verify_active_kernels(
            config=cfg_l2low,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_l2low.ok)
        self.assertTrue(any(f.code == "ILLEGAL_L2_CAP" and f.subject == "STRATA_L2_PERSIST_MIB" for f in rep_l2low.findings))

        # GRAPH_KEY_COLLAPSE=2 without mode=2/canonical banner must fail closed.
        cfg_gkc2 = copy.deepcopy(_good_ada_config())
        cfg_gkc2["env"]["STRATA_GRAPH_KEY_COLLAPSE"] = "2"
        rep_gkc2 = vak.verify_active_kernels(
            config=cfg_gkc2,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_gkc2.ok)
        self.assertTrue(any(f.code == "GRAPH_COLLAPSE_MODE_MISMATCH" for f in rep_gkc2.findings))

        # Invariant [pp4-micro-chunk-mutual-exclusion]: PP4_MICRO_CHUNK=1 shadows PP4_RAMP_CHUNKS / PREFILL_TAIL_BALANCE.
        cfg_r25 = copy.deepcopy(_good_ada_config())
        cfg_r25["env"]["STRATA_PP4_MICRO_CHUNK"] = "1"
        cfg_r25["env"]["STRATA_PP4_RAMP_CHUNKS"] = "1"
        rep_r25 = vak.verify_active_kernels(
            config=cfg_r25,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_r25.ok)
        self.assertTrue(any(f.code == "MUTUAL_EXCLUSION" and f.subject == "STRATA_PP4_MICRO_CHUNK" for f in rep_r25.findings))

        # Invariant [vit-fp8-tc-graph-pipeline-exclusion]: VIT_FP8_TC=2 silently disables vision_graph_pipeline (CUDA graph / depth=2 / zero-copy out).
        cfg_r26 = copy.deepcopy(_good_ada_config())
        cfg_r26["vision"]["env"]["STRATA_VIT_FP8_TC"] = "2"
        cfg_r26["vision"]["env"]["STRATA_VIT_CUDA_GRAPH"] = "1"
        rep_r26 = vak.verify_active_kernels(
            config=cfg_r26,
            engine_log=_good_ada_engine_log(),
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_r26.ok)
        self.assertTrue(any(f.code == "MUTUAL_EXCLUSION" and f.subject == "STRATA_VIT_FP8_TC" for f in rep_r26.findings))

    def test_real_live_log_lora_swap_gpu0_experts_and_ple_io_ram(self) -> None:
        # 1. LoRA GPU base-swap line `swap_mib=715.6` must NOT falsely trip VMSWAP_NONZERO,
        #    `LD_PRELOAD` (jemalloc) must NOT falsely trip UNKNOWN_ENV_KEY, and real GPU0
        #    `expert cache 2560 slots, 14.10 GiB of VRAM; policy is` + CUDA1..3 +
        #    `every expert is in the GPU caches (10240 of 10240)` must pass 10240/10240 on Ada.
        ada_cfg = copy.deepcopy(_good_ada_config())
        ada_cfg["env"]["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
        ada_base_log = _good_ada_engine_log()
        ada_live_log = ada_base_log.replace(
            "strata generate: layer split: CUDA0 runs layers 0-9, expert cache 2560 slots (14.10 GiB), 2560 of its 2560 profiled pairs; slot 0 verified",
            "\n".join(
                [
                    "strata generate: expert cache 2560 slots, 14.10 GiB of VRAM; policy is",
                    "strata generate: layer split: CUDA0 runs layers 0-9",
                    "strata generate: every expert is in the GPU caches (10240 of 10240): the file tier's Linux defaults (io prefetch, the decode gate) are off",
                    "strata-agx lora: runtime attached (static_q8=0 static_bf16=0 online=0 delta_pairs=0 swap_slots=16 swap_mib=715.6 d2d=1)",
                ]
            ),
        )
        self.assertNotEqual(ada_live_log, ada_base_log)
        rep_ada = vak.verify_active_kernels(
            config=ada_cfg,
            engine_log=ada_live_log,
            server_log=_good_ada_server_log(),
            proc_status="Name:\tstrata\nVmRSS:\t74000000 kB\nVmSwap:\t0 kB\n",
            host_profile="ada",
            reader_index=self.idx,
            protected_gpu_mask=0x2,
        )
        self.assertTrue(rep_ada.ok, f"Unexpected Ada live-log false positives: {rep_ada.findings}")
        self.assertEqual(rep_ada.counts["experts_resident"], 10240)
        self.assertEqual(rep_ada.counts["max_vmswap_kb"], 0)

        # 2. Ampere 2-GPU real format: GPU0 `expert cache 5120 slots` + CUDA1 5120 + LoRA `swap_mib=429.4`
        #    + `--ple-io ram` (both via config args AND detected from `PLE table locked in RAM (--ple-io ram)`)
        #    with `2 MiB THP (uva_rw=0, subpage=0)` must PASS.
        amp_cfg = copy.deepcopy(_good_ampere_config())
        amp_cfg["args"] = ["--serve", "--layer-split", "20", "--ple-io", "ram"]
        amp_cfg["env"]["STRATA_PLE_HUGEPAGE_RAM"] = "1"
        amp_cfg["env"]["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
        amp_base_log = _good_ampere_engine_log()
        amp_live_log = (
            amp_base_log.replace(
                "strata generate: layer split: CUDA0 runs layers 0-19, expert cache 5120 slots (16.0 GiB), 5120 of its 5120 profiled pairs; slot 0 verified",
                "\n".join(
                    [
                        "strata generate: expert cache 5120 slots, 16.00 GiB of VRAM; policy is",
                        "strata generate: layer split: CUDA0 runs layers 0-19",
                        "strata generate: every expert is in the GPU caches (10240 of 10240): the file tier's Linux defaults are off",
                        "strata-agx lora: runtime attached (static_q8=0 static_bf16=0 online=0 delta_pairs=0 swap_slots=8 swap_mib=429.4 d2d=1)",
                        "strata-agx ple_ram: loaded 38.15 GiB via 2 MiB THP (uva_rw=0, subpage=0)",
                        "strata generate: PLE table locked in RAM (--ple-io ram) in 3.7 s",
                    ]
                ),
            )
        )
        self.assertNotEqual(amp_live_log, amp_base_log)
        rep_amp = vak.verify_active_kernels(
            config=amp_cfg,
            engine_log=amp_live_log,
            proc_status="Name:\tstrata\nVmSwap:\t0 kB\n",
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertTrue(rep_amp.ok, f"Unexpected Ampere --ple-io ram false positives: {rep_amp.findings}")
        self.assertEqual(rep_amp.counts["experts_resident"], 10240)
        self.assertEqual(rep_amp.counts["max_vmswap_kb"], 0)

        # 2b. Bare config without `args`: still detects `(--ple-io ram)` from engine_log and passes.
        amp_bare_cfg = copy.deepcopy(amp_cfg)
        amp_bare_cfg.pop("args", None)
        rep_amp_bare = vak.verify_active_kernels(
            config=amp_bare_cfg,
            engine_log=amp_live_log,
            proc_status="Name:\tstrata\nVmSwap:\t0 kB\n",
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertTrue(rep_amp_bare.ok, f"Unexpected bare-config Ampere false positives: {rep_amp_bare.findings}")

        # 3. Negative control: `--ple-io anon` with `uva_rw=0` STILL fails closed (`PLE_RAM_DEGRADED`).
        amp_anon_cfg = copy.deepcopy(amp_cfg)
        amp_anon_cfg["args"] = ["--serve", "--layer-split", "20", "--ple-io", "anon"]
        rep_anon = vak.verify_active_kernels(
            config=amp_anon_cfg,
            engine_log=amp_live_log,
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_anon.ok)
        self.assertTrue(any(f.code == "PLE_RAM_DEGRADED" for f in rep_anon.findings))

        # 4. Negative control: `--ple-io ram` with `4 KiB` fallback STILL fails closed (`PLE_RAM_DEGRADED`).
        rep_4k = vak.verify_active_kernels(
            config=amp_cfg,
            engine_log=amp_live_log.replace("2 MiB THP", "4 KiB pages"),
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_4k.ok)
        self.assertTrue(any(f.code == "PLE_RAM_DEGRADED" for f in rep_4k.findings))

        # 5. Negative control: real non-zero `vmswap_kb=2048` STILL fails closed (`VMSWAP_NONZERO`).
        rep_swap = vak.verify_active_kernels(
            config=amp_cfg,
            engine_log=amp_live_log + "\nvmswap_kb=2048",
            host_profile="ampere",
            reader_index=self.idx,
        )
        self.assertFalse(rep_swap.ok)
        self.assertTrue(any(f.code == "VMSWAP_NONZERO" for f in rep_swap.findings))

        # 6. Negative control [pf-p2p-pieced-dma-ce-exclusion]: STRATA_PF_P2P_PIECED_DMA_CE=1 silently shadows generic DMA CE flags.
        ada_dma_cfg = copy.deepcopy(ada_cfg)
        ada_dma_cfg["env"]["STRATA_PF_P2P_PIECED_DMA_CE"] = "1"
        ada_dma_cfg["env"]["STRATA_PF_DMA_CE"] = "1"
        idx_dma = copy.deepcopy(self.idx)
        idx_dma.register_active.update({"STRATA_PF_P2P_PIECED_DMA_CE", "STRATA_PF_DMA_CE"})
        idx_dma.cpp_readers["STRATA_PF_P2P_PIECED_DMA_CE"] = ["engine/src/agx/core/prefill_agx.cpp:2080"]
        idx_dma.cpp_readers["STRATA_PF_DMA_CE"] = ["engine/src/agx/core/prefill_agx.cpp:2138"]
        rep_dma = vak.verify_active_kernels(
            config=ada_dma_cfg,
            engine_log=ada_live_log + "\nstrata-agx prefill: pieced P2P DMA CE handoff active (STRATA_PF_P2P_PIECED_DMA_CE=1 [fp32], pieces=4, 16.00 MiB/chunk)",
            server_log=_good_ada_server_log(),
            host_profile="ada",
            reader_index=idx_dma,
            protected_gpu_mask=0x2,
        )
        self.assertFalse(rep_dma.ok)
        self.assertTrue(
            any(f.code == "MUTUAL_EXCLUSION" and f.subject == "STRATA_PF_P2P_PIECED_DMA_CE" for f in rep_dma.findings)
        )

    def test_live_repo_reader_index_when_in_repo(self) -> None:
        repo_root = Path(vak.__file__).resolve().parents[2]
        if not (repo_root / "engine" / "src" / "agx" / "env.cpp").is_file():
            self.skipTest("Running outside Strata-AGX checkout")
        idx = vak.build_reader_index(repo_root)
        self.assertGreater(idx.scanned_cpp_files, 100)
        self.assertGreater(idx.scanned_py_files, 10)
        self.assertGreater(len(idx.register_active), 2000)
        self.assertEqual(
            sorted(k for k in (idx.register_active - idx.all_live_readers) if not k.startswith("STRATA_TEST_")),
            [],
            "Every non-test active setting in settings-register.json must be discovered by ReaderIndex",
        )
        self.assertIn("STRATA_SPLIT_HEAD_BM64_TOPK64", idx.cpp_readers)
        self.assertNotIn("STRATA_SPLIT_HEAD_ZERO_DRAM", idx.cpp_readers)
        self.assertIn("STRATA_BATCH_ADMIT", idx.python_readers)


if __name__ == "__main__":
    unittest.main()
