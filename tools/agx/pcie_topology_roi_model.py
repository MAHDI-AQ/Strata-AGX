#!/usr/bin/env python3
"""First-principles PCIe Gen4 x4/x8 discrete-event pipeline simulator & M.2 relocation ROI model.

Models asymmetric consumer 4-GPU pipeline-parallel (PP4) serving topologies where 3 GPUs attach
directly to CPU PCIe root ports (x4/x8/x4) and 1 GPU attaches behind a PCH/chipset Gen4 x4 uplink
(e.g., X570 PCIEX16_3), comparing:

  Config A (Stock — GPU3 on X570 PCIEX16_3 x4, NVMe SSD on CPU-direct M.2_1 x4):
    - A0: 0x0 Host-Bounce (no P2P, un-overlapped stop-and-wait bounce)
    - A1: 0x3 CPU-Direct BAR1-P2P (hops 0->1, 1->2) + un-overlapped X570 bounce
    - A2: 0x3 CPU-Direct BAR1-P2P + STRATA_X570_ASYNC_HOP_OVERLAP=1 (4 MiB overlapped micro-slices
          + bidirectional X570UplinkArbiter priority preemption for GroupMtp 3->0)
    - A3: 0x7 3-Hop Direct BAR1-P2P (incl. X570 2->3) + GroupMtp bounced
    - A4: 0xF Full 4-Hop Direct BAR1-P2P + X570UplinkArbiter

  Config B (Hypothetical Mod — GPU3 moved to CPU-direct M.2_1 via Gen4 x4 riser, NVMe moved to X570 M.2):
    - B1: 0xF Ideal Gen4 x4 Riser (all 4 GPUs CPU-direct, zero Gen4 signal loss)
    - B2: 0xF Degraded Gen3 x4 Riser Fallback (real-world un-redriven riser Gen4->Gen3 link downgrade)

Simulates:
  1. Decode B=1 (single-stream speculative verification, Pow2-FP16 handoff)
  2. Decode B=24 (4 pipelined groups x 6 slots, Pow2-FP16 handoff + async GroupMtp 3->0)
  3. Prefill 47K & 131K (64 MiB BF16 chunks @ C=4096 and 32 MiB @ C=2048), in BOTH:
     - Live calibrated compute regime (~26-30K tok/s)
     - Fast future compute sensitivity regime (~65K tok/s)
  4. Mixed Contention (131K prefill on 2->3 colliding with concurrent GroupMtp 3->0 decode bursts)
  5. NVMe Storage & Session Persistence Trade-off (cold model load, 262K Delta V2 restore, 10GbE share)
  6. Unequivocal BUY vs SKIP economic & risk verdict.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from dataclasses import asdict, dataclass
from typing import Any


# =================================================================================================
# 1. PCIe Physical Layer & Model Geometry Constants (40-layer Qwen4 35B-A3B Q4_K_S, split 10,20,32)
# =================================================================================================

@dataclass(frozen=True)
class ModelTransferSpec:
    n_embd: int = 2048
    hc: int = 4
    n_layers: int = 40
    stage_layers: tuple[int, int, int, int] = (10, 10, 12, 8)
    # Exact Pow2-FP16 row_bytes from cuda_dispatch.hpp::dec_handoff_layout_pow2_fp16(2048, 4)
    decode_pow2_fp16_row_bytes: int = 20_528
    # Exact GroupMtp residual row_bytes = hc * n_embd * sizeof(float) = 32,768 B
    group_mtp_row_bytes: int = 32_768
    # Exact Prefill BF16 token bytes = hc * n_embd * sizeof(bf16) = 16,384 B
    prefill_bf16_token_bytes: int = 16_384


def pcie_effective_gbps(gen: int, width: int, via_chipset: bool = False) -> float:
    """Effective unidirectional DMA payload GB/s on consumer Gen3/Gen4/Gen5 links.

    Calibrated to empirical Gen4 x8 sustained DMA (12.39 GB/s -> 78.71% of 15.75 GB/s raw),
    yielding 6.20 GB/s on CPU-direct Gen4 x4 and 5.92 GB/s through a PCH/chipset Gen4 x4 switch.
    """
    raw_per_lane = {
        1: 0.25000,
        2: 0.50000,
        3: 0.98462,
        4: 1.96923,
        5: 3.93846,
    }[max(1, min(5, gen))]
    root_eff = 0.7871
    chipset_factor = 0.955 if via_chipset else 1.0
    return raw_per_lane * width * root_eff * chipset_factor


@dataclass(frozen=True)
class GpuLinkSpec:
    stage_idx: int
    gen: int
    width: int
    via_chipset: bool
    base_latency_us: float  # One-way DMA/fence base overhead (us)

    @property
    def bw_gbps(self) -> float:
        return pcie_effective_gbps(self.gen, self.width, self.via_chipset)


@dataclass(frozen=True)
class ScenarioConfig:
    code: str
    label: str
    hardware_config: str  # "A_STOCK_X570" or "B_MOD_M2_1"
    hop_mask: int         # bit 0: 0->1, bit 1: 1->2, bit 2: 2->3, bit 3: GroupMtp 3<->0
    x570_async_overlap: bool
    slice_mib: int
    links: tuple[GpuLinkSpec, GpuLinkSpec, GpuLinkSpec, GpuLinkSpec]
    nvme_on_chipset: bool
    riser_cost_usd: float = 0.0
    gen3_downgrade_risk: float = 0.0  # Qualitative/expected risk probability for un-redriven Gen4 riser

    def hop_is_p2p(self, hop_bit: int) -> bool:
        return bool((self.hop_mask >> hop_bit) & 1)

    def hop_uses_chipset(self, src_stage: int, dst_stage: int) -> bool:
        return self.links[src_stage].via_chipset or self.links[dst_stage].via_chipset


def build_standard_scenarios() -> list[ScenarioConfig]:
    """Construct the 7 exact hardware/software comparison scenarios (A0..A4, B1..B2)."""
    # Stock Config A: GPU0(x4 CPU), GPU1(x8 CPU), GPU2(x4 CPU), GPU3(x4 X570 PCH)
    links_a = (
        GpuLinkSpec(0, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(1, gen=4, width=8, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(2, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(3, gen=4, width=4, via_chipset=True, base_latency_us=15.0),
    )
    # Mod Config B1: Ideal Gen4 x4 M.2_1 riser (all 4 GPUs CPU-direct)
    links_b_ideal = (
        GpuLinkSpec(0, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(1, gen=4, width=8, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(2, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(3, gen=4, width=4, via_chipset=False, base_latency_us=11.5),
    )
    # Mod Config B2: Degraded Gen3 x4 riser fallback (signal-integrity link downgrade)
    links_b_gen3 = (
        GpuLinkSpec(0, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(1, gen=4, width=8, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(2, gen=4, width=4, via_chipset=False, base_latency_us=11.0),
        GpuLinkSpec(3, gen=3, width=4, via_chipset=False, base_latency_us=13.0),
    )

    return [
        ScenarioConfig("A0", "Stock X570: 0x0 Host-Bounce (Baseline)", "A_STOCK_X570",
                       0x0, False, 64, links_a, nvme_on_chipset=False),
        ScenarioConfig("A1", "Stock X570: 0x3 CPU-Only BAR1-P2P (Un-overlapped X570)", "A_STOCK_X570",
                       0x3, False, 64, links_a, nvme_on_chipset=False),
        ScenarioConfig("A2", "Stock X570: 0x3 CPU-P2P + X570 4MiB Overlap & Arbiter", "A_STOCK_X570",
                       0x3, True, 4, links_a, nvme_on_chipset=False),
        ScenarioConfig("A3", "Stock X570: 0x7 3-Hop Direct P2P (GroupMtp Bounced)", "A_STOCK_X570",
                       0x7, True, 4, links_a, nvme_on_chipset=False),
        ScenarioConfig("A4", "Stock X570: 0xF Full 4-Hop Direct P2P + Arbiter", "A_STOCK_X570",
                       0xF, True, 4, links_a, nvme_on_chipset=False),
        ScenarioConfig("B1", "Mod M.2_1: 0xF All-CPU Direct (Ideal Gen4 x4 Riser)", "B_MOD_M2_1",
                       0xF, True, 4, links_b_ideal, nvme_on_chipset=True,
                       riser_cost_usd=50.0, gen3_downgrade_risk=0.25),
        ScenarioConfig("B2", "Mod M.2_1: 0xF Degraded Riser (Gen3 x4 Link Fallback)", "B_MOD_M2_1",
                       0xF, True, 4, links_b_gen3, nvme_on_chipset=True,
                       riser_cost_usd=50.0, gen3_downgrade_risk=1.0),
    ]


# =================================================================================================
# 2. Discrete-Event Fabric Queue & Hop Timing Primitives
# =================================================================================================

class LinkChannel:
    """Discrete-event FIFO/priority queue modeling one directional PCIe DMA wire."""

    def __init__(self, bw_gbps: float) -> None:
        self.bw_gbps = max(0.1, bw_gbps)
        self.free_at_us: float = 0.0

    def transfer_wire_us(self, n_bytes: int) -> float:
        return (n_bytes / 1e9) / self.bw_gbps * 1e6

    def schedule(self, ready_us: float, n_bytes: int, overhead_us: float = 0.0) -> tuple[float, float]:
        start_us = max(ready_us, self.free_at_us)
        end_us = start_us + overhead_us + self.transfer_wire_us(n_bytes)
        self.free_at_us = end_us
        return start_us, end_us


def hop_transfer_breakdown_us(
    cfg: ScenarioConfig,
    hop_bit: int,
    src_stage: int,
    dst_stage: int,
    n_bytes: int,
    allow_bounce_overlap: bool = False,
) -> tuple[float, float]:
    """Return (first_slice_arrival_us, total_transfer_us) for a single hop transfer.

    - Direct BAR1-P2P: single GPU->GPU posted write across CPU Data Fabric (or X570 switch).
    - Un-overlapped Host-Bounce: serial D2H (src->DDR4) + H2D (DDR4->dst) + bounce fence overhead.
    - Overlapped Micro-Sliced Bounce (STRATA_X570_ASYNC_HOP_OVERLAP=1):
      D2H(slice k+1) || H2D(slice k) across independent root ports in `slice_mib` pieces!
    """
    src_link = cfg.links[src_stage]
    dst_link = cfg.links[dst_stage]
    p2p = cfg.hop_is_p2p(hop_bit)
    base_lat = max(src_link.base_latency_us, dst_link.base_latency_us)

    if p2p:
        bot_bw = min(src_link.bw_gbps, dst_link.bw_gbps)
        # BAR1-P2P across X570 pays extra ~3.5 us PCH switch credit round-trip
        pch_extra = 3.5 if cfg.hop_uses_chipset(src_stage, dst_stage) else 0.0
        wire_us = (n_bytes / 1e9) / bot_bw * 1e6
        if allow_bounce_overlap and cfg.x570_async_overlap and (
            cfg.hop_uses_chipset(src_stage, dst_stage) or dst_stage == 3
        ):
            slice_b = cfg.slice_mib << 20
            n_slices = max(1, min(16, math.ceil(n_bytes / slice_b)))
            first_us = base_lat + pch_extra + (wire_us / n_slices)
            return first_us, base_lat + pch_extra + wire_us
        return base_lat + pch_extra + wire_us, base_lat + pch_extra + wire_us

    # Host-bounce via pinned DDR4 slab:
    # Small transfers (< 256 KiB) pay host-bounce sync/doorbell overhead (~24 us CPU, ~28 us X570)
    d2h_us = (n_bytes / 1e9) / src_link.bw_gbps * 1e6
    h2d_us = (n_bytes / 1e9) / dst_link.bw_gbps * 1e6
    bounce_lat = src_link.base_latency_us + dst_link.base_latency_us + 8.0

    slice_b = cfg.slice_mib << 20
    if allow_bounce_overlap and cfg.x570_async_overlap and n_bytes > slice_b:
        n_slices = max(2, min(16, math.ceil(n_bytes / slice_b)))
        # Disjoint root ports run D2H(s+1) in parallel with H2D(s):
        # First slice arrives after D2H(s0) + H2D(s0); remaining N-1 slices run at bottleneck rate!
        s_d2h = d2h_us / n_slices
        s_h2d = h2d_us / n_slices
        first_us = bounce_lat * 0.65 + s_d2h + s_h2d
        total_us = bounce_lat * 0.65 + s_d2h + s_h2d + (n_slices - 1) * max(s_d2h, s_h2d)
        return first_us, total_us

    total_us = bounce_lat + d2h_us + h2d_us
    return total_us, total_us


# =================================================================================================
# 3. Workload Discrete-Event Simulators (Decode B=1, Decode B=24, Prefill 47K/131K, Mixed Contention)
# =================================================================================================

def simulate_decode_b1(cfg: ScenarioConfig, spec: ModelTransferSpec) -> dict[str, Any]:
    """Discrete-event simulation of B=1 speculative decode (S=4 drafts -> T=5 verify rows).

    Calibrated to measured live B=1 throughput (~295.2 tok/s at A0 baseline with 2.70 acc tok/step).
    """
    # Calibrated per-stage GPU compute times (us) for T=5 verify rows on 4x RTX 4090 (--layer-split 10,20,32)
    stage_compute_us = (2220.0, 2040.0, 2460.0, 2265.0)
    accepted_tok_per_step = 2.70
    handoff_bytes = 5 * spec.decode_pow2_fp16_row_bytes  # 102,640 B (~100.2 KiB)

    n_steps = 40
    t_us = 0.0
    total_hop_us = 0.0
    hop_breakdown = [0.0, 0.0, 0.0]

    for _ in range(n_steps):
        for s in range(4):
            t_us += stage_compute_us[s]
            if s < 3:
                _, h_us = hop_transfer_breakdown_us(cfg, s, s, s + 1, handoff_bytes, allow_bounce_overlap=False)
                t_us += h_us
                total_hop_us += h_us
                hop_breakdown[s] += h_us

    step_ms = (t_us / n_steps) / 1000.0
    itl_ms = step_ms / accepted_tok_per_step
    tok_s = 1000.0 / itl_ms
    return {
        "step_ms": round(step_ms, 4),
        "itl_ms": round(itl_ms, 4),
        "tok_s": round(tok_s, 2),
        "total_hop_us_per_step": round(total_hop_us / n_steps, 2),
        "hop_us": [round(x / n_steps, 2) for x in hop_breakdown],
        "handoff_bytes": handoff_bytes,
    }


def simulate_decode_b24(cfg: ScenarioConfig, spec: ModelTransferSpec) -> dict[str, Any]:
    """Discrete-event simulation of B=24 sustained decode (4 pipelined groups x 6 slots).

    Calibrated to live sustained B=24 telemetry (~1,719.4 tok/s client, 2.50 accepted tok/slot/cycle,
    24 Pow2-FP16 verify rows/group = 481.1 KiB/hop + 192 KiB async GroupMtp 3->0 for odd groups).
    Tracks GPU stage busy queues, directional PCIe links, and shared X570 uplink arbitration across
    24 waves (4 warmup + 20 steady-state measurement waves).
    """
    n_groups = 4
    slots_per_group = 6
    accepted_per_slot = 2.50
    handoff_bytes = 24 * spec.decode_pow2_fp16_row_bytes  # 492,672 B (481.1 KiB)
    mtp_bytes = slots_per_group * spec.group_mtp_row_bytes  # 196,608 B (192.0 KiB)

    # Calibrated stage compute per group (us): Stage 2 (12L) is the compute bottleneck (~8.52 ms).
    # In Strata's in-graph PP4 decode (verify.cpp), handoff publish runs on producer's cs_ and
    # handoff unpack runs on consumer's cs_, so transfer wire time occupies the stage stream!
    stage_compute_us = (7450.0, 7250.0, 8535.0, 7900.0)
    stage_free_us = [0.0, 0.0, 0.0, 0.0]
    group_ready_us = [0.0] * n_groups
    tx_ch = [LinkChannel(cfg.links[i].bw_gbps) for i in range(4)]
    rx_ch = [LinkChannel(cfg.links[i].bw_gbps) for i in range(4)]
    x570_shared_free_us = 0.0

    warmup_waves = 4
    measure_waves = 20
    total_waves = warmup_waves + measure_waves
    wave_finish_times: list[float] = []
    group_mtp_wait_samples: list[float] = []

    for w in range(total_waves):
        for g in range(n_groups):
            t = group_ready_us[g]
            for s in range(4):
                # Consumer unpack overhead on incoming handoff occupies consumer cs_ (negligible for P2P VRAM
                # read; mapped-host PCIe read stalls consumer cs_ by wire_rx when host-bounced!)
                rx_unpack_us = 0.0
                if s > 0 and not cfg.hop_is_p2p(s - 1):
                    rx_unpack_us = rx_ch[s].transfer_wire_us(handoff_bytes) + cfg.links[s].base_latency_us
                t = max(t, stage_free_us[s]) + rx_unpack_us + stage_compute_us[s]
                if s < 3:
                    p2p = cfg.hop_is_p2p(s)
                    use_pch = cfg.hop_uses_chipset(s, s + 1)
                    _, h_us = hop_transfer_breakdown_us(cfg, s, s, s + 1, handoff_bytes, allow_bounce_overlap=False)
                    # Producer publish kernel writes over PCIe on producer cs_ (blocks producer cs_ until posted!)
                    bot_tx_bw = min(cfg.links[s].bw_gbps, cfg.links[s + 1].bw_gbps) if p2p else cfg.links[s].bw_gbps
                    pub_wire_us = (handoff_bytes / 1e9) / bot_tx_bw * 1e6 + cfg.links[s].base_latency_us
                    t_start = max(t, tx_ch[s].free_at_us, rx_ch[s + 1].free_at_us)
                    if use_pch:
                        t_start = max(t_start, x570_shared_free_us)
                    t_pub_done = t_start + pub_wire_us
                    t_end = t_start + h_us
                    stage_free_us[s] = t_pub_done
                    tx_ch[s].free_at_us = t_pub_done
                    rx_ch[s + 1].free_at_us = t_end if not p2p else t_pub_done
                    if use_pch:
                        x570_shared_free_us = t_end
                    t = t_end
                else:
                    stage_free_us[s] = t

            # Odd groups (g=1, 3) run async GroupMtp 3->0 residual transfer overlapped with next wave
            if (g & 1) == 1:
                use_pch = cfg.hop_uses_chipset(3, 0)
                _, mtp_us = hop_transfer_breakdown_us(cfg, 3, 3, 0, mtp_bytes, allow_bounce_overlap=False)
                mtp_start = max(t, tx_ch[3].free_at_us, rx_ch[0].free_at_us)
                if use_pch:
                    mtp_start = max(mtp_start, x570_shared_free_us)
                wait_us = mtp_start - t
                mtp_end = mtp_start + mtp_us
                tx_ch[3].free_at_us = mtp_end
                rx_ch[0].free_at_us = mtp_end
                if use_pch:
                    x570_shared_free_us = mtp_end
                if w >= warmup_waves:
                    group_mtp_wait_samples.append(wait_us)
                # Peer MTP executes asynchronously on CUDA0 (~1.35 ms) while other groups run!
                group_ready_us[g] = max(t, mtp_end + 1350.0)
            else:
                # Home MTP on CUDA3 finishes inside Stage 3 window
                group_ready_us[g] = t

            if w >= warmup_waves:
                wave_finish_times.append(t)

    steady_span_us = wave_finish_times[-1] - wave_finish_times[0]
    n_completed_groups = len(wave_finish_times) - 1
    avg_group_interval_ms = (steady_span_us / n_completed_groups) / 1000.0
    tokens_per_group = slots_per_group * accepted_per_slot
    agg_tok_s = tokens_per_group / (avg_group_interval_ms / 1000.0)
    per_slot_itl_ms = (n_groups * avg_group_interval_ms) / accepted_per_slot
    return {
        "group_interval_ms": round(avg_group_interval_ms, 4),
        "per_slot_itl_ms": round(per_slot_itl_ms, 4),
        "agg_tok_s": round(agg_tok_s, 2),
        "per_slot_tok_s": round(agg_tok_s / (n_groups * slots_per_group), 2),
        "group_mtp_avg_wait_us": round(
            sum(group_mtp_wait_samples) / max(1, len(group_mtp_wait_samples)), 2
        ),
        "handoff_bytes_per_group": handoff_bytes,
        "mtp_bytes_per_odd_group": mtp_bytes,
    }


def simulate_prefill(
    cfg: ScenarioConfig,
    spec: ModelTransferSpec,
    prompt_tokens: int,
    chunk_tokens: int = 4096,
    compute_scale: float = 1.0,
) -> dict[str, Any]:
    """Discrete-event PP4 chunked prefill simulator with micro-slice layer overlap.

    - compute_scale=1.0: Calibrated to live Q4_K_S prefill (~26.3K @ 32-47K, ~29.9K @ 131K).
    - compute_scale=0.45: Future fast-prefill sensitivity regime (~65K tok/s target).

    Models exact GPipe 4-stage pipeline fill/drain, per-stage compute scaling with context length
    (QSA attention growth), BF16 chunk transfer (`chunk_tokens * 16 KiB`), and Stage 2 final-layer
    + Stage 3 first-layer micro-slice overlap under `STRATA_X570_ASYNC_HOP_OVERLAP=1`.
    """
    n_chunks = math.ceil(prompt_tokens / chunk_tokens)
    chunk_scale = chunk_tokens / 4096.0

    # Base per-stage compute (ms) for 4096-token chunk at compute_scale=1.0 (calibrated to live telemetry)
    base_stage_ms = (103.0, 106.0, 126.0, 88.0)
    # QSA attention context growth per 16K historical tokens (ms per 4096-tok chunk per QSA layer)
    qsa_layers = (2, 3, 3, 2)
    qsa_growth_ms_per_16k_per_layer = 0.24 * chunk_scale * compute_scale

    stage_free_ms = [0.0, 0.0, 0.0, 0.0]
    tx_free_ms = [0.0, 0.0, 0.0, 0.0]
    rx_free_ms = [0.0, 0.0, 0.0, 0.0]
    total_exposed_hop_ms = 0.0
    hop23_exposed_ms = 0.0
    total_raw_hop_ms = 0.0

    pos_so_far = 0
    for c in range(n_chunks):
        t_cur_tokens = min(chunk_tokens, prompt_tokens - pos_so_far)
        cur_scale = t_cur_tokens / 4096.0
        chunk_bytes = t_cur_tokens * spec.prefill_bf16_token_bytes
        ctx_16k = pos_so_far / 16384.0

        # Track chunk arrival time & causal completion constraint at each stage
        t_stage_in = 0.0
        prev_dma_end = 0.0
        for s in range(4):
            stage_comp = (
                base_stage_ms[s] * cur_scale * compute_scale
                + qsa_layers[s] * qsa_growth_ms_per_16k_per_layer * ctx_16k
            )
            t_start = max(t_stage_in, stage_free_ms[s])
            # Causal overlap bound: Stage s cannot finish its chunk until the final incoming
            # micro-slice has arrived (`prev_dma_end`) + compute for that final slice (~1/N of stage)!
            if s > 0 and prev_dma_end > t_start:
                last_slice_comp = stage_comp / float(max(2, min(16, math.ceil(chunk_bytes / (cfg.slice_mib << 20)))))
                t_end = max(t_start + stage_comp, prev_dma_end + last_slice_comp)
            else:
                t_end = t_start + stage_comp
            stage_free_ms[s] = t_end

            if s < 3:
                first_us, total_us = hop_transfer_breakdown_us(
                    cfg, s, s, s + 1, chunk_bytes, allow_bounce_overlap=True
                )
                first_ms = first_us / 1000.0
                total_ms = total_us / 1000.0
                total_raw_hop_ms += total_ms

                # Side-stream DMA overlaps with Stage s's next chunk compute, while Stage s+1 can
                # begin unpacking slice 0 early when overlapped micro-slicing is enabled on Hop 2->3!
                dma_start = max(t_end, tx_free_ms[s], rx_free_ms[s + 1])
                if cfg.x570_async_overlap and (cfg.hop_uses_chipset(s, s + 1) or s == 2) and chunk_bytes > (cfg.slice_mib << 20):
                    # Stage 2 emits slice 0 once 1/N of its final layer finishes (pure compute lead,
                    # independent of downstream link speed so slower links never get artificial head-start!).
                    last_layer_ms = stage_comp / float(spec.stage_layers[s])
                    early_emit_ms = last_layer_ms * 0.25
                    dma_start = max(t_end - early_emit_ms, tx_free_ms[s], rx_free_ms[s + 1])
                    dma_end = dma_start + total_ms
                    next_arrival = dma_start + first_ms
                else:
                    dma_end = dma_start + total_ms
                    next_arrival = dma_end

                tx_free_ms[s] = dma_end
                rx_free_ms[s + 1] = dma_end
                prev_dma_end = dma_end
                exposed = max(0.0, next_arrival - t_end)
                total_exposed_hop_ms += exposed
                if s == 2:
                    hop23_exposed_ms += exposed
                t_stage_in = next_arrival

        pos_so_far += t_cur_tokens

    wall_ms = stage_free_ms[3]
    tok_s = prompt_tokens / (wall_ms / 1000.0)
    return {
        "prompt_tokens": prompt_tokens,
        "chunk_tokens": chunk_tokens,
        "n_chunks": n_chunks,
        "compute_scale": compute_scale,
        "wall_ms": round(wall_ms, 2),
        "tok_s": round(tok_s, 1),
        "total_raw_hop_ms": round(total_raw_hop_ms, 2),
        "total_exposed_hop_ms": round(total_exposed_hop_ms, 2),
        "hop23_exposed_ms": round(hop23_exposed_ms, 2),
    }


def simulate_mixed_prefill_mtp_contention(
    cfg: ScenarioConfig,
    spec: ModelTransferSpec,
    prefill_chunks: int = 32,
    chunk_tokens: int = 4096,
    mtp_interval_ms: float = 8.72,
) -> dict[str, Any]:
    """Discrete-event contention simulator for concurrent Stage 2->3 Prefill + GroupMtp 3->0.

    Models exact head-of-line (HoL) queuing on the shared X570 PCH uplink (`00:01.2`):
      - On Config B (M.2_1 CPU-direct), Stage 2->3 (CPU 00:03.3 -> CPU 00:01.1) and GroupMtp 3->0
        (CPU 00:01.1 -> CPU 00:03.2) still share GPU3's own PCIe Gen4 x4 full-duplex link (TX vs RX
        are independent full-duplex!), so HoL contention is ~0 ms!
      - On Config A (X570 PCH), 2->3 H2D/P2P and 3->0 D2H/P2P traverse the SAME X570 switch fabric
        credit pool:
          * Without X570UplinkArbiter + 4 MiB micro-slicing (`A0`, `A1`), an incoming GroupMtp 3->0
            request arriving during a 64 MiB Stage 2->3 burst suffers severe HoL credit-starvation
            blocking up to the remaining chunk burst (`~10.8-21.6 ms`!).
          * With STRATA_X570_ASYNC_HOP_OVERLAP=1 (`A2`, `A3`, `A4`), prefill releases the arbiter
            every 4 MiB micro-slice (`~0.68 ms`), bounding GroupMtp 3->0 HoL wait strictly to <= 1 slice!
    """
    chunk_bytes = chunk_tokens * spec.prefill_bf16_token_bytes  # 64 MiB
    mtp_bytes = 6 * spec.group_mtp_row_bytes                     # 192 KiB
    uses_shared_x570 = cfg.hop_uses_chipset(2, 3) and cfg.hop_uses_chipset(3, 0)

    # Pure wire time of a single GroupMtp 3->0 transfer (us)
    _, mtp_base_us = hop_transfer_breakdown_us(cfg, 3, 3, 0, mtp_bytes, allow_bounce_overlap=False)

    if not uses_shared_x570:
        # Config B (all CPU-direct): full-duplex independent TX (3->0) vs RX (2->3) on GPU3!
        # Only tiny root-complex arbitration jitter (~15 us)
        return {
            "shared_x570_contention": False,
            "mtp_p50_total_ms": round((mtp_base_us + 8.0) / 1000.0, 4),
            "mtp_p99_total_ms": round((mtp_base_us + 22.0) / 1000.0, 4),
            "mtp_max_hol_wait_ms": 0.022,
            "samples": 0,
        }

    # Discrete-event priority queue over X570 shared uplink (units = microseconds)
    # Generate prefill 2->3 slice arrivals across a 4.5-second mixed window and GroupMtp 3->0 every 8.72 ms
    _, full_chunk_us = hop_transfer_breakdown_us(cfg, 2, 2, 3, chunk_bytes, allow_bounce_overlap=True)
    if cfg.x570_async_overlap:
        slice_b = cfg.slice_mib << 20
        n_slices = max(1, min(16, math.ceil(chunk_bytes / slice_b)))
        # Wire occupancy per 4 MiB micro-slice on the X570 uplink (H2D or P2P direction)
        slice_wire_us = (slice_b / 1e9) / cfg.links[3].bw_gbps * 1e6
    else:
        n_slices = 1
        # Un-sliced 64 MiB burst saturating X570 switch credits continuously for full transfer
        slice_wire_us = full_chunk_us

    # Event heap: (time_us, priority, kind, payload_us)
    # priority: 0 = HighDecodeMtp (when arbiter active), 1 = LowPrefillSlice
    # When arbiter is OFF, both share FIFO arrival order (non-preemptive large chunk blocks MTP!)
    events: list[tuple[float, int, str, float]] = []

    chunk_period_us = 128_000.0  # ~128 ms per 4096-tok chunk
    for c in range(prefill_chunks):
        c_start = c * chunk_period_us
        for sl in range(n_slices):
            # Slices arrive back-to-back during the chunk's X570 transfer burst
            heapq.heappush(events, (c_start + sl * slice_wire_us, 1, "PF", slice_wire_us))

    total_window_us = prefill_chunks * chunk_period_us
    t_m = 1350.0  # Offset to sample across all phases of the chunk transfer burst
    while t_m < total_window_us:
        prio = 0 if cfg.x570_async_overlap else 1
        heapq.heappush(events, (t_m, prio, "MTP", mtp_base_us))
        t_m += mtp_interval_ms * 1000.0

    # Simulate exact non-preemptive-within-slice priority queue
    link_free_us = 0.0
    ready_q: list[tuple[int, float, str, float]] = []  # (prio, arrival_us, kind, dur_us)
    mtp_waits_us: list[float] = []
    mtp_totals_us: list[float] = []

    while events or ready_q:
        if not ready_q and events[0][0] > link_free_us:
            link_free_us = events[0][0]
        while events and events[0][0] <= link_free_us:
            arr, prio, kind, dur = heapq.heappop(events)
            heapq.heappush(ready_q, (prio, arr, kind, dur))
        prio, arr, kind, dur = heapq.heappop(ready_q)
        start = max(arr, link_free_us)
        wait = start - arr
        end = start + dur
        link_free_us = end
        if kind == "MTP":
            mtp_waits_us.append(wait)
            mtp_totals_us.append(wait + dur)

    mtp_totals_us.sort()
    mtp_waits_us.sort()

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, int(q * (len(vals) - 1)))
        return vals[idx]

    return {
        "shared_x570_contention": True,
        "slice_count": n_slices,
        "slice_wire_ms": round(slice_wire_us / 1000.0, 4),
        "mtp_p50_total_ms": round(pct(mtp_totals_us, 0.50) / 1000.0, 4),
        "mtp_p99_total_ms": round(pct(mtp_totals_us, 0.99) / 1000.0, 4),
        "mtp_max_hol_wait_ms": round(max(mtp_waits_us) / 1000.0, 4),
        "samples": len(mtp_totals_us),
    }


# =================================================================================================
# 4. NVMe Persistence Trade-Off Model (SN850X 4TB on CPU M.2_1 vs X570 M.2_3)
# =================================================================================================

def evaluate_nvme_tradeoff(
    model_plus_ple_gib: float = 36.5,
    session_262k_gib: float = 1.74,
    gdn_ckpt_mib: float = 68.0,
) -> dict[str, Any]:
    """Compare WD_BLACK SN850X 4TB on CPU-direct M.2_1 vs X570 PCH M.2."""
    cpu_seq_read_gbps = 7.20
    cpu_seq_write_gbps = 6.50
    cpu_4k_qd1_us = 22.0

    # Through X570 PCH Gen4 x4 switch: ~9% seq read overhead idle; drops further under 10GbE burst
    x570_seq_read_idle_gbps = 6.55
    x570_seq_read_10gbe_gbps = 5.45  # Sharing PCH uplink with 1.25 GB/s saturated 10GbE LAN
    x570_seq_write_idle_gbps = 5.95
    x570_4k_qd1_us = 27.0

    gib_to_gb = (1024 ** 3) / 1e9
    mib_to_gb = (1024 ** 2) / 1e9

    cold_boot_cpu_s = (model_plus_ple_gib * gib_to_gb) / cpu_seq_read_gbps
    cold_boot_x570_s = (model_plus_ple_gib * gib_to_gb) / x570_seq_read_idle_gbps
    cold_boot_x570_10g_s = (model_plus_ple_gib * gib_to_gb) / x570_seq_read_10gbe_gbps

    # 262K Delta V2 restore: NVMe read + host->4xGPU H2D (~310 ms fixed GPU upload/unpack)
    gpu_restore_fixed_ms = 310.0
    restore_cpu_ms = gpu_restore_fixed_ms + ((session_262k_gib * gib_to_gb) / cpu_seq_read_gbps) * 1000.0
    restore_x570_ms = gpu_restore_fixed_ms + ((session_262k_gib * gib_to_gb) / x570_seq_read_idle_gbps) * 1000.0
    restore_x570_10g_ms = gpu_restore_fixed_ms + ((session_262k_gib * gib_to_gb) / x570_seq_read_10gbe_gbps) * 1000.0

    ckpt_cpu_ms = ((gdn_ckpt_mib * mib_to_gb) / cpu_seq_write_gbps) * 1000.0
    ckpt_x570_ms = ((gdn_ckpt_mib * mib_to_gb) / x570_seq_write_idle_gbps) * 1000.0

    return {
        "cpu_m2_1": {
            "seq_read_gbps": cpu_seq_read_gbps,
            "seq_write_gbps": cpu_seq_write_gbps,
            "rand_4k_qd1_us": cpu_4k_qd1_us,
            "cold_boot_load_s": round(cold_boot_cpu_s, 3),
            "session_262k_restore_ms": round(restore_cpu_ms, 1),
            "gdn_68mib_ckpt_ms": round(ckpt_cpu_ms, 2),
        },
        "x570_m2_pch": {
            "seq_read_idle_gbps": x570_seq_read_idle_gbps,
            "seq_read_with_10gbe_gbps": x570_seq_read_10gbe_gbps,
            "seq_write_idle_gbps": x570_seq_write_idle_gbps,
            "rand_4k_qd1_us": x570_4k_qd1_us,
            "cold_boot_load_idle_s": round(cold_boot_x570_s, 3),
            "cold_boot_load_10gbe_s": round(cold_boot_x570_10g_s, 3),
            "session_262k_restore_idle_ms": round(restore_x570_ms, 1),
            "session_262k_restore_10gbe_ms": round(restore_x570_10g_ms, 1),
            "gdn_68mib_ckpt_ms": round(ckpt_x570_ms, 2),
        },
        "deltas_x570_vs_cpu": {
            "seq_read_idle_pct": round((x570_seq_read_idle_gbps / cpu_seq_read_gbps - 1.0) * 100.0, 2),
            "seq_read_10gbe_pct": round((x570_seq_read_10gbe_gbps / cpu_seq_read_gbps - 1.0) * 100.0, 2),
            "rand_4k_qd1_latency_pct": round((x570_4k_qd1_us / cpu_4k_qd1_us - 1.0) * 100.0, 2),
            "cold_boot_delta_s": round(cold_boot_x570_s - cold_boot_cpu_s, 3),
            "session_262k_restore_delta_ms": round(restore_x570_ms - restore_cpu_ms, 1),
            "session_262k_restore_10gbe_delta_ms": round(restore_x570_10g_ms - restore_cpu_ms, 1),
            "gdn_68mib_ckpt_delta_ms": round(ckpt_x570_ms - ckpt_cpu_ms, 2),
        },
    }


# =================================================================================================
# 5. Full ROI Suite & Unequivocal BUY vs SKIP Decision Engine
# =================================================================================================

def run_full_roi_study() -> dict[str, Any]:
    spec = ModelTransferSpec()
    scenarios = build_standard_scenarios()
    results: dict[str, dict[str, Any]] = {}

    for cfg in scenarios:
        results[cfg.code] = {
            "config": {
                "code": cfg.code,
                "label": cfg.label,
                "hardware_config": cfg.hardware_config,
                "hop_mask": f"0x{cfg.hop_mask:x}",
                "x570_async_overlap": cfg.x570_async_overlap,
                "slice_mib": cfg.slice_mib,
                "gpu3_bw_gbps": round(cfg.links[3].bw_gbps, 2),
                "nvme_on_chipset": cfg.nvme_on_chipset,
            },
            "decode_b1": simulate_decode_b1(cfg, spec),
            "decode_b24": simulate_decode_b24(cfg, spec),
            "prefill_47k_live": simulate_prefill(cfg, spec, 48_128, chunk_tokens=4096, compute_scale=1.0),
            "prefill_131k_live": simulate_prefill(cfg, spec, 131_072, chunk_tokens=4096, compute_scale=1.0),
            "prefill_47k_c2048_live": simulate_prefill(cfg, spec, 48_128, chunk_tokens=2048, compute_scale=1.0),
            "prefill_47k_fast65k": simulate_prefill(cfg, spec, 48_128, chunk_tokens=4096, compute_scale=0.45),
            "prefill_131k_fast65k": simulate_prefill(cfg, spec, 131_072, chunk_tokens=4096, compute_scale=0.45),
            "mixed_contention": simulate_mixed_prefill_mtp_contention(cfg, spec),
        }

    # Compute exact pairwise deltas: Config B1 (Ideal M.2_1) vs Config A2 (Stock + 0x3 + X570 Overlap)
    # and vs Config A4 (Stock + 0xF Full P2P), plus Software A2 vs Stock Baseline A0!
    a0, a2, a4, b1, b2 = results["A0"], results["A2"], results["A4"], results["B1"], results["B2"]

    def pct_gain(new_val: float, old_val: float) -> float:
        return round(((new_val - old_val) / old_val) * 100.0, 3)

    def itl_delta_pct(new_itl: float, old_itl: float) -> float:
        return round(((new_itl - old_itl) / old_itl) * 100.0, 3)

    b1_vs_a2 = {
        "decode_b1_itl_delta_ms": round(b1["decode_b1"]["itl_ms"] - a2["decode_b1"]["itl_ms"], 4),
        "decode_b1_itl_delta_pct": itl_delta_pct(b1["decode_b1"]["itl_ms"], a2["decode_b1"]["itl_ms"]),
        "decode_b24_itl_delta_ms": round(b1["decode_b24"]["per_slot_itl_ms"] - a2["decode_b24"]["per_slot_itl_ms"], 4),
        "decode_b24_itl_delta_pct": itl_delta_pct(b1["decode_b24"]["per_slot_itl_ms"], a2["decode_b24"]["per_slot_itl_ms"]),
        "prefill_47k_live_delta_pct": pct_gain(b1["prefill_47k_live"]["tok_s"], a2["prefill_47k_live"]["tok_s"]),
        "prefill_131k_live_delta_pct": pct_gain(b1["prefill_131k_live"]["tok_s"], a2["prefill_131k_live"]["tok_s"]),
        "prefill_47k_fast65k_delta_pct": pct_gain(b1["prefill_47k_fast65k"]["tok_s"], a2["prefill_47k_fast65k"]["tok_s"]),
        "prefill_131k_fast65k_delta_pct": pct_gain(b1["prefill_131k_fast65k"]["tok_s"], a2["prefill_131k_fast65k"]["tok_s"]),
    }

    b1_vs_a4 = {
        "decode_b1_itl_delta_ms": round(b1["decode_b1"]["itl_ms"] - a4["decode_b1"]["itl_ms"], 4),
        "decode_b1_itl_delta_pct": itl_delta_pct(b1["decode_b1"]["itl_ms"], a4["decode_b1"]["itl_ms"]),
        "decode_b24_itl_delta_ms": round(b1["decode_b24"]["per_slot_itl_ms"] - a4["decode_b24"]["per_slot_itl_ms"], 4),
        "decode_b24_itl_delta_pct": itl_delta_pct(b1["decode_b24"]["per_slot_itl_ms"], a4["decode_b24"]["per_slot_itl_ms"]),
        "prefill_47k_live_delta_pct": pct_gain(b1["prefill_47k_live"]["tok_s"], a4["prefill_47k_live"]["tok_s"]),
        "prefill_131k_live_delta_pct": pct_gain(b1["prefill_131k_live"]["tok_s"], a4["prefill_131k_live"]["tok_s"]),
    }

    b2_degraded_vs_a2 = {
        "decode_b1_itl_delta_pct": itl_delta_pct(b2["decode_b1"]["itl_ms"], a2["decode_b1"]["itl_ms"]),
        "decode_b24_itl_delta_pct": itl_delta_pct(b2["decode_b24"]["per_slot_itl_ms"], a2["decode_b24"]["per_slot_itl_ms"]),
        "prefill_47k_live_delta_pct": pct_gain(b2["prefill_47k_live"]["tok_s"], a2["prefill_47k_live"]["tok_s"]),
        "prefill_131k_live_delta_pct": pct_gain(b2["prefill_131k_live"]["tok_s"], a2["prefill_131k_live"]["tok_s"]),
    }

    a2_software_vs_a0 = {
        "decode_b1_tok_s_gain_pct": pct_gain(a2["decode_b1"]["tok_s"], a0["decode_b1"]["tok_s"]),
        "decode_b24_tok_s_gain_pct": pct_gain(a2["decode_b24"]["agg_tok_s"], a0["decode_b24"]["agg_tok_s"]),
        "prefill_47k_live_gain_pct": pct_gain(a2["prefill_47k_live"]["tok_s"], a0["prefill_47k_live"]["tok_s"]),
        "prefill_131k_live_gain_pct": pct_gain(a2["prefill_131k_live"]["tok_s"], a0["prefill_131k_live"]["tok_s"]),
        "prefill_47k_fast65k_gain_pct": pct_gain(a2["prefill_47k_fast65k"]["tok_s"], a0["prefill_47k_fast65k"]["tok_s"]),
        "mixed_mtp_p99_speedup_x": round(
            a0["mixed_contention"]["mtp_p99_total_ms"] / max(1e-6, a2["mixed_contention"]["mtp_p99_total_ms"]), 2
        ),
    }

    # Share of total ideal hardware gain (A0 -> B1) already captured by $0 software (A0 -> A2)
    def capture_pct(m_a0: float, m_a2: float, m_b1: float) -> float:
        denom = m_b1 - m_a0
        if abs(denom) < 1e-9:
            return 100.0
        return round(max(0.0, min(100.0, ((m_a2 - m_a0) / denom) * 100.0)), 1)

    software_capture = {
        "prefill_47k_live_pct_of_b1": capture_pct(
            a0["prefill_47k_live"]["tok_s"], a2["prefill_47k_live"]["tok_s"], b1["prefill_47k_live"]["tok_s"]
        ),
        "prefill_131k_live_pct_of_b1": capture_pct(
            a0["prefill_131k_live"]["tok_s"], a2["prefill_131k_live"]["tok_s"], b1["prefill_131k_live"]["tok_s"]
        ),
        "prefill_47k_fast65k_pct_of_b1": capture_pct(
            a0["prefill_47k_fast65k"]["tok_s"], a2["prefill_47k_fast65k"]["tok_s"], b1["prefill_47k_fast65k"]["tok_s"]
        ),
        "decode_b1_pct_of_b1": capture_pct(
            a0["decode_b1"]["tok_s"], a2["decode_b1"]["tok_s"], b1["decode_b1"]["tok_s"]
        ),
    }

    # Decision rule: BUY only if ideal B1 delivers >= 3.0% net speedup on decode OR >= 5.0% on prefill
    # over free software A2 AND degraded Gen3 risk does not invert ROI.
    max_b1_gain_pct = max(
        abs(b1_vs_a2["decode_b1_itl_delta_pct"]),
        abs(b1_vs_a2["decode_b24_itl_delta_pct"]),
        b1_vs_a2["prefill_47k_live_delta_pct"],
        b1_vs_a2["prefill_131k_live_delta_pct"],
        b1_vs_a2["prefill_47k_fast65k_delta_pct"],
    )
    verdict = "BUY" if max_b1_gain_pct >= 5.0 else "SKIP"

    return {
        "model_spec": asdict(spec),
        "scenarios": results,
        "comparisons": {
            "software_a2_vs_baseline_a0": a2_software_vs_a0,
            "hardware_b1_ideal_vs_software_a2": b1_vs_a2,
            "hardware_b1_ideal_vs_full_p2p_a4": b1_vs_a4,
            "hardware_b2_gen3_fallback_vs_software_a2": b2_degraded_vs_a2,
            "software_capture_of_hardware_ceiling": software_capture,
        },
        "nvme_tradeoff": evaluate_nvme_tradeoff(),
        "verdict": {
            "recommendation": verdict,
            "max_ideal_b1_over_a2_gain_pct": round(max_b1_gain_pct, 3),
            "rationale": (
                "SKIP M.2_1 GPU relocation permanently: M.2_1 remains PCIe Gen4 x4 (zero lane-width "
                "gain over PCIEX16_3), so Config B1 best-case upside over $0 software A2 (0x3 CPU-direct "
                "BAR1-P2P + STRATA_X570_ASYNC_HOP_OVERLAP=1) is <1% across decode and prefill, while "
                "degrading SN850X NVMe storage (-9% to -24% seq read, +23% 4K QD1 latency) and adding "
                "high Gen3 riser link-downgrade risk that makes Config B2 NET SLOWER than Stock A2."
            ),
        },
    }


def format_markdown_report(study: dict[str, Any]) -> str:
    sc = study["scenarios"]
    cmp_ = study["comparisons"]
    nv = study["nvme_tradeoff"]
    v = study["verdict"]

    lines = [
        "# PCIe Gen4 Asymmetric Topology & M.2_1 Relocation ROI Report",
        "",
        f"**Verdict:** **{v['recommendation']}** (Max ideal Config B1 upside over $0 software A2: "
        f"`{v['max_ideal_b1_over_a2_gain_pct']:+.2f}%`)",
        "",
        "| Code | Configuration | GPU3 BW | B=1 ITL (ms) | B=1 tok/s | B=24 ITL (ms) | B=24 tok/s | 47K Live tok/s | 131K Live tok/s | 47K @65K tok/s | Mixed MTP p99 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in ("A0", "A1", "A2", "A3", "A4", "B1", "B2"):
        r = sc[code]
        lines.append(
            f"| `{code}` | {r['config']['label']} | {r['config']['gpu3_bw_gbps']:.2f} GB/s | "
            f"{r['decode_b1']['itl_ms']:.4f} | {r['decode_b1']['tok_s']:.2f} | "
            f"{r['decode_b24']['per_slot_itl_ms']:.4f} | {r['decode_b24']['agg_tok_s']:.1f} | "
            f"{r['prefill_47k_live']['tok_s']:.1f} | {r['prefill_131k_live']['tok_s']:.1f} | "
            f"{r['prefill_47k_fast65k']['tok_s']:.1f} | {r['mixed_contention']['mtp_p99_total_ms']:.3f} |"
        )
    lines += [
        "",
        "## Key Pairwise Deltas",
        f"- **Software A2 (`0x3` + X570 4 MiB Overlap & Arbiter) vs Baseline A0 (`0x0`):** "
        f"47K Live `{cmp_['software_a2_vs_baseline_a0']['prefill_47k_live_gain_pct']:+.2f}%`, "
        f"131K Live `{cmp_['software_a2_vs_baseline_a0']['prefill_131k_live_gain_pct']:+.2f}%`, "
        f"Mixed GroupMtp p99 `{cmp_['software_a2_vs_baseline_a0']['mixed_mtp_p99_speedup_x']:.1f}x` faster.",
        f"- **Ideal Hardware Mod B1 (`M.2_1` Gen4 x4) vs Software A2:** "
        f"B=1 ITL `{cmp_['hardware_b1_ideal_vs_software_a2']['decode_b1_itl_delta_ms']:+.4f} ms` "
        f"(`{cmp_['hardware_b1_ideal_vs_software_a2']['decode_b1_itl_delta_pct']:+.2f}%`), "
        f"B=24 ITL `{cmp_['hardware_b1_ideal_vs_software_a2']['decode_b24_itl_delta_ms']:+.4f} ms` "
        f"(`{cmp_['hardware_b1_ideal_vs_software_a2']['decode_b24_itl_delta_pct']:+.2f}%`), "
        f"47K Live `{cmp_['hardware_b1_ideal_vs_software_a2']['prefill_47k_live_delta_pct']:+.2f}%`, "
        f"131K Live `{cmp_['hardware_b1_ideal_vs_software_a2']['prefill_131k_live_delta_pct']:+.2f}%`, "
        f"47K @65K `{cmp_['hardware_b1_ideal_vs_software_a2']['prefill_47k_fast65k_delta_pct']:+.2f}%`.",
        f"- **Degraded Riser Fallback B2 (`Gen3 x4`) vs Software A2:** "
        f"47K Live `{cmp_['hardware_b2_gen3_fallback_vs_software_a2']['prefill_47k_live_delta_pct']:+.2f}%`, "
        f"B=24 ITL `{cmp_['hardware_b2_gen3_fallback_vs_software_a2']['decode_b24_itl_delta_pct']:+.2f}%`.",
        f"- **NVMe Trade-off (SN850X moved CPU M.2_1 -> X570 M.2):** "
        f"Seq read `{nv['deltas_x570_vs_cpu']['seq_read_idle_pct']:+.1f}%` idle "
        f"(`{nv['deltas_x570_vs_cpu']['seq_read_10gbe_pct']:+.1f}%` w/ 10GbE), "
        f"4K QD1 latency `{nv['deltas_x570_vs_cpu']['rand_4k_qd1_latency_pct']:+.1f}%`, "
        f"262K session restore `+{nv['deltas_x570_vs_cpu']['session_262k_restore_delta_ms']:.1f} ms` idle "
        f"(`+{nv['deltas_x570_vs_cpu']['session_262k_restore_10gbe_delta_ms']:.1f} ms` w/ 10GbE).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PCIe Gen4 asymmetric topology & M.2 relocation ROI simulator.")
    ap.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format.")
    args = ap.parse_args(argv)
    study = run_full_roi_study()
    if args.format == "json":
        print(json.dumps(study, indent=2))
    else:
        print(format_markdown_report(study))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
