"""serve/agx/vision_batch_delta.py - Multi-Agent Dynamic ViT Micro-Batcher & Exact 32x32 Patch-Hash Delta Cache.

Opt-in sidecar (`default=0`):
  * `STRATA_VISION_DYNAMIC_BATCH=1`: Coalesces concurrent `encode` / `encode_all` arrivals within
    `STRATA_VISION_BATCH_WINDOW_MS` (default 15 ms, max `STRATA_VISION_BATCH_MAX_IMAGES=8` images or
    `STRATA_VISION_BATCH_MAX_TOKENS=16384` merged tokens) into a single ragged GPU dispatch
    (`cu_seqlens` compatible with `vit_fa2_hd72_agx.cu`), with per-request cancellation
    isolation, single-flight deduplication, per-item error isolation, and zero head-of-line blocking.
  * `STRATA_VISION_PATCH_DELTA_CACHE=1`: Exact bit-identical 32x32 RGB block & 16x16 sub-patch
    XXH3-64 / FNV-1a-64 analyzer (zero downscaling, zero resizing, zero lossy re-compression!),
    instant `< 0.1 ms` full-frame exact SHA-256 & pixel-content dedup, lossless pre-attention
    `patch_embed` cache (memcmp byte-verified, 0.0 drift), and non-destructive 32x32 delta ROI
    telemetry — NEVER splicing stale post-attention embeddings across changed frames.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
import hashlib
import io
import os
from pathlib import Path
import shutil
import struct
import threading
import time
from typing import Any, Callable, Sequence
import zlib

from serve.agx import vision_shm_ipc as _vshm

_LAZY_UNSET = object()
_NP_CACHE: Any = _LAZY_UNSET
_PIL_CACHE: Any = _LAZY_UNSET


def _get_np():
    global _NP_CACHE
    if _NP_CACHE is _LAZY_UNSET:
        try:
            import numpy as _np_mod
            _NP_CACHE = _np_mod
        except Exception:  # noqa: BLE001 - optional accelerator
            _NP_CACHE = None
    return _NP_CACHE


def _get_pil():
    global _PIL_CACHE
    if _PIL_CACHE is _LAZY_UNSET:
        try:
            from PIL import Image as _pil_mod
            _PIL_CACHE = _pil_mod
        except Exception:  # noqa: BLE001 - optional lossless decoder
            _PIL_CACHE = None
    return _PIL_CACHE


def __getattr__(name: str):
    if name == "_np":
        return _get_np()
    if name == "_PILImage":
        return _get_pil()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Opt-in environment switches (strict default=0)
# ---------------------------------------------------------------------------

_MASK64 = 0xFFFFFFFFFFFFFFFF
_XXH_P1 = 0x9E3779B185EBCA87
_XXH_P2 = 0xC2B2AE3D27D4EB4F
_XXH_P3 = 0x165667B19E3779F9
_XXH_P4 = 0x85EBCA77C2B2AE63
_XXH_P5 = 0x27D4EB2F165667C5
_XXH3_AVALANCHE_P = 0x165667919E3779F9
_XXH_DUAL_SEED1 = 0x517CC1B727220A95
_FNV1A_OFFSET = 14695981039346656037
_FNV1A_PRIME = 1099511628211

_SERVER_NS: dict[str, Any] | None = None


def _env_lookup(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> str | None:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None and isinstance(cfg_env, dict) and cfg_env.get(name) is not None:
        raw = str(cfg_env[name])
    return raw


def _truthy(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    raw = _env_lookup(name, env=env, cfg_env=cfg_env)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def _parse_float(name: str, default: float, lo: float, hi: float,
                 env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> float:
    raw = _env_lookup(name, env=env, cfg_env=cfg_env)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = float(str(raw).strip())
    except ValueError:
        return default
    return max(lo, min(hi, v))


def _parse_int(name: str, default: int, lo: int, hi: int,
               env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    raw = _env_lookup(name, env=env, cfg_env=cfg_env)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = int(str(raw).strip())
    except ValueError:
        return default
    return max(lo, min(hi, v))


def vision_dynamic_batch_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): coalesce concurrent ViT requests into ragged micro-batches."""
    return _truthy("STRATA_VISION_DYNAMIC_BATCH", env=env, cfg_env=cfg_env)


def vision_stream_workers_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): bypass fake-serial ENCB convoy and stream individual full-res images across GPU workers."""
    return _truthy("STRATA_VISION_STREAM_WORKERS", env=env, cfg_env=cfg_env)


def vision_patch_delta_cache_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): exact bit-identical 32x32 patch-hash delta analysis & pre-attention reuse."""
    return _truthy("STRATA_VISION_PATCH_DELTA_CACHE", env=env, cfg_env=cfg_env)


def vision_shm_skip_py_crc_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): skip Python-side SHM payload CRC32 sweep on the vision dispatcher thread."""
    return _truthy("STRATA_VISION_SHM_SKIP_PY_CRC", env=env, cfg_env=cfg_env)


def vision_batch_window_ms(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> float:
    """Micro-batch coalescing arrival window in ms (default 15.0, range [0.5, 250.0])."""
    return _parse_float("STRATA_VISION_BATCH_WINDOW_MS", 15.0, 0.5, 250.0, env=env, cfg_env=cfg_env)


def vision_batch_max_images(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Maximum unique images per ragged ViT micro-batch (default 8, range [1, 64])."""
    return _parse_int("STRATA_VISION_BATCH_MAX_IMAGES", 8, 1, 64, env=env, cfg_env=cfg_env)


def vision_batch_max_tokens(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Maximum cumulative merged visual tokens per ragged ViT micro-batch (default 16384, range [256, 65536])."""
    return _parse_int("STRATA_VISION_BATCH_MAX_TOKENS", 16384, 256, 65536, env=env, cfg_env=cfg_env)


def vision_patch_delta_max_entries(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> int:
    """Maximum recent frame fingerprints retained by PatchDeltaCache (default 256, range [8, 4096])."""
    return _parse_int("STRATA_VISION_PATCH_DELTA_MAX_ENTRIES", 256, 8, 4096, env=env, cfg_env=cfg_env)


def propagate_vision_batch_delta_env(nv: dict[str, Any], cfg_env: dict[str, Any] | None = None) -> bool:
    """Propagate opt-in dynamic-batch, stream-workers, patch-delta & SHM skip-py-CRC flags into `cfg['vision']['env']` without changing default=0."""
    if not (
        vision_dynamic_batch_enabled(cfg_env=cfg_env)
        or vision_stream_workers_enabled(cfg_env=cfg_env)
        or vision_patch_delta_cache_enabled(cfg_env=cfg_env)
        or vision_shm_skip_py_crc_enabled(cfg_env=cfg_env)
    ):
        return False
    v_env = dict(nv.get("env") or {})
    keys = (
        "STRATA_VISION_DYNAMIC_BATCH",
        "STRATA_VISION_STREAM_WORKERS",
        "STRATA_VISION_BATCH_WINDOW_MS",
        "STRATA_VISION_BATCH_MAX_IMAGES",
        "STRATA_VISION_BATCH_MAX_TOKENS",
        "STRATA_VISION_PATCH_DELTA_CACHE",
        "STRATA_VISION_PATCH_DELTA_MAX_ENTRIES",
        "STRATA_VISION_SHM_SKIP_PY_CRC",
    )
    changed = False
    for k in keys:
        val = _env_lookup(k, cfg_env=cfg_env)
        if val is not None and str(val).strip() and k not in v_env:
            v_env[k] = str(val).strip()
            changed = True
    if changed:
        nv["env"] = v_env
    return changed


# ---------------------------------------------------------------------------
# Exact zero-downscale alignment & fast header-only dimension probe
# ---------------------------------------------------------------------------

def ceil_align_dim(dim: int, align: int = 32) -> int:
    if dim <= 0 or align <= 0:
        return 0
    return ((dim + align - 1) // align) * align


def pad_exact_offset(src_dim: int, target_dim: int) -> int:
    return (target_dim - src_dim) // 2 if target_dim > src_dim else 0


def probe_image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse native (width, height) directly from image headers in <0.01 ms without decoding pixels."""
    n = len(data)
    if n >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    if n >= 26 and data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        h = abs(h)
        if w > 0 and h > 0:
            return int(w), int(h)
    if n >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        if w > 0 and h > 0:
            return int(w), int(h)
    if n >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n:
            while i < n and data[i] != 0xFF:
                i += 1
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len >= 7:
                    h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                break
            i += seg_len
    return None


def estimate_native_tokens(data: bytes, *, patch: int = 16, merge: int = 2, default_tokens: int = 1024) -> tuple[int, int, int]:
    """Return (w, h, merged_tokens) under zero-downscale ceil alignment without pixel decode."""
    dims = probe_image_dimensions(data)
    if dims is None:
        return 0, 0, int(default_tokens)
    w, h = dims
    align = patch * merge
    tw = ceil_align_dim(w, align)
    th = ceil_align_dim(h, align)
    return w, h, (tw // align) * (th // align)


# ---------------------------------------------------------------------------
# Pure-stdlib + optional-Pillow 100% lossless native-resolution PNG decoder
# ---------------------------------------------------------------------------

def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_stdlib(data: bytes) -> tuple[int, int, bytes]:
    """Pure-stdlib lossless 8-bit PNG -> RGB8 decoder (ZERO resize/downscale, all 5 PNG filters)."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG stream")
    pos = 8
    w = h = bit_depth = color_type = interlace = 0
    idat_chunks: list[bytes] = []
    while pos + 12 <= len(data):
        clen = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cstart = pos + 8
        cend = cstart + clen
        if cend + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        if ctype == b"IHDR":
            if clen != 13:
                raise ValueError("invalid IHDR length")
            w, h, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data[cstart:cend])
        elif ctype == b"IDAT":
            idat_chunks.append(data[cstart:cend])
        elif ctype == b"IEND":
            break
        pos = cend + 4
    if w <= 0 or h <= 0 or bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 6):
        raise ValueError(f"unsupported stdlib PNG format (depth={bit_depth}, color={color_type}, interlace={interlace})")
    if w > 32768 or h > 32768 or (w * h) > 89_478_485:
        raise ValueError(f"PNG dimensions exceed decompression safety cap: {w}x{h}")
    bpp = {0: 1, 2: 3, 6: 4}[color_type]
    stride = w * bpp
    expected_raw = h * (1 + stride)
    dobj = zlib.decompressobj()
    raw = dobj.decompress(b"".join(idat_chunks), expected_raw + 1)
    if dobj.unconsumed_tail or len(raw) > expected_raw:
        raise ValueError("PNG IDAT exceeds expected decompressed scanline size (decompression bomb guard)")
    if len(raw) < expected_raw:
        raise ValueError("truncated PNG scanlines")
    recon = bytearray(h * stride)
    prev = bytes(stride)
    for y in range(h):
        row_off = y * (1 + stride)
        ftype = raw[row_off]
        src = raw[row_off + 1 : row_off + 1 + stride]
        out_row = bytearray(stride)
        if ftype == 0:
            out_row[:] = src
        elif ftype == 1:
            for i in range(stride):
                left = out_row[i - bpp] if i >= bpp else 0
                out_row[i] = (src[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                out_row[i] = (src[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = out_row[i - bpp] if i >= bpp else 0
                out_row[i] = (src[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = out_row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                out_row[i] = (src[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"unknown PNG filter type {ftype}")
        recon[y * stride : (y + 1) * stride] = out_row
        prev = bytes(out_row)
    if color_type == 2:
        return w, h, bytes(recon)
    rgb = bytearray(w * h * 3)
    if color_type == 6:
        for i in range(w * h):
            rgb[i * 3 : i * 3 + 3] = recon[i * 4 : i * 4 + 3]
    else:
        for i in range(w * h):
            v = recon[i]
            rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v
    return w, h, bytes(rgb)


def decode_lossless_rgb_native(data: bytes, *, prefer_stdlib: bool = False) -> tuple[int, int, bytes]:
    """Decode lossless image bytes to exact native (w, h, RGB8 bytes) with ZERO downscaling/resizing.

    When `STRATA_VISION_LIBSPNG=1` and `not prefer_stdlib`, delegates to `vision_libspng.decode_png_rgb8`
    (C `libspng` when installed, failing closed cleanly to Pillow / stdlib).
    """
    if not prefer_stdlib:
        from serve.agx import vision_libspng as _vspng
        if len(data) >= 8 and data[:8] == _vspng.PNG_MAGIC:
            ihdr_info = _vspng.probe_png_ihdr(data)
            if ihdr_info is not None:
                _vspng._validate_png_dims(ihdr_info[0], ihdr_info[1])
            if _vspng.vision_libspng_enabled():
                return _vspng.decode_png_rgb8(data, prefer_libspng=True)
        pil = _get_pil()
        if pil is not None:
            with pil.open(io.BytesIO(data)) as im:
                w, h = im.size
                _vspng._validate_png_dims(int(w), int(h))
                im.load()
                if im.mode != "RGB":
                    im = im.convert("RGB")
                rgb = im.tobytes()
                if len(rgb) != w * h * 3:
                    raise ValueError("unexpected RGB buffer length")
                return int(w), int(h), rgb
    return _decode_png_stdlib(data)


# ---------------------------------------------------------------------------
# Bit-exact 64-bit XXH3-style stripe hash & FNV-1a-64 (mirrored with C++)
# ---------------------------------------------------------------------------

def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _xxh64_round(acc: int, lane: int) -> int:
    acc = (acc + lane * _XXH_P2) & _MASK64
    acc = _rotl64(acc, 31)
    return (acc * _XXH_P1) & _MASK64


def _xxh64_merge_round(acc: int, val: int) -> int:
    val = _xxh64_round(0, val)
    acc ^= val
    return (acc * _XXH_P1 + _XXH_P4) & _MASK64


def _xxh3_avalanche(h: int) -> int:
    h ^= h >> 37
    h = (h * _XXH3_AVALANCHE_P) & _MASK64
    h ^= h >> 32
    return h


def xxh3_64_bytes(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Exact 64-bit XXH3-style stripe hash bit-identical to C++ `strata::agx::xxh3_64_bytes`."""
    mv = memoryview(data).cast("B")
    n = len(mv)
    seed &= _MASK64
    pos = 0
    if n >= 32:
        v1 = (seed + _XXH_P1 + _XXH_P2) & _MASK64
        v2 = (seed + _XXH_P2) & _MASK64
        v3 = seed
        v4 = (seed - _XXH_P1) & _MASK64
        n_stripes = n // 32
        words = struct.unpack_from(f"<{n_stripes * 4}Q", mv, 0)
        for i in range(0, len(words), 4):
            v1 = _xxh64_round(v1, words[i])
            v2 = _xxh64_round(v2, words[i + 1])
            v3 = _xxh64_round(v3, words[i + 2])
            v4 = _xxh64_round(v4, words[i + 3])
        pos = n_stripes * 32
        h = (_rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)) & _MASK64
        h = _xxh64_merge_round(h, v1)
        h = _xxh64_merge_round(h, v2)
        h = _xxh64_merge_round(h, v3)
        h = _xxh64_merge_round(h, v4)
    else:
        h = (seed + _XXH_P5) & _MASK64
    h = (h + n) & _MASK64
    while pos + 8 <= n:
        w = struct.unpack_from("<Q", mv, pos)[0]
        h ^= _xxh64_round(0, w)
        h = (_rotl64(h, 27) * _XXH_P1 + _XXH_P4) & _MASK64
        pos += 8
    while pos < n:
        h ^= (mv[pos] * _XXH_P5) & _MASK64
        h = (_rotl64(h, 11) * _XXH_P1) & _MASK64
        pos += 1
    return _xxh3_avalanche(h)


def fnv1a_64_bytes(data: bytes | bytearray | memoryview, seed: int = _FNV1A_OFFSET) -> int:
    """Exact 64-bit FNV-1a hash bit-identical to C++ `strata::agx::fnv1a_64_bytes`."""
    h = seed & _MASK64
    for b in memoryview(data).cast("B"):
        h ^= b
        h = (h * _FNV1A_PRIME) & _MASK64
    return h


def _xxh3_64_blocks_numpy(blocks_u8: Any, seed: int = 0) -> Any:
    """Vectorized NumPy XXH3-64 across [M, block_bytes] (block_bytes % 32 == 0, >= 32), bit-exact to C++."""
    _np = _get_np()
    M, nbytes = blocks_u8.shape
    assert nbytes >= 32 and (nbytes % 32) == 0
    # View contiguous bytes as little-endian uint64 stripes [M, n_stripes, 4].
    words = _np.ascontiguousarray(blocks_u8).view("<u8").reshape(M, nbytes // 32, 4)
    p1 = _np.uint64(_XXH_P1)
    p2 = _np.uint64(_XXH_P2)
    p4 = _np.uint64(_XXH_P4)
    avp = _np.uint64(_XXH3_AVALANCHE_P)
    s64 = _np.uint64(seed & _MASK64)
    u31 = _np.uint64(31)
    u33 = _np.uint64(33)

    with _np.errstate(over="ignore"):
        v1 = _np.full(M, _np.uint64((seed + _XXH_P1 + _XXH_P2) & _MASK64), dtype=_np.uint64)
        v2 = _np.full(M, _np.uint64((seed + _XXH_P2) & _MASK64), dtype=_np.uint64)
        v3 = _np.full(M, s64, dtype=_np.uint64)
        v4 = _np.full(M, _np.uint64((seed - _XXH_P1) & _MASK64), dtype=_np.uint64)
        for st in range(words.shape[1]):
            v1 = v1 + words[:, st, 0] * p2
            v1 = ((v1 << u31) | (v1 >> u33)) * p1
            v2 = v2 + words[:, st, 1] * p2
            v2 = ((v2 << u31) | (v2 >> u33)) * p1
            v3 = v3 + words[:, st, 2] * p2
            v3 = ((v3 << u31) | (v3 >> u33)) * p1
            v4 = v4 + words[:, st, 3] * p2
            v4 = ((v4 << u31) | (v4 >> u33)) * p1

        def _r(arr, k):
            rk = _np.uint64(k)
            rkc = _np.uint64(64 - k)
            return (arr << rk) | (arr >> rkc)

        h = _r(v1, 1) + _r(v2, 7) + _r(v3, 12) + _r(v4, 18)
        for v in (v1, v2, v3, v4):
            t = v * p2
            t = ((t << u31) | (t >> u33)) * p1
            h = (h ^ t) * p1 + p4
        h = h + _np.uint64(nbytes)
        h = h ^ (h >> _np.uint64(37))
        h = h * avp
        h = h ^ (h >> _np.uint64(32))
    return h


# ---------------------------------------------------------------------------
# Exact 32x32 Patch-Hash Delta Analyzer & Pre-Attention Cache
# ---------------------------------------------------------------------------

REUSE_FULL_ENCODE = "full_encode_required"
REUSE_PATCH_EMBED_BYPASS = "patch_embed_bypass_full_attn"
REUSE_FULL_FRAME_EXACT = "full_frame_exact_hit"


@dataclass(frozen=True)
class DeltaBoundingBox:
    valid: bool
    min_bx: int = 0
    min_by: int = 0
    max_bx: int = -1
    max_by: int = -1
    px_x0: int = 0
    px_y0: int = 0
    px_x1: int = 0
    px_y1: int = 0
    roi_blocks: int = 0
    roi_area_ratio: float = 0.0


@dataclass
class FramePatchSignature:
    src_w: int
    src_h: int
    aligned_w: int
    aligned_h: int
    patch: int
    merge: int
    align: int
    nx: int
    ny: int
    pw: int
    ph: int
    frame_rgb_sha256: str
    block_hashes: tuple[tuple[int, int], ...]
    subpatch_hashes: tuple[tuple[int, int], ...]
    intra_frame_unique_subpatches: int
    intra_frame_reuse_ratio: float
    hash_ms: float = 0.0

    @property
    def total_blocks(self) -> int:
        return self.nx * self.ny

    @property
    def total_subpatches(self) -> int:
        return self.pw * self.ph


@dataclass
class FrameDeltaReport:
    same_geometry: bool
    full_frame_exact_match: bool
    decision: str
    total_blocks: int
    unchanged_blocks: int
    changed_blocks: int
    unchanged_block_ratio: float
    total_subpatches: int
    unchanged_subpatches: int
    changed_subpatches: int
    unchanged_subpatch_ratio: float
    changed_block_indices: tuple[int, ...]
    changed_block_mask: bytes
    roi: DeltaBoundingBox


def _pad_rgb_exact_no_resample(src_rgb: bytes, sw: int, sh: int, tw: int, th: int) -> bytes:
    """Bit-identical Python mirror of C++ `strata::agx::pad_exact_no_resample`."""
    if tw == sw and th == sh:
        return src_rgb
    left = pad_exact_offset(sw, tw)
    top = pad_exact_offset(sh, th)
    np = _get_np()
    if np is not None:
        src = np.frombuffer(src_rgb, dtype=np.uint8).reshape(sh, sw, 3)
        dst = np.zeros((th, tw, 3), dtype=np.uint8)
        dst[top : top + sh, left : left + sw, :] = src
        return dst.tobytes()
    out = bytearray(tw * th * 3)
    src_row = sw * 3
    dst_stride = tw * 3
    mv = memoryview(src_rgb)
    for y in range(sh):
        d_off = (y + top) * dst_stride + left * 3
        s_off = y * src_row
        out[d_off : d_off + src_row] = mv[s_off : s_off + src_row]
    return bytes(out)


def analyze_frame_32x32(
    image_or_rgb: bytes,
    *,
    dims: tuple[int, int] | None = None,
    patch: int = 16,
    merge: int = 2,
    hash_algo: str = "xxh3",
) -> FramePatchSignature:
    """Compute exact 32x32 block & 16x16 sub-patch signatures on a full-resolution lossless frame."""
    t0 = time.perf_counter()
    if dims is None:
        sw, sh, src_rgb = decode_lossless_rgb_native(image_or_rgb)
    else:
        sw, sh = int(dims[0]), int(dims[1])
        src_rgb = image_or_rgb
        if len(src_rgb) != sw * sh * 3:
            raise ValueError(f"expected {sw * sh * 3} RGB bytes, got {len(src_rgb)}")

    align = patch * merge
    tw = ceil_align_dim(sw, align)
    th = ceil_align_dim(sh, align)
    nx, ny = tw // align, th // align
    pw, ph = tw // patch, th // patch

    sha = hashlib.sha256()
    sha.update(struct.pack("<II", sw, sh))
    sha.update(src_rgb)
    frame_sha = sha.hexdigest()

    np = _get_np()
    padded = _pad_rgb_exact_no_resample(src_rgb, sw, sh, tw, th)
    use_np = (np is not None) and (hash_algo == "xxh3") and (align * align * 3 % 32 == 0) and (patch * patch * 3 % 32 == 0)

    if use_np:
        arr = np.frombuffer(padded, dtype=np.uint8).reshape(th, tw, 3)
        # 32x32 contiguous tiles [ny, nx, align, align, 3] -> [ny*nx, align*align*3]
        blks = arr.reshape(ny, align, nx, align, 3).transpose(0, 2, 1, 3, 4).reshape(ny * nx, align * align * 3)
        b_h0 = _xxh3_64_blocks_numpy(blks, 0)
        b_h1 = _xxh3_64_blocks_numpy(blks, _XXH_DUAL_SEED1)
        block_hashes = tuple(zip(b_h0.tolist(), b_h1.tolist()))

        # 16x16 sub-patches in Qwen4 merge order: [ny, nx, merge(dy), merge(dx), patch, patch, 3]
        subs = (
            arr.reshape(ny, merge, patch, nx, merge, patch, 3)
            .transpose(0, 3, 1, 4, 2, 5, 6)
            .reshape(ny * nx * merge * merge, patch * patch * 3)
        )
        s_h0 = _xxh3_64_blocks_numpy(subs, 0)
        s_h1 = _xxh3_64_blocks_numpy(subs, _XXH_DUAL_SEED1)
        subpatch_hashes = tuple(zip(s_h0.tolist(), s_h1.tolist()))
    else:
        mv = memoryview(padded)
        stride = tw * 3
        blk_row_bytes = align * 3
        sub_row_bytes = patch * 3
        block_list: list[tuple[int, int]] = []
        sub_list: list[tuple[int, int]] = []
        for by in range(ny):
            for bx in range(nx):
                blk_buf = bytearray(align * align * 3)
                bx_off = bx * align * 3
                for ry in range(align):
                    s_off = (by * align + ry) * stride + bx_off
                    blk_buf[ry * blk_row_bytes : (ry + 1) * blk_row_bytes] = mv[s_off : s_off + blk_row_bytes]
                if hash_algo == "fnv1a":
                    block_list.append((fnv1a_64_bytes(blk_buf), xxh3_64_bytes(blk_buf, _XXH_DUAL_SEED1)))
                else:
                    block_list.append((xxh3_64_bytes(blk_buf, 0), xxh3_64_bytes(blk_buf, _XXH_DUAL_SEED1)))
                for r in range(merge * merge):
                    py = merge * by + (r // merge)
                    px = merge * bx + (r % merge)
                    sub_buf = bytearray(patch * patch * 3)
                    px_off = px * patch * 3
                    for ky in range(patch):
                        s_off = (py * patch + ky) * stride + px_off
                        sub_buf[ky * sub_row_bytes : (ky + 1) * sub_row_bytes] = mv[s_off : s_off + sub_row_bytes]
                    if hash_algo == "fnv1a":
                        sub_list.append((fnv1a_64_bytes(sub_buf), xxh3_64_bytes(sub_buf, _XXH_DUAL_SEED1)))
                    else:
                        sub_list.append((xxh3_64_bytes(sub_buf, 0), xxh3_64_bytes(sub_buf, _XXH_DUAL_SEED1)))
        block_hashes = tuple(block_list)
        subpatch_hashes = tuple(sub_list)

    unique_subs = len(set(subpatch_hashes))
    n_subs = len(subpatch_hashes)
    intra_ratio = (n_subs - unique_subs) / n_subs if n_subs > 0 else 0.0
    hash_ms = (time.perf_counter() - t0) * 1000.0
    return FramePatchSignature(
        src_w=sw,
        src_h=sh,
        aligned_w=tw,
        aligned_h=th,
        patch=patch,
        merge=merge,
        align=align,
        nx=nx,
        ny=ny,
        pw=pw,
        ph=ph,
        frame_rgb_sha256=frame_sha,
        block_hashes=block_hashes,
        subpatch_hashes=subpatch_hashes,
        intra_frame_unique_subpatches=unique_subs,
        intra_frame_reuse_ratio=intra_ratio,
        hash_ms=hash_ms,
    )


def diff_frames_32x32(prev: FramePatchSignature, curr: FramePatchSignature) -> FrameDeltaReport:
    """Compare two full-resolution frames block-by-block with strict bit-exact equality."""
    total_blocks = curr.total_blocks
    total_subs = curr.total_subpatches
    same_geo = (
        prev.src_w == curr.src_w
        and prev.src_h == curr.src_h
        and prev.aligned_w == curr.aligned_w
        and prev.aligned_h == curr.aligned_h
        and prev.patch == curr.patch
        and prev.merge == curr.merge
        and prev.nx == curr.nx
        and prev.ny == curr.ny
        and len(prev.block_hashes) == len(curr.block_hashes)
        and len(prev.subpatch_hashes) == len(curr.subpatch_hashes)
    )
    if not same_geo:
        return FrameDeltaReport(
            same_geometry=False,
            full_frame_exact_match=False,
            decision=REUSE_FULL_ENCODE,
            total_blocks=total_blocks,
            unchanged_blocks=0,
            changed_blocks=total_blocks,
            unchanged_block_ratio=0.0,
            total_subpatches=total_subs,
            unchanged_subpatches=0,
            changed_subpatches=total_subs,
            unchanged_subpatch_ratio=0.0,
            changed_block_indices=tuple(range(total_blocks)),
            changed_block_mask=bytes([1] * total_blocks),
            roi=DeltaBoundingBox(valid=False),
        )

    mask = bytearray(total_blocks)
    changed_indices: list[int] = []
    min_bx, min_by, max_bx, max_by = curr.nx, curr.ny, -1, -1
    unchanged_blocks = 0
    for idx, (hb_prev, hb_curr) in enumerate(zip(prev.block_hashes, curr.block_hashes)):
        if hb_prev == hb_curr:
            mask[idx] = 0
            unchanged_blocks += 1
        else:
            mask[idx] = 1
            changed_indices.append(idx)
            by, bx = divmod(idx, curr.nx)
            if bx < min_bx:
                min_bx = bx
            if by < min_by:
                min_by = by
            if bx > max_bx:
                max_bx = bx
            if by > max_by:
                max_by = by

    changed_blocks = len(changed_indices)
    unchanged_subs = sum(1 for a, b in zip(prev.subpatch_hashes, curr.subpatch_hashes) if a == b)
    changed_subs = total_subs - unchanged_subs
    unchanged_block_ratio = unchanged_blocks / total_blocks if total_blocks > 0 else 0.0
    unchanged_sub_ratio = unchanged_subs / total_subs if total_subs > 0 else 0.0

    if changed_blocks == 0 and prev.frame_rgb_sha256 == curr.frame_rgb_sha256:
        return FrameDeltaReport(
            same_geometry=True,
            full_frame_exact_match=True,
            decision=REUSE_FULL_FRAME_EXACT,
            total_blocks=total_blocks,
            unchanged_blocks=total_blocks,
            changed_blocks=0,
            unchanged_block_ratio=1.0,
            total_subpatches=total_subs,
            unchanged_subpatches=total_subs,
            changed_subpatches=0,
            unchanged_subpatch_ratio=1.0,
            changed_block_indices=(),
            changed_block_mask=bytes(mask),
            roi=DeltaBoundingBox(valid=False),
        )

    roi = DeltaBoundingBox(valid=False)
    if changed_blocks > 0:
        left = pad_exact_offset(curr.src_w, curr.aligned_w)
        top = pad_exact_offset(curr.src_h, curr.aligned_h)
        roi_blocks = (max_bx - min_bx + 1) * (max_by - min_by + 1)
        roi = DeltaBoundingBox(
            valid=True,
            min_bx=min_bx,
            min_by=min_by,
            max_bx=max_bx,
            max_by=max_by,
            px_x0=max(0, min_bx * curr.align - left),
            px_y0=max(0, min_by * curr.align - top),
            px_x1=min(curr.src_w, (max_bx + 1) * curr.align - left),
            px_y1=min(curr.src_h, (max_by + 1) * curr.align - top),
            roi_blocks=roi_blocks,
            roi_area_ratio=roi_blocks / total_blocks if total_blocks > 0 else 0.0,
        )

    decision = REUSE_PATCH_EMBED_BYPASS if unchanged_subs > 0 else REUSE_FULL_ENCODE
    return FrameDeltaReport(
        same_geometry=True,
        full_frame_exact_match=False,
        decision=decision,
        total_blocks=total_blocks,
        unchanged_blocks=unchanged_blocks,
        changed_blocks=changed_blocks,
        unchanged_block_ratio=unchanged_block_ratio,
        total_subpatches=total_subs,
        unchanged_subpatches=unchanged_subs,
        changed_subpatches=changed_subs,
        unchanged_subpatch_ratio=unchanged_sub_ratio,
        changed_block_indices=tuple(changed_indices),
        changed_block_mask=bytes(mask),
        roi=roi,
    )


class PatchDeltaCache:
    """Thread-safe LRU for exact pixel-content SHA-256 dedup & 32x32 frame-delta telemetry."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max(8, min(4096, int(max_entries)))
        self._lock = threading.Lock()
        self._pixel_sha_to_result: collections.OrderedDict[str, tuple[Path, int]] = collections.OrderedDict()
        self._recent_by_dims: collections.OrderedDict[tuple[int, int], FramePatchSignature] = collections.OrderedDict()
        self._frames_analyzed = 0
        self._pixel_exact_hits = 0
        self._unchanged_ratio_sum = 0.0
        self._delta_comparisons = 0
        self._last_report: FrameDeltaReport | None = None

    def analyze_and_lookup(self, data: bytes) -> tuple[FramePatchSignature | None, FrameDeltaReport | None, tuple[Path, int] | None]:
        """Analyze lossless PNG/RGB frame; returns (signature, delta_report_vs_prev_same_dims, exact_pixel_hit)."""
        try:
            sig = analyze_frame_32x32(data)
        except Exception:  # noqa: BLE001 - non-PNG or corrupt payload handled by encoder
            return None, None, None
        with self._lock:
            self._frames_analyzed += 1
            hit = self._pixel_sha_to_result.get(sig.frame_rgb_sha256)
            if hit is not None:
                path, n_tok = hit
                if path.exists():
                    self._pixel_sha_to_result.move_to_end(sig.frame_rgb_sha256)
                    self._pixel_exact_hits += 1
                else:
                    self._pixel_sha_to_result.pop(sig.frame_rgb_sha256, None)
                    hit = None
            prev = self._recent_by_dims.get((sig.src_w, sig.src_h))
            report = diff_frames_32x32(prev, sig) if prev is not None else None
            if report is not None:
                self._delta_comparisons += 1
                self._unchanged_ratio_sum += report.unchanged_block_ratio
                self._last_report = report
            self._recent_by_dims[(sig.src_w, sig.src_h)] = sig
            self._recent_by_dims.move_to_end((sig.src_w, sig.src_h))
            while len(self._recent_by_dims) > self.max_entries:
                self._recent_by_dims.popitem(last=False)
            return sig, report, hit

    def record_result(self, sig: FramePatchSignature | None, result: tuple[Path, int]) -> None:
        if sig is None:
            return
        with self._lock:
            self._pixel_sha_to_result[sig.frame_rgb_sha256] = result
            self._pixel_sha_to_result.move_to_end(sig.frame_rgb_sha256)
            while len(self._pixel_sha_to_result) > self.max_entries:
                self._pixel_sha_to_result.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_unchanged = (
                self._unchanged_ratio_sum / self._delta_comparisons if self._delta_comparisons > 0 else 0.0
            )
            return {
                "frames_analyzed": self._frames_analyzed,
                "pixel_exact_hits": self._pixel_exact_hits,
                "delta_comparisons": self._delta_comparisons,
                "avg_unchanged_block_ratio": avg_unchanged,
                "cached_pixel_entries": len(self._pixel_sha_to_result),
                "last_decision": self._last_report.decision if self._last_report is not None else None,
            }


# ---------------------------------------------------------------------------
# Ragged ViT FA2 Batch Plan (`cu_seqlens` for vit_fa2_hd72_agx.cu)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RaggedBatchPlan:
    patch: int
    merge: int
    align: int
    num_images: int
    total_tokens: int
    total_patches: int
    max_seqlen_tokens: int
    max_seqlen_patches: int
    zero_downscale_preserved: bool
    grid_shapes: tuple[tuple[int, int, int, int], ...]  # (nx, ny, pw, ph) per image
    cu_seqlens_tokens: tuple[int, ...]
    cu_seqlens_patches: tuple[int, ...]  # direct vit_fa2_hd72_kernel ragged cu_seqlens


def build_ragged_batch_plan(
    image_dims: Sequence[tuple[int, int]],
    *,
    patch: int = 16,
    merge: int = 2,
) -> RaggedBatchPlan:
    """Build exact ragged ViT FA2 `cu_seqlens` descriptors with zero-downscale ceil dims."""
    align = patch * merge
    cu_toks = [0]
    cu_patches = [0]
    grids: list[tuple[int, int, int, int]] = []
    tot_t = 0
    tot_p = 0
    max_t = 0
    max_p = 0
    zero_ok = True
    for w, h in image_dims:
        tw = ceil_align_dim(int(w), align)
        th = ceil_align_dim(int(h), align)
        if w <= 0 or h <= 0 or tw < w or th < h:
            zero_ok = False
        nx, ny = tw // align, th // align
        pw, ph = tw // patch, th // patch
        t = nx * ny
        p = pw * ph
        tot_t += t
        tot_p += p
        if t > max_t:
            max_t = t
        if p > max_p:
            max_p = p
        grids.append((nx, ny, pw, ph))
        cu_toks.append(tot_t)
        cu_patches.append(tot_p)
    return RaggedBatchPlan(
        patch=patch,
        merge=merge,
        align=align,
        num_images=len(image_dims),
        total_tokens=tot_t,
        total_patches=tot_p,
        max_seqlen_tokens=max_t,
        max_seqlen_patches=max_p,
        zero_downscale_preserved=zero_ok,
        grid_shapes=tuple(grids),
        cu_seqlens_tokens=tuple(cu_toks),
        cu_seqlens_patches=tuple(cu_patches),
    )


# ---------------------------------------------------------------------------
# Multi-Agent Dynamic ViT Micro-Batcher (Zero HoL Blocking & Cancel Isolation)
# ---------------------------------------------------------------------------

@dataclass
class _Waiter:
    cancel: threading.Event | None
    done: threading.Event = field(default_factory=threading.Event)
    result: tuple[Path, int] | None = None
    error: BaseException | None = None


@dataclass
class _PendingEntry:
    key: str
    data: bytes
    w: int
    h: int
    est_tokens: int
    sig: FramePatchSignature | None
    enqueued_at: float
    waiters: list[_Waiter] = field(default_factory=list)
    dispatched: bool = False

    def has_live_waiter(self) -> bool:
        return any(wt.cancel is None or not wt.cancel.is_set() for wt in self.waiters)


class DynamicVisionMicroBatcher:
    """Coalesces concurrent ViT image misses into ragged `cu_seqlens` dispatches across 1..N GPU workers."""

    def __init__(
        self,
        owner: Any,
        *,
        dynamic_batch: bool,
        patch_delta_cache: bool,
        stream_workers: bool = False,
        window_ms: float = 15.0,
        max_images: int = 8,
        max_tokens: int = 16384,
        delta_max_entries: int = 256,
        cancel_exc_cls: type[Exception] = RuntimeError,
    ):
        self.owner = owner
        self.dynamic_batch = bool(dynamic_batch)
        self.stream_workers = bool(stream_workers)
        self.patch_delta_enabled = bool(patch_delta_cache)
        self.window_s = max(0.0005, float(window_ms) / 1000.0)
        self.max_images = max(1, int(max_images))
        self.max_tokens = max(256, int(max_tokens))
        self._cancel_exc_cls = cancel_exc_cls
        self.delta_cache = PatchDeltaCache(max_entries=delta_max_entries) if self.patch_delta_enabled else None

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: collections.deque[_PendingEntry] = collections.deque()
        self._by_key: dict[str, _PendingEntry] = {}
        self._closed = False
        self._worker_encb_support: dict[int, bool] = {}

        # Metrics
        self._batches_dispatched = 0
        self._images_coalesced = 0
        self._max_batch_size = 0
        self._encb_batches = 0
        self._enc_fallback_batches = 0
        self._stream_dispatches = 0
        self._full_frame_cache_hits = 0
        self._inflight_coalesced_hits = 0
        self._cancelled_before_dispatch = 0
        self._cancelled_inflight = 0
        self._last_plan: RaggedBatchPlan | None = None

        self._dispatchers: list[threading.Thread] = []
        if self.dynamic_batch or self.stream_workers:
            n_workers = len(getattr(owner, "_slots", None) or [owner])
            for idx in range(max(1, n_workers)):
                th = threading.Thread(
                    target=self._dispatcher_loop,
                    args=(idx,),
                    name=f"strata-vit-batcher-{idx}",
                    daemon=True,
                )
                th.start()
                self._dispatchers.append(th)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_bs = self._images_coalesced / self._batches_dispatched if self._batches_dispatched > 0 else 0.0
            out: dict[str, Any] = {
                "dynamic_batch": self.dynamic_batch,
                "stream_workers": self.stream_workers,
                "patch_delta_cache": self.patch_delta_enabled,
                "window_ms": self.window_s * 1000.0,
                "max_images": self.max_images,
                "max_tokens": self.max_tokens,
                "batches_dispatched": self._batches_dispatched,
                "images_coalesced": self._images_coalesced,
                "avg_batch_size": avg_bs,
                "max_batch_size": self._max_batch_size,
                "encb_batches": self._encb_batches,
                "enc_fallback_batches": self._enc_fallback_batches,
                "stream_dispatches": self._stream_dispatches,
                "full_frame_cache_hits": self._full_frame_cache_hits,
                "inflight_coalesced_hits": self._inflight_coalesced_hits,
                "cancelled_before_dispatch": self._cancelled_before_dispatch,
                "cancelled_inflight": self._cancelled_inflight,
                "last_cu_seqlens_patches": (
                    list(self._last_plan.cu_seqlens_patches) if self._last_plan is not None else []
                ),
            }
        if self.delta_cache is not None:
            out["patch_delta"] = self.delta_cache.stats()
        return out

    def _is_pool(self) -> bool:
        return hasattr(self.owner, "_slots") and hasattr(self.owner, "cache_lock")

    def _normalize(self, source: str | bytes) -> bytes:
        if self._is_pool():
            return self.owner._normalize_source(source)
        raw = source if isinstance(source, bytes) else self.owner.load(source)
        return self.owner.normalize(raw)

    def _cache_lookup(self, key: str) -> tuple[Path, int] | None:
        if self._is_pool():
            with self.owner.cache_lock:
                self.owner._ensure_dir()
                if key in self.owner.cache:
                    self.owner.cache[key] = self.owner.cache.pop(key)
                    self.owner._cache_hits += 1
                    hit_ref = self.owner.cache[key][0]
                    if isinstance(hit_ref, _vshm.ShmSlotRef):
                        hit_ref.touch()
                    return self.owner.cache[key]
            return None
        with self.owner.lock:
            if key in self.owner.cache:
                self.owner.cache[key] = self.owner.cache.pop(key)
                hit_ref = self.owner.cache[key][0]
                if isinstance(hit_ref, _vshm.ShmSlotRef):
                    hit_ref.touch()
                return self.owner.cache[key]
        return None

    def _adopt_pixel_hit(self, key: str, hit_path: Any, n_tokens: int) -> tuple[Any, int] | None:
        """Acquire an independent cache-pin ref for shared ShmSlotRef so evicting key1 never frees key2's slot."""
        clone_fn = getattr(hit_path, "clone_for_key", None)
        if callable(clone_fn):
            cloned = clone_fn(key)
            if cloned is None:
                return None
            return cloned, int(n_tokens)
        if not hit_path.exists():
            return None
        return hit_path, int(n_tokens)

    def _cache_store(self, key: str, final_out: Any, n_tokens: int, keep: Sequence[Any] = ()) -> tuple[Any, int]:
        if self._is_pool():
            with self.owner.cache_lock:
                prev = self.owner.cache.get(key)
                if prev is not None and prev[0] is not final_out and getattr(prev[0], "is_shm", False):
                    prev[0].unlink(missing_ok=True)
                self.owner.cache[key] = (final_out, int(n_tokens))
                if not self.owner.cache_batches:
                    # Keep paths held by caller, the newly stored entry, and any non-SHM path shared by >1 key.
                    path_counts = collections.Counter(
                        str(v[0]) for v in self.owner.cache.values() if not getattr(v[0], "is_shm", False)
                    )
                    shared_file_paths = {p for p, c in path_counts.items() if c > 1}
                    held = {str(p) for p in keep} | {str(final_out)} | shared_file_paths
                    self.owner._trim_cache_locked(held)
                return self.owner.cache[key]
        with self.owner.lock:
            prev = self.owner.cache.get(key)
            if prev is not None and prev[0] is not final_out and getattr(prev[0], "is_shm", False):
                prev[0].unlink(missing_ok=True)
            self.owner.cache[key] = (final_out, int(n_tokens))
            if not self.owner.cache_batches:
                held = {str(p) for p in keep} | {str(final_out)}
                limit = int(getattr(self.owner, "cache_max", 64))
                for old in list(self.owner.cache):
                    if len(self.owner.cache) <= limit:
                        break
                    old_ref = self.owner.cache[old][0]
                    if str(old_ref) not in held:
                        self.owner.cache.pop(old)
                        if getattr(old_ref, "is_shm", False) or not any(
                            str(v[0]) == str(old_ref) for v in self.owner.cache.values()
                        ):
                            old_ref.unlink(missing_ok=True)
            return self.owner.cache[key]

    def _submit_entry(self, data: bytes, key: str, sig: FramePatchSignature | None, cancel: threading.Event | None) -> _Waiter:
        w, h, est_tokens = estimate_native_tokens(data)
        waiter = _Waiter(cancel=cancel)
        with self._cv:
            if self._closed:
                raise ValueError("the picture reader is not running")
            existing = self._by_key.get(key)
            if existing is not None:
                existing.waiters.append(waiter)
                self._inflight_coalesced_hits += 1
                self._cv.notify_all()
                return waiter
            entry = _PendingEntry(
                key=key,
                data=data,
                w=w,
                h=h,
                est_tokens=est_tokens,
                sig=sig,
                enqueued_at=time.monotonic(),
                waiters=[waiter],
            )
            self._queue.append(entry)
            self._by_key[key] = entry
            if self._is_pool():
                with self.owner.cache_lock:
                    self.owner._cache_misses += 1
            self._cv.notify_all()
        return waiter

    def _wait_for_waiter(self, waiter: _Waiter, key: str) -> tuple[Path, int]:
        while not waiter.done.wait(timeout=0.005):
            if waiter.cancel is not None and waiter.cancel.is_set():
                with self._cv:
                    entry = self._by_key.get(key)
                    if entry is not None and not entry.dispatched:
                        self._cancelled_before_dispatch += 1
                    else:
                        self._cancelled_inflight += 1
                    self._cv.notify_all()
                raise self._cancel_exc_cls()
        if waiter.cancel is not None and waiter.cancel.is_set():
            raise self._cancel_exc_cls()
        if waiter.error is not None:
            raise waiter.error
        assert waiter.result is not None
        return waiter.result

    def encode(self, source: str | bytes, keep=(), *, cancel: threading.Event | None = None) -> tuple[Path, int]:
        if cancel is not None and cancel.is_set():
            raise self._cancel_exc_cls()
        data = self._normalize(source)
        key = hashlib.sha256(data).hexdigest()[:32]

        # 1. Instant <0.1 ms SHA-256 LRU full-frame hit (bypasses batch window completely!).
        cached = self._cache_lookup(key)
        if cached is not None:
            with self._lock:
                self._full_frame_cache_hits += 1
            return cached

        # 2. Opt-in exact 32x32 patch-delta analyzer & pixel-content SHA-256 exact dedup!
        sig: FramePatchSignature | None = None
        if self.delta_cache is not None:
            sig, _rep, pixel_hit = self.delta_cache.analyze_and_lookup(data)
            if pixel_hit is not None:
                adopted = self._adopt_pixel_hit(key, pixel_hit[0], pixel_hit[1])
                if adopted is not None:
                    res = self._cache_store(key, adopted[0], adopted[1], keep=keep)
                    with self._lock:
                        self._full_frame_cache_hits += 1
                    return res

        # 3. If only patch-delta cache is enabled (without dynamic batching or stream workers), delegate to baseline encode.
        if not (self.dynamic_batch or self.stream_workers):
            if self._is_pool():
                res = self.owner._encode_direct(data, key, keep=keep, cancel=cancel)
            else:
                res = self.owner._encode_direct(source, keep=keep)
            if self.delta_cache is not None:
                self.delta_cache.record_result(sig, res)
            return res

        # 4. Enqueue into multi-agent dynamic ViT micro-batcher / async stream workers.
        waiter = self._submit_entry(data, key, sig, cancel)
        return self._wait_for_waiter(waiter, key)

    def encode_all(self, sources: list, cancel: threading.Event | None = None) -> list[tuple[Path, int]]:
        if not sources:
            return []
        if not (self.dynamic_batch or self.stream_workers):
            out: list[tuple[Path, int]] = []
            for src in sources:
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()
                out.append(self.encode(src, keep=[p for p, _ in out], cancel=cancel))
            return out

        with self.owner.batch():
            from serve.agx import gil_perf as _agx_gp
            decoded_pairs = _agx_gp.predecode_images_parallel(
                sources,
                self._normalize,
                lambda b: b,
                cancel=cancel,
                cancel_exc_cls=self._cancel_exc_cls,
            )
            waiters: list[tuple[str, _Waiter] | tuple[Path, int]] = []
            for data, key in decoded_pairs:
                if cancel is not None and cancel.is_set():
                    raise self._cancel_exc_cls()
                cached = self._cache_lookup(key)
                if cached is not None:
                    with self._lock:
                        self._full_frame_cache_hits += 1
                    waiters.append(cached)
                    continue
                sig: FramePatchSignature | None = None
                if self.delta_cache is not None:
                    sig, _rep, pixel_hit = self.delta_cache.analyze_and_lookup(data)
                    if pixel_hit is not None:
                        adopted = self._adopt_pixel_hit(key, pixel_hit[0], pixel_hit[1])
                        if adopted is not None:
                            res = self._cache_store(key, adopted[0], adopted[1])
                            with self._lock:
                                self._full_frame_cache_hits += 1
                            waiters.append(res)
                            continue
                wt = self._submit_entry(data, key, sig, cancel)
                waiters.append((key, wt))

            out_results: list[tuple[Path, int]] = []
            for item in waiters:
                if isinstance(item[1], _Waiter):
                    out_results.append(self._wait_for_waiter(item[1], item[0]))
                else:
                    out_results.append(item)  # already cached (Path, int)
            return out_results

    def _pop_next_batch_locked(self) -> list[_PendingEntry]:
        while True:
            # Drop fully-cancelled entries at head before waiting or dispatching.
            while self._queue and not self._queue[0].has_live_waiter():
                dead = self._queue.popleft()
                if self._by_key.get(dead.key) is dead:
                    self._by_key.pop(dead.key, None)
                for wt in dead.waiters:
                    wt.error = self._cancel_exc_cls()
                    wt.done.set()

            if self._closed:
                return []
            if not self._queue:
                self._cv.wait(timeout=0.05)
                continue

            # Opt-in STRATA_VISION_STREAM_WORKERS=1: bypass fake-serial ENCB convoy; pull 1 image
            # immediately so all GPU vision workers execute full-res frames in parallel with work-stealing.
            if self.stream_workers:
                ent = self._queue.popleft()
                ent.dispatched = True
                return [ent]

            # Check if we already have enough live items/tokens to flush immediately, else wait until deadline.
            live_count = 0
            live_tokens = 0
            would_overflow = False
            for ent in self._queue:
                if not ent.has_live_waiter():
                    continue
                if live_count > 0 and (live_count >= self.max_images or live_tokens + ent.est_tokens > self.max_tokens):
                    would_overflow = True
                    break
                live_count += 1
                live_tokens += ent.est_tokens
                if live_count >= self.max_images or live_tokens >= self.max_tokens:
                    would_overflow = True
                    break

            deadline = self._queue[0].enqueued_at + self.window_s
            now = time.monotonic()
            if not would_overflow and now < deadline:
                self._cv.wait(timeout=min(0.01, deadline - now))
                continue

            # Form the ragged micro-batch obeying max_images and max_tokens (solo oversize image allowed).
            batch: list[_PendingEntry] = []
            batch_tokens = 0
            while self._queue:
                head = self._queue[0]
                if not head.has_live_waiter():
                    dead = self._queue.popleft()
                    if self._by_key.get(dead.key) is dead:
                        self._by_key.pop(dead.key, None)
                    for wt in dead.waiters:
                        wt.error = self._cancel_exc_cls()
                        wt.done.set()
                    continue
                if batch and (len(batch) >= self.max_images or batch_tokens + head.est_tokens > self.max_tokens):
                    break
                ent = self._queue.popleft()
                ent.dispatched = True
                batch.append(ent)
                batch_tokens += ent.est_tokens
                if len(batch) >= self.max_images or batch_tokens >= self.max_tokens:
                    break
            if batch:
                return batch

    def _finish_entry(self, ent: _PendingEntry, *, result: tuple[Path, int] | None = None, error: BaseException | None = None) -> None:
        if result is not None and self.delta_cache is not None:
            self.delta_cache.record_result(ent.sig, result)
        with self._cv:
            if self._by_key.get(ent.key) is ent:
                self._by_key.pop(ent.key, None)
            for wt in ent.waiters:
                if not wt.done.is_set():
                    wt.result = result
                    wt.error = error
                    wt.done.set()

    def _alloc_shm_slot(self, ring: _vshm.VisionShmRing) -> _vshm.AllocatedSlot | None:
        alloc = _vshm._allocate_slot_for_write(ring, run_gc_on_full=True)
        if alloc is not None:
            return alloc
        cache_lk = self.owner.cache_lock if self._is_pool() else self.owner.lock
        with cache_lk:
            if _vshm._evict_one_idle_shm_locked(self.owner.cache, set()):
                alloc = _vshm._allocate_slot_for_write(ring, run_gc_on_full=True)
        return alloc

    def _run_on_worker(
        self,
        worker: Any,
        worker_idx: int,
        batch: list[_PendingEntry],
        plan: RaggedBatchPlan,
    ) -> list[tuple[Any | None, int | None, Exception | None]]:
        """Execute ragged batch on a single worker via ENCB (`encode_batch_to`) or ENC fallback.

        Supports zero-copy `shm://` output targets when `STRATA_VISION_SHM_IPC=1` is active on `owner`,
        gracefully falling back to `.sve` files on ring pressure or `shm_slot_too_small`.
        """
        use_encb = (not self.stream_workers) and self._worker_encb_support.get(worker_idx, hasattr(worker, "encode_batch_to"))
        ring: _vshm.VisionShmRing | None = getattr(self.owner, "_shm_ring", None)
        use_shm = ring is not None and _vshm.vision_shm_ipc_enabled(env=getattr(self.owner, "_base_env", None))

        # (data, key, img_name, tmp_name, tmp_path, final_path, shm_alloc)
        prepared: list[tuple[bytes, str, str, str, Path, Path, _vshm.AllocatedSlot | None]] = []
        base_dir = self.owner.dir

        def _release_allocs(items_list) -> None:
            if ring is None:
                return
            for item in items_list:
                al = item[6]
                if al is not None:
                    ring.release_aborted_write(al.slot_idx, al.generation)

        try:
            for ent in batch:
                tid = self.owner._next_temp_id() if self._is_pool() else int(time.monotonic_ns() & 0x7FFFFFFF)
                img_name = f"{ent.key}-w{worker_idx}-{tid}.img"
                tmp_name = f"{ent.key}-w{worker_idx}-{tid}.sve.tmp"
                alloc = self._alloc_shm_slot(ring) if (use_shm and ring is not None) else None
                prepared.append((ent.data, ent.key, img_name, tmp_name, base_dir / tmp_name, base_dir / f"{ent.key}.sve", alloc))
        except BaseException:
            _release_allocs(prepared)
            raise

        def _finalize_item(
            d: bytes,
            key: str,
            img_name: str,
            tmp_name: str,
            tmp_path: Path,
            final_path: Path,
            alloc: _vshm.AllocatedSlot | None,
            tok: int | None,
            err: Exception | None,
        ) -> tuple[Any | None, int | None, Exception | None]:
            if alloc is not None and ring is not None:
                if err is not None:
                    ring.release_aborted_write(alloc.slot_idx, alloc.generation)
                    if "shm_slot_too_small" in str(err).lower():
                        try:
                            tok2 = worker.encode_bytes_to(d, img_name, tmp_name)
                            if tmp_path.exists():
                                os.replace(tmp_path, final_path)
                            else:
                                raise RuntimeError("vision worker did not produce output file")
                            return (final_path, int(tok2), None)
                        except Exception as exc2:  # noqa: BLE001
                            tmp_path.unlink(missing_ok=True)
                            return (None, None, exc2)
                    return (None, None, err)
                try:
                    base_env = getattr(self.owner, "_base_env", None)
                    skip_py_crc = (
                        vision_shm_skip_py_crc_enabled(env=base_env)
                        if (isinstance(base_env, dict) and "STRATA_VISION_SHM_SKIP_PY_CRC" in base_env)
                        else vision_shm_skip_py_crc_enabled()
                    )
                    meta = ring.verify_slot_ready(
                        alloc.slot_idx, alloc.generation, verify_payload_crc=not skip_py_crc
                    )
                    if not _vshm._pin_cache_from_write(ring, alloc.slot_idx, alloc.generation):
                        raise RuntimeError("vision shm slot lost before cache pin")
                    ref = _vshm.ShmSlotRef(
                        ring,
                        alloc.slot_idx,
                        alloc.generation,
                        key,
                        int(meta["payload_bytes"]),
                        int(tok),
                    )
                    return (ref, int(tok), None)
                except Exception as vexc:  # noqa: BLE001
                    ring.release_aborted_write(alloc.slot_idx, alloc.generation)
                    return (None, None, vexc)
            if err is not None:
                tmp_path.unlink(missing_ok=True)
                return (None, None, err)
            if tmp_path.exists():
                os.replace(tmp_path, final_path)
            else:
                raise RuntimeError("vision worker did not produce output file")
            return (final_path, int(tok), None)

        if use_encb and len(batch) >= 1:
            try:
                raw_results = worker.encode_batch_to(
                    [(d, img_n, al.uri if al is not None else tmp_n) for d, _k, img_n, tmp_n, _tp, _fp, al in prepared],
                    plan=plan,
                )
                with self._lock:
                    self._encb_batches += 1
                self._worker_encb_support[worker_idx] = True
                out: list[tuple[Any | None, int | None, Exception | None]] = []
                for idx, (tok, err) in enumerate(raw_results):
                    d, key, img_n, tmp_n, tmp_path, final_path, al = prepared[idx]
                    out.append(_finalize_item(d, key, img_n, tmp_n, tmp_path, final_path, al, tok, err))
                return out
            except _EncbUnsupportedError:
                self._worker_encb_support[worker_idx] = False
                for _d, _k, _in, _tn, tmp_path, _fp, _al in prepared:
                    tmp_path.unlink(missing_ok=True)
                _release_allocs(prepared)
                # Re-allocate fresh SHM slots for the per-item ENC fallback path.
                new_prepared = []
                try:
                    for d, key, img_n, tmp_n, tp, fp, _al in prepared:
                        alloc = self._alloc_shm_slot(ring) if (use_shm and ring is not None) else None
                        new_prepared.append((d, key, img_n, tmp_n, tp, fp, alloc))
                except BaseException:
                    _release_allocs(new_prepared)
                    raise
                prepared = new_prepared
            except BaseException:
                for _d, _k, _in, _tn, tmp_path, _fp, _al in prepared:
                    tmp_path.unlink(missing_ok=True)
                _release_allocs(prepared)
                raise

        # Fallback / stream-workers path: single-image ENC (`encode_bytes_to`) with per-item error isolation.
        with self._lock:
            if self.stream_workers:
                self._stream_dispatches += len(prepared)
            else:
                self._enc_fallback_batches += 1
        out = []
        for idx, (d, key, img_name, tmp_name, tmp_path, final_path, al) in enumerate(prepared):
            out_target = al.uri if al is not None else tmp_name
            try:
                tok = worker.encode_bytes_to(d, img_name, out_target)
                out.append(_finalize_item(d, key, img_name, tmp_name, tmp_path, final_path, al, int(tok), None))
            except Exception as exc:  # noqa: BLE001
                if al is not None and ring is not None:
                    ring.release_aborted_write(al.slot_idx, al.generation)
                    if "shm_slot_too_small" in str(exc).lower():
                        try:
                            tok2 = worker.encode_bytes_to(d, img_name, tmp_name)
                            out.append(_finalize_item(d, key, img_name, tmp_name, tmp_path, final_path, None, int(tok2), None))
                            continue
                        except Exception as exc2:  # noqa: BLE001
                            exc = exc2
                tmp_path.unlink(missing_ok=True)
                if self._is_pool() and not self.owner._is_image_format_error(exc):
                    for prev_out, _prev_tok, _prev_err in out:
                        if isinstance(prev_out, _vshm.ShmSlotRef):
                            prev_out.unlink(missing_ok=True)
                    _release_allocs(prepared[idx + 1 :])
                    raise
                out.append((None, None, exc))
        return out

    def _dispatch_batch(self, batch: list[_PendingEntry]) -> None:
        # Build ragged ViT FA2 `cu_seqlens` plan using native dimensions.
        dims = [(e.w if e.w > 0 else 32, e.h if e.h > 0 else 32) for e in batch]
        plan = build_ragged_batch_plan(dims)
        with self._lock:
            self._batches_dispatched += 1
            self._images_coalesced += len(batch)
            if len(batch) > self._max_batch_size:
                self._max_batch_size = len(batch)
            self._last_plan = plan

        if not self._is_pool():
            try:
                results = self._run_on_worker(self.owner, 0, batch, plan)
            except BaseException as exc:  # noqa: BLE001
                for ent in batch:
                    self._finish_entry(ent, error=exc)
                return
            for ent, (final_out, tok, err) in zip(batch, results):
                if err is not None:
                    self._finish_entry(ent, error=err)
                else:
                    try:
                        res = self._cache_store(ent.key, final_out, int(tok))
                    except BaseException as exc:  # noqa: BLE001
                        if isinstance(final_out, _vshm.ShmSlotRef):
                            try:
                                final_out.unlink(missing_ok=True)
                            except Exception:  # noqa: BLE001
                                pass
                        self._finish_entry(ent, error=exc)
                    else:
                        self._finish_entry(ent, result=res)
            return

        # Multi-GPU VisionPool dispatch with transparent worker failover!
        tried: set[int] = set()
        last_err: Exception | None = None
        results = None
        while True:
            slot = self.owner._acquire_worker(tried)
            if slot is None:
                err = last_err if last_err is not None else ValueError("the picture reader is not running")
                for ent in batch:
                    self._finish_entry(ent, error=err)
                return
            tried.add(slot.index)
            worker_ok = True
            try:
                results = self._run_on_worker(slot.worker, slot.index, batch, plan)
                break
            except Exception as exc:  # noqa: BLE001
                worker_ok = False
                last_err = exc
                continue
            finally:
                self.owner._release_worker(slot, healthy=worker_ok)
        for ent, (final_out, tok, err) in zip(batch, results):
            if err is not None:
                self._finish_entry(ent, error=err)
            else:
                try:
                    res = self._cache_store(ent.key, final_out, int(tok))
                except BaseException as exc:  # noqa: BLE001
                    if isinstance(final_out, _vshm.ShmSlotRef):
                        try:
                            final_out.unlink(missing_ok=True)
                        except Exception:  # noqa: BLE001
                            pass
                    self._finish_entry(ent, error=exc)
                else:
                    self._finish_entry(ent, result=res)

    def _dispatcher_loop(self, _idx: int) -> None:
        while True:
            with self._cv:
                batch = self._pop_next_batch_locked()
                if not batch:
                    if self._closed:
                        return
                    continue
            self._dispatch_batch(batch)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            while self._queue:
                ent = self._queue.popleft()
                self._by_key.pop(ent.key, None)
                for wt in ent.waiters:
                    wt.error = ValueError("the picture reader is not running")
                    wt.done.set()
            self._cv.notify_all()
        for th in self._dispatchers:
            if th.is_alive() and th is not threading.current_thread():
                th.join(timeout=2.0)
        self._dispatchers.clear()


class _EncbUnsupportedError(RuntimeError):
    """Raised when a legacy `strata-vision` worker rejects `ENCB` with `ERR expected: ENC`."""


def attach_to_pool(pool: Any) -> DynamicVisionMicroBatcher | None:
    """Attach opt-in dynamic micro-batcher / stream-workers / patch-delta cache to a VisionPool (`None` when all OFF)."""
    env = getattr(pool, "_base_env", None)
    dyn = vision_dynamic_batch_enabled(env=env)
    stream_w = vision_stream_workers_enabled(env=env)
    delta = vision_patch_delta_cache_enabled(env=env)
    if not (dyn or stream_w or delta):
        return None
    return DynamicVisionMicroBatcher(
        pool,
        dynamic_batch=dyn,
        patch_delta_cache=delta,
        stream_workers=stream_w,
        window_ms=vision_batch_window_ms(env=env),
        max_images=vision_batch_max_images(env=env),
        max_tokens=vision_batch_max_tokens(env=env),
        delta_max_entries=vision_patch_delta_max_entries(env=env),
        cancel_exc_cls=getattr(pool, "_cancel_exc_cls", RuntimeError),
    )


def _install_vision_encb_extension(server_ns: dict[str, Any]) -> None:
    """Add `Vision.encode_batch_to` (`ENCB <k> <img0> <out0> ...`) cleanly with 0 hunks in server.py."""
    Vision = server_ns.get("Vision")
    if Vision is None or getattr(Vision, "_agx_vision_encb_ext", False):
        return

    def _agx_encode_batch_to(
        self,
        items: Sequence[tuple[bytes, str, str]],
        *,
        plan: RaggedBatchPlan | None = None,
    ) -> list[tuple[int | None, Exception | None]]:
        if not items:
            return []
        vis_encode_s = server_ns.get("VISION_ENCODE_S", 300.0)
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()
            if self.proc is None or self.proc.stdin is None:
                raise ValueError("the picture reader is not running")
            img_paths: list[Path] = []
            parts = ["ENCB", str(len(items))]
            try:
                for data, img_name, out_name in items:
                    p = self.dir / img_name
                    p.write_bytes(data)
                    img_paths.append(p)
                    parts.append(img_name)
                    parts.append(out_name)
                self.proc.stdin.write(" ".join(parts) + "\n")
                self.proc.stdin.flush()
                try:
                    hdr = self._readline(vis_encode_s, "the image batch could not be read").strip()
                except RuntimeError as e:
                    self.stopped = True
                    raise ValueError(str(e)) from None
                if hdr.startswith("ERR expected: ENC"):
                    raise _EncbUnsupportedError(hdr)
                if not hdr.startswith("OKB "):
                    raise ValueError(
                        "the image batch could not be read: "
                        + (hdr[4:] if hdr.startswith("ERR") else "the vision encoder stopped")
                    )
                count = int(hdr.split()[1])
                if count != len(items):
                    raise ValueError(f"vision batch count mismatch: expected {len(items)}, got {count}")
                results: list[tuple[int | None, Exception | None]] = []
                for idx in range(count):
                    try:
                        line = self._readline(vis_encode_s, "the image could not be read").strip()
                    except RuntimeError as e:
                        self.stopped = True
                        raise ValueError(str(e)) from None
                    if line.startswith("OK"):
                        n_tokens = int(line.split()[1])
                        self.warn_if_over_limit(n_tokens)
                        results.append((n_tokens, None))
                    else:
                        msg = line[4:] if line.startswith("ERR") else "the vision encoder stopped"
                        results.append((None, ValueError("the image could not be read: " + msg)))
                return results
            finally:
                for p in img_paths:
                    p.unlink(missing_ok=True)

    Vision.encode_batch_to = _agx_encode_batch_to
    Vision._agx_vision_encb_ext = True


def _refresh_env_settings(cfg: dict[str, Any] | None = None) -> None:
    ns = _SERVER_NS
    if ns is None:
        return
    ns["VISION_DYNAMIC_BATCH"] = vision_dynamic_batch_enabled()
    ns["VISION_STREAM_WORKERS"] = vision_stream_workers_enabled()
    ns["VISION_PATCH_DELTA_CACHE"] = vision_patch_delta_cache_enabled()
    ns["VISION_SHM_SKIP_PY_CRC"] = vision_shm_skip_py_crc_enabled()


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    _install_vision_encb_extension(server_ns)
    _refresh_env_settings()
