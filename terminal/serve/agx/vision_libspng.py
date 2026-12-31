"""Strata-AGX Opt-In Fast PNG Decode (`STRATA_VISION_LIBSPNG=1`).

Provides:
  - Opt-in `STRATA_VISION_LIBSPNG=1` (strict `default=0`) C `libspng` (+ `libdeflate`) fast PNG
    decoder via `ctypes`, producing bit-identical 8-bit RGB8 output vs `stb_image` / Pillow.
  - Fail-closed automatic fallback to Pillow (`PIL.Image`) or pure-stdlib PNG decoder whenever
    `libspng` is not installed on the host, or for non-PNG / 16-bit / animated / exotic PNGs.
  - Zero-copy `< 5 us` PNG IHDR dimension/depth/color probe (`probe_png_ihdr`).
  - Bounded 12-worker parallel batch decode (`decode_png_batch_parallel`) for `12x1440p` Vision
    prep (C `libspng` / Pillow / zlib all release the Python GIL!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.util
import io
import os
import struct
import threading
from typing import Any, Sequence

_PIL_UNSET = object()
_PIL_CACHE: Any = _PIL_UNSET


def _get_pil():
    global _PIL_CACHE
    if _PIL_CACHE is _PIL_UNSET:
        try:
            from PIL import Image as _pil_mod
            _PIL_CACHE = _pil_mod
        except Exception:  # noqa: BLE001
            _PIL_CACHE = None
    return _PIL_CACHE


def __getattr__(name: str):
    if name == "_PILImage":
        return _get_pil()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# libspng C constants (spng.h ABI v0.7+)
SPNG_FMT_RGB8 = 4
SPNG_COLOR_TYPE_GRAYSCALE = 0
SPNG_COLOR_TYPE_TRUECOLOR = 2
SPNG_COLOR_TYPE_INDEXED = 3
SPNG_COLOR_TYPE_GRAYSCALE_ALPHA = 4
SPNG_COLOR_TYPE_TRUECOLOR_ALPHA = 6


class _SpngIhdr(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("bit_depth", ctypes.c_uint8),
        ("color_type", ctypes.c_uint8),
        ("compression_method", ctypes.c_uint8),
        ("filter_method", ctypes.c_uint8),
        ("interlace_method", ctypes.c_uint8),
    ]


_LIB_LOCK = threading.Lock()
_LIB_PROBED = False
_LIBSPNG: ctypes.CDLL | None = None
_LIB_PATH: str | None = None

_DECODE_POOL_LOCK = threading.Lock()
_DECODE_POOL: ThreadPoolExecutor | None = None
_SERVER_NS: dict[str, Any] = {}


def _env_lookup(name: str, env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> str | None:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None and isinstance(cfg_env, dict) and cfg_env.get(name) is not None:
        raw = str(cfg_env[name])
    return raw


def vision_libspng_enabled(env: dict[str, str] | None = None, cfg_env: dict[str, Any] | None = None) -> bool:
    """Opt-in (`default=0`): enable fast `libspng` PNG decoding + parallel Vision PNG decode fan-out."""
    raw = _env_lookup("STRATA_VISION_LIBSPNG", env=env, cfg_env=cfg_env)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def _configure_spng_lib(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    try:
        lib.spng_ctx_new.argtypes = [ctypes.c_int]
        lib.spng_ctx_new.restype = ctypes.c_void_p

        lib.spng_ctx_free.argtypes = [ctypes.c_void_p]
        lib.spng_ctx_free.restype = None

        lib.spng_set_png_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.spng_set_png_buffer.restype = ctypes.c_int

        lib.spng_get_ihdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SpngIhdr)]
        lib.spng_get_ihdr.restype = ctypes.c_int

        lib.spng_decoded_image_size.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
        lib.spng_decoded_image_size.restype = ctypes.c_int

        lib.spng_decode_image.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.spng_decode_image.restype = ctypes.c_int
        return lib
    except AttributeError:
        return None


def _load_libspng(*, force_reload: bool = False) -> ctypes.CDLL | None:
    global _LIB_PROBED, _LIBSPNG, _LIB_PATH
    with _LIB_LOCK:
        if _LIB_PROBED and not force_reload:
            return _LIBSPNG
        _LIB_PROBED = True
        _LIBSPNG = None
        _LIB_PATH = None
        candidates: list[str] = []
        explicit = os.environ.get("STRATA_LIBSPNG_PATH", "").strip()
        if explicit:
            candidates.append(explicit)
        try:
            found = ctypes.util.find_library("spng")
        except (KeyError, OSError):
            found = None
        if found:
            candidates.append(found)
        if os.name == "nt":
            candidates.extend(["spng.dll", "libspng.dll"])
        else:
            candidates.extend(["libspng.so.0", "libspng.so", "libspng.dylib"])
        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
            except OSError:
                continue
            configured = _configure_spng_lib(lib)
            if configured is not None:
                _LIBSPNG = configured
                _LIB_PATH = cand
                return _LIBSPNG
        return None


def libspng_available() -> bool:
    """Return True iff the native C `libspng` shared library loaded cleanly on this host."""
    return _load_libspng() is not None


def probe_png_ihdr(data: bytes | bytearray | memoryview) -> tuple[int, int, int, int, int] | None:
    """Zero-copy `< 5 us` PNG IHDR probe -> `(width, height, bit_depth, color_type, interlace)` or None."""
    if len(data) < 33:
        return None
    mv = memoryview(data)
    if bytes(mv[:8]) != PNG_MAGIC or bytes(mv[12:16]) != b"IHDR":
        return None
    clen = struct.unpack_from(">I", mv, 8)[0]
    if clen != 13:
        return None
    w, h, bit_depth, color_type, _comp, _filt, interlace = struct.unpack_from(">IIBBBBB", mv, 16)
    if w <= 0 or h <= 0:
        return None
    return int(w), int(h), int(bit_depth), int(color_type), int(interlace)


_MAX_PNG_SIDE = 32768
_MAX_PNG_PIXELS = 89_478_485


def _validate_png_dims(w: int, h: int) -> None:
    if w <= 0 or h <= 0 or w > _MAX_PNG_SIDE or h > _MAX_PNG_SIDE or (w * h) > _MAX_PNG_PIXELS:
        raise ValueError(f"PNG dimensions exceed decompression safety cap: {w}x{h}")


def _decode_with_libspng(data: bytes | bytearray | memoryview) -> tuple[int, int, bytes] | None:
    """Attempt fast C `libspng` 8-bit RGB/RGBA -> RGB8 decode; return None to fail closed to Pillow/stdlib."""
    lib = _load_libspng()
    if lib is None:
        return None
    ihdr_info = probe_png_ihdr(data)
    if ihdr_info is None:
        return None
    w, h, bit_depth, color_type, interlace = ihdr_info
    _validate_png_dims(w, h)
    # Restrict fast path to exact 8-bit non-interlaced RGB/RGBA (guaranteed 0-LSB memcmp==0 vs stb_image & Pillow).
    if bit_depth != 8 or interlace != 0 or color_type not in (SPNG_COLOR_TYPE_TRUECOLOR, SPNG_COLOR_TYPE_TRUECOLOR_ALPHA):
        return None

    raw_bytes = data if isinstance(data, bytes) else bytes(data)
    ctx = lib.spng_ctx_new(0)
    if not ctx:
        return None
    try:
        rc = lib.spng_set_png_buffer(ctx, raw_bytes, len(raw_bytes))
        if rc != 0:
            return None
        ihdr = _SpngIhdr()
        if lib.spng_get_ihdr(ctx, ctypes.byref(ihdr)) != 0:
            return None
        out_size = ctypes.c_size_t(0)
        if lib.spng_decoded_image_size(ctx, SPNG_FMT_RGB8, ctypes.byref(out_size)) != 0:
            return None
        nbytes = int(out_size.value)
        _validate_png_dims(int(ihdr.width), int(ihdr.height))
        expected = int(ihdr.width) * int(ihdr.height) * 3
        if nbytes != expected or nbytes <= 0:
            return None
        buf = (ctypes.c_ubyte * nbytes)()
        if lib.spng_decode_image(ctx, buf, nbytes, SPNG_FMT_RGB8, 0) != 0:
            return None
        return int(ihdr.width), int(ihdr.height), bytes(buf)
    finally:
        lib.spng_ctx_free(ctx)


def decode_png_rgb8(
    data: bytes | bytearray | memoryview,
    *,
    prefer_libspng: bool | None = None,
) -> tuple[int, int, bytes]:
    """Decode PNG (or image bytes) to native `(w, h, RGB8 bytes)` with ZERO resizing/downscaling.

    When `STRATA_VISION_LIBSPNG=1` (or `prefer_libspng=True`), tries C `libspng` first and
    fails closed cleanly to Pillow (`PIL.Image`) or pure-stdlib PNG decoding if `libspng` is
    absent or declines the PNG format.
    """
    ihdr_info = probe_png_ihdr(data)
    if ihdr_info is not None:
        _validate_png_dims(ihdr_info[0], ihdr_info[1])
    use_spng = vision_libspng_enabled() if prefer_libspng is None else bool(prefer_libspng)
    if use_spng:
        fast = _decode_with_libspng(data)
        if fast is not None:
            return fast
    pil = _get_pil()
    if pil is not None:
        raw_b = data if isinstance(data, bytes) else bytes(data)
        with pil.open(io.BytesIO(raw_b)) as im:
            w, h = im.size
            _validate_png_dims(int(w), int(h))
            im.load()
            if im.mode != "RGB":
                im = im.convert("RGB")
            rgb = im.tobytes()
            if len(rgb) != w * h * 3:
                raise ValueError("unexpected RGB buffer length")
            return int(w), int(h), rgb
    from serve.agx.vision_batch_delta import _decode_png_stdlib
    return _decode_png_stdlib(data if isinstance(data, bytes) else bytes(data))


def _get_decode_pool() -> ThreadPoolExecutor:
    global _DECODE_POOL
    pool = _DECODE_POOL
    if pool is not None:
        return pool
    with _DECODE_POOL_LOCK:
        if _DECODE_POOL is None:
            _DECODE_POOL = ThreadPoolExecutor(
                max_workers=min(12, max(2, os.cpu_count() or 4)),
                thread_name_prefix="strata-libspng",
            )
        return _DECODE_POOL


def decode_png_batch_parallel(
    items: Sequence[bytes | bytearray | memoryview],
    *,
    prefer_libspng: bool | None = None,
    max_workers: int = 12,
) -> list[tuple[int, int, bytes]]:
    """Decode up to 12 PNG images concurrently across CPU cores (0-LSB exact RGB8 order preserved)."""
    if not items:
        return []
    if len(items) == 1:
        return [decode_png_rgb8(items[0], prefer_libspng=prefer_libspng)]
    cap = max(1, int(max_workers))
    if cap == 1:
        return [decode_png_rgb8(raw, prefer_libspng=prefer_libspng) for raw in items]
    pool = _get_decode_pool()
    if cap >= len(items):
        futs = [pool.submit(decode_png_rgb8, raw, prefer_libspng=prefer_libspng) for raw in items]
        return [f.result() for f in futs]
    sem = threading.Semaphore(cap)

    def _run_capped(raw: bytes | bytearray | memoryview) -> tuple[int, int, bytes]:
        with sem:
            return decode_png_rgb8(raw, prefer_libspng=prefer_libspng)

    futs = [pool.submit(_run_capped, raw) for raw in items]
    return [f.result() for f in futs]


def _refresh_env_settings(cfg: dict | None = None) -> None:
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k in ("STRATA_VISION_LIBSPNG", "STRATA_LIBSPNG_PATH"):
            if k in cfg["env"] and cfg["env"][k] is not None:
                os.environ.setdefault(k, str(cfg["env"][k]))
    _SERVER_NS["VISION_LIBSPNG"] = vision_libspng_enabled()
    _SERVER_NS["VISION_LIBSPNG_AVAILABLE"] = libspng_available()


def install(server_ns: dict[str, Any]) -> None:
    global _SERVER_NS
    _SERVER_NS = server_ns
    _refresh_env_settings()
    server_ns["vision_libspng_enabled"] = vision_libspng_enabled
    server_ns["libspng_available"] = libspng_available
    server_ns["probe_png_ihdr"] = probe_png_ihdr
    server_ns["decode_png_rgb8"] = decode_png_rgb8
    server_ns["decode_png_batch_parallel"] = decode_png_batch_parallel
