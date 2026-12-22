"""AGX R7-6 zero-copy array('i') tokenization and binary/delta IPC helpers."""
from __future__ import annotations

import array
import os
import sys
import zlib


def _fast_prompt_prep_enabled() -> bool:
    return os.environ.get("STRATA_FAST_PROMPT_PREP", "0").strip() == "1"


def _bin_token_ipc_enabled() -> bool:
    return os.environ.get("STRATA_BIN_TOKEN_IPC", "0").strip() == "1"


def _to_i32_array(seq) -> array.array | None:
    """Return a 4-byte signed int32 array.array('i') for zero-copy memoryview prefix ops."""
    if seq is None or array.array("i").itemsize != 4:
        return None
    if isinstance(seq, array.array) and seq.typecode == "i":
        return seq
    try:
        return array.array("i", seq)
    except (OverflowError, TypeError, ValueError):
        return None


def _pack_ids_i32(ids) -> array.array | None:
    if sys.byteorder != "little" or array.array("i").itemsize != 4:
        return None
    if isinstance(ids, array.array) and ids.typecode == "i":
        return ids
    try:
        return array.array("i", ids)
    except (TypeError, OverflowError):
        return None


def _select_bin_ids(prompt, cancel):
    if isinstance(prompt, array.array) and prompt.typecode == "i":
        return prompt
    if not _bin_token_ipc_enabled():
        return prompt
    pre = getattr(cancel, "_strata_prompt_arr", None)
    if pre is not None and isinstance(pre, array.array) and pre.typecode == "i" and len(pre) == len(prompt):
        return pre
    return prompt


def _zero_copy_ids_enabled() -> bool:
    return (
        array.array("i").itemsize == 4
        and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or _bin_token_ipc_enabled())
    )


def _append_tokens(seq, *tails):
    if isinstance(seq, array.array) and seq.typecode == "i":
        out = array.array("i", seq)
        for tail in tails:
            if tail:
                out.extend(tail)
        return out
    out = list(seq)
    for tail in tails:
        if tail:
            out.extend(tail)
    return out


def _concat_i32_prefix(prefix, cut_n: int, suffix):
    if isinstance(prefix, array.array) and prefix.typecode == "i":
        out = prefix[:cut_n]
        if suffix:
            out.extend(suffix)
        return out
    if isinstance(suffix, array.array) and suffix.typecode == "i" and array.array("i").itemsize == 4:
        arr = _to_i32_array(prefix[:cut_n])
        if arr is not None:
            if suffix:
                arr.extend(suffix)
            return arr
    return list(prefix[:cut_n]) + list(suffix)


def _encode_marked_i32(tok, text, **kwargs):
    if hasattr(tok, "encode_marked_array"):
        return tok.encode_marked_array(text, **kwargs)
    ids, marks = tok.encode_marked(text, **kwargs)
    arr = _to_i32_array(ids)
    return (arr if arr is not None else ids), marks


def _lcp_len_zero_copy(a, b, *, mv_a: memoryview | None = None, mv_b: memoryview | None = None) -> int:
    """O(log N) binary-search LCP via zero-copy memoryview(array('i'))[lo:mid]."""
    la = len(mv_a) if mv_a is not None else len(a)
    lb = len(mv_b) if mv_b is not None else len(b)
    lim = min(la, lb)
    if lim <= 0:
        return 0
    v0_a = mv_a[0] if mv_a is not None else a[0]
    v0_b = mv_b[0] if mv_b is not None else b[0]
    if v0_a != v0_b:
        return 0
    if mv_a is None:
        src_a = a if (isinstance(a, array.array) and a.typecode == "i") else (a[:lim] if la > lim else a)
        arr_a = _to_i32_array(src_a)
        if arr_a is not None:
            mv_a = memoryview(arr_a)
    if mv_b is None:
        src_b = b if (isinstance(b, array.array) and b.typecode == "i") else (b[:lim] if lb > lim else b)
        arr_b = _to_i32_array(src_b)
        if arr_b is not None:
            mv_b = memoryview(arr_b)
    if mv_a is not None and mv_b is not None:
        if mv_a[:lim] == mv_b[:lim]:
            return lim
        lo, hi = 1, lim - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if mv_a[lo:mid] == mv_b[lo:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo
    pfx = 1
    while pfx < lim and a[pfx] == b[pfx]:
        pfx += 1
    return pfx


def _prefix_eq_zero_copy(a, b, length: int, *, mv_a: memoryview | None = None, mv_b: memoryview | None = None) -> bool:
    """Zero-copy exact prefix equality on the first `length` tokens."""
    if length <= 0:
        return True
    la = len(mv_a) if mv_a is not None else len(a)
    lb = len(mv_b) if mv_b is not None else len(b)
    if la < length or lb < length:
        return False
    if (mv_a[0] if mv_a is not None else a[0]) != (mv_b[0] if mv_b is not None else b[0]):
        return False
    if (mv_a[length - 1] if mv_a is not None else a[length - 1]) != (mv_b[length - 1] if mv_b is not None else b[length - 1]):
        return False
    if mv_a is None:
        src_a = a if (isinstance(a, array.array) and a.typecode == "i") else (a[:length] if la > length else a)
        arr_a = _to_i32_array(src_a)
        if arr_a is not None:
            mv_a = memoryview(arr_a)
    if mv_b is None:
        src_b = b if (isinstance(b, array.array) and b.typecode == "i") else (b[:length] if lb > length else b)
        arr_b = _to_i32_array(src_b)
        if arr_b is not None:
            mv_b = memoryview(arr_b)
    if mv_a is not None and mv_b is not None:
        return mv_a[:length] == mv_b[:length]
    return list(a[:length]) == list(b[:length])


def _prefix_crc32_zero_copy(seq, length: int, *, mv: memoryview | None = None) -> int:
    """Zero-copy CRC32 matching C++ batch_crc32_prefix over the first `length` int32 tokens."""
    if length <= 0:
        return 0
    if mv is None:
        src = seq if (isinstance(seq, array.array) and seq.typecode == "i") else (seq[:length] if len(seq) > length else seq)
        arr = _to_i32_array(src)
        if arr is not None:
            mv = memoryview(arr)
    if mv is not None:
        return int(zlib.crc32(mv[:length].cast("B")) & 0xFFFFFFFF)
    return int(zlib.crc32(array.array("i", seq[:length]).tobytes()) & 0xFFFFFFFF)


def _parse_done_dict(line: str) -> dict:
    f = line.split()
    d: dict = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
               "decode_ms": float(f[4]), "finish": f[5]}
    if len(f) >= 9:
        d.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
    if len(f) >= 11:
        d.update(hits=int(f[9]), lookups=int(f[10]))
    if len(f) >= 14:
        d.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
    if len(f) >= 15:
        d.update(prompt_read=int(f[14]))
    if len(f) >= 16:
        d.update(offloaded=int(f[15]))
    for tok in f[16:]:
        key, eq, value = tok.partition("=")
        if eq and key in ("chunk", "experts_streamed", "pred_drafted", "pred_accepted"):
            try:
                d[key] = int(value)
            except ValueError:
                pass
    return d
