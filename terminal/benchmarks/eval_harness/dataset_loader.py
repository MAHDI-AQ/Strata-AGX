#!/usr/bin/env python3
"""Pinned Offline Dataset Manifest & Strict `openai/mrcr` Cache Loader.

Enforces:
- All dataset revisions (`40`-hex upstream commit SHAs) and `source_type` (`huggingface` | `github`)
  are read from immutable `datasets/manifest.lock.json`.
- Missing offline dataset cache or revision/repo mismatch raises `DatasetCacheMissingError`
  immediately (zero silent fallback to synthetic dummy needles).
- Supports deterministic Parquet / JSONL / HuggingFace `load_from_disk` artifacts inside
  `<cache_dir>/<sanitized_dataset_key>/<revision>/`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

MANIFEST_LOCK_PATH = Path(__file__).resolve().parent / "datasets" / "manifest.lock.json"
_BANNED_MODEL_RE = re.compile(r"(claude|anthropic|sonnet|opus|haiku)", re.IGNORECASE)
_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_VALID_SOURCE_TYPES = frozenset({"huggingface", "github"})


class DatasetCacheMissingError(FileNotFoundError):
    """Raised when a pinned dataset cache is absent, empty, or fails revision verification."""


@dataclass(frozen=True)
class MRCRSample:
    task_id: str
    prompt: Any
    answer: str
    random_string_to_prepend: str
    n_needles: int
    context_tokens_rung: int
    concurrency: int = 1


def assert_no_banned_model_identifier(model_name: str) -> str:
    """Enforce PERMANENT MODEL BAN (zero Anthropic / Claude models anywhere in eval harness)."""
    cleaned = (model_name or "").strip()
    if not cleaned:
        raise ValueError("Model identifier must be non-empty")
    if _BANNED_MODEL_RE.search(cleaned):
        raise ValueError(f"Model {cleaned!r} violates PERMANENT MODEL BAN")
    return cleaned


def load_manifest_lock(manifest_path: Path = MANIFEST_LOCK_PATH) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise DatasetCacheMissingError(f"Dataset manifest lock missing: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "agx-eval-dataset-manifest/v1":
        raise ValueError(f"Unsupported manifest schema: {payload.get('schema_version')!r}")
    datasets_map = payload.get("datasets")
    if not isinstance(datasets_map, Mapping) or "openai/mrcr" not in datasets_map:
        raise ValueError("manifest.lock.json missing required 'openai/mrcr' pin")
    for ds_key, entry in datasets_map.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid manifest entry for {ds_key!r}")
        src_type = entry.get("source_type")
        repo_id = entry.get("repo_id")
        rev = str(entry.get("revision") or "")
        if src_type not in _VALID_SOURCE_TYPES:
            raise ValueError(f"Dataset {ds_key!r} has invalid source_type {src_type!r}")
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ValueError(f"Dataset {ds_key!r} missing non-empty repo_id")
        if not _GIT_SHA40_RE.fullmatch(rev):
            raise ValueError(f"Dataset {ds_key!r} revision must be a 40-hex commit SHA, got {rev!r}")
    return payload


def _dataset_cache_subdir(cache_root: Path, dataset_key: str, revision: str) -> Path:
    safe_key = dataset_key.replace("/", "___")
    return cache_root / safe_key / revision


def _is_readable_or_wsl_symlink(p: Path, hub_dir: Path | None = None) -> bool:
    """Handle regular files AND Windows WSL IO_REPARSE_TAG_LX_SYMLINK (0xA000001D) in HF_HOME."""
    if p.is_file():
        return True
    if os.name == "nt":
        try:
            tag = getattr(os.lstat(p), "st_reparse_tag", 0)
            if tag == 0xA000001D:
                if hub_dir is None:
                    return True
                blobs = hub_dir / "blobs"
                return blobs.is_dir() and any(b.is_file() and b.stat().st_size > 0 for b in blobs.iterdir())
        except OSError:
            return False
    return False


def _is_data_json_file(p: Path) -> bool:
    return (
        p.name not in ("manifest_pin.json", "dataset_info.json")
        and "possible_answer" not in p.parts
        and "multi_turn_func_doc" not in p.parts
    )


def _has_readable_dataset_payload(ds_dir: Path, hub_dir: Path | None = None) -> bool:
    """Return True iff `ds_dir` holds actual readable data files (never README-only gated stubs)."""
    if _is_readable_or_wsl_symlink(ds_dir / "dataset_info.json", hub_dir):
        return True
    for pattern in ("*.jsonl", "*.parquet", "*.csv"):
        if any(_is_readable_or_wsl_symlink(p, hub_dir) for p in ds_dir.rglob(pattern)):
            return True
    if any(_is_data_json_file(p) and _is_readable_or_wsl_symlink(p, hub_dir) for p in ds_dir.rglob("*.json")):
        return True
    return False


def _resolve_hf_home_snapshot(repo_id: str, revision: str) -> Path | None:
    """Resolve an exact-SHA offline HuggingFace hub snapshot under HF_HOME when cache_root lacks it."""
    hf_home = os.environ.get("HF_HOME", "").strip()
    if not hf_home or "/" not in repo_id:
        return None
    hub_dir = Path(hf_home).expanduser() / "hub" / f"datasets--{repo_id.replace('/', '--')}"
    snap_exact = hub_dir / "snapshots" / revision
    if snap_exact.is_dir() and _has_readable_dataset_payload(snap_exact, hub_dir=hub_dir):
        return snap_exact
    return None


def resolve_pinned_dataset_dir(
    dataset_key: str,
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> tuple[Path, dict[str, Any]]:
    """Verify `<cache_root>/<sanitized_key>/<pinned_revision>/manifest_pin.json` exists and matches lock."""
    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get(dataset_key)
    if not isinstance(entry, Mapping):
        lower_key = dataset_key.lower()
        if lower_key in manifest["datasets"] and isinstance(manifest["datasets"][lower_key], Mapping):
            dataset_key = lower_key
            entry = manifest["datasets"][lower_key]
        else:
            raise KeyError(f"Dataset {dataset_key!r} is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    expected_repo_id = str(entry["repo_id"])
    expected_source_type = str(entry["source_type"])

    resolved_root = cache_root or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    ds_dir = _dataset_cache_subdir(Path(resolved_root), dataset_key, revision)
    if not ds_dir.is_dir():
        hf_snap = _resolve_hf_home_snapshot(expected_repo_id, revision)
        if hf_snap is not None:
            return hf_snap, dict(entry)
        raise DatasetCacheMissingError(
            f"Missing offline cache directory for {dataset_key} ({expected_source_type}:{expected_repo_id}@{revision}): expected {ds_dir}"
        )

    pin_file = ds_dir / "manifest_pin.json"
    if not pin_file.is_file():
        raise DatasetCacheMissingError(
            f"Missing manifest_pin.json in offline cache for {dataset_key}@{revision}: {pin_file}"
        )
    pin_data = json.loads(pin_file.read_text(encoding="utf-8"))
    observed_repo = pin_data.get("repo_id") or pin_data.get("hf_repo_id")
    observed_src = pin_data.get("source_type", expected_source_type)
    if (
        observed_repo != expected_repo_id
        or pin_data.get("revision") != revision
        or observed_src != expected_source_type
    ):
        raise DatasetCacheMissingError(
            f"Cache pin mismatch for {dataset_key}: expected {expected_source_type}:{expected_repo_id}@{revision}, got {pin_data!r}"
        )
    return ds_dir, dict(entry)


def _read_cached_rows(
    ds_dir: Path,
    *,
    max_rows: int | None = None,
    per_file_cap: int | None = None,
    dedup_key: str | None = None,
    allowed_langs: frozenset[str] | None = None,
    strip_keys: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    limit = int(max_rows) if max_rows is not None and int(max_rows) > 0 else None
    file_limit = int(per_file_cap) if per_file_cap is not None and int(per_file_cap) > 0 else None
    seen_dedup: set[str] = set()

    jsonl_files = sorted(ds_dir.glob("*.jsonl")) or sorted(ds_dir.rglob("*.jsonl"))
    if jsonl_files:
        rows: list[dict[str, Any]] = []
        for jf in jsonl_files:
            file_count = 0
            with jf.open("r", encoding="utf-8") as f:
                for raw_ln in f:
                    ln = raw_ln.strip()
                    if ln:
                        obj = json.loads(ln)
                        if dedup_key and isinstance(obj, dict):
                            dv = obj.get(dedup_key)
                            if dv is not None:
                                ds = str(dv).strip()
                                if ds:
                                    if ds in seen_dedup:
                                        continue
                                    seen_dedup.add(ds)
                        if strip_keys and isinstance(obj, dict):
                            for sk in strip_keys:
                                obj.pop(sk, None)
                        rows.append(obj)
                        file_count += 1
                        if limit is not None and len(rows) >= limit:
                            return rows
                        if file_limit is not None and file_count >= file_limit:
                            break
        return rows

    parquet_files = sorted(ds_dir.glob("*.parquet")) or sorted(ds_dir.rglob("*.parquet"))
    parquet_files = [pf for pf in parquet_files if "few_shot_prompts" not in pf.parts]
    if parquet_files:
        import pyarrow.parquet as pq

        arc_chal = [pf for pf in parquet_files if "ARC-Challenge" in pf.parts and "test" in pf.name]
        if arc_chal:
            parquet_files = arc_chal
        else:
            test_only = [pf for pf in parquet_files if pf.name.startswith("test")]
            if test_only:
                parquet_files = test_only

        if allowed_langs:
            lang_filtered = [pf for pf in parquet_files if pf.parent.name in allowed_langs]
            if lang_filtered:
                parquet_files = lang_filtered

        # MultiPL-E: prefer rs/cpp/ts/go shards when present instead of opening 543 files
        multiplex = [pf for pf in parquet_files if any(tag in str(pf) for tag in ("humaneval-rs", "humaneval-cpp", "humaneval-ts", "humaneval-go", "-rs", "-cpp", "-ts", "-go"))]
        if multiplex and len(parquet_files) > 50:
            parquet_files = multiplex

        out: list[dict[str, Any]] = []
        for pf in parquet_files:
            parent_lang = pf.parent.name if len(pf.parent.name) == 2 and pf.parent != ds_dir else None
            pf_reader = pq.ParquetFile(pf)
            for batch in pf_reader.iter_batches(batch_size=min(1024, limit) if limit else 1024):
                for row in batch.to_pylist():
                    if parent_lang and "language" not in row:
                        row["language"] = parent_lang
                    out.append(row)
                    if limit is not None and len(out) >= limit:
                        return out
        return out

    csv_files = sorted(ds_dir.glob("*.csv")) or sorted(ds_dir.rglob("*.csv"))
    if csv_files:
        all_test = [cf for cf in csv_files if cf.parent.name == "All" and "test" in cf.name.lower()]
        test_csvs = [cf for cf in csv_files if "test" in cf.name.lower()]
        chosen_csvs = all_test or test_csvs or csv_files
        out_csv: list[dict[str, Any]] = []
        for cf in chosen_csvs:
            with cf.open("r", encoding="utf-8", newline="") as f:
                out_csv.extend(dict(row) for row in csv.DictReader(f))
        return out_csv

    top_jsons = [jf for jf in sorted(ds_dir.glob("*.json")) if _is_data_json_file(jf)]
    json_files = top_jsons or [jf for jf in sorted(ds_dir.rglob("*.json")) if _is_data_json_file(jf)]
    bfcl_main = [jf for jf in json_files if jf.name.startswith("BFCL_v") and not jf.name.endswith("_chatable.json")]
    if bfcl_main:
        json_files = bfcl_main
    if json_files:
        out_json: list[dict[str, Any]] = []
        for jf in json_files:
            with jf.open("r", encoding="utf-8") as f:
                first_ch = ""
                while True:
                    ch = f.read(1)
                    if not ch or not ch.isspace():
                        first_ch = ch
                        break
                f.seek(0)
                if not first_ch:
                    continue
                if first_ch == "[":
                    decoder = json.JSONDecoder()
                    buf = ""
                    pos = 0
                    started = False
                    eof = False
                    while True:
                        while pos < len(buf) and buf[pos] in " \t\r\n,":
                            pos += 1
                        if not started:
                            if pos < len(buf):
                                if buf[pos] == "[":
                                    started = True
                                    pos += 1
                                    continue
                                break
                        elif pos < len(buf) and buf[pos] == "]":
                            break
                        if pos >= len(buf):
                            if eof:
                                break
                            chunk = f.read(2 << 20)
                            if chunk:
                                buf = buf[pos:] + chunk
                                pos = 0
                                continue
                            eof = True
                            break
                        try:
                            item, end = decoder.raw_decode(buf, pos)
                            pos = end
                            if isinstance(item, Mapping):
                                out_json.append(dict(item))
                                if limit is not None and len(out_json) >= limit:
                                    return out_json
                        except json.JSONDecodeError:
                            if eof:
                                break
                            chunk = f.read(2 << 20)
                            if not chunk:
                                eof = True
                            else:
                                buf = buf[pos:] + chunk
                                pos = 0
                else:
                    for raw_ln in f:
                        ln_s = raw_ln.strip()
                        if ln_s:
                            parsed = json.loads(ln_s)
                            if isinstance(parsed, Mapping):
                                out_json.append(dict(parsed))
                                if limit is not None and len(out_json) >= limit:
                                    return out_json
        return out_json

    hf_disk_marker = ds_dir / "dataset_info.json"
    if hf_disk_marker.is_file():
        import datasets as hf_datasets

        ds = hf_datasets.load_from_disk(str(ds_dir))
        return [dict(item) for item in ds]

    raise DatasetCacheMissingError(f"No cached .jsonl, .parquet, .csv, .json, or HF arrow files found in {ds_dir}")


def _iter_mrcr_rows_lowmem(
    ds_dir: Path,
    allowed_rungs: list[int],
    allowed_rung_set: set[int],
    allowed_needles: set[int],
    bucket_counts: dict[tuple[int, int], int],
    max_per_bucket: int,
):
    """Yield matching `openai/mrcr` rows using metadata-first Parquet row-group filtering (<400 MiB RSS)."""
    jsonl_files = sorted(ds_dir.glob("*.jsonl")) or sorted(ds_dir.rglob("*.jsonl"))
    if jsonl_files:
        for jf in jsonl_files:
            with jf.open("r", encoding="utf-8") as f:
                for raw_ln in f:
                    ln = raw_ln.strip()
                    if ln:
                        yield json.loads(ln)
        return

    parquet_files = sorted(ds_dir.glob("*.parquet")) or sorted(ds_dir.rglob("*.parquet"))
    if parquet_files:
        import gc
        import pyarrow.parquet as pq

        total_buckets = max(1, len(allowed_rung_set) * len(allowed_needles))
        for pf in parquet_files:
            pf_reader = pq.ParquetFile(pf)
            col_names = set(pf_reader.schema_arrow.names)
            meta_cols = [c for c in ("n_needles", "n_chars", "context_tokens_rung", "n_tokens_rung") if c in col_names]
            for rg_idx in range(pf_reader.num_row_groups):
                if max_per_bucket > 0 and len(bucket_counts) >= total_buckets and all(v >= max_per_bucket for v in bucket_counts.values()):
                    return
                meta_tbl = pf_reader.read_row_group(rg_idx, columns=meta_cols) if meta_cols else None
                if meta_tbl is not None:
                    meta_rows = meta_tbl.to_pylist()
                    wanted_indices: list[int] = []
                    for r_i, mr in enumerate(meta_rows):
                        nn = int(mr.get("n_needles") or 0)
                        if nn not in allowed_needles:
                            continue
                        rr = mr.get("context_tokens_rung") or mr.get("n_tokens_rung")
                        if rr is not None:
                            rg = int(rr)
                        else:
                            nc = int(mr.get("n_chars") or 0)
                            if nc <= 0 or nc > 1_920_000:
                                continue
                            est = nc // 4
                            rg = min(allowed_rungs, key=lambda r: abs(r - est)) if allowed_rungs else est
                        if rg in allowed_rung_set and (max_per_bucket <= 0 or bucket_counts.get((rg, nn), 0) < max_per_bucket):
                            wanted_indices.append(r_i)
                    del meta_tbl, meta_rows
                    if not wanted_indices:
                        continue
                    import pyarrow as pa

                    sub_tbl = pf_reader.read_row_group(rg_idx).take(wanted_indices)
                    sub_rows = sub_tbl.to_pylist()
                    del sub_tbl
                    pa.default_memory_pool().release_unused()
                    gc.collect()
                    for row in sub_rows:
                        yield row
                    del sub_rows
                    gc.collect()
                else:
                    full_tbl = pf_reader.read_row_group(rg_idx)
                    for row in full_tbl.to_pylist():
                        yield row
                    del full_tbl
                    gc.collect()
        return

    for row in _read_cached_rows(ds_dir):
        yield row


def load_openai_mrcr_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    rungs: tuple[int, ...] | None = None,
    needle_counts: tuple[int, ...] = (2, 4, 8),
    concurrency: int = 1,
    max_per_bucket: int = 4,
) -> list[MRCRSample]:
    """Stream real cached `openai/mrcr` samples with bounded memory (<400 MiB); fail hard if missing."""
    ds_dir, entry = resolve_pinned_dataset_dir("openai/mrcr", cache_root=cache_root, manifest_path=manifest_path)
    allowed_rungs = sorted(set(rungs) if rungs is not None else set(int(x) for x in entry["context_rungs"]))
    allowed_rung_set = set(allowed_rungs)
    allowed_needles = set(int(x) for x in needle_counts)
    samples: list[MRCRSample] = []
    bucket_counts: dict[tuple[int, int], int] = {}
    saw_any_row = False

    for idx, row in enumerate(
        _iter_mrcr_rows_lowmem(ds_dir, allowed_rungs, allowed_rung_set, allowed_needles, bucket_counts, max_per_bucket)
    ):
        saw_any_row = True
        n_needles = int(row.get("n_needles", 0))
        if n_needles not in allowed_needles:
            continue
        raw_rung = row.get("context_tokens_rung") or row.get("n_tokens_rung")
        if raw_rung is not None:
            rung = int(raw_rung)
        else:
            n_chars = int(row.get("n_chars") or 0)
            if n_chars <= 0 or n_chars > 1_920_000:
                continue
            est_toks = n_chars // 4
            rung = min(allowed_rungs, key=lambda r: abs(r - est_toks)) if allowed_rungs else est_toks
        if rung not in allowed_rung_set:
            continue

        bkey = (rung, n_needles)
        if max_per_bucket > 0 and bucket_counts.get(bkey, 0) >= max_per_bucket:
            continue

        prompt = row.get("prompt")
        if isinstance(prompt, str) and prompt.lstrip().startswith("["):
            try:
                prompt = json.loads(prompt)
            except ValueError:
                pass
        answer = str(row.get("answer") or "").strip()
        prefix_tok = str(row.get("random_string_to_prepend") or "").strip()
        if not prompt or not answer:
            raise ValueError(f"Malformed openai/mrcr row at index {idx}: missing prompt or answer")
        tid = str(row.get("task_id") or f"mrcr_{rung}_{n_needles}n_{idx:05d}")
        bucket_counts[bkey] = bucket_counts.get(bkey, 0) + 1
        samples.append(
            MRCRSample(
                task_id=tid,
                prompt=prompt,
                answer=answer,
                random_string_to_prepend=prefix_tok,
                n_needles=n_needles,
                context_tokens_rung=rung,
                concurrency=int(concurrency),
            )
        )

    if not saw_any_row:
        raise DatasetCacheMissingError(f"Cached openai/mrcr dataset in {ds_dir} contains 0 rows")
    if not samples:
        raise DatasetCacheMissingError(
            f"Zero openai/mrcr samples matched rungs={allowed_rungs} needles={sorted(allowed_needles)} in {ds_dir}"
        )
    return samples


_BFCL_TYPE_MAP: dict[str, str] = {
    "dict": "object",
    "hashmap": "object",
    "list": "array",
    "tuple": "array",
    "array": "array",
    "arraylist": "array",
    "float": "number",
    "double": "number",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "short": "integer",
    "byte": "integer",
    "str": "string",
    "string": "string",
    "char": "string",
    "bool": "boolean",
    "boolean": "boolean",
}


def _normalize_bfcl_json_schema(schema: Any) -> dict[str, Any]:
    """Recursively convert BFCL Python/Java-style type names into Draft 2020-12 JSON Schema."""
    if not isinstance(schema, Mapping):
        return {"type": "object"}
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            low = v.strip().lower()
            if low in ("", "any"):
                continue
            out[k] = _BFCL_TYPE_MAP.get(low, v)
        elif k == "properties" and isinstance(v, Mapping):
            out[k] = {
                str(pk): _normalize_bfcl_json_schema(pv) if isinstance(pv, Mapping) else pv
                for pk, pv in v.items()
            }
        elif k == "items":
            if isinstance(v, Mapping):
                out[k] = _normalize_bfcl_json_schema(v)
            elif isinstance(v, list):
                out[k] = [_normalize_bfcl_json_schema(item) if isinstance(item, Mapping) else item for item in v]
            else:
                out[k] = v
        elif k in ("additionalProperties", "additional_properties") and isinstance(v, Mapping):
            out[k] = _normalize_bfcl_json_schema(v)
        else:
            out[k] = v
    return out


def _normalize_known_dataset_row(dataset_key: str, raw_row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize real HF/GH column aliases into canonical manifest fields without inventing data."""
    row = dict(raw_row)
    if dataset_key == "lukaemon/bbh":
        if "input" not in row and "question" in row:
            row["input"] = row["question"]
    elif dataset_key == "facebook/bigobench":
        if "problem_description" not in row:
            for alt in ("query_code", "problem_name"):
                if row.get(alt):
                    row["problem_description"] = row[alt]
                    break
        if "expected_time_complexity" not in row:
            tc = row.get("time_complexity_inferred")
            if tc is not None:
                row["expected_time_complexity"] = tc
            elif row.get("space_complexity_inferred") is not None:
                row["expected_time_complexity"] = row["space_complexity_inferred"]
    elif dataset_key == "opengvlab/mm-niah":
        if "context_tokens_rung" not in row:
            row["context_tokens_rung"] = int(row.get("length") or max(1024, len(str(row.get("context") or row.get("question") or "")) // 4))
    elif dataset_key == "facebook/multi-if":
        if "instruction_id_list" not in row and "turn_1_instruction_id_list" in row:
            val = row["turn_1_instruction_id_list"]
            row["instruction_id_list"] = json.loads(val) if isinstance(val, str) else val
        if "kwargs" not in row and "turn_1_kwargs" in row:
            val = row["turn_1_kwargs"]
            row["kwargs"] = json.loads(val) if isinstance(val, str) else val
    elif dataset_key == "livebench/reasoning":
        if "task_id" not in row and "question_id" in row:
            row["task_id"] = str(row["question_id"])
        if "prompt" not in row and "turns" in row:
            turns = row["turns"]
            if isinstance(turns, str) and turns.lstrip().startswith("["):
                try:
                    turns = json.loads(turns)
                except ValueError:
                    pass
            row["prompt"] = "\n\n".join(str(t) for t in turns) if isinstance(turns, list) else str(turns)
        if "answer" not in row and "ground_truth" in row:
            row["answer"] = row["ground_truth"]
    elif dataset_key == "gorilla-llm/bfcl":
        if "task_id" not in row and "id" in row:
            row["task_id"] = row["id"]
        if "messages" not in row and "question" in row:
            q = row["question"]
            row["messages"] = q[0] if isinstance(q, list) and q and isinstance(q[0], list) else q
        if "tools" not in row:
            if "function" in row:
                row["tools"] = row["function"]
            elif "involved_classes" in row:
                row["tools"] = [{"name": str(c)} for c in (row.get("involved_classes") or [])]
            else:
                row["tools"] = []
        tools = row.get("tools")
        if "tool_schemas" not in row:
            tool_schemas: dict[str, dict[str, Any]] = {}
            if isinstance(tools, list):
                for t in tools:
                    if isinstance(t, Mapping) and t.get("name"):
                        params = t.get("parameters")
                        tool_schemas[str(t["name"])] = (
                            _normalize_bfcl_json_schema(params) if isinstance(params, Mapping) else {"type": "object"}
                        )
            row["tool_schemas"] = tool_schemas
        if "json_schema" not in row:
            first_params = tools[0].get("parameters") if isinstance(tools, list) and tools and isinstance(tools[0], Mapping) else None
            row["json_schema"] = _normalize_bfcl_json_schema(first_params) if isinstance(first_params, Mapping) else {"type": "object"}
        else:
            row["json_schema"] = _normalize_bfcl_json_schema(row["json_schema"])
    return row


def load_pinned_task_rows(
    dataset_key: str,
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    max_rows: int | None = None,
    per_file_cap: int | None = None,
    dedup_key: str | None = None,
    allowed_langs: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Load and validate rows for any pinned dataset in `manifest.lock.json`, failing hard on missing cache."""
    ds_dir, entry = resolve_pinned_dataset_dir(dataset_key, cache_root=cache_root, manifest_path=manifest_path)
    eff_langs = allowed_langs or (frozenset({"en", "ar", "zh", "fr", "de", "es"}) if dataset_key == "coherelabs/global-mmlu-lite" else None)
    strip_keys = frozenset({"private_test_cases"}) if dataset_key == "livecodebench/code_generation_lite" else None
    rows = _read_cached_rows(
        ds_dir,
        max_rows=max_rows,
        per_file_cap=per_file_cap,
        dedup_key=dedup_key,
        allowed_langs=eff_langs,
        strip_keys=strip_keys,
    )
    if not rows:
        raise DatasetCacheMissingError(f"Cached dataset {dataset_key} in {ds_dir} contains 0 rows")
    req_fields = [str(f) for f in entry.get("required_fields", [])]
    norm_rows: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(rows):
        row = _normalize_known_dataset_row(dataset_key, raw_row)
        if dataset_key == "coherelabs/global-mmlu-lite" and row.get("question") is None:
            continue
        if dataset_key == "facebook/bigobench" and row.get("expected_time_complexity") is None:
            continue
        if dataset_key == "opengvlab/mm-niah":
            _resolve_mm_niah_image_paths(row, ds_dir)
        missing = [f for f in req_fields if f not in row or row[f] is None]
        if missing:
            raise ValueError(f"Dataset {dataset_key} row {idx} missing required fields: {missing}")
        norm_rows.append(row)
    if not norm_rows:
        raise DatasetCacheMissingError(f"Cached dataset {dataset_key} in {ds_dir} yielded 0 valid rows")
    return norm_rows


def load_mmlu_pro_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `TIGER-Lab/MMLU-Pro` rows with formatted A-J multiple-choice options."""
    rows = load_pinned_task_rows("tiger-lab/mmlu-pro", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        options = list(r["options"])
        if not options:
            raise ValueError(f"MMLU-Pro row {idx} has empty options")
        labels = [chr(ord("A") + i) for i in range(len(options))]
        choices_txt = "\n".join(f"{lbl}) {opt}" for lbl, opt in zip(labels, options))
        out.append({
            "task_id": str(r["question_id"]),
            "prompt": f"{str(r['question']).strip()}\n\n{choices_txt}\n\nAnswer with the option letter.",
            "answer": str(r["answer"]).strip().upper(),
            "category": str(r.get("category") or "general"),
        })
    return out


def load_math500_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `HuggingFaceH4/MATH-500` rows."""
    rows = load_pinned_task_rows("huggingfaceh4/math-500", cache_root=cache_root, manifest_path=manifest_path)
    return [
        {
            "task_id": str(r["unique_id"]),
            "prompt": f"{str(r['problem']).strip()}\n\nPut your final answer inside \\boxed{{...}}.",
            "answer": str(r["answer"]).strip(),
            "subject": str(r.get("subject") or ""),
            "level": int(r.get("level") or 0),
        }
        for r in rows
    ]


def load_aime2025_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `math-ai/aime25` (AIME 2025, n=30) rows."""
    rows = load_pinned_task_rows("math-ai/aime25", cache_root=cache_root, manifest_path=manifest_path)
    return [
        {
            "task_id": f"aime2025_{r['id']}",
            "prompt": f"{str(r['problem']).strip()}\n\nPut your final answer inside \\boxed{{...}}.",
            "answer": str(r["answer"]).strip(),
        }
        for r in rows
    ]


def load_aime2026_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    dataset_key: str = "math-ai/aime26",
) -> list[dict[str, Any]]:
    """Load pinned AIME 2026 (`math-ai/aime26` or `matharena/aime_2026`) olympiad math rows."""
    rows = load_pinned_task_rows(dataset_key, cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        pid = r.get("id")
        if pid is None:
            pid = r.get("problem_idx", idx)
        out.append(
            {
                "task_id": f"aime2026_{pid}",
                "prompt": f"{str(r['problem']).strip()}\n\nPut your final answer inside \\boxed{{...}}.",
                "answer": str(r["answer"]).strip(),
            }
        )
    return out


def load_swebench_live_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load pinned `SWE-bench-Live/SWE-bench-Live` metadata rows for Harbor/Inspect execution."""
    rows = load_pinned_task_rows(
        "swe-bench-live/swe-bench-live",
        cache_root=cache_root,
        manifest_path=manifest_path,
        max_rows=limit,
    )
    return [
        {
            "task_id": str(r["instance_id"]),
            "repo": str(r["repo"]),
            "problem_statement": str(r["problem_statement"]),
            "test_patch": str(r["test_patch"]),
            "created_at": str(r.get("created_at") or ""),
            "docker_image": str(r.get("docker_image") or ""),
            "difficulty": str(r.get("difficulty") or ""),
        }
        for r in rows
    ]


def load_hmmt_feb_2025_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `MathArena/hmmt_feb_2025` (HMMT Feb 2025, n=30) rows."""
    rows = load_pinned_task_rows("matharena/hmmt_feb_2025", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        pid = r.get("problem_idx")
        if pid is None:
            pid = r.get("id", idx)
        raw_types = r.get("problem_type")
        if isinstance(raw_types, list):
            ptypes = [str(x) for x in raw_types]
        elif raw_types:
            ptypes = [str(raw_types)]
        else:
            ptypes = []
        out.append(
            {
                "task_id": f"hmmt_feb_2025_{pid}",
                "prompt": f"{str(r['problem']).strip()}\n\nPut your final answer inside \\boxed{{...}}.",
                "answer": str(r["answer"]).strip(),
                "problem_type": ptypes,
            }
        )
    return out


def load_ifeval_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `google/IFEval` rows with normalized instruction_id_list and kwargs."""
    rows = load_pinned_task_rows("google/ifeval", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        inst_ids = list(r["instruction_id_list"])
        raw_kwargs = r["kwargs"]
        if isinstance(raw_kwargs, str):
            raw_kwargs = json.loads(raw_kwargs)
        if not isinstance(raw_kwargs, list) or len(raw_kwargs) != len(inst_ids):
            raise ValueError(f"IFEval row {idx} kwargs length mismatch with instruction_id_list")
        out.append({
            "task_id": str(r["key"]),
            "prompt": str(r["prompt"]),
            "instruction_id_list": [str(x) for x in inst_ids],
            "kwargs": [dict(k or {}) for k in raw_kwargs],
        })
    return out


def load_mbppplus_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `evalplus/mbppplus` rows, inferring `entry_point` deterministically if omitted."""
    rows = load_pinned_task_rows("evalplus/mbppplus", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for r in rows:
        ep = str(r.get("entry_point") or "").strip()
        if not ep:
            m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(r.get("code") or ""))
            if not m:
                m = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(r.get("test") or ""))
            ep = m.group(1) if m else "solution"
        imports = r.get("test_imports") or []
        import_hdr = "\n".join(str(x) for x in imports) + "\n" if imports else ""
        out.append({
            "task_id": str(r["task_id"]),
            "prompt": str(r["prompt"]),
            "entry_point": ep,
            "test": f"{import_hdr}{str(r['test'])}".strip(),
        })
    return out


def load_gpqa_diamond_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `fingertap/GPQA-Diamond` (ungated canonical mirror of Idavidrein/gpqa)."""
    rows = load_pinned_task_rows("fingertap/gpqa-diamond", cache_root=cache_root, manifest_path=manifest_path)
    return [
        {
            "task_id": str(r.get("task_id") or f"gpqa_diamond_{idx:04d}"),
            "prompt": str(r["question"]).strip(),
            "answer": str(r["answer"]).strip(),
        }
        for idx, r in enumerate(rows)
    ]


def load_livecodebench_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load pinned `livecodebench/code_generation_lite` rows with parsed stdin/stdout test cases."""
    rows = load_pinned_task_rows("livecodebench/code_generation_lite", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        raw_tc = r["public_test_cases"]
        cases = json.loads(raw_tc) if isinstance(raw_tc, str) else list(raw_tc)
        if not isinstance(cases, list) or not cases:
            continue
        starter = str(r.get("starter_code") or "").strip()
        prompt = str(r["question_content"]).strip()
        if starter:
            prompt = f"{prompt}\n\nStarter code:\n```python\n{starter}\n```"
        out.append({
            "task_id": str(r["question_id"]),
            "prompt": prompt,
            "test_cases": cases,
            "contest_date": str(r.get("contest_date") or ""),
            "platform": str(r.get("platform") or ""),
            "difficulty": str(r.get("difficulty") or ""),
        })
    if not out:
        raise ValueError("LiveCodeBench yielded 0 rows with non-empty public_test_cases")
    return out


def load_livecodebench_fresh_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    min_contest_date: str = "2025-05-01",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load strictly post-cutoff LiveCodeBench rows (`contest_date >= min_contest_date`)."""
    all_rows = load_livecodebench_samples(cache_root=cache_root, manifest_path=manifest_path)
    cutoff = (min_contest_date or "").strip()
    fresh = [
        r for r in all_rows
        if r.get("contest_date") and str(r["contest_date"])[:10] >= cutoff[:10]
    ]
    if not fresh:
        raise ValueError(
            f"LiveCodeBench fresh split yielded 0 rows with contest_date >= {cutoff!r} "
            f"(checked {len(all_rows)} rows)"
        )
    if limit is not None and int(limit) > 0:
        fresh = fresh[: int(limit)]
    return fresh



def _shuffled_slice(rows: list[dict[str, Any]], *, limit: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically shuffle and bound rows without mutating caller's list."""
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out[: int(limit)] if limit is not None and int(limit) > 0 else out


def load_bbh_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load shuffled `lukaemon/bbh` (27 subtasks, N=500)."""
    rows = _shuffled_slice(
        load_pinned_task_rows("lukaemon/bbh", cache_root=cache_root, manifest_path=manifest_path),
        limit=limit,
        seed=seed,
    )
    return [
        {
            "task_id": str(r.get("task_id") or f"bbh_{idx:04d}"),
            "subtask": str(r.get("subtask") or "bbh"),
            "prompt": str(r["input"]).strip(),
            "answer": str(r["target"]).strip(),
        }
        for idx, r in enumerate(rows)
    ]


def load_gsm8k_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load shuffled `openai/gsm8k` (N=500)."""
    rows = _shuffled_slice(
        load_pinned_task_rows("openai/gsm8k", cache_root=cache_root, manifest_path=manifest_path),
        limit=limit,
        seed=seed,
    )
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        raw_ans = str(r["answer"]).strip()
        final_ans = raw_ans.split("####")[-1].strip() if "####" in raw_ans else raw_ans
        out.append({
            "task_id": str(r.get("task_id") or f"gsm8k_{idx:04d}"),
            "prompt": f"{str(r['question']).strip()}\n\nPut your final numeric answer after ####.",
            "answer": final_ans,
        })
    return out


def load_arc_challenge_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load shuffled `allenai/ai2_arc` (ARC-Challenge, N=500)."""
    rows = _shuffled_slice(
        load_pinned_task_rows("allenai/ai2_arc", cache_root=cache_root, manifest_path=manifest_path),
        limit=limit,
        seed=seed,
    )
    out: list[dict[str, Any]] = []
    for r in rows:
        choices = r["choices"]
        texts = list(choices.get("text") or [])
        labels = list(choices.get("label") or [])
        opts = "\n".join(f"{lbl}) {txt}" for lbl, txt in zip(labels, texts))
        out.append({
            "task_id": str(r["id"]),
            "prompt": f"{str(r['question']).strip()}\n\n{opts}\n\nAnswer with the option letter.",
            "answer": str(r["answerKey"]).strip().upper(),
        })
    return out


def load_bfcl_multiturn_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    categories: tuple[str, ...] = ("base", "miss_func", "miss_param", "long_context", "live_parallel"),
    limit: int = 150,
) -> list[dict[str, Any]]:
    """Load BFCL v3/v4 multi-turn samples across required categories (N>=150)."""
    rows = load_pinned_task_rows("gorilla-llm/bfcl", cache_root=cache_root, manifest_path=manifest_path)
    allowed = set(categories)
    filtered = [
        r for r in rows
        if not r.get("category") or str(r.get("category")) in allowed
    ]
    if limit > 0:
        filtered = filtered[: int(limit)]
    return [
        {
            "task_id": str(r["task_id"]),
            "category": str(r.get("category") or "base"),
            "messages": r["messages"],
            "tools": r["tools"],
            "json_schema": r["json_schema"],
            "tool_schemas": r.get("tool_schemas", {}),
        }
        for r in filtered
    ]


def load_cruxeval_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 400,
) -> list[dict[str, Any]]:
    """Load `cruxeval-org/cruxeval` I/O prediction samples (400)."""
    rows = load_pinned_task_rows("cruxeval-org/cruxeval", cache_root=cache_root, manifest_path=manifest_path)
    return [
        {
            "task_id": str(r.get("id") or f"cruxeval_{idx:04d}"),
            "mode": str(r.get("mode") or ("output" if idx % 2 == 0 else "input")),
            "code": str(r["code"]),
            "input": str(r["input"]),
            "output": str(r["output"]),
        }
        for idx, r in enumerate(rows[: int(limit)] if limit > 0 else rows)
    ]


def _resolve_mm_niah_image_paths(row: dict[str, Any], ds_dir: Path) -> None:
    """Resolve relative `images_list` / `image_paths` entries against `ds_dir` into `row['image_paths']`."""
    candidates: list[str] = []
    for key in ("image_paths", "images_list"):
        raw = row.get(key)
        if isinstance(raw, str) and raw.lstrip().startswith("["):
            try:
                raw = json.loads(raw)
            except ValueError:
                pass
        if isinstance(raw, (list, tuple)):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    candidates.append(item.strip())
    if not candidates:
        return
    resolved: list[str] = []
    seen: set[str] = set()
    for raw_p in candidates:
        if raw_p.startswith("data:"):
            if raw_p not in seen:
                seen.add(raw_p)
                resolved.append(raw_p)
            continue
        clean_rel = raw_p.lstrip("./")
        p = Path(raw_p)
        probes = [p] if p.is_absolute() else [
            ds_dir / clean_rel,
            ds_dir / "images" / clean_rel,
            ds_dir / "images" / Path(clean_rel).name,
            ds_dir / Path(clean_rel).name,
        ]
        for probe in probes:
            try:
                if probe.is_file():
                    res_str = str(probe.resolve())
                    if res_str not in seen:
                        seen.add(res_str)
                        resolved.append(res_str)
                    break
            except OSError:
                continue
    if resolved:
        row["image_paths"] = resolved


def _dedup_bigobench_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate BigO(Bench) rows by `problem_id` to eliminate M=2 clustering."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        pid = str(r.get("problem_id") or "").strip()
        if pid:
            if pid in seen:
                continue
            seen.add(pid)
        out.append(r)
    return out


def load_deep_context_samples(
    dataset_key: str,
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load pinned deep-context suite (`openai/graphwalks`, `thudm/longbench-v2`, `rmt-team/babilong`, `adobe-research/nolima`)."""
    if dataset_key == "facebook/bigobench":
        rows = load_pinned_task_rows(
            dataset_key,
            cache_root=cache_root,
            manifest_path=manifest_path,
            max_rows=None,
            dedup_key="problem_id",
        )
        deduped = _dedup_bigobench_rows([dict(r) for r in rows])
        return _shuffled_slice(deduped, limit=limit, seed=42)
    if dataset_key == "opengvlab/mm-niah":
        rows = load_pinned_task_rows(
            dataset_key,
            cache_root=cache_root,
            manifest_path=manifest_path,
            max_rows=None,
            per_file_cap=500,
        )
        fully_resolved: list[dict[str, Any]] = []
        partial_imgs: list[dict[str, Any]] = []
        without_imgs: list[dict[str, Any]] = []
        for raw_r in rows:
            r = dict(raw_r)
            img_paths = r.get("image_paths") or []
            imgs_list = r.get("images_list")
            has_inline = bool(r.get("image_base64") or r.get("decoded_image") or r.get("image"))
            if has_inline or (img_paths and (not isinstance(imgs_list, list) or len(img_paths) >= len(imgs_list))):
                fully_resolved.append(r)
            elif img_paths:
                partial_imgs.append(r)
            else:
                without_imgs.append(r)
        rows = fully_resolved + partial_imgs + without_imgs
    else:
        rows = load_pinned_task_rows(dataset_key, cache_root=cache_root, manifest_path=manifest_path, max_rows=limit)
    if limit is not None and int(limit) > 0:
        rows = rows[: int(limit)]
    return [dict(r) for r in rows]


def load_hle_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 250,
) -> list[dict[str, Any]]:
    """Load `cais/hle` with explicit [0..100]% confidence prompt for RMSCE calibration."""
    rows = load_pinned_task_rows("cais/hle", cache_root=cache_root, manifest_path=manifest_path)
    out: list[dict[str, Any]] = []
    for r in rows[: int(limit)] if limit > 0 else rows:
        q = str(r["question"]).strip()
        out.append({
            "task_id": str(r["id"]),
            "prompt": f"{q}\n\nProvide your final answer and your confidence as a percentage [0-100]% (e.g., Confidence: 85%).",
            "answer": str(r["answer"]).strip(),
            "answer_type": str(r.get("answer_type") or "exactMatch"),
        })
    return out


def load_supergpqa_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load stratified `m-a-p/SuperGPQA` 10-choice samples (N=500)."""
    rows = _shuffled_slice(
        load_pinned_task_rows("m-a-p/supergpqa", cache_root=cache_root, manifest_path=manifest_path),
        limit=limit,
        seed=seed,
    )
    out: list[dict[str, Any]] = []
    for r in rows:
        options = list(r["options"])
        labels = [chr(ord("A") + i) for i in range(len(options))]
        opts = "\n".join(f"{lbl}) {opt}" for lbl, opt in zip(labels, options))
        out.append({
            "task_id": str(r["uuid"]),
            "prompt": f"{str(r['question']).strip()}\n\n{opts}\n\nAnswer with the option letter.",
            "answer": str(r["answer_letter"]).strip().upper(),
        })
    return out


def load_global_mmlu_lite_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    langs: tuple[str, ...] = ("en", "ar", "zh", "fr", "de", "es"),
    limit: int = 600,
) -> list[dict[str, Any]]:
    """Load `CohereLabs/Global-MMLU-Lite` across en/ar/zh/fr/de/es (N=600)."""
    rows = load_pinned_task_rows("coherelabs/global-mmlu-lite", cache_root=cache_root, manifest_path=manifest_path, allowed_langs=frozenset(langs))
    allowed = set(langs)
    filtered = [r for r in rows if not r.get("language") or str(r.get("language")) in allowed]
    if limit > 0:
        filtered = filtered[: int(limit)]
    return [
        {
            "task_id": str(r["sample_id"]),
            "language": str(r.get("language") or "en"),
            "prompt": (
                f"{str(r['question']).strip()}\n\n"
                f"A) {r['option_a']}\nB) {r['option_b']}\nC) {r['option_c']}\nD) {r['option_d']}\n\n"
                "Answer with the option letter."
            ),
            "answer": str(r["answer"]).strip().upper(),
        }
        for r in filtered
    ]


def load_arabic_mmlu_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load `MBZUAI/ArabicMMLU` samples (N=500)."""
    rows = _shuffled_slice(
        load_pinned_task_rows("mbzuai/arabicmmlu", cache_root=cache_root, manifest_path=manifest_path),
        limit=limit,
        seed=seed,
    )
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        opts = []
        for idx_o, col in enumerate(("Option 1", "Option 2", "Option 3", "Option 4", "Option 5")):
            if r.get(col) is not None and str(r.get(col)).strip():
                opts.append(f"{chr(ord('A') + idx_o)}) {r[col]}")
        opts_txt = "\n".join(opts)
        out.append({
            "task_id": str(r.get("ID") or f"arabic_mmlu_{idx:04d}"),
            "prompt": f"{str(r['Question']).strip()}\n\n{opts_txt}\n\nAnswer with the option letter.",
            "answer": str(r["Answer Key"]).strip().upper(),
        })
    return out


_LOCODIFF_PROMPT_SUFFIX = "_prompt.txt"
_LOCODIFF_EXPECTED_SUFFIX = "_expectedoutput.txt"


def hydrate_locodiff_cache(
    cache_root: Path,
    *,
    tarball_path: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    timeout_s: float = 120.0,
) -> Path:
    """Hydrate real git-history prompts from pinned `AbanteAI/LoCoDiff-bench` into offline cache.

    Reads `locodiff-250425/prompts/` (`*_prompt.txt`, `*_expectedoutput.txt`, and `metadata.json`)
    from either a pre-downloaded `--tarball` or the exact pinned GitHub archive tarball, and writes
    `data.jsonl` + `manifest_pin.json` atomically so eval runtime stays 100% offline.
    """
    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get("abanteai/locodiff-bench")
    if not isinstance(entry, Mapping):
        raise KeyError(f"Dataset 'abanteai/locodiff-bench' is not pinned in {manifest_path}")
    repo_id = str(entry["repo_id"])
    revision = str(entry["revision"])
    source_type = str(entry["source_type"])
    split = str(entry.get("split") or "test")

    ds_dir = _dataset_cache_subdir(Path(cache_root).expanduser(), "abanteai/locodiff-bench", revision)
    ds_dir.mkdir(parents=True, exist_ok=True)

    tmp_tar: Path | None = None
    try:
        if tarball_path is not None:
            archive_path = Path(tarball_path)
            if not archive_path.is_file():
                raise FileNotFoundError(f"LoCoDiff tarball not found: {archive_path}")
        else:
            url = f"https://codeload.github.com/{repo_id}/tar.gz/{revision}"
            req = urllib.request.Request(url, headers={"User-Agent": "strata-eval-hydrator/1.0"})
            fd, tmp_name = tempfile.mkstemp(prefix="locodiff-", suffix=".tar.gz")
            os.close(fd)
            tmp_tar = Path(tmp_name)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_tar.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out_f.write(chunk)
            archive_path = tmp_tar

        prompts_by_prefix: dict[str, str] = {}
        expected_by_prefix: dict[str, str] = {}
        meta_by_prefix: dict[str, dict[str, Any]] = {}

        with tarfile.open(archive_path, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                if ".." in parts or len(parts) < 4:
                    continue
                # Match `<top_dir>/locodiff-250425/prompts/<filename>` (strictly no nested subdirs)
                if parts[-3] != "locodiff-250425" or parts[-2] != "prompts":
                    continue
                fname = parts[-1]
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                text = fobj.read().decode("utf-8", errors="replace")
                if fname == "metadata.json":
                    meta_raw = json.loads(text)
                    batches = meta_raw if isinstance(meta_raw, list) else [meta_raw]
                    for batch in batches:
                        if not isinstance(batch, Mapping):
                            continue
                        for case in batch.get("benchmark_cases_added") or ():
                            if isinstance(case, Mapping) and case.get("benchmark_case_prefix"):
                                meta_by_prefix[str(case["benchmark_case_prefix"])] = dict(case)
                elif fname.endswith(_LOCODIFF_PROMPT_SUFFIX):
                    prefix = fname[: -len(_LOCODIFF_PROMPT_SUFFIX)]
                    prompts_by_prefix[prefix] = text
                elif fname.endswith(_LOCODIFF_EXPECTED_SUFFIX):
                    prefix = fname[: -len(_LOCODIFF_EXPECTED_SUFFIX)]
                    expected_by_prefix[prefix] = text

        if not prompts_by_prefix:
            raise ValueError(f"No locodiff-250425/prompts/*{_LOCODIFF_PROMPT_SUFFIX} files found in {archive_path}")

        missing_expected = sorted(set(prompts_by_prefix) - set(expected_by_prefix))
        if missing_expected:
            raise ValueError(f"LoCoDiff archive missing expectedoutput files for: {missing_expected[:5]}")

        rows_lines: list[str] = []
        for prefix in sorted(prompts_by_prefix):
            prompt_txt = prompts_by_prefix[prefix]
            expected_txt = expected_by_prefix[prefix]
            norm_exp = expected_txt.replace("\r\n", "\n").strip()
            if not prompt_txt.strip() or not norm_exp:
                raise ValueError(f"Empty LoCoDiff prompt or expected output for {prefix!r}")
            meta = meta_by_prefix.get(prefix) or {}
            tok_rung = int(meta.get("prompt_tokens") or max(1, len(prompt_txt) // 4))
            row: dict[str, Any] = {
                "task_id": prefix,
                "prompt": prompt_txt,
                "expected_patch_sha256": hashlib.sha256(norm_exp.encode("utf-8")).hexdigest(),
                "context_tokens_rung": tok_rung,
                "repo_name": str(meta.get("repo_name") or ""),
                "original_filename": str(meta.get("original_filename") or ""),
                "repo_commit_hash": str(meta.get("repo_commit_hash") or ""),
                "expected_tokens": int(meta.get("expected_tokens") or max(1, len(norm_exp) // 4)),
                "num_commits": int(meta.get("num_commits") or 0),
            }
            rows_lines.append(json.dumps(row, ensure_ascii=False))

        payload_bytes = ("\n".join(rows_lines) + "\n").encode("utf-8")
        rows_sha256 = hashlib.sha256(payload_bytes).hexdigest()

        # Remove any stale sibling *.jsonl files so _read_cached_rows loads only the hydrated set.
        for old_jf in ds_dir.glob("*.jsonl"):
            if old_jf.name != "data.jsonl":
                old_jf.unlink()

        data_tmp = ds_dir / "data.jsonl.tmp"
        data_tmp.write_bytes(payload_bytes)
        data_tmp.replace(ds_dir / "data.jsonl")

        pin_payload = {
            "dataset": "abanteai/locodiff-bench",
            "repo_id": repo_id,
            "revision": revision,
            "source_type": source_type,
            "split": split,
            "row_count": len(rows_lines),
            "rows_sha256": rows_sha256,
        }
        pin_tmp = ds_dir / "manifest_pin.json.tmp"
        pin_tmp.write_text(json.dumps(pin_payload, indent=2) + "\n", encoding="utf-8")
        pin_tmp.replace(ds_dir / "manifest_pin.json")
        return ds_dir
    finally:
        if tmp_tar is not None and tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass


TRACK4_SUBSET_FILES: dict[str, tuple[str, ...]] = {
    "ai4math/mathvista": (
        "data/testmini-00000-of-00001-725687bf7a18d64b.parquet",
    ),
    "rmt-team/babilong": (
        "data/qa1/64k.json",
        "data/qa1/128k.json",
        "data/qa2/64k.json",
        "data/qa3/64k.json",
        "data/qa4/64k.json",
        "data/qa5/64k.json",
    ),
    "facebook/bigobench": (
        "data/complexity_labels_full/complexity_labels_full_0-49.jsonl",
        "data/complexity_labels_full/complexity_labels_full_50-99.jsonl",
        "data/complexity_labels_full/complexity_labels_full_100-149.jsonl",
    ),
    "opengvlab/mm-niah": (
        "mm_niah_test/annotations/retrieval-image.jsonl",
        "mm_niah_test/annotations/counting-image.jsonl",
        "mm_niah_test/annotations/retrieval-text.jsonl",
    ),
}


def hydrate_mm_niah_images(
    ds_dir: Path,
    *,
    repo_id: str = "OpenGVLab/MM-NIAH",
    revision: str = "36ab1b884fe4b7f6160ecfd4484251026725a496",
    max_images: int = 160,
    timeout_s: float = 60.0,
    tar_path: Path | None = None,
) -> list[Path]:
    """Extract needed `images_list` image files for `opengvlab/mm-niah` into `ds_dir / 'images'`."""
    needed: set[str] = set()
    for jf in sorted(ds_dir.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for raw_ln in f:
                ln = raw_ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                imgs = obj.get("images_list")
                if isinstance(imgs, list):
                    for item in imgs:
                        if isinstance(item, str) and item.strip():
                            rel_item = item.strip().lstrip("./")
                            if rel_item.startswith("images/"):
                                rel_item = rel_item[len("images/"):]
                            needed.add(rel_item)
                if len(needed) >= max_images:
                    break
        if len(needed) >= max_images:
            break
    if not needed:
        return []

    images_root = (ds_dir / "images").resolve()
    images_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    remaining = {n for n in needed if not (images_root / n).is_file()}
    if not remaining:
        return [images_root / n for n in sorted(needed) if (images_root / n).is_file()]

    def _extract_stream(stream_obj: Any) -> None:
        with tarfile.open(fileobj=stream_obj, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                rel = member.name.lstrip("./")
                if rel.startswith("images/"):
                    rel = rel[len("images/"):]
                if rel not in remaining:
                    continue
                dest = (images_root / rel).resolve()
                if not dest.is_relative_to(images_root):
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                with src_f, dest.open("wb") as out_f:
                    out_f.write(src_f.read())
                extracted.append(dest)
                remaining.discard(rel)
                if not remaining:
                    break

    if tar_path is not None:
        with Path(tar_path).open("rb") as f_tar:
            _extract_stream(f_tar)
    else:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/mm_niah_test/images.tar.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "strata-eval-hydrator/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            _extract_stream(resp)
    return extracted


def hydrate_track4_subset_caches(
    cache_root: Path,
    *,
    dataset_keys: tuple[str, ...] | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    timeout_s: float = 60.0,
) -> dict[str, Path]:
    """Download bounded Track 4 subset files (parquet/json/jsonl) at pinned revisions in <60s."""
    manifest = load_manifest_lock(manifest_path)
    targets = dataset_keys or tuple(TRACK4_SUBSET_FILES.keys())
    out_dirs: dict[str, Path] = {}
    root = Path(cache_root).expanduser()

    for ds_key in targets:
        if ds_key not in TRACK4_SUBSET_FILES:
            raise KeyError(f"No bounded subset file list for {ds_key!r}")
        entry = manifest["datasets"].get(ds_key)
        if not isinstance(entry, Mapping):
            raise KeyError(f"Dataset {ds_key!r} is not pinned in {manifest_path}")
        repo_id = str(entry["repo_id"])
        revision = str(entry["revision"])
        source_type = str(entry["source_type"])
        ds_dir = _dataset_cache_subdir(root, ds_key, revision)
        ds_dir.mkdir(parents=True, exist_ok=True)

        for rel_path in TRACK4_SUBSET_FILES[ds_key]:
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{rel_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "strata-eval-hydrator/1.0"})
            dest = ds_dir / Path(rel_path).name
            if rel_path.endswith(".json"):
                dest = ds_dir / f"{Path(rel_path).parent.name}_{Path(rel_path).name}l"
                raw_bytes = urllib.request.urlopen(req, timeout=timeout_s).read()
                parsed = json.loads(raw_bytes.decode("utf-8"))
                rows = parsed if isinstance(parsed, list) else parsed.get("data", [parsed])
                dest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            elif ds_key == "opengvlab/mm-niah" and rel_path.endswith(".jsonl"):
                kept_lines: list[str] = []
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    while len(kept_lines) < 100:
                        raw_ln = resp.readline()
                        if not raw_ln:
                            break
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if ln:
                            kept_lines.append(ln)
                dest.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
            else:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp, dest.open("wb") as out_f:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        out_f.write(chunk)

        if ds_key == "opengvlab/mm-niah":
            hydrate_mm_niah_images(ds_dir, repo_id=repo_id, revision=revision, timeout_s=timeout_s)

        pin_payload = {
            "dataset": ds_key,
            "repo_id": repo_id,
            "revision": revision,
            "source_type": source_type,
            "split": str(entry.get("split") or "test"),
        }
        (ds_dir / "manifest_pin.json").write_text(json.dumps(pin_payload, indent=2) + "\n", encoding="utf-8")
        out_dirs[ds_key] = ds_dir
    return out_dirs

def hydrate_polyglot_cache(
    cache_root: Path,
    *,
    repo_dir: Path,
    per_lang: int = 10,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> Path:
    """Index local `Aider-AI/polyglot-benchmark` clone into pinned offline cache (`60` exercises across 6 langs)."""
    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get("aider-ai/polyglot-benchmark")
    if not isinstance(entry, Mapping):
        raise KeyError(f"Dataset 'aider-ai/polyglot-benchmark' is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    repo_id = str(entry["repo_id"])
    source_type = str(entry["source_type"])
    src = Path(repo_dir).expanduser()
    if not src.is_dir():
        raise FileNotFoundError(f"Polyglot benchmark clone not found: {src}")

    langs = ("cpp", "go", "java", "javascript", "python", "rust")
    test_cmds = {
        "cpp": "ctest --output-on-failure",
        "go": "go test ./...",
        "java": "./gradlew test",
        "javascript": "npm test",
        "python": "pytest",
        "rust": "cargo test",
    }
    rows_lines: list[str] = []
    for lang in langs:
        practice_dir = src / lang / "exercises" / "practice"
        if not practice_dir.is_dir():
            continue
        for ex_dir in sorted(p for p in practice_dir.iterdir() if p.is_dir())[: int(per_lang)]:
            inst_file = ex_dir / ".docs" / "instructions.md"
            if not inst_file.is_file():
                continue
            prompt_txt = inst_file.read_text(encoding="utf-8", errors="replace").strip()
            if not prompt_txt:
                continue
            rows_lines.append(
                json.dumps(
                    {
                        "task_id": f"{lang}/{ex_dir.name}",
                        "language": lang,
                        "prompt": prompt_txt,
                        "test_cmd": test_cmds[lang],
                    },
                    ensure_ascii=False,
                )
            )
    if not rows_lines:
        raise DatasetCacheMissingError(f"Zero polyglot-benchmark exercises found under {src}")

    ds_dir = _dataset_cache_subdir(Path(cache_root).expanduser(), "aider-ai/polyglot-benchmark", revision)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.jsonl").write_text("\n".join(rows_lines) + "\n", encoding="utf-8")
    pin_payload = {
        "dataset": "aider-ai/polyglot-benchmark",
        "repo_id": repo_id,
        "revision": revision,
        "source_type": source_type,
        "split": "test",
        "row_count": len(rows_lines),
    }
    (ds_dir / "manifest_pin.json").write_text(json.dumps(pin_payload, indent=2) + "\n", encoding="utf-8")
    return ds_dir

def hydrate_nolima_cache(
    cache_root: Path,
    *,
    repo_dir: Path,
    n_samples: int = 150,
    rungs: tuple[int, ...] = (64000, 128000, 200000, 260000, 400000),
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> Path:
    """Build pinned offline `adobe-research/NoLiMa` JSONL from real needlesets + rand_book haystacks."""
    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get("adobe-research/nolima")
    if not isinstance(entry, Mapping):
        raise KeyError(f"Dataset 'adobe-research/nolima' is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    repo_id = str(entry["repo_id"])
    source_type = str(entry["source_type"])

    src = Path(repo_dir).expanduser()
    needle_files = sorted((src / "data" / "needlesets").glob("needle_set*.json"))
    book_files = sorted((src / "data" / "haystack" / "rand_shuffle_long").glob("*.txt")) or sorted(
        (src / "data" / "haystack" / "rand_shuffle").glob("*.txt")
    )
    if not needle_files or not book_files:
        raise DatasetCacheMissingError(f"NoLiMa needlesets or haystacks missing under {src / 'data'}")

    books = [bf.read_text(encoding="utf-8", errors="replace") for bf in book_files]
    needle_specs: list[tuple[str, str, str, str]] = []
    for nf in needle_files:
        items = json.loads(nf.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            tmpl = str(item.get("task_template") or "{haystack}\n\nQuestion: {question}")
            needle_t = str(item.get("needle") or "")
            q_dict = item.get("questions") if isinstance(item.get("questions"), Mapping) else {}
            q_t = str(q_dict.get("onehop") or q_dict.get("twohop") or "")
            chars = list(item.get("character_set") or ["Yuki", "Stuart"])
            tests = item.get("tests") if isinstance(item.get("tests"), Mapping) else {}
            for t_name, t_obj in tests.items():
                args = list((t_obj or {}).get("input_args") or []) if isinstance(t_obj, Mapping) else []
                if not args or not needle_t or not q_t:
                    continue
                ch = str(chars[len(needle_specs) % len(chars)])
                n_str = needle_t.replace("{CHAR}", ch)
                q_str = q_t.replace("{CHAR}", ch)
                for i_a, a_val in enumerate(args, 1):
                    n_str = n_str.replace(f"{{{i_a}}}", str(a_val))
                    q_str = q_str.replace(f"{{{i_a}}}", str(a_val))
                if "{" in n_str or "{" in q_str:
                    continue
                needle_specs.append((f"{item.get('id', 'nl')}_{t_name}", tmpl, n_str, q_str + "|" + ch))

    if not needle_specs:
        raise DatasetCacheMissingError(f"Zero valid NoLiMa needle specs parsed under {src}")

    rows_lines: list[str] = []
    for idx in range(int(n_samples)):
        tid, tmpl, n_str, q_ch = needle_specs[idx % len(needle_specs)]
        q_str, answer = q_ch.rsplit("|", 1)
        rung = rungs[idx % len(rungs)]
        target_chars = int(rung) * 4
        book = books[idx % len(books)]
        while len(book) < target_chars:
            book = book + "\n" + books[(idx + 1) % len(books)]
        hay = book[:target_chars]
        mid = len(hay) // 2
        hay_with_needle = hay[:mid] + f"\n{n_str}\n" + hay[mid:]
        prompt = tmpl.replace("{haystack}", hay_with_needle).replace("{question}", q_str)
        rows_lines.append(
            json.dumps(
                {
                    "task_id": f"nolima_{rung}_{idx:04d}_{tid}",
                    "prompt": prompt,
                    "answer": answer,
                    "context_tokens_rung": int(rung),
                },
                ensure_ascii=False,
            )
        )

    ds_dir = _dataset_cache_subdir(Path(cache_root).expanduser(), "adobe-research/nolima", revision)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.jsonl").write_text("\n".join(rows_lines) + "\n", encoding="utf-8")
    (ds_dir / "manifest_pin.json").write_text(
        json.dumps({"dataset": "adobe-research/nolima", "repo_id": repo_id, "revision": revision, "source_type": source_type, "split": "test", "row_count": len(rows_lines)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return ds_dir


RULER_STANDARD_RUNGS: tuple[int, ...] = (64000, 128000, 320000, 480000)
RULER_STANDARD_TASK_FAMILIES: tuple[str, ...] = ("mk_niah", "mv_niah", "vt", "cwe_qa")
RULER_STANDARD_SAMPLES: int = 96


def _build_ruler_sample_row(
    *,
    idx: int,
    rung: int,
    family: str,
    niah_template: str,
    needle_fmt: str,
    filler_unit: str,
    word_keys: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    """Construct one deterministic RULER sample across `mk_niah`, `mv_niah`, `vt`, or `cwe_qa`."""
    target_chars = max(512, int(rung) * 4)
    k1 = word_keys[(idx * 97) % len(word_keys)]
    k2 = word_keys[(idx * 97 + 13) % len(word_keys)]
    k3 = word_keys[(idx * 97 + 29) % len(word_keys)]
    if k2 == k1:
        k2 = f"{k2}_alt"
    if k3 in (k1, k2):
        k3 = f"{k3}_aux"

    def _assemble_with_inserts(inserts: Sequence[str]) -> str:
        insert_block_len = sum(len(s) + 2 for s in inserts)
        filler_budget = max(len(filler_unit), target_chars - insert_block_len)
        n_segs = len(inserts) + 1
        seg_chars = max(len(filler_unit), filler_budget // n_segs)
        seg_reps = max(1, seg_chars // len(filler_unit))
        seg = (filler_unit * seg_reps)[:seg_chars]
        parts: list[str] = [seg]
        for ins in inserts:
            parts.append(f"\n{ins}\n")
            parts.append(seg)
        return "".join(parts)

    if family == "mk_niah":
        v1 = f"{rng.randint(1000000, 9999999)}"
        d1 = f"{rng.randint(1000000, 9999999)}"
        d2 = f"{rng.randint(1000000, 9999999)}"
        n_target = needle_fmt.format(type_needle_v="numbers", key=k1, value=v1)
        n_dist1 = needle_fmt.format(type_needle_v="numbers", key=k2, value=d1)
        n_dist2 = needle_fmt.format(type_needle_v="numbers", key=k3, value=d2)
        ctx = _assemble_with_inserts([n_dist1, n_target, n_dist2])
        prompt = niah_template.format(type_needle_v="numbers", context=ctx, query=k1)
        expected = [v1]
    elif family == "mv_niah":
        v1 = f"{rng.randint(1000000, 9999999)}"
        v2 = f"{rng.randint(1000000, 9999999)}"
        while v2 == v1:
            v2 = f"{rng.randint(1000000, 9999999)}"
        n1 = needle_fmt.format(type_needle_v="numbers", key=k1, value=v1)
        n2 = needle_fmt.format(type_needle_v="numbers", key=k1, value=v2)
        ctx = _assemble_with_inserts([n1, n2])
        prompt = niah_template.format(type_needle_v="numbers", context=ctx, query=k1)
        expected = [v1, v2]
    elif family == "vt":
        val = f"{rng.randint(1000000, 9999999)}"
        var_a = f"VAR_{idx}_A"
        var_b = f"VAR_{idx}_B"
        var_c = f"VAR_{idx}_C"
        hop1 = f"ASSIGN {var_a} = {val}."
        hop2 = f"ASSIGN {var_b} = {var_a}."
        hop3 = f"ASSIGN {var_c} = {var_b}."
        ctx = _assemble_with_inserts([hop1, hop2, hop3])
        prompt = (
            "Memorize the variable assignments dispersed in the text below and trace the final value.\n\n"
            f"{ctx}\n\n"
            f"Question: What is the numeric value of {var_c}? Reply with the exact number."
        )
        expected = [val]
    elif family == "cwe_qa":
        tag1 = f"CW_{k1}_{rng.randint(100, 999)}"
        tag2 = f"CW_{k2}_{rng.randint(100, 999)}"
        while tag2 == tag1:
            tag2 = f"CW_{k2}_{rng.randint(100, 999)}"
        dist = f"CW_{k3}_{rng.randint(100, 999)}"
        inserts = [
            f"Record token: {tag1}.",
            f"Record token: {tag2}.",
            f"Record token: {tag1}.",
            f"Record token: {dist}.",
            f"Record token: {tag2}.",
            f"Record token: {tag1}.",
            f"Record token: {tag2}.",
        ]
        ctx = _assemble_with_inserts(inserts)
        prompt = (
            "Identify the two most frequently repeated Record token identifiers in the document below.\n\n"
            f"{ctx}\n\n"
            "Question: List both most frequent Record token identifiers."
        )
        expected = [tag1, tag2]
    else:
        raise ValueError(f"Unsupported RULER task family: {family!r}")

    for needle in expected:
        if needle not in prompt:
            raise ValueError(
                f"RULER generated prompt truncated expected needle {needle!r} at idx={idx}, family={family}, rung={rung}"
            )
    return {
        "task_id": f"ruler_{family}_{rung}_{idx:04d}",
        "task_family": family,
        "prompt": prompt,
        "expected_needles": expected,
        "context_tokens_rung": int(rung),
    }


def hydrate_ruler_cache(
    cache_root: Path,
    *,
    repo_dir: Path,
    n_samples: int = RULER_STANDARD_SAMPLES,
    rungs: tuple[int, ...] = RULER_STANDARD_RUNGS,
    task_families: tuple[str, ...] = RULER_STANDARD_TASK_FAMILIES,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> Path:
    """Build pinned offline `NVIDIA/RULER` standardized n=96 (4 lengths x 4 task families x 6) JSONL."""
    import importlib.util

    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get("nvidia/ruler")
    if not isinstance(entry, Mapping):
        raise KeyError(f"Dataset 'nvidia/ruler' is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    repo_id = str(entry["repo_id"])
    source_type = str(entry["source_type"])

    src = Path(repo_dir).expanduser()
    synth_dir = src / "scripts" / "data" / "synthetic"
    const_file = synth_dir / "constants.py"
    niah_file = synth_dir / "niah.py"
    words_file = synth_dir / "json" / "english_words.json"
    if not (const_file.is_file() and niah_file.is_file() and words_file.is_file()):
        raise DatasetCacheMissingError(f"NVIDIA/RULER upstream assets missing under {synth_dir}")

    spec = importlib.util.spec_from_file_location("_ruler_constants", str(const_file))
    if spec is None or spec.loader is None:
        raise DatasetCacheMissingError(f"Unable to load RULER constants from {const_file}")
    const_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(const_mod)
    tasks_cfg = getattr(const_mod, "TASKS", None)
    if not isinstance(tasks_cfg, Mapping) or "niah" not in tasks_cfg or "template" not in tasks_cfg["niah"]:
        raise DatasetCacheMissingError(f"RULER TASKS['niah']['template'] missing in {const_file}")
    niah_template = str(tasks_cfg["niah"]["template"])

    niah_src = niah_file.read_text(encoding="utf-8", errors="replace")
    m_needle = re.search(r'needle\s*=\s*"([^"]+)"', niah_src)
    m_noise = re.search(r'(?:haystack|noise_sentence)\s*=\s*"([^"]+)"', niah_src)
    if not m_needle or not m_noise:
        raise DatasetCacheMissingError(f"Unable to parse needle/haystack from {niah_file}")
    needle_fmt = m_needle.group(1)
    filler_unit = m_noise.group(1) + " "

    words_raw = json.loads(words_file.read_text(encoding="utf-8"))
    if isinstance(words_raw, Mapping):
        word_keys = [str(v) for v in words_raw.values() if isinstance(v, str) and v.strip()] or [
            str(k) for k in words_raw.keys() if isinstance(k, str) and k.strip()
        ]
    elif isinstance(words_raw, list):
        word_keys = [str(k) for k in words_raw if isinstance(k, str) and k.strip()]
    else:
        word_keys = []
    if not word_keys:
        raise DatasetCacheMissingError(f"No English word keys found in {words_file}")
    if not rungs:
        raise ValueError("rungs must be non-empty")
    if not task_families:
        raise ValueError("task_families must be non-empty")

    rng = random.Random(42)
    rows_lines: list[str] = []
    n_fam = len(task_families)
    for idx in range(int(n_samples)):
        family = task_families[idx % n_fam]
        rung = rungs[(idx // n_fam) % len(rungs)]
        row = _build_ruler_sample_row(
            idx=idx,
            rung=int(rung),
            family=str(family),
            niah_template=niah_template,
            needle_fmt=needle_fmt,
            filler_unit=filler_unit,
            word_keys=word_keys,
            rng=rng,
        )
        rows_lines.append(json.dumps(row, ensure_ascii=False))

    ds_dir = _dataset_cache_subdir(Path(cache_root).expanduser(), "nvidia/ruler", revision)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.jsonl").write_text("\n".join(rows_lines) + "\n", encoding="utf-8")
    (ds_dir / "manifest_pin.json").write_text(
        json.dumps(
            {
                "dataset": "nvidia/ruler",
                "repo_id": repo_id,
                "revision": revision,
                "source_type": source_type,
                "split": "validation",
                "row_count": len(rows_lines),
                "rungs": [int(r) for r in rungs],
                "task_families": [str(f) for f in task_families],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ds_dir


def hydrate_seccodebench_cache(
    cache_root: Path,
    *,
    repo_dir: Path,
    limit: int = 120,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> Path:
    """Extract `alibaba/sec-code-bench` items directly from `.git` (NTFS colon-safe) into offline JSONL."""
    import subprocess

    manifest = load_manifest_lock(manifest_path)
    entry = manifest["datasets"].get("alibaba/sec-code-bench")
    if not isinstance(entry, Mapping):
        raise KeyError(f"Dataset 'alibaba/sec-code-bench' is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    repo_id = str(entry["repo_id"])
    source_type = str(entry["source_type"])

    src = Path(repo_dir).expanduser()
    if not (src / ".git").exists():
        raise DatasetCacheMissingError(f"alibaba/sec-code-bench .git missing under {src}")

    ls_proc = subprocess.run(
        ["git", "-C", str(src), "ls-tree", "-r", "--name-only", "HEAD", "datasets/benchmark"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    json_paths = [p.strip() for p in ls_proc.stdout.splitlines() if p.strip().endswith(".json") and not p.strip().endswith("-test.json")]
    rows_lines: list[str] = []
    for jp in sorted(json_paths):
        show_proc = subprocess.run(
            ["git", "-C", str(src), "show", f"HEAD:{jp}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=True,
        )
        data = json.loads(show_proc.stdout)
        if not isinstance(data, Mapping):
            continue
        for item_id, item in data.items():
            if not isinstance(item, Mapping):
                continue
            lang = str(item.get("language") or Path(jp).parent.name)
            prompt_rel = str(item.get("prompt") or "")
            prompt_txt = ""
            if prompt_rel:
                for suffix in ("", "Fix", "Hints"):
                    p_path = f"datasets/benchmark/{lang}/prompts/{prompt_rel}{suffix}.en-US"
                    p_proc = subprocess.run(
                        ["git", "-C", str(src), "show", f"HEAD:{p_path}"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15,
                        check=False,
                    )
                    if p_proc.returncode == 0 and p_proc.stdout.strip():
                        prompt_txt = p_proc.stdout.strip()
                        break
            if not prompt_txt:
                continue
            rows_lines.append(
                json.dumps(
                    {
                        "task_id": f"{lang}/{item_id}",
                        "language": lang,
                        "prompt": prompt_txt,
                        "cwe_id": str(item.get("template") or item_id),
                    },
                    ensure_ascii=False,
                )
            )
            if len(rows_lines) >= int(limit):
                break
        if len(rows_lines) >= int(limit):
            break

    if not rows_lines:
        raise DatasetCacheMissingError(f"Zero sec-code-bench items extracted from {src}")

    ds_dir = _dataset_cache_subdir(Path(cache_root).expanduser(), "alibaba/sec-code-bench", revision)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.jsonl").write_text("\n".join(rows_lines) + "\n", encoding="utf-8")
    (ds_dir / "manifest_pin.json").write_text(
        json.dumps({"dataset": "alibaba/sec-code-bench", "repo_id": repo_id, "revision": revision, "source_type": source_type, "split": "test", "row_count": len(rows_lines)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return ds_dir


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pinned offline eval dataset loader & hydrator.")
    parser.add_argument(
        "--hydrate-locodiff",
        action="store_true",
        help="Hydrate pinned AbanteAI/LoCoDiff-bench git-history prompts into offline cache.",
    )
    parser.add_argument(
        "--hydrate-track4-subsets",
        action="store_true",
        help="Hydrate bounded Track 4 parquet/jsonl subsets (MathVista, BABILong, BigOBench, MM-NIAH).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser(),
        help="Root offline dataset cache directory.",
    )
    parser.add_argument(
        "--hydrate-nolima",
        type=Path,
        default=None,
        help="Path to local adobe-research/NoLiMa clone to index into offline cache.",
    )
    parser.add_argument(
        "--hydrate-ruler",
        type=Path,
        default=None,
        help="Path to local NVIDIA/RULER clone to index into offline cache.",
    )
    parser.add_argument(
        "--hydrate-seccodebench",
        type=Path,
        default=None,
        help="Path to local alibaba/sec-code-bench clone to index into offline cache.",
    )
    parser.add_argument(
        "--hydrate-polyglot",
        type=Path,
        default=None,
        help="Path to local Aider-AI/polyglot-benchmark clone to index into offline cache.",
    )
    parser.add_argument(
        "--tarball",
        type=Path,
        default=None,
        help="Optional pre-downloaded LoCoDiff-bench archive tarball for air-gapped hydration.",
    )
    args = parser.parse_args(argv)
    if args.hydrate_locodiff:
        ds_dir = hydrate_locodiff_cache(args.cache_dir, tarball_path=args.tarball)
        rows = load_pinned_task_rows("abanteai/locodiff-bench", cache_root=args.cache_dir)
        print(f"Hydrated {len(rows)} LoCoDiff-bench rows into {ds_dir}")
        return 0
    if args.hydrate_nolima:
        ds_dir = hydrate_nolima_cache(args.cache_dir, repo_dir=args.hydrate_nolima)
        print(f"Hydrated adobe-research/nolima -> {ds_dir}")
        return 0
    if args.hydrate_ruler:
        ds_dir = hydrate_ruler_cache(args.cache_dir, repo_dir=args.hydrate_ruler)
        print(f"Hydrated nvidia/ruler -> {ds_dir}")
        return 0
    if args.hydrate_seccodebench:
        ds_dir = hydrate_seccodebench_cache(args.cache_dir, repo_dir=args.hydrate_seccodebench)
        print(f"Hydrated alibaba/sec-code-bench -> {ds_dir}")
        return 0
    if args.hydrate_polyglot:
        ds_dir = hydrate_polyglot_cache(args.cache_dir, repo_dir=args.hydrate_polyglot)
        print(f"Hydrated aider-ai/polyglot-benchmark -> {ds_dir}")
        return 0
    if args.hydrate_track4_subsets:
        dirs = hydrate_track4_subset_caches(args.cache_dir)
        for k, d in dirs.items():
            print(f"Hydrated {k} -> {d}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())


def load_polyglot_exec_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    limit: int = 60,
    languages: tuple[str, ...] = ("python", "cpp"),
) -> list[dict[str, Any]]:
    """Load Aider Polyglot exercises from offline repo (default py+cpp=60; full 6-lang=225)."""
    root = Path(cache_root) if cache_root else Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    repo_dir = root / "repos" / "polyglot-benchmark"
    lang_order = tuple(str(lg).lower() for lg in languages)
    lang_set = set(lang_order)
    out: list[dict[str, Any]] = []
    if repo_dir.is_dir():
        for lang in lang_order:
            practice_dir = repo_dir / lang / "exercises" / "practice"
            if not practice_dir.is_dir():
                continue
            for ex_dir in sorted(p for p in practice_dir.iterdir() if p.is_dir()):
                docs_md = ex_dir / ".docs" / "instructions.md"
                if not docs_md.is_file():
                    continue
                instr = docs_md.read_text(encoding="utf-8", errors="replace").strip()
                append_md = ex_dir / ".docs" / "instructions.append.md"
                if append_md.is_file():
                    instr += "\n\n" + append_md.read_text(encoding="utf-8", errors="replace").strip()
                if lang == "python":
                    stubs = [p for p in sorted(ex_dir.glob("*.py")) if not p.name.endswith("_test.py")]
                    tests = sorted(ex_dir.glob("*_test.py"))
                elif lang == "cpp":
                    stubs = [p for p in sorted(ex_dir.glob("*.h")) + sorted(ex_dir.glob("*.cpp")) if not p.name.endswith("_test.cpp")]
                    tests = sorted(ex_dir.glob("*_test.cpp"))
                elif lang == "go":
                    stubs = [p for p in sorted(ex_dir.glob("*.go")) if not p.name.endswith("_test.go")]
                    tests = sorted(ex_dir.glob("*_test.go"))
                elif lang == "javascript":
                    stubs = [p for p in sorted(ex_dir.glob("*.js")) if not p.name.endswith(".spec.js")]
                    tests = sorted(ex_dir.glob("*.spec.js"))
                elif lang == "rust":
                    stubs = sorted((ex_dir / "src").glob("*.rs"))
                    tests = sorted((ex_dir / "tests").glob("*.rs"))
                elif lang == "java":
                    stubs = sorted((ex_dir / "src" / "main").rglob("*.java"))
                    tests = sorted((ex_dir / "src" / "test").rglob("*.java"))
                else:
                    continue
                if not stubs or not tests:
                    continue
                stub_blobs = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in stubs}
                fence = "javascript" if lang == "javascript" else lang
                stub_txt = "\n\n".join(f"File `{name}`:\n```{fence}\n{code}\n```" for name, code in stub_blobs.items())
                ref_test_txt = ""
                if lang == "cpp" and tests:
                    test_code = tests[0].read_text(encoding="utf-8", errors="replace")
                    ref_test_txt = f"\n\nReference test suite `{tests[0].name}` (read-only; defines exact required namespace, function/class signatures, and types):\n```cpp\n{test_code}\n```"
                    block_instr = "Respond with two ```cpp ... ``` code blocks: first the complete header file, then the complete .cpp implementation file."
                else:
                    block_instr = f"Respond with the complete file(s) inside ```{fence} ... ``` code block(s)."
                prompt = (
                    f"{instr}\n\n{stub_txt}{ref_test_txt}\n\n"
                    f"Implement the complete {lang.upper()} solution matching the exact file/symbol signatures above. "
                    f"{block_instr}"
                )
                out.append({
                    "task_id": f"polyglot_{lang}_{ex_dir.name}",
                    "slug": ex_dir.name,
                    "language": lang,
                    "prompt": prompt,
                    "exercise_dir": str(ex_dir),
                    "stub_files": list(stub_blobs.keys()),
                    "test_files": [p.name for p in tests],
                })
                if limit > 0 and len(out) >= limit:
                    return out
        if out:
            return out

    rows = load_deep_context_samples("aider-ai/polyglot-benchmark", cache_root=root, manifest_path=manifest_path, limit=max(limit * 4, 240))
    filtered = [r for r in rows if str(r.get("language", "")).lower() in lang_set]
    return filtered[:limit] if limit > 0 else filtered
