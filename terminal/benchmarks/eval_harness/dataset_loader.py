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

import json
import os
import re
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
        raise KeyError(f"Dataset {dataset_key!r} is not pinned in {manifest_path}")
    revision = str(entry["revision"])
    expected_repo_id = str(entry["repo_id"])
    expected_source_type = str(entry["source_type"])

    resolved_root = cache_root or Path(os.environ.get("AGX_DATASET_CACHE_DIR", "~/.cache/strata-eval")).expanduser()
    ds_dir = _dataset_cache_subdir(Path(resolved_root), dataset_key, revision)
    if not ds_dir.is_dir():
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


def _read_cached_rows(ds_dir: Path) -> list[dict[str, Any]]:
    jsonl_files = sorted(ds_dir.glob("*.jsonl"))
    if jsonl_files:
        rows: list[dict[str, Any]] = []
        for jf in jsonl_files:
            for raw_ln in jf.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if ln:
                    rows.append(json.loads(ln))
        return rows

    parquet_files = sorted(ds_dir.glob("*.parquet"))
    if parquet_files:
        import pyarrow.parquet as pq

        out: list[dict[str, Any]] = []
        for pf in parquet_files:
            table = pq.read_table(pf)
            out.extend(table.to_pylist())
        return out

    hf_disk_marker = ds_dir / "dataset_info.json"
    if hf_disk_marker.is_file():
        import datasets as hf_datasets

        ds = hf_datasets.load_from_disk(str(ds_dir))
        return [dict(item) for item in ds]

    raise DatasetCacheMissingError(f"No cached .jsonl, .parquet, or HF arrow files found in {ds_dir}")


def load_openai_mrcr_samples(
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
    rungs: tuple[int, ...] | None = None,
    needle_counts: tuple[int, ...] = (2, 4, 8),
    concurrency: int = 1,
) -> list[MRCRSample]:
    """Load real cached `openai/mrcr` multi-needle disambiguation samples; fail hard if cache missing."""
    ds_dir, entry = resolve_pinned_dataset_dir("openai/mrcr", cache_root=cache_root, manifest_path=manifest_path)
    raw_rows = _read_cached_rows(ds_dir)
    if not raw_rows:
        raise DatasetCacheMissingError(f"Cached openai/mrcr dataset in {ds_dir} contains 0 rows")

    allowed_rungs = set(rungs) if rungs is not None else set(int(x) for x in entry["context_rungs"])
    allowed_needles = set(int(x) for x in needle_counts)
    samples: list[MRCRSample] = []

    for idx, row in enumerate(raw_rows):
        n_needles = int(row.get("n_needles", 0))
        rung = int(row.get("context_tokens_rung") or row.get("n_tokens_rung") or 0)
        if n_needles not in allowed_needles or rung not in allowed_rungs:
            continue
        prompt = row.get("prompt")
        answer = str(row.get("answer") or "").strip()
        prefix_tok = str(row.get("random_string_to_prepend") or "").strip()
        if not prompt or not answer:
            raise ValueError(f"Malformed openai/mrcr row at index {idx}: missing prompt or answer")
        tid = str(row.get("task_id") or f"mrcr_{rung}_{n_needles}n_{idx:05d}")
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

    if not samples:
        raise DatasetCacheMissingError(
            f"Zero openai/mrcr samples matched rungs={sorted(allowed_rungs)} needles={sorted(allowed_needles)} in {ds_dir}"
        )
    return samples


def load_pinned_task_rows(
    dataset_key: str,
    *,
    cache_root: Path | None = None,
    manifest_path: Path = MANIFEST_LOCK_PATH,
) -> list[dict[str, Any]]:
    """Load and validate rows for any pinned dataset in `manifest.lock.json`, failing hard on missing cache."""
    ds_dir, entry = resolve_pinned_dataset_dir(dataset_key, cache_root=cache_root, manifest_path=manifest_path)
    rows = _read_cached_rows(ds_dir)
    if not rows:
        raise DatasetCacheMissingError(f"Cached dataset {dataset_key} in {ds_dir} contains 0 rows")
    req_fields = [str(f) for f in entry.get("required_fields", [])]
    for idx, row in enumerate(rows):
        missing = [f for f in req_fields if f not in row or row[f] is None]
        if missing:
            raise ValueError(f"Dataset {dataset_key} row {idx} missing required fields: {missing}")
    return rows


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
            raise ValueError(f"LiveCodeBench row {idx} has empty public_test_cases")
        starter = str(r.get("starter_code") or "").strip()
        prompt = str(r["question_content"]).strip()
        if starter:
            prompt = f"{prompt}\n\nStarter code:\n```python\n{starter}\n```"
        out.append({
            "task_id": str(r["question_id"]),
            "prompt": prompt,
            "test_cases": cases,
        })
    return out
