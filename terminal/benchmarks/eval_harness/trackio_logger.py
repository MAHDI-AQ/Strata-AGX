#!/usr/bin/env python3
"""Optional Local-First `trackio` Experiment Logger Adapter.

Wraps `gradio-app/trackio` when installed (`import trackio`), configuring `TRACKIO_DIR`
strictly from:
  1. explicit `trackio_dir` argument
  2. `STRATA_TRACKIO_DIR` environment variable
  3. `TRACKIO_DIR` environment variable
  4. `~/.cache/strata-trackio` default

When `trackio` is not installed, gracefully degrades to a local stdlib SQLite database
at `<trackio_dir>/<project>.db` with a clean read-only SQL query helper for agents.
Zero hardcoded user paths, zero cloud account required, and secret/banned-model guards.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Mapping, Sequence
import uuid

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.eval_harness.dataset_loader import assert_no_banned_model_identifier

_SAFE_PROJECT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SECRET_KEY_RE = re.compile(r"(api[_-]?key|secret|password|auth[_-]?token|bearer)", re.IGNORECASE)
_READONLY_SQL_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN|PRAGMA)\b", re.IGNORECASE)


def is_trackio_available() -> bool:
    """Return True iff `trackio` is importable in the active Python environment."""
    return importlib.util.find_spec("trackio") is not None


def resolve_trackio_dir(trackio_dir: Path | str | None = None) -> Path:
    """Resolve configurable local Trackio directory with zero hardcoded user paths."""
    if trackio_dir is not None and str(trackio_dir).strip():
        return Path(trackio_dir).expanduser()
    env_strata = os.environ.get("STRATA_TRACKIO_DIR", "").strip()
    if env_strata:
        return Path(env_strata).expanduser()
    env_trackio = os.environ.get("TRACKIO_DIR", "").strip()
    if env_trackio:
        return Path(env_trackio).expanduser()
    return Path("~/.cache/strata-trackio").expanduser()


def _sanitize_project_name(project: str) -> str:
    cleaned = _SAFE_PROJECT_RE.sub("-", (project or "").strip()).strip("-.")
    if not cleaned:
        raise ValueError("Trackio project name must be non-empty")
    return cleaned


def _sanitize_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = str(k)
        if _SECRET_KEY_RE.search(key):
            continue
        if isinstance(v, (bool, int, str)) or v is None:
            out[key] = v
        elif isinstance(v, float):
            if math.isfinite(v):
                out[key] = v
        elif isinstance(v, Mapping):
            out[key] = json.dumps(_sanitize_mapping(v), sort_keys=True)
        else:
            out[key] = str(v)
    return out


class TrackioArmLogger:
    """Local-first per-arm metrics logger with `trackio` native backend + SQLite fallback."""

    def __init__(
        self,
        *,
        project: str = "strata-frontier-eval",
        run_name: str | None = None,
        config: Mapping[str, Any] | None = None,
        trackio_dir: Path | str | None = None,
        prefer_native: bool = True,
    ) -> None:
        self.project = _sanitize_project_name(project)
        self.trackio_dir = resolve_trackio_dir(trackio_dir)
        self.trackio_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = (run_name or f"run-{uuid.uuid4().hex[:8]}").strip()
        self.run_id = f"{self.run_name}-{uuid.uuid4().hex[:6]}"

        safe_cfg = _sanitize_mapping(config or {})
        model_val = safe_cfg.get("model")
        if isinstance(model_val, str) and model_val.strip():
            assert_no_banned_model_identifier(model_val)
        self.config = safe_cfg

        self._use_native = bool(prefer_native and is_trackio_available())
        self.backend = "trackio" if self._use_native else "sqlite_fallback"
        self._trackio_mod: Any = None
        self.db_path = self.trackio_dir / f"{self.project}.db"
        self._conn: sqlite3.Connection | None = None
        self._step = 0

        if self._use_native:
            os.environ["TRACKIO_DIR"] = str(self.trackio_dir)
            import trackio  # type: ignore[import-not-found]

            self._trackio_mod = trackio
            self._trackio_mod.init(
                project=self.project,
                name=self.run_name,
                config=self.config,
            )
        else:
            self._conn = sqlite3.connect(str(self.db_path))
            self._init_sqlite_schema()
            self._conn.execute(
                "INSERT INTO runs (run_id, project, run_name, created_at, config_json) VALUES (?, ?, ?, ?, ?)",
                (
                    self.run_id,
                    self.project,
                    self.run_name,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(self.config, sort_keys=True),
                ),
            )
            self._conn.commit()

    def _init_sqlite_schema(self) -> None:
        assert self._conn is not None
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                run_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                config_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON metrics(run_id, step);
            """
        )

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> dict[str, Any]:
        """Log a single per-arm metric dictionary and return the sanitized payload."""
        clean = _sanitize_mapping(metrics)
        eff_step = self._step if step is None else int(step)
        self._step = eff_step + 1

        if self._use_native and self._trackio_mod is not None:
            self._trackio_mod.log(clean, step=eff_step)
        else:
            assert self._conn is not None
            self._conn.execute(
                "INSERT INTO metrics (run_id, step, timestamp, metrics_json) VALUES (?, ?, ?, ?)",
                (
                    self.run_id,
                    eff_step,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(clean, sort_keys=True),
                ),
            )
            self._conn.commit()
        return {"backend": self.backend, "step": eff_step, "metrics": clean}

    def finish(self) -> None:
        if self._use_native and self._trackio_mod is not None:
            try:
                self._trackio_mod.finish()
            except Exception:
                pass
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "TrackioArmLogger":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.finish()


def query_metrics_sqlite(
    project: str,
    sql: str,
    *,
    trackio_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run a read-only SQL query against the local Trackio SQLite database."""
    if not _READONLY_SQL_RE.match(sql or ""):
        raise ValueError("Only read-only SELECT/WITH/EXPLAIN/PRAGMA queries are permitted")
    safe_proj = _sanitize_project_name(project)
    db_path = resolve_trackio_dir(trackio_dir) / f"{safe_proj}.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"Trackio SQLite DB not found: {db_path}")
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _load_metrics_arg(raw_m: str) -> Any:
    """Parse `--metrics-json` as inline JSON or path to a JSON file safely across OSes."""
    stripped = (raw_m or "").lstrip()
    if stripped.startswith(("{", "[")):
        return json.loads(raw_m)
    try:
        cand = Path(raw_m)
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    except OSError:
        pass
    return json.loads(raw_m)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optional local-first Trackio metric logger & SQL query helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("log", help="Log a JSON metric payload for one run arm")
    p_log.add_argument("--project", default="strata-frontier-eval")
    p_log.add_argument("--name", required=True)
    p_log.add_argument("--metrics-json", required=True, help="JSON object or path to JSON file")
    p_log.add_argument("--config-json", default="{}", help="Optional run config JSON object")
    p_log.add_argument("--trackio-dir", default=None)

    p_q = sub.add_parser("query", help="Run a read-only SQL query against local SQLite DB")
    p_q.add_argument("--project", default="strata-frontier-eval")
    p_q.add_argument("--sql", required=True)
    p_q.add_argument("--trackio-dir", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "log":
        raw_m = args.metrics_json
        metrics = _load_metrics_arg(raw_m)
        cfg = json.loads(args.config_json)
        with TrackioArmLogger(
            project=args.project,
            run_name=args.name,
            config=cfg,
            trackio_dir=args.trackio_dir,
        ) as logger:
            res = logger.log(metrics)
            print(json.dumps({"db_path": str(logger.db_path), **res}, indent=2))
        return 0

    rows = query_metrics_sqlite(args.project, args.sql, trackio_dir=args.trackio_dir)
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
