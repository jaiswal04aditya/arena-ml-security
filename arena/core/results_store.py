"""SQLite + Parquet persistent results store keyed by config hash."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    config_hash TEXT NOT NULL,
    experiment_name TEXT,
    stage TEXT NOT NULL,
    mode TEXT,
    modality TEXT,
    dataset TEXT,
    model_name TEXT,
    seed INTEGER,
    primary_metric TEXT,
    clean_score REAL,
    clean_accuracy REAL,
    macro_f1 REAL,
    latency_ms REAL,
    config_json TEXT,
    library_versions_json TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attack_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    modality TEXT,
    dataset TEXT,
    model_name TEXT,
    seed INTEGER,
    attack_name TEXT NOT NULL,
    family TEXT NOT NULL,
    access TEXT,
    epsilon REAL,
    status TEXT NOT NULL,
    reason TEXT,
    clean_metric REAL,
    robust_metric REAL,
    attack_success_rate REAL,
    queries_used INTEGER,
    elapsed_seconds REAL,
    constraint_valid INTEGER,
    owasp_id TEXT,
    severity_score REAL,
    severity_band TEXT,
    impact REAL,
    exploitability REAL,
    k_score REAL,
    c_score REAL,
    v_score REAL,
    details_json TEXT,
    library_versions_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS defence_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    modality TEXT,
    dataset TEXT,
    model_name TEXT,
    seed INTEGER,
    defence_combo TEXT NOT NULL,
    clean_accuracy REAL,
    robust_accuracy REAL,
    tradeoff_index REAL,
    latency_ms REAL,
    is_pareto INTEGER,
    details_json TEXT,
    library_versions_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS selfplay_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    modality TEXT,
    dataset TEXT,
    model_name TEXT,
    seed INTEGER,
    round_num INTEGER NOT NULL,
    defence_name TEXT NOT NULL,
    attack_name TEXT NOT NULL,
    adaptive INTEGER NOT NULL,
    clean_metric REAL,
    robust_metric REAL,
    severity_score REAL,
    severity_band TEXT,
    queries_used INTEGER,
    details_json TEXT,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id(prefix: str = "run") -> str:
    """Generate a compact unique run ID."""
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


class ResultsStore:
    """Stores experiment records in SQLite and exports mirror Parquet tables."""

    def __init__(self, db_path: str | Path = "outputs/arena_results.db", parquet_dir: str | Path = "outputs/parquet") -> None:
        self.db_path = Path(db_path)
        self.parquet_dir = Path(parquet_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Commit (or roll back) AND close. sqlite3's own `with conn` only commits, leaving the file
        open until garbage collection, which on Windows blocks deleting or rebuilding the database."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _sync_parquet(self, table: str) -> Path:
        df = self.read_table(table)
        out_path = self.parquet_dir / f"{table}.parquet"
        df.to_parquet(out_path, index=False)
        return out_path

    def log_run(
        self,
        *,
        run_id: str,
        config_hash: str,
        experiment_name: str,
        stage: str,
        mode: str,
        modality: str,
        dataset: str,
        model_name: str,
        seed: int,
        primary_metric: str,
        clean_score: float,
        clean_accuracy: float,
        macro_f1: float,
        latency_ms: float,
        config_dict: dict[str, Any],
        library_versions: dict[str, str],
        metadata: dict[str, Any] | None = None,
        sync_parquet: bool = True,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, config_hash, experiment_name, stage, mode, modality,
                    dataset, model_name, seed, primary_metric, clean_score,
                    clean_accuracy, macro_f1, latency_ms, config_json,
                    library_versions_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    config_hash,
                    experiment_name,
                    stage,
                    mode,
                    modality,
                    dataset,
                    model_name,
                    int(seed),
                    primary_metric,
                    float(clean_score),
                    float(clean_accuracy),
                    float(macro_f1),
                    float(latency_ms),
                    json.dumps(config_dict, sort_keys=True, default=str),
                    json.dumps(library_versions, sort_keys=True),
                    json.dumps(metadata or {}, sort_keys=True, default=str),
                    _utc_now(),
                ),
            )
        if sync_parquet:
            self._sync_parquet("runs")

    def log_attack_result(
        self,
        *,
        run_id: str,
        config_hash: str,
        modality: str,
        dataset: str,
        model_name: str,
        seed: int,
        attack_name: str,
        family: str,
        access: str,
        epsilon: float | None,
        status: str,
        reason: str = "",
        clean_metric: float | None = None,
        robust_metric: float | None = None,
        attack_success_rate: float | None = None,
        queries_used: int = 0,
        elapsed_seconds: float = 0.0,
        constraint_valid: bool | None = None,
        owasp_id: str = "",
        severity_score: float | None = None,
        severity_band: str = "",
        impact: float | None = None,
        exploitability: float | None = None,
        k_score: float | None = None,
        c_score: float | None = None,
        v_score: float | None = None,
        details: dict[str, Any] | None = None,
        library_versions: dict[str, str] | None = None,
        sync_parquet: bool = True,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO attack_results (
                    run_id, config_hash, modality, dataset, model_name, seed,
                    attack_name, family, access, epsilon, status, reason,
                    clean_metric, robust_metric, attack_success_rate,
                    queries_used, elapsed_seconds, constraint_valid,
                    owasp_id, severity_score, severity_band, impact,
                    exploitability, k_score, c_score, v_score,
                    details_json, library_versions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    config_hash,
                    modality,
                    dataset,
                    model_name,
                    int(seed),
                    attack_name,
                    family,
                    access,
                    float(epsilon) if epsilon is not None else None,
                    status,
                    reason,
                    float(clean_metric) if clean_metric is not None else None,
                    float(robust_metric) if robust_metric is not None else None,
                    float(attack_success_rate) if attack_success_rate is not None else None,
                    int(queries_used),
                    float(elapsed_seconds),
                    None if constraint_valid is None else int(bool(constraint_valid)),
                    owasp_id,
                    float(severity_score) if severity_score is not None else None,
                    severity_band,
                    float(impact) if impact is not None else None,
                    float(exploitability) if exploitability is not None else None,
                    float(k_score) if k_score is not None else None,
                    float(c_score) if c_score is not None else None,
                    float(v_score) if v_score is not None else None,
                    json.dumps(details or {}, sort_keys=True, default=str),
                    json.dumps(library_versions or {}, sort_keys=True),
                    _utc_now(),
                ),
            )
        if sync_parquet:
            self._sync_parquet("attack_results")

    def log_defence_result(
        self,
        *,
        run_id: str,
        config_hash: str,
        modality: str,
        dataset: str,
        model_name: str,
        seed: int,
        defence_combo: str,
        clean_accuracy: float,
        robust_accuracy: float,
        tradeoff_index: float,
        latency_ms: float,
        is_pareto: bool,
        details: dict[str, Any] | None = None,
        library_versions: dict[str, str] | None = None,
        sync_parquet: bool = True,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO defence_results (
                    run_id, config_hash, modality, dataset, model_name, seed,
                    defence_combo, clean_accuracy, robust_accuracy,
                    tradeoff_index, latency_ms, is_pareto,
                    details_json, library_versions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    config_hash,
                    modality,
                    dataset,
                    model_name,
                    int(seed),
                    defence_combo,
                    float(clean_accuracy),
                    float(robust_accuracy),
                    float(tradeoff_index),
                    float(latency_ms),
                    int(bool(is_pareto)),
                    json.dumps(details or {}, sort_keys=True, default=str),
                    json.dumps(library_versions or {}, sort_keys=True),
                    _utc_now(),
                ),
            )
        if sync_parquet:
            self._sync_parquet("defence_results")

    def log_selfplay_round(
        self,
        *,
        run_id: str,
        config_hash: str,
        modality: str,
        dataset: str,
        model_name: str,
        seed: int,
        round_num: int,
        defence_name: str,
        attack_name: str,
        adaptive: bool,
        clean_metric: float,
        robust_metric: float,
        severity_score: float,
        severity_band: str,
        queries_used: int = 0,
        details: dict[str, Any] | None = None,
        sync_parquet: bool = True,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO selfplay_rounds (
                    run_id, config_hash, modality, dataset, model_name, seed,
                    round_num, defence_name, attack_name, adaptive,
                    clean_metric, robust_metric, severity_score, severity_band,
                    queries_used, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    config_hash,
                    modality,
                    dataset,
                    model_name,
                    int(seed),
                    int(round_num),
                    defence_name,
                    attack_name,
                    int(bool(adaptive)),
                    float(clean_metric),
                    float(robust_metric),
                    float(severity_score),
                    severity_band,
                    int(queries_used),
                    json.dumps(details or {}, sort_keys=True, default=str),
                    _utc_now(),
                ),
            )
        if sync_parquet:
            self._sync_parquet("selfplay_rounds")

    def read_table(self, table: str, config_hash: str | None = None) -> pd.DataFrame:
        """Load a store table as a pandas DataFrame, optionally filtered by config hash."""
        allowed = {"runs", "attack_results", "defence_results", "selfplay_rounds"}
        if table not in allowed:
            raise ValueError(f"Unknown table '{table}'. Allowed: {sorted(allowed)}")
        query = f"SELECT * FROM {table}"
        params: tuple[Any, ...] = ()
        if config_hash is not None:
            query += " WHERE config_hash = ?"
            params = (config_hash,)
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def sync_all_parquet(self) -> list[Path]:
        """Export all tables to Parquet files."""
        return [
            self._sync_parquet(t)
            for t in ("runs", "attack_results", "defence_results", "selfplay_rounds")
        ]
