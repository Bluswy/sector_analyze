from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
import yaml

from app.main import create_app


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _build_config_dir(tmp_path: Path) -> tuple[Path, Path]:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = tmp_path / "config"
    db_path = tmp_path / "persist.db"

    example = _read_yaml(root / "config" / "config.example.yaml")
    local = _read_yaml(root / "config" / "config.local.yaml")

    example["storage"]["sqlite_path"] = str(db_path)
    example["news_sources"]["rss_feeds"] = []
    example["news_sources"]["enable_exchange_scrapers"] = False
    example["refresh"]["use_synthetic_fallback"] = False
    example["refresh"]["max_sectors"] = 12
    example["refresh"]["max_symbols_per_sector"] = 8

    _write_yaml(cfg_dir / "config.example.yaml", example)
    _write_yaml(cfg_dir / "config.local.yaml", local)
    return cfg_dir, db_path


def test_refresh_is_incremental_and_upserted(tmp_path: Path) -> None:
    cfg_dir, db_path = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    r1 = client.post("/api/v1/refresh/daily?market=A")
    assert r1.status_code == 200
    assert r1.json()["status"] == "success"

    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "exports" / "sector_lists" / "A_ths_index_all_for_analysis.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        csv_ids = {
            str((row or {}).get("sector_id") or "").strip()
            for row in reader
            if str((row or {}).get("sector_id") or "").strip()
        }

    with sqlite3.connect(str(db_path)) as conn:
        c1 = conn.execute("SELECT COUNT(*) FROM price_daily WHERE market='A'").fetchone()[0]
        s1 = conn.execute("SELECT COUNT(*) FROM sector_score_daily WHERE market='A'").fetchone()[0]
        cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(sector_score_daily)").fetchall()
        }
        required_cols = {
            "strength_score",
            "entry_score",
            "composite_score",
            "action",
            "target_weight",
            "hot_score",
            "is_trade_tag",
            "exit_signal",
            "exit_signal_count",
            "p_trend",
            "p_rot",
            "p_turb",
            "pen_crowd",
            "pen_gate",
            "pen_mom",
            "strength_rank",
            "composite_rank",
        }
        assert required_cols.issubset(cols)
        sample = conn.execute(
            """
            SELECT strength_score,entry_score,composite_score,action,target_weight,hot_score,exit_signal
            FROM sector_score_daily
            WHERE market='A'
            LIMIT 1
            """
        ).fetchone()
        assert sample is not None
        catalog_ids = {
            str(r[0])
            for r in conn.execute(
                "SELECT sector_id FROM sector_universe_catalog WHERE market='A'"
            ).fetchall()
        }
        sources = {
            str(r[0])
            for r in conn.execute(
                "SELECT DISTINCT source FROM sector_universe_catalog WHERE market='A'"
            ).fetchall()
        }

    assert catalog_ids == csv_ids
    assert sources == {"csv.universe_files.a"}

    r2 = client.post("/api/v1/refresh/daily?market=A")
    assert r2.status_code == 200
    assert r2.json()["status"] == "success"
    assert r2.json()["markets"]["A"]["skipped"] is True
    assert r2.json()["markets"]["A"]["reason"] == "latest_trade_day_already_refreshed"

    with sqlite3.connect(str(db_path)) as conn:
        c2 = conn.execute("SELECT COUNT(*) FROM price_daily WHERE market='A'").fetchone()[0]
        s2 = conn.execute("SELECT COUNT(*) FROM sector_score_daily WHERE market='A'").fetchone()[0]

    # second refresh should not explode row counts via duplicates.
    assert c2 >= c1
    assert s2 == s1
