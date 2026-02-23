from __future__ import annotations

from pathlib import Path
import time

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


def _build_config_dir(tmp_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = tmp_path / "config"
    example = _read_yaml(root / "config" / "config.example.yaml")
    local = _read_yaml(root / "config" / "config.local.yaml")

    example["storage"]["sqlite_path"] = str(tmp_path / "monitor.db")
    example["news_sources"]["rss_feeds"] = []
    example["news_sources"]["enable_exchange_scrapers"] = False
    example["refresh"]["use_synthetic_fallback"] = False
    example["refresh"]["max_sectors"] = 12
    example["refresh"]["max_symbols_per_sector"] = 8

    _write_yaml(cfg_dir / "config.example.yaml", example)
    _write_yaml(cfg_dir / "config.local.yaml", local)
    return cfg_dir


def test_refresh_then_snapshot(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    refresh = client.post("/api/v1/refresh/daily")
    assert refresh.status_code == 200
    assert refresh.json()["status"] == "success"

    snapshot = client.get("/api/v1/snapshot")
    assert snapshot.status_code == 200
    payload = snapshot.json()
    assert len(payload["markets"]) == 3
    for market in payload["markets"]:
        assert len(market["top_sectors"]) <= 10
        for sec in market["top_sectors"]:
            assert "selection_reasons" in sec
            assert "news_reasons" in sec
            assert "short_term_score" in sec
            assert "long_term_score" in sec
            assert "strength_score" in sec
            assert "entry_score" in sec
            assert "composite_score" in sec
            assert "action" in sec
            assert "target_weight" in sec
            assert "is_trade_tag" in sec
            assert "exit_signal" in sec
            assert "return_1w" in sec
            assert "return_1m" in sec
            assert "short_term_rank" in sec
            assert "long_term_rank" in sec


def test_news_limit_capped_to_10(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily")
    sectors = client.get("/api/v1/markets/A/sectors/top").json()["sectors"]
    sector_id = sectors[0]["sector_id"]
    news_resp = client.get(f"/api/v1/markets/A/sectors/{sector_id}/news?limit=99")
    assert news_resp.status_code == 200
    assert len(news_resp.json()["news"]) <= 10


def test_hot_sectors_respect_entry_min(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily?market=A")
    resp = client.get("/api/v1/markets/A/sectors/hot")
    assert resp.status_code == 200
    sectors = resp.json()["sectors"]
    for sec in sectors:
        assert float(sec.get("entry_score") or 0.0) >= -0.2 - 1e-9


def test_config_version_does_not_expose_secrets(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    resp = client.get("/api/v1/meta/config-version")
    assert resp.status_code == 200
    payload = resp.json()
    text = str(payload).lower()
    assert "token" not in text
    assert "secret" not in text


def test_hk_fundamental_neutralized_sets_s3_zero(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily?market=HK")
    sectors = client.get("/api/v1/markets/HK/sectors/top").json()["sectors"]
    if not sectors:
        return

    sector_id = sectors[0]["sector_id"]
    stocks = client.get(f"/api/v1/markets/HK/sectors/{sector_id}/stocks/top").json()["stocks"]
    assert len(stocks) > 0
    assert all(abs(item["score_breakdown"]["s3"]) < 1e-9 for item in stocks)
    assert all("return_1w" in item and "return_1m" in item for item in stocks)
    assert all("trend_points" in item for item in stocks)
    assert all("signal_reasons" in item for item in stocks)


def test_top_sector_trends_endpoint_returns_timeseries(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily?market=A")
    resp = client.get("/api/v1/markets/A/sectors/top/trends?limit=5&lookback_days=30")
    assert resp.status_code == 200
    payload = resp.json()
    sectors = payload["sectors"]
    assert len(sectors) <= 5
    for sec in sectors:
        assert "sector_id" in sec
        assert "sector_name" in sec
        assert "rank" in sec
        assert "trend_points" in sec
        dates = [p["trade_date"] for p in sec["trend_points"]]
        assert dates == sorted(dates)
        for p in sec["trend_points"]:
            assert "index_close" in p
            assert "change_pct_from_start" in p


def test_a_sector_filter_excludes_keywords(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily?market=A")
    sectors = client.get("/api/v1/markets/A/sectors/top").json()["sectors"]
    banned = ("沪深", "涨停", "同花顺")
    assert all(not any(k in sec["sector_name"] for k in banned) for sec in sectors)


def test_async_refresh_job_endpoint(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    start = client.post("/api/v1/refresh/daily/async?market=A")
    assert start.status_code == 200
    payload = start.json()
    job_id = payload["job_id"]
    assert payload["status"] == "running"

    status = None
    for _ in range(300):
        resp = client.get(f"/api/v1/refresh/jobs/{job_id}")
        assert resp.status_code == 200
        status = resp.json()
        if status["status"] in {"success", "failed"}:
            break
        time.sleep(0.2)

    assert status is not None
    assert status["status"] == "success"
    assert isinstance(status.get("result"), dict)


def test_trading_date_reports_refresh_enabled_flag(tmp_path: Path) -> None:
    cfg_dir = _build_config_dir(tmp_path)
    app = create_app(config_dir=cfg_dir)
    client = TestClient(app)

    client.post("/api/v1/refresh/daily?market=A")
    resp = client.get("/api/v1/meta/trading-date?market=A")
    assert resp.status_code == 200
    payload = resp.json()
    assert "has_strategy_snapshot" in payload
    assert "refresh_enabled" in payload
    assert "market_timezone" in payload
    assert "market_local_date" in payload
    assert "is_query_trade_day" in payload
    assert "used_previous_trade_day" in payload
    assert payload["refresh_enabled"] is (not payload["has_strategy_snapshot"])
