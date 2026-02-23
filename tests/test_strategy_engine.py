from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from app.config import AppConfig
from app.strategy_engine import StrategyEngine, dedupe_news_candidates


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_config() -> AppConfig:
    root = Path(__file__).resolve().parents[1]
    cfg_data = _read_yaml(root / "config" / "config.example.yaml")
    cfg_data["credentials"]["tushare"]["token"] = "local_tushare_token_test_1234"
    cfg_data["credentials"]["longport"]["app_key"] = "local_longport_app_key_test_1234"
    cfg_data["credentials"]["longport"]["app_secret"] = "local_longport_app_secret_test_1234"
    cfg_data["credentials"]["longport"]["access_token"] = "local_longport_access_token_test_1234"
    return AppConfig.model_validate(cfg_data)


def _build_inputs(trade_date: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    days = [trade_date - timedelta(days=i) for i in range(220, -1, -1) if (trade_date - timedelta(days=i)).weekday() < 5]

    sector_map_rows = []
    for sec in ["A_SEC_01", "A_SEC_02"]:
        for i in range(1, 7):
            sector_map_rows.append(
                {
                    "market": "A",
                    "sector_id": sec,
                    "sector_name": f"Sector-{sec[-2:]}",
                    "symbol": f"{sec[-2:]}{i:04d}.SZ",
                    "symbol_name": f"Sym-{sec[-2:]}-{i}",
                }
            )
    sector_map_df = pd.DataFrame(sector_map_rows)

    price_rows = []
    rng = np.random.default_rng(42)
    for symbol in sector_map_df["symbol"].unique():
        px = 20 + rng.random() * 30
        for d in days:
            drift = 0.0005
            shock = (rng.random() - 0.5) * 0.03
            px = max(1, px * (1 + drift + shock))
            volume = 1e6 * (1 + rng.random() * 2)
            price_rows.append(
                {
                    "market": "A",
                    "symbol": symbol,
                    "trade_date": d,
                    "open": px * (1 - 0.002),
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": volume,
                    "amount": volume * px,
                    "turnover_rate": 2 + rng.random() * 3,
                    "pe_ttm": 10 + rng.random() * 30,
                    "pb": 1 + rng.random() * 4,
                    "total_market_value": volume * px * 50,
                }
            )
    price_df = pd.DataFrame(price_rows)

    fund_rows = []
    for symbol in sector_map_df["symbol"].unique():
        fund_rows.append(
            {
                "market": "A",
                "symbol": symbol,
                "trade_date": trade_date,
                "roe": 12,
                "revenue_yoy": 18,
                "netprofit_yoy": 15,
                "grossprofit_margin": 28,
                "debt_to_assets": 40,
            }
        )
    fundamental_df = pd.DataFrame(fund_rows)

    news_input = [
        {
            "news_id": "n1",
            "market": "A",
            "source": "RSS",
            "source_type": "rss",
            "title": "Sector-01 policy support and growth",
            "summary": "order growth and upgraded guidance",
            "url": "https://example.com/1",
            "published_at": f"{trade_date.isoformat()}T09:00:00",
            "novelty": 0.9,
        },
        {
            "news_id": "n2",
            "market": "A",
            "source": "RSS",
            "source_type": "rss",
            "title": "Sector-02 investigation risk",
            "summary": "downgrade and lawsuit concerns",
            "url": "https://example.com/2",
            "published_at": f"{trade_date.isoformat()}T10:00:00",
            "novelty": 0.8,
        },
    ]
    return sector_map_df, price_df, fundamental_df, news_input


def test_strategy_core_outputs() -> None:
    cfg = _build_config()
    engine = StrategyEngine(cfg)
    trade_date = date.today()
    sector_map_df, price_df, fundamental_df, news_input = _build_inputs(trade_date)

    result = engine.run(
        market="A",
        trade_date=trade_date,
        sector_map_df=sector_map_df,
        price_df=price_df,
        fundamental_df=fundamental_df,
        news_input_rows=news_input,
    )

    assert len(result.sector_rows) > 0
    assert len(result.stock_rows) > 0
    assert all("f1" in r and "f6" in r for r in result.sector_rows)
    assert all("strength_score" in r and "entry_score" in r and "composite_score" in r for r in result.sector_rows)
    assert all("action" in r and "target_weight" in r and "exit_signal" in r for r in result.sector_rows)
    for row in result.sector_rows:
        p_sum = float(row.get("p_trend", 0.0)) + float(row.get("p_rot", 0.0)) + float(row.get("p_turb", 0.0))
        assert abs(p_sum - 1.0) < 1e-5
        assert row["action"] in {"可买入", "可持有", "可卖出"}
        assert row.get("short_tag") in {"可买入", "可持有", "可卖出"}
        assert row.get("long_tag") in {"可买入", "可持有", "可卖出"}
    assert all("signal_label" in r for r in result.stock_rows)
    assert {r["signal_label"] for r in result.stock_rows}.issubset({"短线买点", "中长线买点", "观察", "减仓", "卖点"})


def test_trend_label_threshold_config_changes_output() -> None:
    cfg = _build_config()
    cfg.strategy.trend_labels.up_threshold = 999
    cfg.strategy.trend_labels.down_threshold = -999
    engine = StrategyEngine(cfg)
    trade_date = date.today()
    sector_map_df, price_df, fundamental_df, news_input = _build_inputs(trade_date)

    result = engine.run(
        market="A",
        trade_date=trade_date,
        sector_map_df=sector_map_df,
        price_df=price_df,
        fundamental_df=fundamental_df,
        news_input_rows=news_input,
    )

    assert len(result.sector_rows) > 0
    assert all(row["trend_state"] == "flat" for row in result.sector_rows)


def test_dedupe_news_candidates_removes_same_source_anchor_day() -> None:
    rows = [
        {
            "news_id": "n1",
            "source": "rss",
            "title": "Semiconductor capex update",
            "url": "https://example.com/a",
            "published_at": "2026-02-20T10:00:00",
            "impact": 0.8,
            "relevance_score": 0.7,
            "quality_score": 0.8,
        },
        {
            "news_id": "n2",
            "source": "rss",
            "title": "Semiconductor capex update  ",
            "url": "https://example.com/a/",
            "published_at": "2026-02-20T11:00:00",
            "impact": 0.6,
            "relevance_score": 0.8,
            "quality_score": 0.7,
        },
        {
            "news_id": "n3",
            "source": "rss",
            "title": "Semiconductor capex update",
            "url": "https://example.com/a",
            "published_at": "2026-02-21T09:00:00",
            "impact": 0.5,
            "relevance_score": 0.7,
            "quality_score": 0.8,
        },
    ]

    deduped = dedupe_news_candidates(rows)
    ids = {row["news_id"] for row in deduped}

    assert ids == {"n1", "n3"}
