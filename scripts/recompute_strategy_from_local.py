#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_config
from app.db import Database
from app.repository import Repository
from app.strategy_engine import StrategyEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute strategy outputs from local DB only (no external data fetching)."
    )
    parser.add_argument("--market", default="A", choices=["A", "HK", "US"], help="target market")
    parser.add_argument("--date", default=None, help="query date YYYY-MM-DD, fallback to latest local price date")
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="override price/factor lookback window, default from config.refresh.lookback_days",
    )
    parser.add_argument(
        "--news-lookback-days",
        type=int,
        default=None,
        help="override local news lookback window, default from config.strategy.news_f6.lookback_days",
    )
    parser.add_argument(
        "--prune-future",
        action="store_true",
        help="delete strategy rows after effective trade date before recompute",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute only, do not persist outputs",
    )
    return parser.parse_args()


def _resolve_effective_trade_date(db: Database, market: str, query_date: date | None) -> date:
    with db.connect() as conn:
        if query_date is None:
            row = conn.execute(
                "SELECT MAX(trade_date) AS d FROM price_daily WHERE market=?",
                (market,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT MAX(trade_date) AS d FROM price_daily WHERE market=? AND trade_date<=?",
                (market, query_date.isoformat()),
            ).fetchone()
    if row is None or row["d"] is None:
        raise RuntimeError(f"no local price data found for market={market}")
    return date.fromisoformat(str(row["d"]))


def _load_local_news_rows(
    db: Database,
    market: str,
    start_date: date,
    end_date: date,
) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT news_id, market, source, source_type, title, summary, url, published_at,
                   sentiment, event_alpha, src_weight, novelty, decay, raw_payload
            FROM news_item
            WHERE market=? AND substr(published_at, 1, 10) >= ? AND substr(published_at, 1, 10) <= ?
            ORDER BY published_at DESC
            """,
            (market, start_date.isoformat(), end_date.isoformat()),
        ).fetchall()

    out: list[dict[str, Any]] = []
    for row in rows:
        payload = dict(row)
        raw_payload = payload.get("raw_payload")
        if isinstance(raw_payload, str) and raw_payload:
            try:
                payload["raw_payload"] = json.loads(raw_payload)
            except Exception:
                payload["raw_payload"] = {}
        elif raw_payload is None:
            payload["raw_payload"] = {}
        out.append(payload)
    return out


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config
    db = Database(cfg.storage.sqlite_path)
    repo = Repository(db)
    strategy = StrategyEngine(cfg)

    query_date = date.fromisoformat(args.date) if args.date else None
    market = str(args.market).upper()
    lookback_days = int(args.lookback_days or cfg.refresh.lookback_days)
    news_lookback_days = int(args.news_lookback_days or cfg.strategy.news_f6.lookback_days)
    min_symbols = int(cfg.strategy.sector_selection.min_symbols_per_sector)

    started_at = datetime.now()
    effective_trade_date = _resolve_effective_trade_date(db, market, query_date)

    sector_map_df = repo.get_sector_map(market)
    if sector_map_df.empty:
        raise RuntimeError(f"no sector_map data found for market={market}")

    universe_ids = repo.get_sector_universe_catalog_ids(market)
    if universe_ids:
        sector_map_df = sector_map_df[sector_map_df["sector_id"].isin(universe_ids)].copy()
    if sector_map_df.empty:
        raise RuntimeError(f"no sector universe rows after filtering for market={market}")

    symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
    lookback_start = effective_trade_date - timedelta(days=lookback_days)

    price_df = repo.load_price_history(market, symbols, lookback_start, effective_trade_date)
    if price_df.empty:
        raise RuntimeError(
            f"no local price history for market={market}, window={lookback_start.isoformat()}~{effective_trade_date.isoformat()}"
        )

    available_symbols = set(price_df["symbol"].dropna().unique().tolist())
    sector_map_df = sector_map_df[sector_map_df["symbol"].isin(available_symbols)].copy()
    if sector_map_df.empty:
        raise RuntimeError("all sector symbols are missing local price history")

    symbol_count_by_sector = sector_map_df.groupby("sector_id")["symbol"].nunique()
    valid_sector_ids = symbol_count_by_sector[symbol_count_by_sector >= min_symbols].index.tolist()
    sector_map_df = sector_map_df[sector_map_df["sector_id"].isin(valid_sector_ids)].copy()
    if sector_map_df.empty:
        raise RuntimeError(f"no sectors have at least {min_symbols} symbols with local prices")

    filtered_symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
    price_df = price_df[price_df["symbol"].isin(filtered_symbols)].copy()
    fundamental_df = repo.load_latest_fundamental(market, filtered_symbols, effective_trade_date)
    if not fundamental_df.empty:
        fundamental_df = fundamental_df[fundamental_df["symbol"].isin(filtered_symbols)].copy()

    news_start = effective_trade_date - timedelta(days=news_lookback_days)
    news_input_rows = _load_local_news_rows(db, market, news_start, effective_trade_date)

    strategy_result = strategy.run(
        market=market,
        trade_date=effective_trade_date,
        sector_map_df=sector_map_df,
        price_df=price_df,
        fundamental_df=fundamental_df,
        news_input_rows=news_input_rows,
    )

    if args.prune_future and not args.dry_run:
        repo.prune_scores_after_trade_date(market, effective_trade_date)

    if not args.dry_run:
        repo.replace_sector_scores(market, effective_trade_date, strategy_result.sector_rows)
        repo.replace_stock_scores(market, effective_trade_date, strategy_result.stock_rows)
        repo.upsert_news_items(strategy_result.news_item_rows)
        repo.replace_sector_news(market, effective_trade_date, strategy_result.sector_news_rows)

    elapsed = round((datetime.now() - started_at).total_seconds(), 2)
    summary = {
        "status": "success",
        "mode": "dry-run" if args.dry_run else "persisted",
        "market": market,
        "query_date": query_date.isoformat() if query_date else None,
        "effective_trade_date": effective_trade_date.isoformat(),
        "lookback_days": lookback_days,
        "news_lookback_days": news_lookback_days,
        "sector_count": int(sector_map_df["sector_id"].nunique()),
        "symbol_count": int(len(filtered_symbols)),
        "price_rows": int(len(price_df)),
        "fundamental_rows": int(len(fundamental_df)),
        "news_input_rows": int(len(news_input_rows)),
        "sector_score_rows": int(len(strategy_result.sector_rows)),
        "stock_score_rows": int(len(strategy_result.stock_rows)),
        "news_rows": int(len(strategy_result.news_item_rows)),
        "sector_news_rows": int(len(strategy_result.sector_news_rows)),
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
