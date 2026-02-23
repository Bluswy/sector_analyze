#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_config
from app.db import Database
from app.providers import MarketDataProvider
from app.refresh_engine import RefreshEngine
from app.repository import Repository
from app.strategy_engine import StrategyEngine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Backfill latest trade-day data for full sector universe by market."
    )
    p.add_argument("--markets", default="A,HK,US", help="comma-separated markets, e.g. A,HK,US")
    p.add_argument("--max-sectors", type=int, default=None, help="override refresh.max_sectors (0 means no cap)")
    p.add_argument("--max-symbols-per-sector", type=int, default=None, help="override refresh.max_symbols_per_sector")
    p.add_argument("--lookback-days", type=int, default=None, help="override refresh.lookback_days")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config

    if args.max_sectors is not None:
        cfg.refresh.max_sectors = int(args.max_sectors)
    if args.max_symbols_per_sector is not None:
        cfg.refresh.max_symbols_per_sector = int(args.max_symbols_per_sector)
    if args.lookback_days is not None:
        cfg.refresh.lookback_days = int(args.lookback_days)

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    markets = [m for m in markets if m in {"A", "HK", "US"}]
    if not markets:
        raise ValueError("no valid markets provided, expected subset of A/HK/US")

    repo = Repository(Database(cfg.storage.sqlite_path))
    provider = MarketDataProvider(cfg)
    strategy = StrategyEngine(cfg)
    refresh = RefreshEngine(cfg, repo, provider, strategy)

    overall_start = datetime.now()
    report: dict[str, object] = {"started_at": overall_start.isoformat(), "markets": {}}
    for market in markets:
        start = datetime.now()
        result = refresh.refresh_daily(markets=[market])
        elapsed = (datetime.now() - start).total_seconds()
        report["markets"][market] = {
            "elapsed_sec": round(elapsed, 2),
            "result": result.get("markets", {}).get(market),
            "status": result.get("status"),
        }
        print(
            f"[{market}] status={result.get('status')} elapsed_sec={elapsed:.2f} "
            f"sector_count={result.get('markets', {}).get(market, {}).get('sector_count')}"
        )

    report["ended_at"] = datetime.now().isoformat()
    report["elapsed_sec"] = round((datetime.now() - overall_start).total_seconds(), 2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
