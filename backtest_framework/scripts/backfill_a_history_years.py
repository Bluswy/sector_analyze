#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_config
from app.db import Database
from app.providers import MarketDataProvider
from app.repository import Repository


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backfill A-share symbol history to target years without deleting data.")
    p.add_argument("--years", type=int, default=3, help="target history years")
    p.add_argument("--workers", type=int, default=3, help="parallel workers")
    p.add_argument("--flush-size", type=int, default=20000, help="batch upsert rows")
    p.add_argument("--max-symbols-per-sector", type=int, default=20, help="universe fetch cap per sector")
    p.add_argument("--refresh-universe", action="store_true", help="refresh sector_map from provider before backfill")
    p.add_argument("--market", default="A", choices=["A"], help="only A market is supported")
    return p.parse_args()


def load_symbol_earliest_dates(repo: Repository, market: str, symbols: list[str]) -> dict[str, date]:
    if not symbols:
        return {}
    placeholders = ",".join(["?"] * len(symbols))
    query = f"""
    SELECT symbol, MIN(trade_date) AS min_date
    FROM price_daily
    WHERE market=? AND symbol IN ({placeholders})
    GROUP BY symbol
    """
    with repo.db.connect() as conn:
        rows = conn.execute(query, [market, *symbols]).fetchall()
    out: dict[str, date] = {}
    for row in rows:
        if row["min_date"]:
            out[str(row["symbol"])] = date.fromisoformat(str(row["min_date"]))
    return out


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config
    cfg.refresh.use_synthetic_fallback = False

    repo = Repository(Database(cfg.storage.sqlite_path))
    provider = MarketDataProvider(cfg)
    market = args.market

    started = datetime.now()
    end_date = provider.latest_trade_date(market, date.today())
    start_date = end_date - timedelta(days=365 * int(args.years))

    if args.refresh_universe:
        print("[1/5] refresh sector universe ...")
        universe_rows = provider.fetch_sector_universe(market, int(args.max_symbols_per_sector))
        repo.upsert_sector_map(universe_rows)
        print(f"universe rows upserted: {len(universe_rows)}")

    print("[2/5] load symbol list ...")
    sector_map_df = repo.get_sector_map(market)
    symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
    if not symbols:
        raise RuntimeError("no symbols found in sector_map for A")
    print(f"symbols in scope: {len(symbols)}")

    print("[3/5] detect missing history windows ...")
    earliest_map = load_symbol_earliest_dates(repo, market, symbols)
    tasks: list[tuple[str, date, date]] = []
    already_covered = 0
    for sym in symbols:
        min_dt = earliest_map.get(sym)
        if min_dt is None:
            tasks.append((sym, start_date, end_date))
        elif min_dt > start_date:
            tasks.append((sym, start_date, min_dt - timedelta(days=1)))
        else:
            already_covered += 1

    print(
        f"target window: {start_date.isoformat()} ~ {end_date.isoformat()}, "
        f"need_backfill_symbols={len(tasks)}, already_covered={already_covered}"
    )

    print("[4/5] fetch and upsert missing history ...")
    workers = max(1, int(args.workers))
    flush_size = max(1000, int(args.flush_size))
    fetched_symbols = 0
    failed_symbols = 0
    inserted_rows = 0
    failures: list[dict[str, str]] = []
    price_buffer: list[dict[str, Any]] = []

    def fetch_one(task: tuple[str, date, date]) -> tuple[str, list[dict[str, Any]], str | None]:
        sym, st, ed = task
        try:
            rows = provider.fetch_symbol_history(market, sym, st, ed) or []
            return sym, rows, None
        except Exception as exc:
            return sym, [], str(exc)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="a3y") as pool:
        fut_map = {pool.submit(fetch_one, t): t for t in tasks}
        total = len(fut_map)
        for i, fut in enumerate(as_completed(fut_map), start=1):
            sym, rows, err = fut.result()
            if err is not None:
                failed_symbols += 1
                failures.append({"symbol": sym, "error": err})
            else:
                fetched_symbols += 1
                if rows:
                    price_buffer.extend(rows)
                    inserted_rows += len(rows)
                    if len(price_buffer) >= flush_size:
                        repo.upsert_price_rows(price_buffer)
                        price_buffer = []
            if i % 100 == 0 or i == total:
                print(f"progress {i}/{total} fetched={fetched_symbols} failed={failed_symbols} rows={inserted_rows}")

    if price_buffer:
        repo.upsert_price_rows(price_buffer)

    print("[5/5] refresh latest fundamentals ...")
    fund_buffer: list[dict[str, Any]] = []
    fund_flush = 2000
    fund_rows = 0
    for i, sym in enumerate(symbols, start=1):
        try:
            f = provider.fetch_fundamental_latest(market, sym, end_date)
        except Exception:
            f = None
        if f:
            fund_rows += 1
            fund_buffer.append(f)
            if len(fund_buffer) >= fund_flush:
                repo.upsert_fundamental_rows(fund_buffer)
                fund_buffer = []
        if i % 400 == 0 or i == len(symbols):
            print(f"fundamental progress {i}/{len(symbols)} saved={fund_rows}")
    if fund_buffer:
        repo.upsert_fundamental_rows(fund_buffer)

    ended = datetime.now()
    summary = {
        "status": "success",
        "market": market,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "symbols_total": len(symbols),
        "symbols_need_backfill": len(tasks),
        "symbols_already_covered": already_covered,
        "symbols_fetched": fetched_symbols,
        "symbols_failed": failed_symbols,
        "price_rows_upserted": inserted_rows,
        "fundamental_rows_upserted": fund_rows,
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "elapsed_sec": round((ended - started).total_seconds(), 2),
        "failures_preview": failures[:30],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

