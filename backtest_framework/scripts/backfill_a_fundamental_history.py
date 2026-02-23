#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_config
from app.db import Database
from app.providers import first_of, parse_date_str, to_float, to_tushare_symbol
from app.repository import Repository


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backfill A-share fundamental history for whitelist sectors.")
    p.add_argument("--years", type=int, default=3, help="history years")
    p.add_argument("--workers", type=int, default=2, help="parallel workers")
    p.add_argument("--flush-size", type=int, default=6000, help="db upsert batch size")
    p.add_argument("--max-retries", type=int, default=3, help="API retry times per symbol")
    return p.parse_args()


def load_whitelist_sector_ids(csv_path: Path) -> set[str]:
    df = pd.read_csv(csv_path)
    if "sector_id" not in df.columns:
        raise RuntimeError(f"whitelist csv missing sector_id: {csv_path}")
    if "market" in df.columns:
        df = df[df["market"].astype(str).str.upper() == "A"]
    return set(df["sector_id"].astype(str).dropna().tolist())


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config
    repo = Repository(Database(cfg.storage.sqlite_path))

    whitelist_path = Path(cfg.market.universe_files.a)
    if not whitelist_path.is_absolute():
        whitelist_path = Path.cwd() / whitelist_path
    if not whitelist_path.exists():
        raise RuntimeError(f"whitelist csv not found: {whitelist_path}")

    sector_ids = load_whitelist_sector_ids(whitelist_path)
    if not sector_ids:
        raise RuntimeError("whitelist sector ids is empty")

    sector_map_df = repo.get_sector_map("A")
    sector_map_df = sector_map_df[sector_map_df["sector_id"].astype(str).isin(sector_ids)].copy()
    symbols = sorted(sector_map_df["symbol"].astype(str).dropna().unique().tolist())
    if not symbols:
        raise RuntimeError("no symbols under whitelist sectors in sector_map")

    start_time = datetime.now()
    end_date = date.today()
    start_date = end_date - timedelta(days=int(args.years) * 365)
    start_s = start_date.strftime("%Y%m%d")
    end_s = end_date.strftime("%Y%m%d")

    print(f"whitelist sectors={len(sector_ids)} symbols={len(symbols)} range={start_date}~{end_date}")

    import tushare as ts

    pro = ts.pro_api(cfg.credentials.tushare.token)
    workers = max(1, int(args.workers))
    flush_size = max(1000, int(args.flush_size))
    max_retries = max(1, int(args.max_retries))

    def fetch_symbol(symbol: str) -> tuple[str, list[dict[str, Any]], str | None]:
        ts_symbol = to_tushare_symbol("A", symbol)
        if not ts_symbol:
            return symbol, [], "invalid_symbol"

        last_err: str | None = None
        for attempt in range(1, max_retries + 1):
            try:
                df = pro.fina_indicator(ts_code=ts_symbol, start_date=start_s, end_date=end_s)
                if df is None or df.empty:
                    return symbol, [], None
                rows: list[dict[str, Any]] = []
                for _, row in df.iterrows():
                    td = parse_date_str(str(first_of(row, ["end_date", "ann_date", "f_ann_date", "trade_date", end_s])))
                    if td < start_date or td > end_date:
                        continue
                    rows.append(
                        {
                            "market": "A",
                            "symbol": symbol,
                            "trade_date": td.isoformat(),
                            "roe": to_float(first_of(row, ["roe", "roe_dt"])),
                            "revenue_yoy": to_float(first_of(row, ["tr_yoy", "revenue_yoy"])),
                            "netprofit_yoy": to_float(first_of(row, ["netprofit_yoy", "or_last_year"])),
                            "grossprofit_margin": to_float(first_of(row, ["grossprofit_margin", "gross_margin"])),
                            "debt_to_assets": to_float(first_of(row, ["debt_to_assets", "debt_to_eqt"])),
                        }
                    )
                return symbol, rows, None
            except Exception as exc:
                last_err = str(exc)
                time.sleep(min(1.5 * attempt, 5.0))
        return symbol, [], last_err

    total = len(symbols)
    ok = 0
    fail = 0
    total_rows = 0
    failures: list[dict[str, str]] = []
    buf: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fund3y") as pool:
        futs = {pool.submit(fetch_symbol, sym): sym for sym in symbols}
        for i, fut in enumerate(as_completed(futs), start=1):
            sym, rows, err = fut.result()
            if err is not None:
                fail += 1
                failures.append({"symbol": sym, "error": err})
            else:
                ok += 1
                for r in rows:
                    k = (r["symbol"], r["trade_date"])
                    if k in seen_keys:
                        continue
                    seen_keys.add(k)
                    buf.append(r)
                    total_rows += 1
                if len(buf) >= flush_size:
                    repo.upsert_fundamental_rows(buf)
                    buf = []
            if i % 100 == 0 or i == total:
                print(f"progress {i}/{total} ok={ok} fail={fail} rows={total_rows}")

    if buf:
        repo.upsert_fundamental_rows(buf)

    summary = {
        "status": "success",
        "whitelist_sector_count": len(sector_ids),
        "symbol_count": len(symbols),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "symbols_ok": ok,
        "symbols_failed": fail,
        "fundamental_rows_upserted": total_rows,
        "elapsed_sec": round((datetime.now() - start_time).total_seconds(), 2),
        "failures_preview": failures[:30],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

