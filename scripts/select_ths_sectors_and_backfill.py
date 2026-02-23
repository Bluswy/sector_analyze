#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_config
from app.db import Database
from app.providers import MarketDataProvider, normalize_member_symbol
from app.refresh_engine import RefreshEngine
from app.repository import Repository
from app.strategy_engine import StrategyEngine

THEME_ORDER = [
    "finance",
    "technology",
    "manufacturing",
    "consumer_electronics",
    "internet",
    "ai",
    "nonferrous_metals",
]
THEME_KEYWORDS: dict[str, list[str]] = {
    "finance": [
        "金融", "银行", "券商", "证券", "保险", "信托", "支付", "互金", "finan", "bank", "insur", "broker",
    ],
    "technology": [
        "科技", "软件", "计算机", "云", "半导体", "芯片", "电子", "数字", "信息技术", "it", "tech",
    ],
    "manufacturing": [
        "制造", "工业", "机械", "装备", "机床", "自动化", "汽车零部件", "高端制造", "manufactur", "industry",
    ],
    "consumer_electronics": [
        "消费电子", "手机", "终端", "可穿戴", "智能硬件", "光学", "面板", "元器件", "electronics",
    ],
    "internet": [
        "互联网", "电商", "平台", "传媒", "社交", "云服务", "online", "internet", "platform",
    ],
    "ai": [
        "人工智能", "ai", "aigc", "大模型", "算力", "智算", "机器学习", "算法", "robot", "机器人",
    ],
    "nonferrous_metals": [
        "有色", "稀土", "铜", "铝", "锂", "镍", "钴", "黄金", "白银", "金属", "矿业", "nonferrous",
    ],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="List THS full sectors, select target sectors per market with theme coverage, then backfill data."
    )
    p.add_argument("--markets", default="A,HK,US", help="comma-separated markets, e.g. A,HK,US")
    p.add_argument("--target-sectors", type=int, default=500, help="target selected sectors per market")
    p.add_argument("--max-symbols-per-sector", type=int, default=8, help="constituents per sector for data pull")
    p.add_argument("--lookback-days", type=int, default=None, help="optional override refresh.lookback_days")
    p.add_argument("--no-backfill", action="store_true", help="only generate full/selected sector records")
    p.add_argument("--output-dir", default="data/ths_sector_catalog", help="directory to save records")
    return p.parse_args()


def normalize_sector_name(name: str) -> str:
    text = (name or "").strip().lower()
    text = re.sub(r"[\s\-\_/,.，。()（）\[\]【】]+", "", text)
    return text


def detect_themes(name: str) -> list[str]:
    text = (name or "").lower()
    hits: list[str] = []
    for theme in THEME_ORDER:
        keywords = THEME_KEYWORDS[theme]
        if any(k.lower() in text for k in keywords):
            hits.append(theme)
    return hits


def first_of(row: Any, cols: list[str]) -> Any:
    for col in cols:
        if col in row and pd.notna(row[col]):
            return row[col]
    return None


def fetch_ths_full_sector_df(provider: MarketDataProvider, market: str) -> pd.DataFrame:
    pro = provider._tushare
    if pro is None:
        raise RuntimeError("tushare client unavailable")
    df = pro.ths_index(exchange=market)
    if df is None or df.empty:
        return pd.DataFrame(columns=["market", "sector_id", "sector_name", "count", "exchange", "type", "list_date"])
    out = df.copy()
    out["market"] = market
    out["sector_id"] = out["ts_code"].astype(str)
    out["sector_name"] = out["name"].astype(str)
    out["count"] = pd.to_numeric(out.get("count"), errors="coerce").fillna(0)
    for col in ["exchange", "type", "list_date"]:
        if col not in out.columns:
            out[col] = ""
    out = out[["market", "sector_id", "sector_name", "count", "exchange", "type", "list_date"]]
    out = out.sort_values(["count", "sector_id"], ascending=[False, True]).reset_index(drop=True)
    out["themes"] = out["sector_name"].apply(detect_themes)
    return out


def dedupe_sector_df(full_df: pd.DataFrame) -> pd.DataFrame:
    if full_df.empty:
        return full_df.copy()
    kept_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, row in full_df.sort_values(["count", "sector_id"], ascending=[False, True]).iterrows():
        key = normalize_sector_name(str(row["sector_name"])) or str(row["sector_id"])
        if key in seen:
            continue
        seen.add(key)
        kept_rows.append(row.to_dict())
    return pd.DataFrame(kept_rows).reset_index(drop=True)


def select_sectors(dedup_df: pd.DataFrame, target: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    if dedup_df.empty:
        return dedup_df.copy(), {"missing_themes": THEME_ORDER, "theme_covered": []}

    picked_idx: list[int] = []
    reasons: dict[int, str] = {}
    theme_quota_pick_count: dict[str, int] = {}
    limit = min(max(target, 1), len(dedup_df))
    # Force diversified theme coverage first, then fill by rank.
    per_theme_floor = max(1, min(30, limit // max(len(THEME_ORDER), 1) // 2))

    for theme in THEME_ORDER:
        theme_df = dedup_df[dedup_df["themes"].apply(lambda x: theme in x)]
        picked_for_theme = 0
        for idx in theme_df.index.tolist():
            if idx in reasons or len(picked_idx) >= limit:
                continue
            picked_idx.append(idx)
            reasons[idx] = f"theme:{theme}:quota"
            picked_for_theme += 1
            if picked_for_theme >= per_theme_floor:
                break
        theme_quota_pick_count[theme] = picked_for_theme

    for idx in dedup_df.index.tolist():
        if len(picked_idx) >= limit:
            break
        if idx in reasons:
            continue
        picked_idx.append(idx)
        reasons[idx] = "rank_fill"

    selected = dedup_df.loc[picked_idx].copy()
    selected["selection_reason"] = [reasons[idx] for idx in picked_idx]
    selected["selected_rank"] = range(1, len(selected) + 1)
    theme_selected_counts: dict[str, int] = {}
    for theme in THEME_ORDER:
        theme_selected_counts[theme] = int(selected["themes"].apply(lambda x: theme in x).sum())
    missing = [theme for theme, cnt in theme_selected_counts.items() if cnt <= 0]
    meta = {
        "missing_themes": missing,
        "theme_covered": [theme for theme, cnt in theme_selected_counts.items() if cnt > 0],
        "theme_floor_target": per_theme_floor,
        "theme_quota_pick_counts": theme_quota_pick_count,
        "theme_selected_counts": theme_selected_counts,
    }
    return selected.reset_index(drop=True), meta


def build_universe_rows(
    provider: MarketDataProvider,
    market: str,
    selected_df: pd.DataFrame,
    max_symbols_per_sector: int,
) -> tuple[list[dict[str, str]], list[str]]:
    pro = provider._tushare
    if pro is None:
        raise RuntimeError("tushare client unavailable")

    out: list[dict[str, str]] = []
    missing_members: list[str] = []
    seen: set[tuple[str, str]] = set()
    for _, row in selected_df.iterrows():
        sector_id = str(row["sector_id"])
        sector_name = str(row["sector_name"])
        try:
            mem_df = pro.ths_member(ts_code=sector_id)
        except Exception:
            mem_df = None
        if mem_df is None or mem_df.empty:
            missing_members.append(sector_id)
            continue

        picked = 0
        for _, m in mem_df.iterrows():
            raw_symbol = str(first_of(m, ["con_code", "ts_code", "code"]) or "")
            symbol = normalize_member_symbol(market, raw_symbol)
            if not symbol:
                continue
            key = (sector_id, symbol)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "market": market,
                    "sector_id": sector_id,
                    "sector_name": sector_name,
                    "symbol": symbol,
                    "symbol_name": str(first_of(m, ["con_name", "name", "stock_name"]) or symbol),
                }
            )
            picked += 1
            if max_symbols_per_sector > 0 and picked >= max_symbols_per_sector:
                break
    return out, missing_members


def run_backfill_for_market(
    refresh: RefreshEngine,
    provider: MarketDataProvider,
    market: str,
    universe_rows: list[dict[str, str]],
) -> dict[str, Any]:
    original = provider.fetch_sector_universe

    def patched_fetch_sector_universe(mkt: str, max_symbols_per_sector: int) -> list[dict[str, str]]:
        if mkt == market:
            return universe_rows
        return original(mkt, max_symbols_per_sector)

    provider.fetch_sector_universe = patched_fetch_sector_universe
    try:
        result = refresh.refresh_daily(markets=[market])
        return {
            "status": result.get("status"),
            "market_result": result.get("markets", {}).get(market),
            "error": result.get("error"),
        }
    finally:
        provider.fetch_sector_universe = original


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if "themes" in out.columns:
        out["themes"] = out["themes"].apply(lambda x: ",".join(x) if isinstance(x, list) else str(x))
    out.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config
    if args.lookback_days is not None:
        cfg.refresh.lookback_days = int(args.lookback_days)

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    markets = [m for m in markets if m in {"A", "HK", "US"}]
    if not markets:
        raise ValueError("no valid markets in --markets, expected subset of A/HK/US")

    provider = MarketDataProvider(cfg)
    repo = Repository(Database(cfg.storage.sqlite_path))
    strategy = StrategyEngine(cfg)
    refresh = RefreshEngine(cfg, repo, provider, strategy)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(args.output_dir) / stamp
    base_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "target_sectors": int(args.target_sectors),
        "max_symbols_per_sector": int(args.max_symbols_per_sector),
        "lookback_days": int(cfg.refresh.lookback_days),
        "markets": {},
        "output_dir": str(base_dir),
    }

    for market in markets:
        print(f"[{market}] fetching full ths sector list ...")
        full_df = fetch_ths_full_sector_df(provider, market)
        dedup_df = dedupe_sector_df(full_df)
        selected_df, select_meta = select_sectors(dedup_df, args.target_sectors)

        save_df(full_df, base_dir / f"{market}_ths_full.csv")
        save_df(dedup_df, base_dir / f"{market}_ths_dedup.csv")
        save_df(selected_df, base_dir / f"{market}_ths_selected.csv")

        market_report: dict[str, Any] = {
            "full_count": int(len(full_df)),
            "dedup_count": int(len(dedup_df)),
            "selected_count": int(len(selected_df)),
            "selected_target": int(args.target_sectors),
            "selection_meta": select_meta,
            "selected_file": str(base_dir / f"{market}_ths_selected.csv"),
        }

        if not args.no_backfill:
            print(f"[{market}] building selected universe rows ...")
            universe_rows, missing_members = build_universe_rows(
                provider=provider,
                market=market,
                selected_df=selected_df,
                max_symbols_per_sector=int(args.max_symbols_per_sector),
            )
            market_report["selected_universe_rows"] = int(len(universe_rows))
            market_report["selected_universe_symbols"] = int(len({r["symbol"] for r in universe_rows}))
            market_report["sectors_missing_member"] = int(len(missing_members))
            if missing_members:
                miss_path = base_dir / f"{market}_missing_member_sectors.txt"
                miss_path.write_text("\n".join(missing_members), encoding="utf-8")
                market_report["missing_member_file"] = str(miss_path)

            print(f"[{market}] backfill from selected sectors ...")
            started = datetime.now()
            backfill_result = run_backfill_for_market(refresh, provider, market, universe_rows)
            elapsed = (datetime.now() - started).total_seconds()
            market_report["backfill_elapsed_sec"] = round(elapsed, 2)
            market_report["backfill"] = backfill_result
            print(
                f"[{market}] backfill status={backfill_result.get('status')} "
                f"elapsed_sec={elapsed:.2f}"
            )

        report["markets"][market] = market_report

    report_path = base_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"summary saved: {report_path}")


if __name__ == "__main__":
    main()
