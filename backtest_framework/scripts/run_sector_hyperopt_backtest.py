#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
import warnings

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AppConfig, load_config
from app.strategy_engine import StrategyEngine


EPS = 1e-12
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice encountered")

STATE_NEUTRAL = "S0"
STATE_OBSERVE = "S1"
STATE_HOLD = "S2"
STATE_DERISK = "S3"

THEME_PATTERNS: dict[str, str] = {
    "有色金属": r"有色|工业金属|小金属|铜|铝|黄金|稀有金属|金属铜",
    "CPO": r"CPO|共封装光学|光模块|光通信",
    "PCB": r"PCB|印制电路板|覆铜板|线路板",
    "半导体设备": r"半导体设备",
    "芯片设计": r"芯片设计|数字芯片设计|模拟芯片设计",
    "电网设备": r"电网设备|智能电网|特高压|电力设备",
}


@dataclass
class CostModel:
    commission_bps: float
    slippage_bps: float
    stamp_tax_sell_bps: float
    execution_penalty_bps: float = 0.0

    @property
    def one_way_bps(self) -> float:
        return self.commission_bps + self.slippage_bps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest framework for sector strategy hyper-parameter optimization.")
    p.add_argument(
        "--search-space",
        default=str(ROOT / "backtest_framework/configs/search_space.yaml"),
        help="Path to search_space.yaml",
    )
    p.add_argument("--output-json", default=str(ROOT / "backtest_framework/reports/backtest_report.json"))
    p.add_argument("--output-md", default=str(ROOT / "backtest_framework/reports/backtest_report.md"))
    p.add_argument("--output-params", default=str(ROOT / "backtest_framework/configs/optimized_params.yaml"))
    p.add_argument("--baseline-json", default="/tmp/backtest_single.json")
    p.add_argument(
        "--signal-cache",
        default=str(ROOT / "backtest_framework/reports/signal_panel_A.csv.gz"),
        help="Signal panel cache path.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-refresh-signals", action="store_true")
    return p.parse_args()


def load_search_space(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_market_data(
    db_path: Path,
    market: str,
    universe_file: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[date]]:
    with sqlite3.connect(db_path) as conn:
        sector_map_df = pd.read_sql_query(
            """
            SELECT market, sector_id, sector_name, symbol, symbol_name
            FROM sector_map
            WHERE market = ?
            """,
            conn,
            params=(market,),
        )
        price_df = pd.read_sql_query(
            """
            SELECT market, symbol, trade_date, open, high, low, close, volume, amount,
                   turnover_rate, pe_ttm, pb, total_market_value
            FROM price_daily
            WHERE market = ?
            ORDER BY trade_date, symbol
            """,
            conn,
            params=(market,),
        )
        fundamental_df = pd.read_sql_query(
            """
            SELECT market, symbol, trade_date, roe, revenue_yoy, netprofit_yoy, grossprofit_margin, debt_to_assets
            FROM fundamental_daily
            WHERE market = ?
            ORDER BY symbol, trade_date DESC
            """,
            conn,
            params=(market,),
        )

    if universe_file is not None and universe_file.exists():
        uni_df = pd.read_csv(universe_file)
        if "sector_id" not in uni_df.columns:
            raise RuntimeError(f"universe file missing sector_id column: {universe_file}")
        allowed = set(uni_df["sector_id"].astype(str).dropna().tolist())
        sector_map_df = sector_map_df[sector_map_df["sector_id"].astype(str).isin(allowed)].copy()

    valid_symbols = set(sector_map_df["symbol"].dropna().astype(str).tolist())
    price_df = price_df[price_df["symbol"].astype(str).isin(valid_symbols)].copy()
    if not fundamental_df.empty:
        fundamental_df = fundamental_df[fundamental_df["symbol"].astype(str).isin(valid_symbols)].copy()

    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"]).dt.date
    if not fundamental_df.empty:
        fundamental_df["trade_date"] = pd.to_datetime(fundamental_df["trade_date"]).dt.date
        fundamental_df = fundamental_df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    trade_dates = sorted(price_df["trade_date"].dropna().unique().tolist())
    return sector_map_df, price_df, fundamental_df, trade_dates


def build_sector_price_panels(price_df: pd.DataFrame, sector_map_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    merged = price_df[["trade_date", "symbol", "open", "close", "amount", "volume"]].merge(
        sector_map_df[["sector_id", "symbol"]].drop_duplicates(),
        on="symbol",
        how="inner",
    )
    vol_num = pd.to_numeric(merged["volume"], errors="coerce")
    amt_num = pd.to_numeric(merged["amount"], errors="coerce")
    # A-share daily amount is in "thousand CNY" and volume is in "lot(100 shares)".
    # Convert to price with amount * 1000 / (volume * 100) == amount * 10 / volume.
    merged["vwap"] = np.where(
        vol_num.fillna(0.0) > 0,
        (amt_num * 10.0) / np.maximum(vol_num, 1e-12),
        pd.to_numeric(merged["close"], errors="coerce"),
    )

    panels: dict[str, pd.DataFrame] = {}
    for fld in ["open", "close", "vwap"]:
        panels[fld] = (
            merged.groupby(["trade_date", "sector_id"], as_index=False)[fld]
            .mean()
            .pivot(index="trade_date", columns="sector_id", values=fld)
            .sort_index()
        )
    return panels


def generate_signal_panel(
    cfg: AppConfig,
    market: str,
    sector_map_df: pd.DataFrame,
    price_df: pd.DataFrame,
    fundamental_df: pd.DataFrame,
    trade_dates: list[date],
    cache_path: Path,
    force_refresh: bool,
    price_lookback_days: int | None = None,
) -> pd.DataFrame:
    sec_members = sector_map_df[["sector_id", "symbol"]].drop_duplicates().copy()

    def _build_leader_fund_snapshot(
        price_slice: pd.DataFrame,
        f_hist_slice: pd.DataFrame,
        f_latest_slice: pd.DataFrame,
    ) -> dict[str, dict[str, float]]:
        if price_slice.empty or sec_members.empty:
            return {}
        latest_px = (
            price_slice.sort_values(["symbol", "trade_date"])
            .drop_duplicates(subset=["symbol"], keep="last")[["symbol", "total_market_value", "pe_ttm", "pb"]]
            .rename(columns={"total_market_value": "leader_mkt_val", "pe_ttm": "leader_pe", "pb": "leader_pb"})
        )
        if latest_px.empty:
            return {}
        if f_latest_slice.empty:
            fund_latest = pd.DataFrame(columns=["symbol", "revenue_yoy", "netprofit_yoy", "roe"])
        else:
            use_cols = [c for c in ["symbol", "revenue_yoy", "netprofit_yoy", "roe"] if c in f_latest_slice.columns]
            fund_latest = f_latest_slice[use_cols].copy()
            for col in ["revenue_yoy", "netprofit_yoy", "roe"]:
                if col not in fund_latest.columns:
                    fund_latest[col] = np.nan
        fund_hist = f_hist_slice.copy() if not f_hist_slice.empty else pd.DataFrame(columns=["symbol", "trade_date"])
        if not fund_hist.empty and "trade_date" in fund_hist.columns:
            fund_hist = fund_hist.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
        hist_by_symbol: dict[str, pd.DataFrame] = {}
        if not fund_hist.empty and "symbol" in fund_hist.columns:
            for sym, g in fund_hist.groupby("symbol", sort=False):
                hist_by_symbol[str(sym)] = g

        def _hist_series(sym: str, col: str) -> pd.Series:
            g = hist_by_symbol.get(sym)
            if g is None or col not in g.columns:
                return pd.Series(dtype=float)
            return pd.to_numeric(g[col], errors="coerce").dropna()

        def _improve_streak(sym: str, col: str, max_len: int = 6) -> int:
            s = _hist_series(sym, col)
            if len(s) <= 1:
                return 0
            d = s.diff().dropna().tail(max_len).values[::-1]
            cnt = 0
            for x in d:
                if float(x) > 0:
                    cnt += 1
                else:
                    break
            return int(cnt)

        def _slope_stability(sym: str, col: str, window: int = 4) -> float:
            s = _hist_series(sym, col).tail(window)
            if len(s) < 3:
                return 0.0
            d = s.diff().dropna().values
            if len(d) < 2:
                return 0.0
            return float(1.0 / (1.0 + np.var(d)))

        def _delta_recent(sym: str, col: str, window: int = 2) -> float:
            s = _hist_series(sym, col)
            if len(s) < window + 1:
                return 0.0
            return float(s.iloc[-1] - s.iloc[-1 - window])

        merged = sec_members.merge(latest_px, on="symbol", how="left").merge(fund_latest, on="symbol", how="left")
        out: dict[str, dict[str, float]] = {}
        for sid, g in merged.groupby("sector_id", sort=False):
            topn = (
                g.sort_values("leader_mkt_val", ascending=False, na_position="last")
                .head(5)
                .copy()
            )
            if topn.empty:
                out[str(sid)] = {
                    "leader_f4": 0.0,
                    "leader_pos_ratio": 0.0,
                    "leader_fund_coverage": 0.0,
                    "secondary_pos_ratio": 0.0,
                    "leader_secondary_converge": 0.0,
                    "leader_improve_streak": 0.0,
                    "leader_slope_stability": 0.0,
                    "growth_accel": 0.0,
                    "valuation_match": 0.0,
                }
                continue
            second = (
                g.sort_values("leader_mkt_val", ascending=False, na_position="last")
                .iloc[5:15]
                .copy()
            )
            rev = pd.to_numeric(topn["revenue_yoy"], errors="coerce")
            npy = pd.to_numeric(topn["netprofit_yoy"], errors="coerce")
            roe = pd.to_numeric(topn["roe"], errors="coerce")
            leader_f4 = float(
                0.35 * np.nanmean(rev.values)
                + 0.40 * np.nanmean(npy.values)
                + 0.25 * np.nanmean(roe.values)
            )
            if np.isnan(leader_f4):
                leader_f4 = 0.0
            valid = rev.notna() & npy.notna() & roe.notna()
            coverage = float(valid.mean()) if len(valid) else 0.0
            if bool(valid.any()):
                pos_ratio = float(((rev > 0) & (npy > 0) & (roe > 0) & valid).sum() / max(int(valid.sum()), 1))
            else:
                pos_ratio = 0.0
            s_pos = 0.0
            if not second.empty:
                s_rev = pd.to_numeric(second["revenue_yoy"], errors="coerce")
                s_npy = pd.to_numeric(second["netprofit_yoy"], errors="coerce")
                s_roe = pd.to_numeric(second["roe"], errors="coerce")
                s_valid = s_rev.notna() & s_npy.notna() & s_roe.notna()
                if bool(s_valid.any()):
                    s_pos = float(((s_rev > 0) & (s_npy > 0) & (s_roe > 0) & s_valid).sum() / max(int(s_valid.sum()), 1))
            converge = float(max(0.0, 1.0 - abs(pos_ratio - s_pos)))
            streak_vals: list[float] = []
            stable_vals: list[float] = []
            accel_vals: list[float] = []
            for sym in topn["symbol"].astype(str).tolist():
                rv_s = _improve_streak(sym, "revenue_yoy")
                np_s = _improve_streak(sym, "netprofit_yoy")
                roe_s = _improve_streak(sym, "roe")
                streak_vals.append(float((rv_s + np_s + roe_s) / 3.0))
                stable_vals.extend(
                    [
                        _slope_stability(sym, "revenue_yoy"),
                        _slope_stability(sym, "netprofit_yoy"),
                        _slope_stability(sym, "roe"),
                    ]
                )
                accel_vals.append(
                    float(
                        0.40 * _delta_recent(sym, "revenue_yoy")
                        + 0.45 * _delta_recent(sym, "netprofit_yoy")
                        + 0.15 * _delta_recent(sym, "roe")
                    )
                )
            improve_streak = float(np.nanmean(streak_vals)) if streak_vals else 0.0
            slope_stability = float(np.nanmean(stable_vals)) if stable_vals else 0.0
            growth_accel = float(np.nanmean(accel_vals)) if accel_vals else 0.0
            pe_med = float(np.nanmedian(pd.to_numeric(topn["leader_pe"], errors="coerce").values)) if len(topn) else 0.0
            pb_med = float(np.nanmedian(pd.to_numeric(topn["leader_pb"], errors="coerce").values)) if len(topn) else 0.0
            if np.isnan(pe_med):
                pe_med = 0.0
            if np.isnan(pb_med):
                pb_med = 0.0
            valuation_pen = 0.70 * max(pe_med, 0.0) + 0.30 * max(pb_med, 0.0)
            valuation_match = float(growth_accel - 0.01 * valuation_pen)
            out[str(sid)] = {
                "leader_f4": leader_f4,
                "leader_pos_ratio": pos_ratio,
                "leader_fund_coverage": coverage,
                "secondary_pos_ratio": s_pos,
                "leader_secondary_converge": converge,
                "leader_improve_streak": improve_streak,
                "leader_slope_stability": slope_stability,
                "growth_accel": growth_accel,
                "valuation_match": valuation_match,
            }
        return out

    def enrich_signal_panel(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.copy().sort_values(["trade_date", "sector_id"]).reset_index(drop=True)
        if "leader_f4" not in out.columns:
            out["leader_f4"] = pd.to_numeric(out.get("f4", 0.0), errors="coerce").fillna(0.0)
        if "leader_pos_ratio" not in out.columns:
            f4_pos = (pd.to_numeric(out.get("f4", 0.0), errors="coerce").fillna(0.0) > 0).astype(float)
            f2_pos = (pd.to_numeric(out.get("f2", 0.0), errors="coerce").fillna(0.0) > 0).astype(float)
            out["leader_pos_ratio"] = 0.5 * f4_pos + 0.5 * f2_pos
        if "leader_fund_coverage" not in out.columns:
            has_f4 = pd.to_numeric(out.get("f4", np.nan), errors="coerce").notna().astype(float)
            out["leader_fund_coverage"] = has_f4
        if "secondary_pos_ratio" not in out.columns:
            out["secondary_pos_ratio"] = out["leader_pos_ratio"] * 0.8
        if "leader_secondary_converge" not in out.columns:
            out["leader_secondary_converge"] = np.clip(1.0 - (out["leader_pos_ratio"] - out["secondary_pos_ratio"]).abs(), 0.0, 1.0)
        if "leader_improve_streak" not in out.columns:
            out["leader_improve_streak"] = rank_pct_01(pd.to_numeric(out.get("leader_f4", 0.0), errors="coerce").fillna(0.0)) * 4.0
        if "leader_slope_stability" not in out.columns:
            out["leader_slope_stability"] = np.clip(1.0 - rank_pct_01(pd.to_numeric(out.get("f5", 0.0), errors="coerce").fillna(0.0)), 0.0, 1.0)
        if "growth_accel" not in out.columns:
            out["growth_accel"] = pd.to_numeric(out.get("leader_f4", 0.0), errors="coerce").fillna(0.0)
        if "valuation_match" not in out.columns:
            out["valuation_match"] = (
                pd.to_numeric(out.get("growth_accel", 0.0), errors="coerce").fillna(0.0)
                - 0.2 * pd.to_numeric(out.get("f5", 0.0), errors="coerce").fillna(0.0)
            )
        out["crowding_prev"] = out.groupby("sector_id")["crowding"].shift(1).fillna(out["crowding"])
        out["crowding_chg"] = out["crowding"] - out["crowding_prev"]

        # Long-line trend mining features: level change + acceleration on LP/F2/F3/F4.
        out["lp_prev"] = out.groupby("sector_id")["long_term_score"].shift(1).fillna(out["long_term_score"])
        out["lp_chg"] = out["long_term_score"] - out["lp_prev"]
        out["lp_chg_prev"] = out.groupby("sector_id")["lp_chg"].shift(1).fillna(out["lp_chg"])
        out["lp_accel"] = out["lp_chg"] - out["lp_chg_prev"]
        for col in ["f2", "f3", "f4"]:
            prev_col = f"{col}_prev"
            chg_col = f"{col}_chg"
            out[prev_col] = out.groupby("sector_id")[col].shift(1).fillna(out[col])
            out[chg_col] = out[col] - out[prev_col]
        out["leader_f4_prev"] = out.groupby("sector_id")["leader_f4"].shift(1).fillna(out["leader_f4"])
        out["leader_f4_chg"] = out["leader_f4"] - out["leader_f4_prev"]
        out["leader_streak_prev"] = out.groupby("sector_id")["leader_improve_streak"].shift(1).fillna(out["leader_improve_streak"])
        out["leader_streak_chg"] = out["leader_improve_streak"] - out["leader_streak_prev"]
        return out

    if cache_path.exists() and not force_refresh:
        panel_df = pd.read_csv(cache_path)
        panel_df["trade_date"] = pd.to_datetime(panel_df["trade_date"]).dt.date
        required = {
            "short_term_score",
            "long_term_score",
            "entry_score",
            "f1",
            "f2",
            "f3",
            "f4",
            "f5",
            "crowding",
            "target_weight",
            "short_tag",
            "long_tag",
        }
        if required.issubset(set(panel_df.columns)):
            return enrich_signal_panel(panel_df)
        print("[signals] cache missing new factor fields, rebuilding signal cache ...")

    engine = StrategyEngine(cfg)
    # Backtest signal panel only consumes sector-level outputs; skip stock scoring for speed.
    if hasattr(engine, "_compute_stock_scores"):
        engine._compute_stock_scores = lambda *args, **kwargs: []  # type: ignore[method-assign]
    rows: list[dict[str, Any]] = []
    total = len(trade_dates)
    price_idx = price_df.sort_values(["trade_date", "symbol"]).set_index("trade_date")
    fund_df = fundamental_df.copy()
    has_fund = not fund_df.empty and "trade_date" in fund_df.columns
    if has_fund:
        fund_df["trade_date"] = pd.to_datetime(fund_df["trade_date"]).dt.date
        fund_df = fund_df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    for i, dt in enumerate(trade_dates, start=1):
        if price_lookback_days is None or price_lookback_days <= 0:
            start_dt = date.min
        else:
            start_dt = dt - timedelta(days=int(price_lookback_days))
        price_slice = price_idx.loc[start_dt:dt].reset_index()
        if has_fund:
            f_hist_slice = fund_df[fund_df["trade_date"] <= dt]
            f_latest_slice = f_hist_slice.sort_values(["symbol", "trade_date"]).drop_duplicates(subset=["symbol"], keep="last")
        else:
            f_hist_slice = pd.DataFrame()
            f_latest_slice = pd.DataFrame()

        leader_snap = _build_leader_fund_snapshot(
            price_slice=price_slice,
            f_hist_slice=f_hist_slice,
            f_latest_slice=f_latest_slice,
        )

        result = engine.run(
            market=market,
            trade_date=dt,
            sector_map_df=sector_map_df,
            price_df=price_slice,
            fundamental_df=f_latest_slice,
            news_input_rows=[],
        )
        for r in result.sector_rows:
            sid = str(r["sector_id"])
            leader = leader_snap.get(sid, {})
            rows.append(
                {
                    "trade_date": dt,
                    "sector_id": sid,
                    "sector_name": str(r["sector_name"]),
                    "short_term_score": float(r["short_term_score"]),
                    "long_term_score": float(r["long_term_score"]),
                    "entry_score": float(r["entry_score"]),
                    "f1": float(r.get("f1", 0.0)),
                    "f2": float(r.get("f2", 0.0)),
                    "f3": float(r.get("f3", 0.0)),
                    "f4": float(r.get("f4", 0.0)),
                    "f5": float(r["f5"]),
                    "crowding": float(r["crowding"]),
                    "score_delta_5d": float(r.get("score_delta_5d", 0.0)),
                    "pen_crowd": float(r.get("pen_crowd", 1.0)),
                    "pen_gate": float(r.get("pen_gate", 1.0)),
                    "pen_mom": float(r.get("pen_mom", 1.0)),
                    "target_weight": float(r["target_weight"]),
                    "short_tag": str(r["short_tag"]),
                    "long_tag": str(r["long_tag"]),
                    "leader_f4": float(leader.get("leader_f4", 0.0)),
                    "leader_pos_ratio": float(leader.get("leader_pos_ratio", 0.0)),
                    "leader_fund_coverage": float(leader.get("leader_fund_coverage", 0.0)),
                    "secondary_pos_ratio": float(leader.get("secondary_pos_ratio", 0.0)),
                    "leader_secondary_converge": float(leader.get("leader_secondary_converge", 0.0)),
                    "leader_improve_streak": float(leader.get("leader_improve_streak", 0.0)),
                    "leader_slope_stability": float(leader.get("leader_slope_stability", 0.0)),
                    "growth_accel": float(leader.get("growth_accel", 0.0)),
                    "valuation_match": float(leader.get("valuation_match", 0.0)),
                }
            )
        if i % 15 == 0 or i == total:
            print(f"[signals] progress={i}/{total}")

    panel_df = enrich_signal_panel(pd.DataFrame(rows))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    panel_df.to_csv(cache_path, index=False, encoding="utf-8")
    return panel_df


def choose_rebalance_dates(trade_dates: list[date], frequency: str) -> list[date]:
    df = pd.DataFrame({"trade_date": pd.to_datetime(pd.Series(trade_dates))})
    df["iso_year"] = df["trade_date"].dt.isocalendar().year.astype(int)
    df["iso_week"] = df["trade_date"].dt.isocalendar().week.astype(int)
    df["year"] = df["trade_date"].dt.year
    df["month"] = df["trade_date"].dt.month

    if frequency == "weekly":
        out = df.groupby(["iso_year", "iso_week"], as_index=False)["trade_date"].min()
        return out["trade_date"].dt.date.tolist()

    if frequency == "biweekly":
        weekly = df.groupby(["iso_year", "iso_week"], as_index=False)["trade_date"].min()
        weekly = weekly.sort_values("trade_date").reset_index(drop=True)
        bi = weekly[weekly.index % 2 == 0]
        return bi["trade_date"].dt.date.tolist()

    if frequency == "monthly":
        out = df.groupby(["year", "month"], as_index=False)["trade_date"].min()
        return out["trade_date"].dt.date.tolist()

    raise ValueError(f"unsupported frequency: {frequency}")


def build_theme_sector_map(sector_map_df: pd.DataFrame) -> dict[str, list[str]]:
    if sector_map_df.empty or "sector_id" not in sector_map_df.columns:
        return {}
    sec = sector_map_df[["sector_id", "sector_name"]].drop_duplicates(subset=["sector_id"]).copy()
    sec["sector_name"] = sec["sector_name"].fillna("").astype(str)
    patterns = {k: re.compile(v, flags=re.IGNORECASE) for k, v in THEME_PATTERNS.items()}
    out: dict[str, list[str]] = {}
    for _, row in sec.iterrows():
        sid = str(row["sector_id"])
        nm = str(row["sector_name"])
        out[sid] = [theme for theme, pat in patterns.items() if bool(pat.search(nm))]
    return out


def aggregate_theme_diagnostics(
    period_rows: list[dict[str, Any]],
    themes: list[str],
) -> dict[str, dict[str, float]]:
    contrib = defaultdict(float)
    start_cnt = defaultdict(int)
    succ_cnt = defaultdict(int)
    false_cnt = defaultdict(int)
    lead_sum = defaultdict(float)

    for row in period_rows:
        c_map = row.get("theme_contrib", {}) or {}
        s_map = row.get("theme_start", {}) or {}
        ok_map = row.get("theme_success", {}) or {}
        f_map = row.get("theme_false", {}) or {}
        l_map = row.get("theme_lead_sum", {}) or {}
        for k, v in c_map.items():
            contrib[str(k)] += float(v)
        for k, v in s_map.items():
            start_cnt[str(k)] += int(v)
        for k, v in ok_map.items():
            succ_cnt[str(k)] += int(v)
        for k, v in f_map.items():
            false_cnt[str(k)] += int(v)
        for k, v in l_map.items():
            lead_sum[str(k)] += float(v)

    out: dict[str, dict[str, float]] = {}
    for t in themes:
        s = int(start_cnt.get(t, 0))
        ok = int(succ_cnt.get(t, 0))
        fs = int(false_cnt.get(t, 0))
        ls = float(lead_sum.get(t, 0.0))
        out[t] = {
            "capture_rate": float(ok / max(s, 1)),
            "false_start_rate": float(fs / max(s, 1)),
            "avg_lead_periods": float(ls / max(ok, 1)),
            "contribution_pnl": float(contrib.get(t, 0.0)),
            "n_start_signals": float(s),
            "n_success": float(ok),
            "n_false_start": float(fs),
        }
    return out


def _validate_signal_lag_features(panel_df: pd.DataFrame) -> dict[str, Any]:
    if panel_df.empty:
        return {"passed": False, "reason": "empty_signal_panel"}
    df = panel_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    lag_defs = [
        ("lp_prev", "long_term_score"),
        ("f2_prev", "f2"),
        ("f3_prev", "f3"),
        ("f4_prev", "f4"),
        ("leader_f4_prev", "leader_f4"),
        ("leader_streak_prev", "leader_improve_streak"),
    ]
    total_checked = 0
    total_fail = 0
    used_pairs: list[str] = []
    for lag_col, src_col in lag_defs:
        if lag_col not in df.columns or src_col not in df.columns:
            continue
        used_pairs.append(f"{lag_col}<-{src_col}")
        part = df[["sector_id", "trade_date", lag_col, src_col]].copy()
        part = part.sort_values(["sector_id", "trade_date"]).reset_index(drop=True)
        expected = part.groupby("sector_id")[src_col].shift(1).fillna(part[src_col])
        lag_v = pd.to_numeric(part[lag_col], errors="coerce").fillna(0.0).values
        exp_v = pd.to_numeric(expected, errors="coerce").fillna(0.0).values
        diff = np.abs(lag_v - exp_v)
        fail = int(np.sum(diff > 1e-10))
        total_checked += int(len(part))
        total_fail += fail
    if not used_pairs:
        return {"passed": False, "reason": "no_lag_columns"}
    return {
        "passed": bool(total_fail == 0),
        "checked_rows": int(total_checked),
        "mismatch_rows": int(total_fail),
        "columns": used_pairs,
    }


def _validate_execution_next_trade_day(results: dict[str, Any], trade_dates: list[date]) -> dict[str, Any]:
    if not trade_dates:
        return {"passed": False, "reason": "empty_trade_dates"}
    trade_index = {d: i for i, d in enumerate(trade_dates)}
    checked = 0
    failed = 0
    for sec in results.values():
        rows = sec.get("best_eval", {}).get("full_path_periods", [])
        for row in rows:
            try:
                d0 = datetime.fromisoformat(str(row["decision_date"])).date()
                d1 = datetime.fromisoformat(str(row["next_decision_date"])).date()
                s0 = datetime.fromisoformat(str(row["start_trade_date"])).date()
                s1 = datetime.fromisoformat(str(row["end_trade_date"])).date()
            except Exception:
                failed += 1
                checked += 1
                continue
            idx_d0 = trade_index.get(d0)
            idx_d1 = trade_index.get(d1)
            idx_s0 = trade_index.get(s0)
            idx_s1 = trade_index.get(s1)
            checked += 1
            if idx_d0 is None or idx_d1 is None or idx_s0 is None or idx_s1 is None:
                failed += 1
                continue
            if idx_s0 != idx_d0 + 1 or idx_s1 != idx_d1 + 1:
                failed += 1
    return {
        "passed": bool(failed == 0),
        "checked_rows": int(checked),
        "failed_rows": int(failed),
    }


def validate_no_lookahead(
    panel_df: pd.DataFrame,
    results: dict[str, Any],
    trade_dates: list[date],
) -> dict[str, Any]:
    signal_lag = _validate_signal_lag_features(panel_df)
    exec_next_day = _validate_execution_next_trade_day(results, trade_dates)
    passed = bool(signal_lag.get("passed", False) and exec_next_day.get("passed", False))
    return {
        "passed": passed,
        "checks": {
            "signal_lag_features": signal_lag,
            "execution_next_trade_day": exec_next_day,
        },
    }


def compare_against_baseline(
    report: dict[str, Any],
    baseline_path: Path,
    no_lookahead_passed: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "baseline_path": str(baseline_path),
        "baseline_found": False,
        "line_comparisons": {},
        "line_acceptance": {},
        "recommended_line_acceptance": {},
    }
    if not baseline_path.exists():
        out["reason"] = "baseline_missing"
        return out

    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except Exception as e:
        out["reason"] = f"baseline_read_error: {e}"
        return out

    out["baseline_found"] = True
    for line_key in ["long_biweekly", "long_monthly"]:
        cur_line = report.get("results", {}).get(line_key, {})
        base_line = baseline.get("results", {}).get(line_key, {})
        if not cur_line or not base_line:
            continue
        cur_full = cur_line.get("best_eval", {}).get("full_metrics", {})
        base_full = base_line.get("best_eval", {}).get("full_metrics", {})
        cur_ann = float(cur_full.get("ann_return", 0.0))
        base_ann = float(base_full.get("ann_return", 0.0))
        cur_rob = float(cur_line.get("robust_min_ann_return", cur_ann))
        base_rob = float(base_line.get("robust_min_ann_return", base_ann))
        cur_dd_abs = abs(float(cur_full.get("max_drawdown", 0.0)))
        base_dd_abs = abs(float(base_full.get("max_drawdown", 0.0)))
        cur_cost_share = float(cur_full.get("cost_share", float("inf")))
        ann_rel = float(cur_ann / base_ann) if abs(base_ann) > EPS else None
        out["line_comparisons"][line_key] = {
            "current": {
                "ann_return": cur_ann,
                "robust_min_ann_return": cur_rob,
                "max_drawdown_abs": cur_dd_abs,
                "cost_share": cur_cost_share,
            },
            "baseline": {
                "ann_return": base_ann,
                "robust_min_ann_return": base_rob,
                "max_drawdown_abs": base_dd_abs,
                "cost_share": float(base_full.get("cost_share", float("inf"))),
            },
            "delta": {
                "ann_return": cur_ann - base_ann,
                "ann_return_ratio": ann_rel,
                "robust_min_ann_return": cur_rob - base_rob,
                "max_drawdown_abs": cur_dd_abs - base_dd_abs,
                "cost_share": cur_cost_share - float(base_full.get("cost_share", float("inf"))),
            },
        }
        ann_ratio = out["line_comparisons"][line_key]["delta"].get("ann_return_ratio")
        if ann_ratio is None:
            crit_ann = bool(out["line_comparisons"][line_key]["delta"]["ann_return"] > 0.0)
        else:
            crit_ann = bool(float(ann_ratio) >= 1.25)
        crit_rob = bool(out["line_comparisons"][line_key]["delta"]["robust_min_ann_return"] >= 0.0)
        crit_dd = bool(out["line_comparisons"][line_key]["delta"]["max_drawdown_abs"] <= 0.03)
        crit_cost = bool(float(out["line_comparisons"][line_key]["current"]["cost_share"]) <= 0.08)
        crit_nl = bool(no_lookahead_passed)
        out["line_acceptance"][line_key] = {
            "passed": bool(crit_ann and crit_rob and crit_dd and crit_cost and crit_nl),
            "criteria": {
                "ann_return_up_25pct": crit_ann,
                "robust_min_not_lower": crit_rob,
                "max_drawdown_not_worse_over_3pct": crit_dd,
                "cost_share_le_0_08": crit_cost,
                "no_lookahead_passed": crit_nl,
            },
        }

    rec_line = str(report.get("recommended_long_line", "long_biweekly"))
    rec_cmp = out["line_acceptance"].get(rec_line)
    if rec_cmp is None:
        out["recommended_line_acceptance"] = {"line": rec_line, "passed": False, "reason": "missing_line_comparison"}
        return out
    out["recommended_line_acceptance"] = {
        "line": rec_line,
        "passed": bool(rec_cmp.get("passed", False)),
        "criteria": rec_cmp.get("criteria", {}),
    }
    return out


def select_recommended_long_line(
    report: dict[str, Any],
    baseline_comparison: dict[str, Any],
) -> str:
    candidates = ["long_biweekly", "long_monthly"]
    acceptance = baseline_comparison.get("line_acceptance", {}) or {}
    passed = [k for k in candidates if bool(acceptance.get(k, {}).get("passed", False))]
    if passed:
        return max(
            passed,
            key=lambda k: float(report["results"][k]["best_eval"]["full_metrics"]["ann_return"]),
        )
    return max(
        candidates,
        key=lambda k: float(report["results"][k]["robust_min_ann_return"]),
    )


def rank_top_pct_desc(values: pd.Series) -> pd.Series:
    return values.rank(method="average", ascending=False, pct=True)


def rank_pct_01(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True)


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(v, 0.0) for v in weights.values()))
    if total <= EPS:
        return {}
    return {k: max(v, 0.0) / total for k, v in weights.items() if v > EPS}


def normalize_positive_weights(weights: dict[str, float], fallback: dict[str, float]) -> dict[str, float]:
    out = {k: float(max(v, 0.0)) for k, v in weights.items()}
    s = float(sum(out.values()))
    if s <= EPS:
        return dict(fallback)
    return {k: v / s for k, v in out.items()}


def cap_and_floor_weights(
    raw_weights: dict[str, float],
    min_weight: float,
    max_weight: float,
) -> dict[str, float]:
    weights = {k: max(v, 0.0) for k, v in raw_weights.items()}
    weights = normalize_weights(weights)
    if not weights:
        return {}

    for _ in range(8):
        over_keys = [k for k, v in weights.items() if v > max_weight]
        if not over_keys:
            break
        excess = sum(weights[k] - max_weight for k in over_keys)
        for k in over_keys:
            weights[k] = max_weight
        under_keys = [k for k in weights if k not in over_keys]
        under_total = sum(weights[k] for k in under_keys)
        if under_total <= EPS:
            break
        for k in under_keys:
            weights[k] += excess * (weights[k] / under_total)
        weights = normalize_weights(weights)

    weights = {k: v for k, v in weights.items() if v >= min_weight}
    weights = normalize_weights(weights)
    return weights


def calc_cost(
    prev_w: dict[str, float],
    new_w: dict[str, float],
    cost_model: CostModel,
) -> tuple[float, float, float]:
    symbols = set(prev_w) | set(new_w)
    turnover = 0.0
    sell_turnover = 0.0
    for sym in symbols:
        prev = prev_w.get(sym, 0.0)
        new = new_w.get(sym, 0.0)
        turnover += abs(new - prev)
        sell_turnover += max(prev - new, 0.0)
    fee = turnover * (cost_model.one_way_bps / 10000.0)
    stamp = sell_turnover * (cost_model.stamp_tax_sell_bps / 10000.0)
    exec_penalty = turnover * (cost_model.execution_penalty_bps / 10000.0)
    return fee + stamp + exec_penalty, turnover, sell_turnover


def apply_turnover_cap(
    prev_w: dict[str, float],
    target_w: dict[str, float],
    turnover_cap: float,
) -> dict[str, float]:
    if not prev_w:
        return target_w
    if turnover_cap >= 1.999:
        return target_w

    symbols = sorted(set(prev_w) | set(target_w))
    desired_delta = {s: target_w.get(s, 0.0) - prev_w.get(s, 0.0) for s in symbols}
    reductions = sorted([s for s in symbols if desired_delta[s] < -EPS], key=lambda s: desired_delta[s])
    adds = sorted([s for s in symbols if desired_delta[s] > EPS], key=lambda s: desired_delta[s], reverse=True)

    new_w = dict(prev_w)
    used_turnover = 0.0
    reduced_total = 0.0

    for s in reductions:
        if used_turnover >= turnover_cap - EPS:
            break
        need = -desired_delta[s]
        allow = min(need, turnover_cap - used_turnover)
        if allow <= 0:
            continue
        new_w[s] = max(new_w.get(s, 0.0) - allow, 0.0)
        used_turnover += allow
        reduced_total += allow

    cash_prev = max(0.0, 1.0 - sum(prev_w.values()))
    add_budget = cash_prev + reduced_total
    add_used = 0.0
    for s in adds:
        if used_turnover >= turnover_cap - EPS:
            break
        if add_used >= add_budget - EPS:
            break
        need = desired_delta[s]
        allow = min(need, turnover_cap - used_turnover, add_budget - add_used)
        if allow <= 0:
            continue
        new_w[s] = new_w.get(s, 0.0) + allow
        used_turnover += allow
        add_used += allow

    new_w = {k: v for k, v in new_w.items() if v > EPS}
    gross = sum(new_w.values())
    if gross > 1.0 + 1e-6:
        scale = 1.0 / gross
        new_w = {k: v * scale for k, v in new_w.items()}
    return new_w


def _new_long_state() -> dict[str, Any]:
    return {
        "state": STATE_NEUTRAL,
        "obs_age": 0,
        "confirm_streak": 0,
        "hold_age_state": 0,
        "derisk_age": 0,
        "add_layers": 0,
        "last_p_keep": 0.0,
        "last_leader_chg": 0.0,
        "last_breadth_chg": 0.0,
    }


def build_long_signal_frame(panel_slice: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    df = panel_slice.copy()
    df["crowd_pct"] = rank_pct_01(df["crowding"])
    df["risk_pct"] = rank_pct_01(df["f5"])

    for c in [
        "leader_f4",
        "leader_f4_chg",
        "leader_streak_chg",
        "leader_pos_ratio",
        "leader_fund_coverage",
        "secondary_pos_ratio",
        "leader_secondary_converge",
        "leader_improve_streak",
        "leader_slope_stability",
        "valuation_match",
    ]:
        if c not in df.columns:
            df[c] = 0.0
    for c in ["lp_chg", "lp_accel", "f2_chg", "f3_chg", "f4_chg"]:
        if c not in df.columns:
            df[c] = 0.0

    # Percentile features
    f4_fill = df["f4"].fillna(float(df["f4"].median()) if df["f4"].notna().any() else 0.0)
    df["leader_f4_pct"] = rank_pct_01(pd.to_numeric(df["leader_f4"], errors="coerce").fillna(0.0))
    df["leader_chg_pct"] = rank_pct_01(pd.to_numeric(df["leader_f4_chg"], errors="coerce").fillna(0.0))
    df["leader_streak_chg_pct"] = rank_pct_01(pd.to_numeric(df["leader_streak_chg"], errors="coerce").fillna(0.0))
    df["leader_pos_pct"] = rank_pct_01(pd.to_numeric(df["leader_pos_ratio"], errors="coerce").fillna(0.0))
    df["leader_cov_pct"] = rank_pct_01(pd.to_numeric(df["leader_fund_coverage"], errors="coerce").fillna(0.0))
    df["secondary_pos_pct"] = rank_pct_01(pd.to_numeric(df["secondary_pos_ratio"], errors="coerce").fillna(0.0))
    df["converge_pct"] = rank_pct_01(pd.to_numeric(df["leader_secondary_converge"], errors="coerce").fillna(0.0))
    df["improve_streak_pct"] = rank_pct_01(pd.to_numeric(df["leader_improve_streak"], errors="coerce").fillna(0.0))
    df["slope_stability_pct"] = rank_pct_01(pd.to_numeric(df["leader_slope_stability"], errors="coerce").fillna(0.0))
    df["valuation_pct"] = rank_pct_01(pd.to_numeric(df["valuation_match"], errors="coerce").fillna(0.0))
    df["consistency_pct"] = 0.60 * df["secondary_pos_pct"] + 0.40 * df["converge_pct"]
    df["sustain_pct"] = 0.55 * df["improve_streak_pct"] + 0.45 * df["slope_stability_pct"]
    df["f3_chg_pct"] = rank_pct_01(pd.to_numeric(df["f3_chg"], errors="coerce").fillna(0.0))

    # P_keep: continuation + fundamentals + consistency + sustain + valuation-growth match.
    df["score_keep"] = df["long_term_score"] - params["b1"] * df["f5"] - params["b2"] * df["crowd_pct"]
    keep_family = normalize_positive_weights(
        {
            "score_keep": 0.56,
            "entry": 0.20,
            "f4": 0.08,
            "leader_f4": float(params.get("w_keep_leader_f4_lp", 0.10)),
            "leader_pos": float(params.get("w_keep_leader_pos_lp", 0.06)),
            "consistency": float(params.get("w_keep_consistency_lp", 0.07)),
            "sustain": float(params.get("w_keep_sustain_lp", 0.06)),
            "valuation": float(params.get("w_keep_valuation_lp", 0.05)),
        },
        fallback={
            "score_keep": 0.50,
            "entry": 0.18,
            "f4": 0.08,
            "leader_f4": 0.08,
            "leader_pos": 0.05,
            "consistency": 0.05,
            "sustain": 0.04,
            "valuation": 0.02,
        },
    )
    keep_base = (
        keep_family["score_keep"] * rank_pct_01(df["score_keep"])
        + keep_family["entry"] * rank_pct_01(df["entry_score"])
        + keep_family["f4"] * rank_pct_01(f4_fill)
        + keep_family["leader_f4"] * df["leader_f4_pct"]
        + keep_family["leader_pos"] * df["leader_pos_pct"]
        + keep_family["consistency"] * df["consistency_pct"]
        + keep_family["sustain"] * df["sustain_pct"]
        + keep_family["valuation"] * df["valuation_pct"]
    )
    keep_cov_scale = np.clip(0.70 + 0.30 * df["leader_cov_pct"], 0.55, 1.00)
    df["p_keep"] = keep_base * keep_cov_scale

    # P_start: early acceleration with structure+fundamentals gating.
    start_family = normalize_positive_weights(
        {
            "lp_chg": float(params.get("w_start_lp_chg", 0.31)),
            "lp_accel": float(params.get("w_start_lp_accel", 0.21)),
            "f2_chg": float(params.get("w_start_f2_chg", 0.16)),
            "f3_chg": float(params.get("w_start_f3_chg", 0.13)),
            "f4_chg": float(params.get("w_start_f4_chg", 0.07)),
            "leader_f4_chg": float(params.get("w_start_leader_f4_chg_lp", 0.12)),
            "leader_streak_chg": float(params.get("w_start_leader_streak_chg_lp", 0.10)),
        },
        fallback={
            "lp_chg": 0.28,
            "lp_accel": 0.19,
            "f2_chg": 0.15,
            "f3_chg": 0.12,
            "f4_chg": 0.07,
            "leader_f4_chg": 0.11,
            "leader_streak_chg": 0.08,
        },
    )
    lp_chg_pct = rank_pct_01(df["lp_chg"])
    lp_accel_pct = rank_pct_01(df["lp_accel"])
    f2_chg_pct = rank_pct_01(df["f2_chg"])
    f3_chg_pct = rank_pct_01(df["f3_chg"])
    f4_chg_pct = rank_pct_01(df["f4_chg"])
    df["p_start_raw"] = (
        start_family["lp_chg"] * lp_chg_pct
        + start_family["lp_accel"] * lp_accel_pct
        + start_family["f2_chg"] * f2_chg_pct
        + start_family["f3_chg"] * f3_chg_pct
        + start_family["f4_chg"] * f4_chg_pct
        + start_family["leader_f4_chg"] * df["leader_chg_pct"]
        + start_family["leader_streak_chg"] * df["leader_streak_chg_pct"]
    )
    cond_trend = (lp_chg_pct >= float(params.get("q_start_trend_lp", 0.55))).astype(float)
    cond_flow = (f2_chg_pct >= float(params.get("q_start_flow_lp", 0.55))).astype(float)
    cond_breadth = (f3_chg_pct >= float(params.get("q_start_breadth_lp", 0.55))).astype(float)
    cond_fund = (
        (df["leader_chg_pct"] >= float(params.get("q_leader_chg_min_lp", 0.55)))
        & (df["leader_pos_pct"] >= float(params.get("q_leader_pos_min_lp", 0.50)))
    ).astype(float)
    cond_consistency = (df["consistency_pct"] >= float(params.get("q_consistency_min_lp", 0.45))).astype(float)
    df["start_gate_score"] = (cond_trend + cond_flow + cond_breadth + cond_fund + cond_consistency) / 5.0
    gate_base = float(params.get("start_gate_base", 0.55))
    gate_span = float(params.get("start_gate_span", 0.45))
    start_cov_scale = np.clip(0.65 + 0.35 * df["leader_cov_pct"], 0.50, 1.00)
    df["p_start"] = (
        df["p_start_raw"]
        * np.clip(gate_base + gate_span * df["start_gate_score"], 0.0, 1.25)
        * start_cov_scale
    )

    start_mix = float(params.get("start_mix_lp", 0.30))
    df["signal_score"] = (1.0 - start_mix) * df["p_keep"] + start_mix * df["p_start"]
    df["top_pct"] = rank_top_pct_desc(df["signal_score"])
    return df


def build_target_weights_long_state_machine(
    panel_slice: pd.DataFrame,
    params: dict[str, Any],
    prev_weights: dict[str, float],
    hold_age: dict[str, int],
    state_by_sector: dict[str, dict[str, Any]],
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    if panel_slice.empty:
        return {}, pd.DataFrame(), {
            "state_count_obs": 0,
            "state_count_confirm": 0,
            "state_count_hold": 0,
            "state_count_derisk": 0,
            "confirm_lead_sum": 0.0,
            "confirm_entries": 0,
            "add_on_count": 0,
            "transitions": {},
        }
    df = build_long_signal_frame(panel_slice, params)
    df["sector_id"] = df["sector_id"].astype(str)

    # State machine hyper-params
    q_obs_start = float(params.get("q_obs_start_lp", 0.58))
    q_obs_gate = float(params.get("q_obs_gate_lp", 0.50))
    obs_ttl = int(params.get("obs_ttl_periods_lp", 3))
    confirm_need = int(params.get("confirm_streak_need_lp", 2))
    q_confirm_keep = float(params.get("q_confirm_keep_lp", 0.60))
    q_confirm_leader_chg = float(params.get("q_confirm_leader_chg_lp", 0.58))
    q_confirm_leader_pos = float(params.get("q_confirm_leader_pos_lp", 0.55))
    q_confirm_breadth = float(params.get("q_confirm_breadth_lp", 0.55))
    q_consistency_min = float(params.get("q_consistency_min_lp", 0.45))
    q_sustain_min = float(params.get("q_sustain_min_lp", 0.45))
    q_valuation_min = float(params.get("q_valuation_min_lp", 0.35))

    q_soft_keep = float(params.get("q_soft_derisk_keep_lp", 0.45))
    q_soft_breadth = float(params.get("q_soft_derisk_breadth_lp", 0.40))
    q_soft_crowd_chg = float(params.get("q_soft_derisk_crowd_chg_lp", 0.08))
    q_hard_keep = float(params.get("q_hard_exit_keep_lp", 0.30))
    q_hard_leader_chg = float(params.get("q_hard_exit_leader_chg_lp", 0.20))
    q_hard_risk = float(params.get("q_hard_exit_risk_lp", 0.90))
    recover_need = int(params.get("recover_streak_need_lp", 2))
    derisk_ttl = int(params.get("derisk_ttl_periods_lp", 4))
    add_max_layers = int(params.get("add_max_layers_lp", 2))
    q_add_keep_slope = float(params.get("q_add_keep_slope_lp", 0.03))
    q_add_leader_chg = float(params.get("q_add_leader_chg_lp", q_confirm_leader_chg))

    transitions = defaultdict(int)
    confirm_lead_sum = 0.0
    confirm_entries = 0
    row_state: dict[str, str] = {}
    row_confirm_streak: dict[str, int] = {}
    row_add_layers: dict[str, int] = {}
    row_confirm_entry: dict[str, int] = {}
    row_add_signal: dict[str, int] = {}

    for _, r in df.iterrows():
        sid = str(r["sector_id"])
        st = state_by_sector.get(sid, _new_long_state())
        prev_state = str(st["state"])

        obs_cond = bool(
            (float(r["p_start"]) >= q_obs_start)
            and (float(r["start_gate_score"]) >= q_obs_gate)
            and (float(r["leader_cov_pct"]) >= float(params.get("q_leader_cov_min_lp", 0.35)))
        )
        confirm_cond = bool(
            (float(r["p_keep"]) >= q_confirm_keep)
            and (float(r["leader_chg_pct"]) >= q_confirm_leader_chg)
            and (float(r["leader_pos_pct"]) >= q_confirm_leader_pos)
            and (float(r["f3_chg_pct"]) >= q_confirm_breadth)
            and (float(r["consistency_pct"]) >= q_consistency_min)
            and (float(r["sustain_pct"]) >= q_sustain_min)
            and (float(r["valuation_pct"]) >= q_valuation_min)
        )
        soft_derisk = bool(
            (float(r["p_keep"]) < q_soft_keep)
            or (float(r["f3_chg_pct"]) < q_soft_breadth)
            or (float(r["crowding_chg"]) > q_soft_crowd_chg)
        )
        hard_exit = bool(
            (float(r["p_keep"]) < q_hard_keep)
            or (float(r["leader_chg_pct"]) < q_hard_leader_chg)
            or (float(r["risk_pct"]) > q_hard_risk)
        )
        add_signal = 0
        confirm_entry = 0

        if prev_state == STATE_NEUTRAL:
            st = _new_long_state()
            if obs_cond:
                st["state"] = STATE_OBSERVE
                st["obs_age"] = 1
        elif prev_state == STATE_OBSERVE:
            st["obs_age"] = int(st.get("obs_age", 0)) + 1
            st["confirm_streak"] = int(st.get("confirm_streak", 0)) + 1 if confirm_cond else 0
            if int(st["confirm_streak"]) >= confirm_need:
                st["state"] = STATE_HOLD
                st["hold_age_state"] = 1
                st["derisk_age"] = 0
                st["add_layers"] = 0
                confirm_lead_sum += float(st.get("obs_age", 1))
                confirm_entries += 1
                confirm_entry = 1
                st["obs_age"] = 0
                st["confirm_streak"] = 0
            elif int(st["obs_age"]) > obs_ttl:
                st = _new_long_state()
        elif prev_state == STATE_HOLD:
            st["hold_age_state"] = int(st.get("hold_age_state", 0)) + 1
            st["confirm_streak"] = 0
            if hard_exit:
                st = _new_long_state()
            elif soft_derisk:
                st["state"] = STATE_DERISK
                st["derisk_age"] = 1
                st["confirm_streak"] = 0
            else:
                add_cond = bool(
                    (float(r["p_keep"]) - float(st.get("last_p_keep", 0.0)) >= q_add_keep_slope)
                    and (float(r["leader_chg_pct"]) >= q_add_leader_chg)
                    and (float(r["consistency_pct"]) >= q_consistency_min)
                )
                if add_cond and int(st.get("add_layers", 0)) < add_max_layers:
                    st["add_layers"] = int(st.get("add_layers", 0)) + 1
                    add_signal = 1
        elif prev_state == STATE_DERISK:
            st["derisk_age"] = int(st.get("derisk_age", 0)) + 1
            if hard_exit or int(st["derisk_age"]) > derisk_ttl:
                st = _new_long_state()
            else:
                st["confirm_streak"] = int(st.get("confirm_streak", 0)) + 1 if confirm_cond else 0
                if int(st["confirm_streak"]) >= recover_need:
                    st["state"] = STATE_HOLD
                    st["hold_age_state"] = 1
                    st["confirm_streak"] = 0
                    st["derisk_age"] = 0
        else:
            st = _new_long_state()

        now_state = str(st["state"])
        if prev_state != now_state:
            transitions[f"{prev_state}->{now_state}"] += 1
        st["last_p_keep"] = float(r["p_keep"])
        st["last_leader_chg"] = float(r["leader_chg_pct"])
        st["last_breadth_chg"] = float(r["f3_chg_pct"])
        state_by_sector[sid] = st
        row_state[sid] = now_state
        row_confirm_streak[sid] = int(st.get("confirm_streak", 0))
        row_add_layers[sid] = int(st.get("add_layers", 0))
        row_confirm_entry[sid] = int(confirm_entry)
        row_add_signal[sid] = int(add_signal)

    df["state"] = df["sector_id"].map(row_state).fillna(STATE_NEUTRAL)
    df["confirm_streak_state"] = df["sector_id"].map(row_confirm_streak).fillna(0).astype(int)
    df["add_layers_state"] = df["sector_id"].map(row_add_layers).fillna(0).astype(int)
    df["confirm_entry"] = df["sector_id"].map(row_confirm_entry).fillna(0).astype(int)
    df["add_signal"] = df["sector_id"].map(row_add_signal).fillna(0).astype(int)

    min_hold = int(params.get("min_hold_periods", 1))
    forced_ids = []
    for sid in prev_weights:
        st = state_by_sector.get(str(sid), _new_long_state())
        if hold_age.get(str(sid), 0) < min_hold and st.get("state") in {STATE_HOLD, STATE_DERISK}:
            forced_ids.append(str(sid))

    hold_df = df[df["state"] == STATE_HOLD].sort_values("signal_score", ascending=False)
    derisk_df = df[df["state"] == STATE_DERISK].sort_values("signal_score", ascending=False)
    forced_df = df[df["sector_id"].isin(forced_ids)].sort_values("signal_score", ascending=False)
    ordered = pd.concat([forced_df, hold_df, derisk_df], axis=0).drop_duplicates(subset=["sector_id"])
    selected = ordered.head(int(params["n_holdings"])).copy()
    if selected.empty:
        stats = {
            "state_count_obs": int((df["state"] == STATE_OBSERVE).sum()),
            "state_count_confirm": int(((df["state"] == STATE_OBSERVE) & (df["confirm_streak_state"] > 0)).sum()),
            "state_count_hold": int((df["state"] == STATE_HOLD).sum()),
            "state_count_derisk": int((df["state"] == STATE_DERISK).sum()),
            "confirm_lead_sum": float(confirm_lead_sum),
            "confirm_entries": int(confirm_entries),
            "add_on_count": 0,
            "transitions": dict(transitions),
        }
        return {}, selected, stats

    raw_weights: dict[str, float] = {}
    start_boost = float(params.get("start_weight_boost_lp", 0.30))
    q_start_min = float(params.get("q_start_min_lp", 0.58))
    add_weight_step = float(params.get("add_weight_step_lp", 0.08))
    derisk_weight_scale = float(params.get("derisk_weight_scale_lp", 0.40))
    for _, row in selected.iterrows():
        sid = str(row["sector_id"])
        base = float(row.get("target_weight", 0.0))
        if base <= 0:
            base = 1.0 / max(len(selected), 1)
        st = str(row.get("state", STATE_NEUTRAL))
        if st == STATE_HOLD:
            start_strength = float(max(0.0, float(row.get("p_start", 0.0)) - q_start_min))
            base *= 1.0 + start_boost * min(start_strength / max(1.0 - q_start_min, EPS), 1.0)
            base *= 1.0 + add_weight_step * float(max(int(row.get("add_layers_state", 0)), 0))
        elif st == STATE_DERISK:
            base *= max(derisk_weight_scale, 0.0)
        raw_weights[sid] = base

    weights = cap_and_floor_weights(
        raw_weights=raw_weights,
        min_weight=float(params["min_weight"]),
        max_weight=float(params["max_single_weight"]),
    )
    stats = {
        "state_count_obs": int((df["state"] == STATE_OBSERVE).sum()),
        "state_count_confirm": int(((df["state"] == STATE_OBSERVE) & (df["confirm_streak_state"] > 0)).sum()),
        "state_count_hold": int((df["state"] == STATE_HOLD).sum()),
        "state_count_derisk": int((df["state"] == STATE_DERISK).sum()),
        "confirm_lead_sum": float(confirm_lead_sum),
        "confirm_entries": int(confirm_entries),
        "add_on_count": int(((selected["state"] == STATE_HOLD) & (selected["add_signal"] > 0)).sum()),
        "transitions": dict(transitions),
    }
    return weights, selected, stats


def build_target_weights(
    line_type: str,
    panel_slice: pd.DataFrame,
    params: dict[str, Any],
    prev_weights: dict[str, float],
    hold_age: dict[str, int],
) -> tuple[dict[str, float], pd.DataFrame]:
    if panel_slice.empty:
        return {}, pd.DataFrame()

    df = panel_slice.copy()
    df["crowd_pct"] = rank_pct_01(df["crowding"])
    df["risk_pct"] = rank_pct_01(df["f5"])

    if line_type == "short":
        df["score_adj"] = df["short_term_score"] - params["a1"] * df["f5"] - params["a2"] * df["crowd_pct"]
        df["top_pct"] = rank_top_pct_desc(df["score_adj"])
        sell_mask = (
            (df["top_pct"] > params["q_sell_sp"])
            | (df["crowd_pct"] > min(params["q_crowd_sp"] + 0.03, 0.99))
            | (df["crowding_chg"] > params["q_crowd_chg_sp"] * 1.20)
        )
        buy_mask = (
            (df["top_pct"] <= params["q_buy_sp"])
            & (df["crowd_pct"] <= params["q_crowd_sp"])
            & (df["crowding_chg"] <= params["q_crowd_chg_sp"])
            & (df["risk_pct"] <= params["q_risk_sp"])
            & (~sell_mask)
        )
        hold_mask = (df["top_pct"] <= params["q_hold_sp"]) & (~sell_mask)

        buy_df = df[buy_mask].sort_values("score_adj", ascending=False)
        hold_df = df[hold_mask].sort_values("score_adj", ascending=False)
        ordered = pd.concat([buy_df, hold_df], axis=0).drop_duplicates(subset=["sector_id"])
        selected = ordered.head(int(params["n_holdings"])).copy()
        if not selected.empty:
            selected["signal_score"] = selected["score_adj"]
            selected["p_keep"] = rank_pct_01(df["score_adj"]).reindex(selected.index).fillna(0.0)
            selected["p_start"] = 0.0
            selected["start_gate_score"] = 0.0
            selected["start_signal"] = 0

    elif line_type == "long":
        # P_keep: continuation quality (trend level + confirmation + fundamentals).
        df["score_keep"] = df["long_term_score"] - params["b1"] * df["f5"] - params["b2"] * df["crowd_pct"]
        f4_fill = df["f4"].fillna(float(df["f4"].median()) if df["f4"].notna().any() else 0.0)
        for c in ["leader_f4", "leader_f4_chg", "leader_pos_ratio", "leader_fund_coverage"]:
            if c not in df.columns:
                df[c] = 0.0
        df["leader_f4_pct"] = rank_pct_01(pd.to_numeric(df["leader_f4"], errors="coerce").fillna(0.0))
        df["leader_chg_pct"] = rank_pct_01(pd.to_numeric(df["leader_f4_chg"], errors="coerce").fillna(0.0))
        df["leader_pos_pct"] = rank_pct_01(pd.to_numeric(df["leader_pos_ratio"], errors="coerce").fillna(0.0))
        df["leader_cov_pct"] = rank_pct_01(pd.to_numeric(df["leader_fund_coverage"], errors="coerce").fillna(0.0))
        keep_family = normalize_positive_weights(
            {
                "score_keep": 0.62,
                "entry": 0.22,
                "f4": 0.10,
                "leader_f4": float(params.get("w_keep_leader_f4_lp", 0.10)),
                "leader_pos": float(params.get("w_keep_leader_pos_lp", 0.06)),
            },
            fallback={
                "score_keep": 0.58,
                "entry": 0.22,
                "f4": 0.10,
                "leader_f4": 0.06,
                "leader_pos": 0.04,
            },
        )
        keep_base = (
            keep_family["score_keep"] * rank_pct_01(df["score_keep"])
            + keep_family["entry"] * rank_pct_01(df["entry_score"])
            + keep_family["f4"] * rank_pct_01(f4_fill)
            + keep_family["leader_f4"] * df["leader_f4_pct"]
            + keep_family["leader_pos"] * df["leader_pos_pct"]
        )
        keep_cov_scale = np.clip(0.75 + 0.25 * df["leader_cov_pct"], 0.60, 1.00)
        df["p_keep"] = keep_base * keep_cov_scale

        # P_start: early trend ignition (delta + acceleration families) with structure gating.
        for c in ["lp_chg", "lp_accel", "f2_chg", "f3_chg", "f4_chg", "leader_f4_chg"]:
            if c not in df.columns:
                df[c] = 0.0
        start_family = normalize_positive_weights(
            {
                "lp_chg": float(params.get("w_start_lp_chg", 0.35)),
                "lp_accel": float(params.get("w_start_lp_accel", 0.25)),
                "f2_chg": float(params.get("w_start_f2_chg", 0.18)),
                "f3_chg": float(params.get("w_start_f3_chg", 0.14)),
                "f4_chg": float(params.get("w_start_f4_chg", 0.08)),
                "leader_f4_chg": float(params.get("w_start_leader_f4_chg_lp", 0.12)),
            },
            fallback={
                "lp_chg": 0.31,
                "lp_accel": 0.21,
                "f2_chg": 0.16,
                "f3_chg": 0.13,
                "f4_chg": 0.07,
                "leader_f4_chg": 0.12,
            },
        )
        lp_chg_pct = rank_pct_01(df["lp_chg"])
        lp_accel_pct = rank_pct_01(df["lp_accel"])
        f2_chg_pct = rank_pct_01(df["f2_chg"])
        f3_chg_pct = rank_pct_01(df["f3_chg"])
        f4_chg_pct = rank_pct_01(df["f4_chg"])
        leader_chg_pct = df["leader_chg_pct"]
        df["p_start_raw"] = (
            start_family["lp_chg"] * lp_chg_pct
            + start_family["lp_accel"] * lp_accel_pct
            + start_family["f2_chg"] * f2_chg_pct
            + start_family["f3_chg"] * f3_chg_pct
            + start_family["f4_chg"] * f4_chg_pct
            + start_family["leader_f4_chg"] * leader_chg_pct
        )
        q_leader_chg_min = float(params.get("q_leader_chg_min_lp", 0.60))
        q_leader_pos_min = float(params.get("q_leader_pos_min_lp", 0.50))
        cond_trend = (lp_chg_pct >= float(params.get("q_start_trend_lp", 0.55))).astype(float)
        cond_flow = (f2_chg_pct >= float(params.get("q_start_flow_lp", 0.55))).astype(float)
        cond_breadth = (f3_chg_pct >= float(params.get("q_start_breadth_lp", 0.55))).astype(float)
        cond_fund = ((leader_chg_pct >= q_leader_chg_min) & (df["leader_pos_pct"] >= q_leader_pos_min)).astype(float)
        df["start_gate_score"] = (cond_trend + cond_flow + cond_breadth + cond_fund) / 4.0
        gate_base = float(params.get("start_gate_base", 0.60))
        gate_span = float(params.get("start_gate_span", 0.40))
        start_cov_scale = np.clip(0.70 + 0.30 * df["leader_cov_pct"], 0.55, 1.00)
        df["p_start"] = (
            df["p_start_raw"]
            * np.clip(gate_base + gate_span * df["start_gate_score"], 0.0, 1.25)
            * start_cov_scale
        )

        start_mix = float(params.get("start_mix_lp", 0.30))
        df["signal_score"] = (1.0 - start_mix) * df["p_keep"] + start_mix * df["p_start"]
        df["top_pct"] = rank_top_pct_desc(df["signal_score"])

        q_start_min = float(params.get("q_start_min_lp", 0.58))
        q_start_gate = float(params.get("q_start_gate_lp", 0.50))
        q_keep_min = float(params.get("q_keep_min_lp", 0.45))
        q_leader_f4_min = float(params.get("q_leader_f4_min_lp", 0.55))
        q_leader_cov_min = float(params.get("q_leader_cov_min_lp", 0.35))
        q_leader_sell_chg = float(params.get("q_leader_sell_chg_lp", 0.20))
        q_leader_sell_pos = float(params.get("q_leader_sell_pos_lp", max(0.0, q_leader_pos_min - 0.15)))

        sell_mask = (
            (df["top_pct"] > params["q_sell_lp"])
            | (df["crowd_pct"] > min(params["q_crowd_lp"] + 0.03, 0.99))
            | (df["p_keep"] < max(0.0, q_keep_min - 0.20))
            | (df["leader_chg_pct"] < q_leader_sell_chg)
            | (df["leader_pos_pct"] < q_leader_sell_pos)
        )
        buy_mask = (
            (df["top_pct"] <= params["q_buy_lp"])
            & (df["crowd_pct"] <= params["q_crowd_lp"])
            & (df["risk_pct"] <= params["q_risk_lp"])
            & (df["p_start"] >= q_start_min)
            & (df["start_gate_score"] >= q_start_gate)
            & (df["p_keep"] >= q_keep_min)
            & (df["leader_f4_pct"] >= q_leader_f4_min)
            & (df["leader_chg_pct"] >= q_leader_chg_min)
            & (df["leader_pos_pct"] >= q_leader_pos_min)
            & (df["leader_cov_pct"] >= q_leader_cov_min)
            & (~sell_mask)
        )
        hold_mask = (
            (df["top_pct"] <= params["q_hold_lp"])
            & (df["p_keep"] >= q_keep_min)
            & (df["leader_f4_pct"] >= max(0.0, q_leader_f4_min - 0.12))
            & (df["leader_pos_pct"] >= max(0.0, q_leader_pos_min - 0.15))
            & (~sell_mask)
        )

        forced_ids = []
        min_hold = int(params.get("min_hold_periods", 1))
        for sid in prev_weights:
            if hold_age.get(sid, 0) < min_hold:
                row = df[df["sector_id"] == sid]
                if not row.empty and not bool(sell_mask.loc[row.index[0]]):
                    forced_ids.append(sid)

        forced_df = df[df["sector_id"].isin(forced_ids)].sort_values("signal_score", ascending=False)
        buy_df = df[buy_mask].sort_values("signal_score", ascending=False)
        hold_df = df[hold_mask].sort_values("signal_score", ascending=False)
        ordered = pd.concat([forced_df, buy_df, hold_df], axis=0).drop_duplicates(subset=["sector_id"])
        selected = ordered.head(int(params["n_holdings"])).copy()
        if not selected.empty:
            selected["start_signal"] = (
                (selected["p_start"] >= q_start_min)
                & (selected["start_gate_score"] >= q_start_gate)
                & (selected["leader_chg_pct"] >= q_leader_chg_min)
                & (selected["leader_pos_pct"] >= q_leader_pos_min)
            ).astype(int)
    else:
        raise ValueError(f"unknown line_type={line_type}")

    if selected.empty:
        return {}, selected

    raw_weights: dict[str, float] = {}
    start_boost = float(params.get("start_weight_boost_lp", 0.35))
    q_start_min = float(params.get("q_start_min_lp", 0.58))
    for _, row in selected.iterrows():
        sid = str(row["sector_id"])
        base = float(row.get("target_weight", 0.0))
        if base <= 0:
            base = 1.0 / max(len(selected), 1)
        if line_type == "long":
            start_strength = float(max(0.0, float(row.get("p_start", 0.0)) - q_start_min))
            base *= 1.0 + start_boost * min(start_strength / max(1.0 - q_start_min, EPS), 1.0)
        raw_weights[sid] = base

    weights = cap_and_floor_weights(
        raw_weights=raw_weights,
        min_weight=float(params["min_weight"]),
        max_weight=float(params["max_single_weight"]),
    )
    return weights, selected


def summarize_period_returns(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "cum_return": 0.0,
            "ann_return": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
            "avg_cost": 0.0,
            "cost_share": float("inf"),
            "worst_month_return": 0.0,
            "n_periods": 0,
            "n_trade_days": 0,
            "n_new_entries": 0,
            "n_start_signals": 0,
            "start_capture_rate": 0.0,
            "false_start_rate": 0.0,
            "avg_lead_days": 0.0,
            "avg_start_capture_ret": 0.0,
            "avg_selected_p_start": 0.0,
            "avg_selected_p_keep": 0.0,
            "avg_selected_leader_f4": 0.0,
            "avg_selected_leader_pos": 0.0,
            "state_days_obs": 0,
            "state_days_confirm": 0,
            "state_days_hold": 0,
            "state_days_derisk": 0,
            "transition_counts": {},
            "avg_confirm_lead_periods": 0.0,
            "add_on_trades_count": 0,
        }

    net = df["net_return"].astype(float).values
    gross = df["gross_return"].astype(float).values
    days = df["n_trade_days"].astype(int).values
    curve = np.cumprod(1.0 + net)
    peaks = np.maximum.accumulate(curve)
    dd = curve / np.maximum(peaks, EPS) - 1.0
    total_days = int(np.sum(days))
    total_days = max(total_days, 1)

    daily_proxy: list[float] = []
    for r, d in zip(net, days):
        d_safe = max(int(d), 1)
        if r <= -0.999:
            r_daily = -0.999
        else:
            r_daily = float((1.0 + r) ** (1.0 / d_safe) - 1.0)
        daily_proxy.extend([r_daily] * d_safe)
    daily_arr = np.array(daily_proxy, dtype=float) if daily_proxy else np.zeros(1)

    cum = float(curve[-1] - 1.0)
    ann = float(curve[-1] ** (252.0 / total_days) - 1.0)
    vol = float(np.std(daily_arr, ddof=0) * np.sqrt(252.0))
    sharpe = float((np.mean(daily_arr) * 252.0) / max(vol, EPS))

    mdf = df.copy()
    mdf["month"] = pd.to_datetime(mdf["end_trade_date"]).dt.to_period("M").astype(str)
    monthly_rets = mdf.groupby("month")["net_return"].apply(lambda x: float(np.prod(1.0 + x.values) - 1.0))
    worst_month = float(monthly_rets.min()) if not monthly_rets.empty else 0.0

    total_cost = float(mdf["cost"].sum())
    gross_profit = float(np.sum(np.clip(gross, a_min=0.0, a_max=None)))
    cost_share = float(total_cost / max(gross_profit, EPS))

    n_new_entries = int(mdf["n_new_entries"].sum()) if "n_new_entries" in mdf.columns else 0
    n_start_signals = int(mdf["n_start_signals"].sum()) if "n_start_signals" in mdf.columns else 0
    n_start_success = int(mdf["n_start_success"].sum()) if "n_start_success" in mdf.columns else 0
    n_false_start = int(mdf["n_false_start"].sum()) if "n_false_start" in mdf.columns else 0
    lead_days_sum = float(mdf["lead_days_sum"].sum()) if "lead_days_sum" in mdf.columns else 0.0
    start_capture_ret_sum = float(mdf["start_capture_ret_sum"].sum()) if "start_capture_ret_sum" in mdf.columns else 0.0
    start_capture_rate = float(n_start_success / max(n_start_signals, 1))
    false_start_rate = float(n_false_start / max(n_start_signals, 1))
    avg_lead_days = float(lead_days_sum / max(n_start_success, 1))
    avg_start_capture_ret = float(start_capture_ret_sum / max(n_start_success, 1))
    avg_selected_p_start = float(mdf["avg_selected_p_start"].mean()) if "avg_selected_p_start" in mdf.columns else 0.0
    avg_selected_p_keep = float(mdf["avg_selected_p_keep"].mean()) if "avg_selected_p_keep" in mdf.columns else 0.0
    avg_selected_leader_f4 = float(mdf["avg_selected_leader_f4"].mean()) if "avg_selected_leader_f4" in mdf.columns else 0.0
    avg_selected_leader_pos = float(mdf["avg_selected_leader_pos"].mean()) if "avg_selected_leader_pos" in mdf.columns else 0.0
    state_days_obs = int(mdf["state_days_obs"].sum()) if "state_days_obs" in mdf.columns else 0
    state_days_confirm = int(mdf["state_days_confirm"].sum()) if "state_days_confirm" in mdf.columns else 0
    state_days_hold = int(mdf["state_days_hold"].sum()) if "state_days_hold" in mdf.columns else 0
    state_days_derisk = int(mdf["state_days_derisk"].sum()) if "state_days_derisk" in mdf.columns else 0
    confirm_lead_sum = float(mdf["confirm_lead_sum"].sum()) if "confirm_lead_sum" in mdf.columns else 0.0
    confirm_entries = int(mdf["confirm_entries"].sum()) if "confirm_entries" in mdf.columns else 0
    avg_confirm_lead = float(confirm_lead_sum / max(confirm_entries, 1))
    add_on_count = int(mdf["add_on_trades_count"].sum()) if "add_on_trades_count" in mdf.columns else 0
    trans_map = {
        "trans_s0_s1": "S0->S1",
        "trans_s1_s2": "S1->S2",
        "trans_s1_s0": "S1->S0",
        "trans_s2_s3": "S2->S3",
        "trans_s2_s0": "S2->S0",
        "trans_s3_s2": "S3->S2",
        "trans_s3_s0": "S3->S0",
    }
    transition_counts = {name: int(mdf[col].sum()) if col in mdf.columns else 0 for col, name in trans_map.items()}

    return {
        "cum_return": cum,
        "ann_return": ann,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": float(np.min(dd)),
        "win_rate": float(np.mean(net > 0)),
        "avg_turnover": float(df["turnover"].mean()),
        "avg_cost": float(df["cost"].mean()),
        "cost_share": cost_share,
        "worst_month_return": worst_month,
        "n_periods": int(len(df)),
        "n_trade_days": int(total_days),
        "n_new_entries": n_new_entries,
        "n_start_signals": n_start_signals,
        "start_capture_rate": start_capture_rate,
        "false_start_rate": false_start_rate,
        "avg_lead_days": avg_lead_days,
        "avg_start_capture_ret": avg_start_capture_ret,
        "avg_selected_p_start": avg_selected_p_start,
        "avg_selected_p_keep": avg_selected_p_keep,
        "avg_selected_leader_f4": avg_selected_leader_f4,
        "avg_selected_leader_pos": avg_selected_leader_pos,
        "state_days_obs": state_days_obs,
        "state_days_confirm": state_days_confirm,
        "state_days_hold": state_days_hold,
        "state_days_derisk": state_days_derisk,
        "transition_counts": transition_counts,
        "avg_confirm_lead_periods": avg_confirm_lead,
        "add_on_trades_count": add_on_count,
    }


def simulate_line(
    line_name: str,
    line_type: str,
    decisions: list[date],
    trade_dates: list[date],
    signal_by_date: dict[date, pd.DataFrame],
    sector_price_panels: dict[str, pd.DataFrame],
    params: dict[str, Any],
    cost_model: CostModel,
    start_price_field: str = "open",
    end_price_field: str = "close",
    start_period: int = 0,
    end_period: int | None = None,
    sector_theme_map: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    if start_price_field not in sector_price_panels or end_price_field not in sector_price_panels:
        raise ValueError(f"missing price field panel: start={start_price_field}, end={end_price_field}")
    start_panel = sector_price_panels[start_price_field]
    end_panel = sector_price_panels[end_price_field]
    close_panel = sector_price_panels.get("close", end_panel)

    if end_period is None:
        end_period = max(len(decisions) - 1, 0)
    if end_period <= start_period:
        return pd.DataFrame()

    trade_index = {d: i for i, d in enumerate(trade_dates)}
    prev_w: dict[str, float] = {}
    hold_age: dict[str, int] = {}
    long_state_by_sector: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for i in range(start_period, end_period):
        d0 = decisions[i]
        d1 = decisions[i + 1]
        idx0 = trade_index.get(d0)
        idx1 = trade_index.get(d1)
        if idx0 is None or idx1 is None:
            continue
        if idx0 + 1 >= len(trade_dates) or idx1 + 1 >= len(trade_dates):
            continue
        exec_start = trade_dates[idx0 + 1]
        exec_end = trade_dates[idx1 + 1]
        idx_exec0 = trade_index[exec_start]
        idx_exec1 = trade_index[exec_end]
        if idx_exec1 <= idx_exec0:
            continue

        panel_slice = signal_by_date.get(d0, pd.DataFrame())
        if line_type == "long":
            target, selected_meta, state_stats = build_target_weights_long_state_machine(
                panel_slice=panel_slice,
                params=params,
                prev_weights=prev_w,
                hold_age=hold_age,
                state_by_sector=long_state_by_sector,
            )
        else:
            target, selected_meta = build_target_weights(line_type, panel_slice, params, prev_w, hold_age)
            state_stats = {
                "state_count_obs": 0,
                "state_count_confirm": 0,
                "state_count_hold": 0,
                "state_count_derisk": 0,
                "confirm_lead_sum": 0.0,
                "confirm_entries": 0,
                "add_on_count": 0,
                "transitions": {},
            }
        target = apply_turnover_cap(prev_w, target, float(params["turnover_cap"]))
        target = cap_and_floor_weights(
            raw_weights=target,
            min_weight=float(params["min_weight"]),
            max_weight=float(params["max_single_weight"]),
        )
        selected_map = {}
        if not selected_meta.empty:
            selected_map = {
                str(r["sector_id"]): r
                for _, r in selected_meta.iterrows()
            }

        cost, turnover, sell_turnover = calc_cost(prev_w, target, cost_model)

        gross = 0.0
        hold_n = 0
        n_new_entries = 0
        n_start_signals = 0
        n_start_success = 0
        n_false_start = 0
        lead_days_sum = 0.0
        start_capture_ret_sum = 0.0
        theme_contrib: dict[str, float] = defaultdict(float)
        theme_start: dict[str, int] = defaultdict(int)
        theme_success: dict[str, int] = defaultdict(int)
        theme_false: dict[str, int] = defaultdict(int)
        theme_lead_sum: dict[str, float] = defaultdict(float)

        q_start_min = float(params.get("q_start_min_lp", 0.58))
        q_start_gate = float(params.get("q_start_gate_lp", 0.50))
        q_leader_chg_min = float(params.get("q_leader_chg_min_lp", 0.60))
        q_leader_pos_min = float(params.get("q_leader_pos_min_lp", 0.50))
        success_ret_thr = float(params.get("start_success_min_ret", 0.02))
        false_ret_thr = float(params.get("false_start_ret_th", -0.03))
        breakout_buffer = float(params.get("start_breakout_buffer", 0.0))

        for sid, w in target.items():
            if sid not in start_panel.columns or sid not in end_panel.columns:
                continue
            p0 = start_panel.at[exec_start, sid] if exec_start in start_panel.index else np.nan
            p1 = end_panel.at[exec_end, sid] if exec_end in end_panel.index else np.nan
            if pd.isna(p0) or pd.isna(p1) or float(p0) <= 0:
                continue
            hold_n += 1
            sid_ret = float(p1) / float(p0) - 1.0
            contrib = w * sid_ret
            gross += contrib
            if sector_theme_map is not None:
                for t in sector_theme_map.get(str(sid), []):
                    theme_contrib[t] += contrib

            is_new = sid not in prev_w
            if is_new:
                n_new_entries += 1

            if line_type == "long" and sid in selected_map:
                m = selected_map[sid]
                is_confirm_entry = int(m.get("confirm_entry", 0)) > 0
                p_start = float(m.get("p_start", 0.0))
                gate_score = float(m.get("start_gate_score", 0.0))
                leader_chg_pct = float(m.get("leader_chg_pct", 0.0))
                leader_pos_pct = float(m.get("leader_pos_pct", 0.0))
                if (
                    is_confirm_entry
                    and
                    p_start >= q_start_min
                    and gate_score >= q_start_gate
                    and leader_chg_pct >= q_leader_chg_min
                    and leader_pos_pct >= q_leader_pos_min
                ):
                    n_start_signals += 1
                    if sector_theme_map is not None:
                        for t in sector_theme_map.get(str(sid), []):
                            theme_start[t] += 1
                    c0 = close_panel.at[exec_start, sid] if exec_start in close_panel.index else np.nan
                    c1 = close_panel.at[exec_end, sid] if exec_end in close_panel.index else np.nan
                    if not pd.isna(c0) and not pd.isna(c1) and float(c0) > 0:
                        period_ret_close = float(c1) / float(c0) - 1.0

                        hist_start = max(0, idx_exec0 - 60)
                        prev_hist = close_panel[sid].iloc[hist_start:idx_exec0].dropna() if sid in close_panel.columns else pd.Series(dtype=float)
                        prev_high = float(prev_hist.max()) if not prev_hist.empty else float(c0)
                        fwd_path = close_panel[sid].iloc[idx_exec0 + 1 : idx_exec1 + 1].dropna() if sid in close_panel.columns else pd.Series(dtype=float)
                        breakout = False
                        lead_days = 0
                        if not fwd_path.empty:
                            hit = fwd_path >= prev_high * (1.0 + breakout_buffer)
                            if bool(hit.any()):
                                breakout = True
                                first_idx = int(np.argmax(hit.values))
                                lead_days = max(first_idx + 1, 1)
                        if breakout and period_ret_close >= success_ret_thr:
                            n_start_success += 1
                            lead_days_sum += float(lead_days)
                            start_capture_ret_sum += max(period_ret_close, 0.0)
                            if sector_theme_map is not None:
                                for t in sector_theme_map.get(str(sid), []):
                                    theme_success[t] += 1
                                    theme_lead_sum[t] += float(lead_days)
                        elif (not breakout) and period_ret_close <= false_ret_thr:
                            n_false_start += 1
                            if sector_theme_map is not None:
                                for t in sector_theme_map.get(str(sid), []):
                                    theme_false[t] += 1
        net = gross - cost

        next_hold_age: dict[str, int] = {}
        for sid in target:
            if sid in prev_w:
                next_hold_age[sid] = hold_age.get(sid, 1) + 1
            else:
                next_hold_age[sid] = 1
        hold_age = next_hold_age
        prev_w = target

        rows.append(
            {
                "line_name": line_name,
                "period_idx": i,
                "decision_date": d0.isoformat(),
                "next_decision_date": d1.isoformat(),
                "start_trade_date": exec_start.isoformat(),
                "end_trade_date": exec_end.isoformat(),
                "n_trade_days": int(idx_exec1 - idx_exec0),
                "gross_return": float(gross),
                "net_return": float(net),
                "cost": float(cost),
                "turnover": float(turnover),
                "sell_turnover": float(sell_turnover),
                "cash_weight": float(max(0.0, 1.0 - sum(target.values()))),
                "n_holdings": int(hold_n),
                "n_new_entries": int(n_new_entries),
                "n_start_signals": int(n_start_signals),
                "n_start_success": int(n_start_success),
                "n_false_start": int(n_false_start),
                "lead_days_sum": float(lead_days_sum),
                "start_capture_ret_sum": float(start_capture_ret_sum),
                "avg_selected_p_start": float(
                    selected_meta["p_start"].mean() if (not selected_meta.empty and "p_start" in selected_meta.columns) else 0.0
                ),
                "avg_selected_p_keep": float(
                    selected_meta["p_keep"].mean() if (not selected_meta.empty and "p_keep" in selected_meta.columns) else 0.0
                ),
                "avg_selected_leader_f4": float(
                    selected_meta["leader_f4"].mean() if (not selected_meta.empty and "leader_f4" in selected_meta.columns) else 0.0
                ),
                "avg_selected_leader_pos": float(
                    selected_meta["leader_pos_ratio"].mean() if (not selected_meta.empty and "leader_pos_ratio" in selected_meta.columns) else 0.0
                ),
                "state_days_obs": int(state_stats.get("state_count_obs", 0)),
                "state_days_confirm": int(state_stats.get("state_count_confirm", 0)),
                "state_days_hold": int(state_stats.get("state_count_hold", 0)),
                "state_days_derisk": int(state_stats.get("state_count_derisk", 0)),
                "confirm_lead_sum": float(state_stats.get("confirm_lead_sum", 0.0)),
                "confirm_entries": int(state_stats.get("confirm_entries", 0)),
                "add_on_trades_count": int(state_stats.get("add_on_count", 0)),
                "trans_s0_s1": int(state_stats.get("transitions", {}).get(f"{STATE_NEUTRAL}->{STATE_OBSERVE}", 0)),
                "trans_s1_s2": int(state_stats.get("transitions", {}).get(f"{STATE_OBSERVE}->{STATE_HOLD}", 0)),
                "trans_s1_s0": int(state_stats.get("transitions", {}).get(f"{STATE_OBSERVE}->{STATE_NEUTRAL}", 0)),
                "trans_s2_s3": int(state_stats.get("transitions", {}).get(f"{STATE_HOLD}->{STATE_DERISK}", 0)),
                "trans_s2_s0": int(state_stats.get("transitions", {}).get(f"{STATE_HOLD}->{STATE_NEUTRAL}", 0)),
                "trans_s3_s2": int(state_stats.get("transitions", {}).get(f"{STATE_DERISK}->{STATE_HOLD}", 0)),
                "trans_s3_s0": int(state_stats.get("transitions", {}).get(f"{STATE_DERISK}->{STATE_NEUTRAL}", 0)),
                "theme_contrib": dict(theme_contrib) if sector_theme_map is not None else {},
                "theme_start": dict(theme_start) if sector_theme_map is not None else {},
                "theme_success": dict(theme_success) if sector_theme_map is not None else {},
                "theme_false": dict(theme_false) if sector_theme_map is not None else {},
                "theme_lead_sum": dict(theme_lead_sum) if sector_theme_map is not None else {},
            }
        )
    return pd.DataFrame(rows)


def build_walk_forward_folds(
    decisions: list[date],
    wf_cfg: dict[str, Any],
) -> tuple[list[dict[str, int]], dict[str, int]]:
    n_periods = max(len(decisions) - 1, 0)
    if n_periods <= 0:
        return [], {"train_periods": 0, "test_periods": 0, "step_periods": 0}

    span_days = max((decisions[-1] - decisions[0]).days, 1)
    months = max(span_days / 30.4, 1.0)
    ppm = n_periods / months

    train_target = int(round(float(wf_cfg["train_months"]) * ppm))
    test_target = int(round(float(wf_cfg["test_months"]) * ppm))
    step_target = int(round(float(wf_cfg["step_months"]) * ppm))

    train_p = max(int(wf_cfg["min_train_periods"]), train_target)
    test_p = max(int(wf_cfg["min_test_periods"]), test_target)
    step_p = max(int(wf_cfg["min_step_periods"]), step_target)

    if train_p + test_p > n_periods:
        train_p = max(int(wf_cfg["min_train_periods"]), int(n_periods * 0.6))
        test_p = max(int(wf_cfg["min_test_periods"]), int(n_periods * 0.25))
        if train_p + test_p > n_periods:
            train_p = max(2, n_periods - test_p)
        if train_p + test_p > n_periods:
            test_p = max(1, n_periods - train_p)
        step_p = max(1, min(step_p, test_p))

    folds: list[dict[str, int]] = []
    start = 0
    while start + train_p + test_p <= n_periods:
        folds.append(
            {
                "start_period": start,
                "train_end_period": start + train_p,
                "test_end_period": start + train_p + test_p,
            }
        )
        start += step_p

    meta = {"train_periods": train_p, "test_periods": test_p, "step_periods": step_p}
    return folds, meta


def check_hard_constraints(metrics: dict[str, Any], constraints: dict[str, Any]) -> list[str]:
    violated = []
    if metrics["cost_share"] > float(constraints["max_cost_share"]):
        violated.append("cost_share")
    if abs(metrics["max_drawdown"]) > float(constraints["max_drawdown"]):
        violated.append("max_drawdown")
    if metrics["worst_month_return"] < float(constraints["min_worst_month_return"]):
        violated.append("worst_month_return")
    return violated


def quick_objective(metrics: dict[str, Any], opt_cfg: dict[str, Any]) -> float:
    pen = opt_cfg.get("objective_penalty", {})
    lam = float(pen.get("lambda_cost_share", 1.0))
    mu = float(pen.get("mu_maxdd", 1.0))
    dd_cap = float(pen.get("dd_cap", 0.40))
    ann = float(metrics["ann_return"])
    cost_share = float(metrics["cost_share"])
    max_dd_abs = abs(float(metrics["max_drawdown"]))
    score = float(
        ann
        - lam * max(0.0, cost_share - 0.50)
        - mu * max(0.0, max_dd_abs - dd_cap)
    )
    trend_obj = opt_cfg.get("trend_objective", {})
    if trend_obj and metrics.get("n_start_signals", 0) > 0:
        w_capture = float(trend_obj.get("weight_capture", 0.20))
        w_false = float(trend_obj.get("weight_false_start", 0.25))
        w_lead = float(trend_obj.get("weight_lead", 0.08))
        w_density = float(trend_obj.get("weight_start_density", 0.05))
        lead_norm = float(trend_obj.get("lead_norm_days", 10.0))
        capture = float(metrics.get("start_capture_rate", 0.0))
        false_rate = float(metrics.get("false_start_rate", 0.0))
        lead_days = float(metrics.get("avg_lead_days", 0.0))
        periods = max(int(metrics.get("n_periods", 1)), 1)
        density = float(metrics.get("n_start_signals", 0) / periods)
        score += (
            w_capture * capture
            - w_false * false_rate
            + w_lead * min(max(lead_days, 0.0) / max(lead_norm, 1.0), 1.0)
            + w_density * density
        )
    return score


def evaluate_quick_train(
    line_name: str,
    line_type: str,
    decisions: list[date],
    trade_dates: list[date],
    signal_by_date: dict[date, pd.DataFrame],
    sector_price_panels: dict[str, pd.DataFrame],
    params: dict[str, Any],
    cost_model: CostModel,
    train_end_period: int,
    constraints: dict[str, Any],
    opt_cfg: dict[str, Any],
    start_price_field: str = "open",
    end_price_field: str = "close",
    sector_theme_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    sim = simulate_line(
        line_name=f"{line_name}_train",
        line_type=line_type,
        decisions=decisions,
        trade_dates=trade_dates,
        signal_by_date=signal_by_date,
        sector_price_panels=sector_price_panels,
        params=params,
        cost_model=cost_model,
        start_price_field=start_price_field,
        end_price_field=end_price_field,
        start_period=0,
        end_period=train_end_period,
        sector_theme_map=sector_theme_map,
    )
    metrics = summarize_period_returns(sim)
    violated = check_hard_constraints(metrics, constraints)
    obj = quick_objective(metrics, opt_cfg)
    if violated:
        obj -= 100.0
    return {
        "objective": float(obj),
        "metrics": metrics,
        "violated_constraints": violated,
    }


def evaluate_candidate(
    line_name: str,
    line_type: str,
    decisions: list[date],
    trade_dates: list[date],
    signal_by_date: dict[date, pd.DataFrame],
    sector_price_panels: dict[str, pd.DataFrame],
    params: dict[str, Any],
    cost_model: CostModel,
    constraints: dict[str, Any],
    wf_cfg: dict[str, Any],
    opt_cfg: dict[str, Any] | None = None,
    start_price_field: str = "open",
    end_price_field: str = "close",
    sector_theme_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    full_df = simulate_line(
        line_name=line_name,
        line_type=line_type,
        decisions=decisions,
        trade_dates=trade_dates,
        signal_by_date=signal_by_date,
        sector_price_panels=sector_price_panels,
        params=params,
        cost_model=cost_model,
        start_price_field=start_price_field,
        end_price_field=end_price_field,
        sector_theme_map=sector_theme_map,
    )
    full_metrics = summarize_period_returns(full_df)

    folds, wf_meta = build_walk_forward_folds(decisions, wf_cfg)
    fold_metrics: list[dict[str, Any]] = []
    for f in folds:
        sim = simulate_line(
            line_name=line_name,
            line_type=line_type,
            decisions=decisions,
            trade_dates=trade_dates,
            signal_by_date=signal_by_date,
            sector_price_panels=sector_price_panels,
            params=params,
            cost_model=cost_model,
            start_price_field=start_price_field,
            end_price_field=end_price_field,
            start_period=int(f["start_period"]),
            end_period=int(f["test_end_period"]),
            sector_theme_map=sector_theme_map,
        )
        if sim.empty:
            continue
        test_slice = sim[sim["period_idx"] >= int(f["train_end_period"])]
        fm = summarize_period_returns(test_slice)
        fold_metrics.append(
            {
                "start_period": int(f["start_period"]),
                "train_end_period": int(f["train_end_period"]),
                "test_end_period": int(f["test_end_period"]),
                "metrics": fm,
            }
        )

    if fold_metrics:
        wf_mean_ann = float(np.mean([f["metrics"]["ann_return"] for f in fold_metrics]))
        wf_worst_ann = float(np.min([f["metrics"]["ann_return"] for f in fold_metrics]))
    else:
        wf_mean_ann = full_metrics["ann_return"]
        wf_worst_ann = full_metrics["ann_return"]

    max_cost_share = float(constraints["max_cost_share"])
    max_dd = float(constraints["max_drawdown"])
    min_worst_month = float(constraints["min_worst_month_return"])

    violated = []
    if full_metrics["cost_share"] > max_cost_share:
        violated.append("cost_share")
    if abs(full_metrics["max_drawdown"]) > max_dd:
        violated.append("max_drawdown")
    if full_metrics["worst_month_return"] < min_worst_month:
        violated.append("worst_month_return")

    score = wf_mean_ann + 0.20 * wf_worst_ann + 0.05 * full_metrics["sharpe"]
    trend_obj = (opt_cfg or {}).get("trend_objective", {}) if opt_cfg else {}
    if line_type == "long" and trend_obj and full_metrics.get("n_start_signals", 0) > 0:
        w_capture = float(trend_obj.get("weight_capture", 0.20))
        w_false = float(trend_obj.get("weight_false_start", 0.25))
        w_lead = float(trend_obj.get("weight_lead", 0.08))
        w_density = float(trend_obj.get("weight_start_density", 0.05))
        lead_norm = float(trend_obj.get("lead_norm_days", 10.0))
        capture = float(full_metrics.get("start_capture_rate", 0.0))
        false_rate = float(full_metrics.get("false_start_rate", 0.0))
        lead_days = float(full_metrics.get("avg_lead_days", 0.0))
        density = float(full_metrics.get("n_start_signals", 0) / max(full_metrics.get("n_periods", 1), 1))
        score += (
            w_capture * capture
            - w_false * false_rate
            + w_lead * min(max(lead_days, 0.0) / max(lead_norm, 1.0), 1.0)
            + w_density * density
        )
    if violated:
        penalty = 0.0
        penalty += max(0.0, full_metrics["cost_share"] - max_cost_share) * 5.0
        penalty += max(0.0, abs(full_metrics["max_drawdown"]) - max_dd) * 3.0
        penalty += max(0.0, min_worst_month - full_metrics["worst_month_return"]) * 4.0
        score -= 100.0 + penalty

    return {
        "score": float(score),
        "violated_constraints": violated,
        "full_metrics": full_metrics,
        "walk_forward": {
            "fold_count": int(len(fold_metrics)),
            "mean_ann_return": wf_mean_ann,
            "worst_fold_ann_return": wf_worst_ann,
            "folds": fold_metrics,
            "window_meta": wf_meta,
        },
        "full_path_periods": full_df.to_dict(orient="records"),
    }


def tunable_keys_for_line(line_type: str) -> list[str]:
    shared = ["turnover_cap", "max_single_weight", "min_weight", "n_holdings"]
    if line_type == "short":
        return shared + [
            "q_buy_sp",
            "q_hold_sp",
            "q_sell_sp",
            "q_crowd_sp",
            "q_crowd_chg_sp",
            "q_risk_sp",
            "a1",
            "a2",
        ]
    return shared + [
        "q_buy_lp",
        "q_hold_lp",
        "q_sell_lp",
        "q_crowd_lp",
        "q_risk_lp",
        "b1",
        "b2",
        "min_hold_periods",
        "start_mix_lp",
        "q_start_min_lp",
        "q_start_gate_lp",
        "q_keep_min_lp",
        "start_weight_boost_lp",
        "w_start_lp_chg",
        "w_start_lp_accel",
        "w_start_f2_chg",
        "w_start_f3_chg",
        "w_start_f4_chg",
        "w_start_leader_f4_chg_lp",
        "w_start_leader_streak_chg_lp",
        "w_keep_leader_f4_lp",
        "w_keep_leader_pos_lp",
        "w_keep_consistency_lp",
        "w_keep_sustain_lp",
        "w_keep_valuation_lp",
        "q_obs_start_lp",
        "q_obs_gate_lp",
        "obs_ttl_periods_lp",
        "confirm_streak_need_lp",
        "q_confirm_keep_lp",
        "q_confirm_leader_chg_lp",
        "q_confirm_leader_pos_lp",
        "q_confirm_breadth_lp",
        "q_consistency_min_lp",
        "q_sustain_min_lp",
        "q_valuation_min_lp",
        "add_weight_step_lp",
        "add_max_layers_lp",
        "q_add_keep_slope_lp",
        "q_add_leader_chg_lp",
        "q_soft_derisk_keep_lp",
        "q_soft_derisk_breadth_lp",
        "q_soft_derisk_crowd_chg_lp",
        "q_hard_exit_keep_lp",
        "q_hard_exit_leader_chg_lp",
        "q_hard_exit_risk_lp",
        "recover_streak_need_lp",
        "derisk_ttl_periods_lp",
        "derisk_weight_scale_lp",
        "q_leader_f4_min_lp",
        "q_leader_chg_min_lp",
        "q_leader_pos_min_lp",
        "q_leader_cov_min_lp",
        "q_leader_sell_chg_lp",
        "q_leader_sell_pos_lp",
    ]


def _gaussian_logpdf(x: float, mean: float, std: float) -> float:
    s = max(std, 1e-8)
    z = (x - mean) / s
    return float(-0.5 * z * z - np.log(s))


def tpe_log_ratio(
    params: dict[str, Any],
    good_params: list[dict[str, Any]],
    bad_params: list[dict[str, Any]],
    keys: list[str],
) -> float:
    if not good_params:
        return 0.0
    if not bad_params:
        return float(np.random.random())

    log_ratio = 0.0
    for key in keys:
        x = float(params[key])
        g = np.array([float(p[key]) for p in good_params], dtype=float)
        b = np.array([float(p[key]) for p in bad_params], dtype=float)
        g_mu = float(np.mean(g))
        b_mu = float(np.mean(b))
        g_std = float(np.std(g, ddof=0) + 1e-5)
        b_std = float(np.std(b, ddof=0) + 1e-5)
        log_ratio += _gaussian_logpdf(x, g_mu, g_std) - _gaussian_logpdf(x, b_mu, b_std)
    return float(log_ratio)


def sample_ordered_thresholds(rng: np.random.Generator, lo: tuple[float, float], hi: tuple[float, float], sx: tuple[float, float]) -> tuple[float, float, float]:
    x1 = float(rng.uniform(lo[0], lo[1]))
    x2 = float(rng.uniform(max(hi[0], x1 + 0.05), hi[1]))
    x3 = float(rng.uniform(max(sx[0], x2 + 0.05), sx[1]))
    return x1, x2, x3


def normalize_start_family_params(p: dict[str, Any]) -> None:
    keys = [
        "w_start_lp_chg",
        "w_start_lp_accel",
        "w_start_f2_chg",
        "w_start_f3_chg",
        "w_start_f4_chg",
        "w_start_leader_f4_chg_lp",
        "w_start_leader_streak_chg_lp",
    ]
    fallback = {
        "w_start_lp_chg": 0.27,
        "w_start_lp_accel": 0.19,
        "w_start_f2_chg": 0.15,
        "w_start_f3_chg": 0.12,
        "w_start_f4_chg": 0.07,
        "w_start_leader_f4_chg_lp": 0.11,
        "w_start_leader_streak_chg_lp": 0.09,
    }
    normed = normalize_positive_weights({k: float(p.get(k, 0.0)) for k in keys}, fallback=fallback)
    for k in keys:
        p[k] = float(normed[k])


def sample_params(space: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    p: dict[str, Any] = {
        "line_type": space["line_type"],
        "frequency": space["frequency"],
        "turnover_cap": float(rng.uniform(*space["turnover_cap_range"])),
        "max_single_weight": float(rng.uniform(*space["max_single_weight_range"])),
        "min_weight": float(rng.uniform(*space["min_weight_range"])),
    }

    if space["line_type"] == "short":
        qb, qh, qs = sample_ordered_thresholds(
            rng,
            tuple(space["q_buy_sp_range"]),
            tuple(space["q_hold_sp_range"]),
            tuple(space["q_sell_sp_range"]),
        )
        p.update(
            {
                "n_holdings": int(rng.integers(int(space["n_holdings_range"][0]), int(space["n_holdings_range"][1]) + 1)),
                "q_buy_sp": qb,
                "q_hold_sp": qh,
                "q_sell_sp": qs,
                "q_crowd_sp": float(rng.uniform(*space["q_crowd_sp_range"])),
                "q_crowd_chg_sp": float(rng.uniform(*space["q_crowd_chg_sp_range"])),
                "q_risk_sp": float(rng.uniform(*space["q_risk_sp_range"])),
                "a1": float(rng.uniform(*space["a1_range"])),
                "a2": float(rng.uniform(*space["a2_range"])),
            }
        )
    else:
        qb, qh, qs = sample_ordered_thresholds(
            rng,
            tuple(space["q_buy_lp_range"]),
            tuple(space["q_hold_lp_range"]),
            tuple(space["q_sell_lp_range"]),
        )
        p.update(
            {
                "n_holdings": int(rng.integers(int(space["n_holdings_range"][0]), int(space["n_holdings_range"][1]) + 1)),
                "q_buy_lp": qb,
                "q_hold_lp": qh,
                "q_sell_lp": qs,
                "q_crowd_lp": float(rng.uniform(*space["q_crowd_lp_range"])),
                "q_risk_lp": float(rng.uniform(*space["q_risk_lp_range"])),
                "b1": float(rng.uniform(*space["b1_range"])),
                "b2": float(rng.uniform(*space["b2_range"])),
                "min_hold_periods": int(
                    rng.integers(int(space["min_hold_periods_range"][0]), int(space["min_hold_periods_range"][1]) + 1)
                ),
                "start_mix_lp": float(rng.uniform(*space["start_mix_lp_range"])),
                "q_start_min_lp": float(rng.uniform(*space["q_start_min_lp_range"])),
                "q_start_gate_lp": float(rng.uniform(*space["q_start_gate_lp_range"])),
                "q_keep_min_lp": float(rng.uniform(*space["q_keep_min_lp_range"])),
                "start_weight_boost_lp": float(rng.uniform(*space["start_weight_boost_lp_range"])),
                "w_start_lp_chg": float(rng.uniform(*space["w_start_lp_chg_range"])),
                "w_start_lp_accel": float(rng.uniform(*space["w_start_lp_accel_range"])),
                "w_start_f2_chg": float(rng.uniform(*space["w_start_f2_chg_range"])),
                "w_start_f3_chg": float(rng.uniform(*space["w_start_f3_chg_range"])),
                "w_start_f4_chg": float(rng.uniform(*space["w_start_f4_chg_range"])),
                "w_start_leader_f4_chg_lp": float(rng.uniform(*space["w_start_leader_f4_chg_lp_range"])),
                "w_start_leader_streak_chg_lp": float(rng.uniform(*space["w_start_leader_streak_chg_lp_range"])),
                "w_keep_leader_f4_lp": float(rng.uniform(*space["w_keep_leader_f4_lp_range"])),
                "w_keep_leader_pos_lp": float(rng.uniform(*space["w_keep_leader_pos_lp_range"])),
                "w_keep_consistency_lp": float(rng.uniform(*space["w_keep_consistency_lp_range"])),
                "w_keep_sustain_lp": float(rng.uniform(*space["w_keep_sustain_lp_range"])),
                "w_keep_valuation_lp": float(rng.uniform(*space["w_keep_valuation_lp_range"])),
                "q_obs_start_lp": float(rng.uniform(*space["q_obs_start_lp_range"])),
                "q_obs_gate_lp": float(rng.uniform(*space["q_obs_gate_lp_range"])),
                "obs_ttl_periods_lp": int(
                    rng.integers(int(space["obs_ttl_periods_lp_range"][0]), int(space["obs_ttl_periods_lp_range"][1]) + 1)
                ),
                "confirm_streak_need_lp": int(
                    rng.integers(int(space["confirm_streak_need_lp_range"][0]), int(space["confirm_streak_need_lp_range"][1]) + 1)
                ),
                "q_confirm_keep_lp": float(rng.uniform(*space["q_confirm_keep_lp_range"])),
                "q_confirm_leader_chg_lp": float(rng.uniform(*space["q_confirm_leader_chg_lp_range"])),
                "q_confirm_leader_pos_lp": float(rng.uniform(*space["q_confirm_leader_pos_lp_range"])),
                "q_confirm_breadth_lp": float(rng.uniform(*space["q_confirm_breadth_lp_range"])),
                "q_consistency_min_lp": float(rng.uniform(*space["q_consistency_min_lp_range"])),
                "q_sustain_min_lp": float(rng.uniform(*space["q_sustain_min_lp_range"])),
                "q_valuation_min_lp": float(rng.uniform(*space["q_valuation_min_lp_range"])),
                "add_weight_step_lp": float(rng.uniform(*space["add_weight_step_lp_range"])),
                "add_max_layers_lp": int(
                    rng.integers(int(space["add_max_layers_lp_range"][0]), int(space["add_max_layers_lp_range"][1]) + 1)
                ),
                "q_add_keep_slope_lp": float(rng.uniform(*space["q_add_keep_slope_lp_range"])),
                "q_add_leader_chg_lp": float(rng.uniform(*space["q_add_leader_chg_lp_range"])),
                "q_soft_derisk_keep_lp": float(rng.uniform(*space["q_soft_derisk_keep_lp_range"])),
                "q_soft_derisk_breadth_lp": float(rng.uniform(*space["q_soft_derisk_breadth_lp_range"])),
                "q_soft_derisk_crowd_chg_lp": float(rng.uniform(*space["q_soft_derisk_crowd_chg_lp_range"])),
                "q_hard_exit_keep_lp": float(rng.uniform(*space["q_hard_exit_keep_lp_range"])),
                "q_hard_exit_leader_chg_lp": float(rng.uniform(*space["q_hard_exit_leader_chg_lp_range"])),
                "q_hard_exit_risk_lp": float(rng.uniform(*space["q_hard_exit_risk_lp_range"])),
                "recover_streak_need_lp": int(
                    rng.integers(int(space["recover_streak_need_lp_range"][0]), int(space["recover_streak_need_lp_range"][1]) + 1)
                ),
                "derisk_ttl_periods_lp": int(
                    rng.integers(int(space["derisk_ttl_periods_lp_range"][0]), int(space["derisk_ttl_periods_lp_range"][1]) + 1)
                ),
                "derisk_weight_scale_lp": float(rng.uniform(*space["derisk_weight_scale_lp_range"])),
                "q_leader_f4_min_lp": float(rng.uniform(*space["q_leader_f4_min_lp_range"])),
                "q_leader_chg_min_lp": float(rng.uniform(*space["q_leader_chg_min_lp_range"])),
                "q_leader_pos_min_lp": float(rng.uniform(*space["q_leader_pos_min_lp_range"])),
                "q_leader_cov_min_lp": float(rng.uniform(*space["q_leader_cov_min_lp_range"])),
                "q_leader_sell_chg_lp": float(rng.uniform(*space["q_leader_sell_chg_lp_range"])),
                "q_leader_sell_pos_lp": float(rng.uniform(*space["q_leader_sell_pos_lp_range"])),
            }
        )
        normalize_start_family_params(p)
        p["q_keep_min_lp"] = float(min(p["q_keep_min_lp"], p["q_start_min_lp"]))

    if p["min_weight"] > p["max_single_weight"] * 0.7:
        p["min_weight"] = p["max_single_weight"] * 0.5
    return p


def mutate_params(seed: dict[str, Any], space: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    p = copy.deepcopy(seed)
    for key, val in list(p.items()):
        if key in {"line_type", "frequency"}:
            continue
        if isinstance(val, int):
            range_key = f"{key}_range"
            if range_key in space:
                lo, hi = int(space[range_key][0]), int(space[range_key][1])
            elif key == "n_holdings":
                lo, hi = int(space["n_holdings_range"][0]), int(space["n_holdings_range"][1])
            elif key == "min_hold_periods":
                lo, hi = int(space["min_hold_periods_range"][0]), int(space["min_hold_periods_range"][1])
            else:
                lo, hi = val - 2, val + 2
            p[key] = int(np.clip(val + int(rng.integers(-2, 3)), lo, hi))
        elif isinstance(val, float):
            range_key = f"{key}_range"
            if range_key in space:
                lo, hi = float(space[range_key][0]), float(space[range_key][1])
                span = hi - lo
                p[key] = float(np.clip(val + rng.normal(0.0, max(span * 0.08, 1e-4)), lo, hi))

    if p["line_type"] == "short":
        p["q_hold_sp"] = float(max(p["q_hold_sp"], p["q_buy_sp"] + 0.05))
        p["q_sell_sp"] = float(max(p["q_sell_sp"], p["q_hold_sp"] + 0.05))
        p["q_hold_sp"] = float(min(p["q_hold_sp"], float(space["q_hold_sp_range"][1])))
        p["q_sell_sp"] = float(min(p["q_sell_sp"], float(space["q_sell_sp_range"][1])))
    else:
        p["q_hold_lp"] = float(max(p["q_hold_lp"], p["q_buy_lp"] + 0.05))
        p["q_sell_lp"] = float(max(p["q_sell_lp"], p["q_hold_lp"] + 0.05))
        p["q_hold_lp"] = float(min(p["q_hold_lp"], float(space["q_hold_lp_range"][1])))
        p["q_sell_lp"] = float(min(p["q_sell_lp"], float(space["q_sell_lp_range"][1])))
        p["q_keep_min_lp"] = float(min(max(p["q_keep_min_lp"], p["q_start_gate_lp"] - 0.10), float(space["q_keep_min_lp_range"][1])))
        p["q_keep_min_lp"] = float(min(p["q_keep_min_lp"], p["q_start_min_lp"]))
        p["q_confirm_keep_lp"] = float(max(p["q_confirm_keep_lp"], p["q_keep_min_lp"]))
        p["q_hard_exit_keep_lp"] = float(min(p["q_hard_exit_keep_lp"], p["q_soft_derisk_keep_lp"]))
        p["q_hard_exit_leader_chg_lp"] = float(min(p["q_hard_exit_leader_chg_lp"], p["q_soft_derisk_breadth_lp"]))
        p["q_add_leader_chg_lp"] = float(max(p["q_add_leader_chg_lp"], p["q_confirm_leader_chg_lp"] - 0.10))
        p["q_leader_sell_chg_lp"] = float(min(max(p["q_leader_sell_chg_lp"], 0.0), min(0.90, p["q_leader_chg_min_lp"])))
        p["q_leader_sell_pos_lp"] = float(min(max(p["q_leader_sell_pos_lp"], 0.0), min(0.90, p["q_leader_pos_min_lp"])))
        normalize_start_family_params(p)
    return p


def optimize_line(
    line_name: str,
    line_space: dict[str, Any],
    decisions: list[date],
    alt_decisions: list[date] | None,
    trade_dates: list[date],
    signal_by_date: dict[date, pd.DataFrame],
    sector_price_panels: dict[str, pd.DataFrame],
    base_cost: CostModel,
    stress_cost_models: dict[str, CostModel],
    constraints: dict[str, Any],
    wf_cfg: dict[str, Any],
    opt_cfg: dict[str, Any],
    rng: np.random.Generator,
    sector_theme_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    line_type = str(line_space["line_type"])
    keys = tunable_keys_for_line(line_type)
    n_random = int(line_space["random_samples"])
    parallel_cfg = opt_cfg.get("parallel", {})
    parallel_enabled = bool(parallel_cfg.get("enabled", True))
    parallel_workers = int(parallel_cfg.get("workers", 1))
    if not parallel_enabled:
        parallel_workers = 1
    parallel_workers = max(1, parallel_workers)

    folds, _ = build_walk_forward_folds(decisions, wf_cfg)
    if folds:
        train_end_period = int(folds[0]["train_end_period"])
    else:
        train_end_period = max(3, int((len(decisions) - 1) * 0.7))
    train_end_period = max(2, min(train_end_period, max(len(decisions) - 1, 2)))

    pool: ThreadPoolExecutor | None = None
    if parallel_workers > 1:
        pool = ThreadPoolExecutor(max_workers=parallel_workers, thread_name_prefix=f"opt-{line_name}")

    def _eval_quick(params: dict[str, Any]) -> dict[str, Any]:
        return evaluate_quick_train(
            line_name=line_name,
            line_type=line_type,
            decisions=decisions,
            trade_dates=trade_dates,
            signal_by_date=signal_by_date,
            sector_price_panels=sector_price_panels,
            params=params,
            cost_model=base_cost,
            train_end_period=train_end_period,
            constraints=constraints,
            opt_cfg=opt_cfg,
            sector_theme_map=sector_theme_map if line_type == "long" else None,
        )

    try:
        stage1_params = [sample_params(line_space, rng) for _ in range(n_random)]
        stage1_all: list[dict[str, Any]] = []
        if pool is None:
            for i, params in enumerate(stage1_params, start=1):
                quick = _eval_quick(params)
                stage1_all.append({"params": params, "quick": quick})
                if i % 100 == 0 or i == n_random:
                    print(f"[{line_name}] stage1 random {i}/{n_random}")
        else:
            futures = {pool.submit(_eval_quick, p): idx for idx, p in enumerate(stage1_params)}
            quick_out: list[dict[str, Any] | None] = [None] * len(stage1_params)
            done = 0
            for fut in as_completed(futures):
                idx = futures[fut]
                quick_out[idx] = fut.result()
                done += 1
                if done % 100 == 0 or done == n_random:
                    print(f"[{line_name}] stage1 random {done}/{n_random}")
            stage1_all = [{"params": p, "quick": q} for p, q in zip(stage1_params, quick_out) if q is not None]

        stage1_legal = [x for x in stage1_all if not x["quick"]["violated_constraints"]]
        stage1_sorted = sorted(stage1_legal, key=lambda x: x["quick"]["objective"], reverse=True)
        top_frac = float(opt_cfg.get("stage1", {}).get("top_frac", 0.10))
        keep_n = max(1, int(max(len(stage1_sorted), 1) * top_frac))
        stage1_top = stage1_sorted[:keep_n] if stage1_sorted else sorted(stage1_all, key=lambda x: x["quick"]["objective"], reverse=True)[:keep_n]

        tpe_cfg = opt_cfg.get("stage2_tpe", {})
        tpe_iters = int(tpe_cfg.get("iterations", 200))
        warm_n = int(tpe_cfg.get("warm_start_top_n", 40))
        tpe_pool_n = int(tpe_cfg.get("candidates_per_iter", 24))
        gamma = float(tpe_cfg.get("gamma", 0.25))

        observed = list(stage1_top[: max(1, min(warm_n, len(stage1_top)))])
        stage2_new: list[dict[str, Any]] = []
        for i in range(tpe_iters):
            legal_obs = [x for x in observed if not x["quick"]["violated_constraints"]]
            legal_obs = sorted(legal_obs, key=lambda x: x["quick"]["objective"], reverse=True)
            if not legal_obs:
                legal_obs = sorted(observed, key=lambda x: x["quick"]["objective"], reverse=True)
            split = max(1, int(len(legal_obs) * gamma))
            good = legal_obs[:split]
            bad = legal_obs[split:] if len(legal_obs) > split else legal_obs[:]

            best_cand: dict[str, Any] | None = None
            best_ratio = -1e18
            for j in range(max(4, tpe_pool_n)):
                if j < tpe_pool_n // 2 and good:
                    seed_item = good[int(rng.integers(0, len(good)))]
                    cand_params = mutate_params(seed_item["params"], line_space, rng)
                else:
                    cand_params = sample_params(line_space, rng)
                ratio = tpe_log_ratio(
                    cand_params,
                    [x["params"] for x in good],
                    [x["params"] for x in bad],
                    keys,
                )
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_cand = cand_params

            assert best_cand is not None
            quick = _eval_quick(best_cand)
            item = {"params": best_cand, "quick": quick}
            observed.append(item)
            stage2_new.append(item)
            if (i + 1) % 50 == 0 or (i + 1) == tpe_iters:
                print(f"[{line_name}] stage2 tpe {i + 1}/{tpe_iters}")

        stage3_cfg = opt_cfg.get("stage3", {})
        stage3_n = int(stage3_cfg.get("candidate_count", 30))
        legal_all = [x for x in observed if not x["quick"]["violated_constraints"]]
        legal_all = sorted(legal_all, key=lambda x: x["quick"]["objective"], reverse=True)
        stage3_inputs = legal_all[: max(1, min(stage3_n, len(legal_all)))]
        if not stage3_inputs:
            stage3_inputs = sorted(observed, key=lambda x: x["quick"]["objective"], reverse=True)[: max(1, stage3_n)]

        def _eval_candidate(params: dict[str, Any]) -> dict[str, Any]:
            return evaluate_candidate(
                line_name=line_name,
                line_type=line_type,
                decisions=decisions,
                trade_dates=trade_dates,
                signal_by_date=signal_by_date,
                sector_price_panels=sector_price_panels,
                params=params,
                cost_model=base_cost,
                constraints=constraints,
                wf_cfg=wf_cfg,
                opt_cfg=opt_cfg,
                sector_theme_map=sector_theme_map if line_type == "long" else None,
            )

        stage3_eval: list[dict[str, Any]] = []
        if pool is None or len(stage3_inputs) <= 1:
            for i, item in enumerate(stage3_inputs, start=1):
                ev = _eval_candidate(item["params"])
                stage3_eval.append({"params": item["params"], "eval": ev, "quick": item["quick"]})
                if i % 10 == 0 or i == len(stage3_inputs):
                    print(f"[{line_name}] stage3 walk-forward {i}/{len(stage3_inputs)}")
        else:
            futures = {pool.submit(_eval_candidate, item["params"]): idx for idx, item in enumerate(stage3_inputs)}
            eval_out: list[dict[str, Any] | None] = [None] * len(stage3_inputs)
            done = 0
            for fut in as_completed(futures):
                idx = futures[fut]
                eval_out[idx] = fut.result()
                done += 1
                if done % 10 == 0 or done == len(stage3_inputs):
                    print(f"[{line_name}] stage3 walk-forward {done}/{len(stage3_inputs)}")
            stage3_eval = [
                {"params": item["params"], "eval": ev, "quick": item["quick"]}
                for item, ev in zip(stage3_inputs, eval_out)
                if ev is not None
            ]

        stage3_eval.sort(
            key=lambda x: (
                x["eval"]["score"],
                x["eval"]["walk_forward"]["mean_ann_return"],
                x["eval"]["walk_forward"]["worst_fold_ann_return"],
            ),
            reverse=True,
        )

        stage4_cfg = opt_cfg.get("stage4", {})
        pressure_top_n = int(stage4_cfg.get("pressure_test_top_n", 8))
        top_candidates = stage3_eval[: max(1, min(pressure_top_n, len(stage3_eval)))]

        def _eval_robust(item: dict[str, Any]) -> dict[str, Any]:
            params = item["params"]
            scenario_metrics: dict[str, Any] = {"base": item["eval"]["full_metrics"]}
            min_ann = item["eval"]["full_metrics"]["ann_return"]

            for s_name, s_cost in stress_cost_models.items():
                stress_eval = evaluate_candidate(
                    line_name=line_name,
                    line_type=line_space["line_type"],
                    decisions=decisions,
                    trade_dates=trade_dates,
                    signal_by_date=signal_by_date,
                    sector_price_panels=sector_price_panels,
                    params=params,
                    cost_model=s_cost,
                    constraints=constraints,
                    wf_cfg=wf_cfg,
                    opt_cfg=opt_cfg,
                    sector_theme_map=sector_theme_map if line_type == "long" else None,
                )
                scenario_metrics[s_name] = stress_eval["full_metrics"]
                min_ann = min(min_ann, stress_eval["full_metrics"]["ann_return"])

            if alt_decisions is not None and len(alt_decisions) > 2:
                freq_eval = evaluate_candidate(
                    line_name=f"{line_name}_freq_perturb",
                    line_type=line_space["line_type"],
                    decisions=alt_decisions,
                    trade_dates=trade_dates,
                    signal_by_date=signal_by_date,
                    sector_price_panels=sector_price_panels,
                    params=params,
                    cost_model=base_cost,
                    constraints=constraints,
                    wf_cfg=wf_cfg,
                    opt_cfg=opt_cfg,
                    sector_theme_map=sector_theme_map if line_type == "long" else None,
                )
                scenario_metrics["freq_perturb"] = freq_eval["full_metrics"]
                min_ann = min(min_ann, freq_eval["full_metrics"]["ann_return"])

            vwap_eval = evaluate_candidate(
                line_name=f"{line_name}_exec_vwap",
                line_type=line_space["line_type"],
                decisions=decisions,
                trade_dates=trade_dates,
                signal_by_date=signal_by_date,
                sector_price_panels=sector_price_panels,
                params=params,
                cost_model=base_cost,
                constraints=constraints,
                wf_cfg=wf_cfg,
                opt_cfg=opt_cfg,
                start_price_field="vwap",
                end_price_field="close",
                sector_theme_map=sector_theme_map if line_type == "long" else None,
            )
            scenario_metrics["exec_vwap"] = vwap_eval["full_metrics"]
            min_ann = min(min_ann, vwap_eval["full_metrics"]["ann_return"])

            return {
                "params": params,
                "base_eval": item["eval"],
                "quick_eval": item["quick"],
                "scenario_metrics": scenario_metrics,
                "robust_min_ann_return": float(min_ann),
            }

        robust_rank: list[dict[str, Any]] = []
        if pool is None or len(top_candidates) <= 1:
            for i, item in enumerate(top_candidates, start=1):
                robust_rank.append(_eval_robust(item))
                if i % 2 == 0 or i == len(top_candidates):
                    print(f"[{line_name}] stage4 stress {i}/{len(top_candidates)}")
        else:
            futures = {pool.submit(_eval_robust, item): idx for idx, item in enumerate(top_candidates)}
            robust_out: list[dict[str, Any] | None] = [None] * len(top_candidates)
            done = 0
            for fut in as_completed(futures):
                idx = futures[fut]
                robust_out[idx] = fut.result()
                done += 1
                if done % 2 == 0 or done == len(top_candidates):
                    print(f"[{line_name}] stage4 stress {done}/{len(top_candidates)}")
            robust_rank = [x for x in robust_out if x is not None]
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    robust_rank.sort(
        key=lambda x: (
            x["robust_min_ann_return"],
            x["base_eval"]["walk_forward"]["mean_ann_return"],
            x["base_eval"]["score"],
        ),
        reverse=True,
    )
    best = robust_rank[0]
    theme_diag = (
        aggregate_theme_diagnostics(
            period_rows=best["base_eval"].get("full_path_periods", []),
            themes=list(THEME_PATTERNS.keys()),
        )
        if line_type == "long"
        else {}
    )
    return {
        "line_name": line_name,
        "line_type": line_space["line_type"],
        "frequency": line_space["frequency"],
        "best_params": best["params"],
        "best_eval": best["base_eval"],
        "best_quick_eval": best["quick_eval"],
        "scenario_metrics": best["scenario_metrics"],
        "robust_min_ann_return": best["robust_min_ann_return"],
        "theme_diagnostics": theme_diag,
        "stages": {
            "stage1_random_samples": n_random,
            "stage1_top_count": len(stage1_top),
            "stage2_tpe_iterations": tpe_iters,
            "stage2_new_count": len(stage2_new),
            "stage3_walk_forward_count": len(stage3_eval),
            "stage4_pressure_count": len(top_candidates),
            "train_end_period": train_end_period,
        },
        "top_candidates": [
            {
                "params": x["params"],
                "score": x["eval"]["score"],
                "ann_return": x["eval"]["full_metrics"]["ann_return"],
                "max_drawdown": x["eval"]["full_metrics"]["max_drawdown"],
                "cost_share": x["eval"]["full_metrics"]["cost_share"],
                "quick_objective": x["quick"]["objective"],
            }
            for x in stage3_eval[:20]
        ],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 板块策略回测与超参优化报告")
    lines.append("")
    lines.append(f"- 生成时间: {report['generated_at']}")
    lines.append(f"- 市场: {report['market']}")
    lines.append(
        f"- 样本区间: {report['dataset']['start_date']} ~ {report['dataset']['end_date']} "
        f"({report['dataset']['n_trade_dates']} 个交易日)"
    )
    lines.append(
        f"- 白名单板块数: {report['dataset'].get('whitelist_sector_count', 0)} | "
        f"回测板块数: {report['dataset']['n_sectors']} | 股票数: {report['dataset']['n_symbols']} | "
        f"回测频段数(短/双周/月): {report['dataset']['n_periods_short']}/"
        f"{report['dataset']['n_periods_long_biweekly']}/{report['dataset']['n_periods_long_monthly']}"
    )
    lines.append("")
    lines.append("## 目标与约束")
    lines.append("- 主目标: 成本后年化收益最大化 (`AnnReturn_net`)。")
    lines.append(
        f"- 硬约束: `CostShare <= {report['constraints']['max_cost_share']}`，"
        f"`MaxDrawdown <= {report['constraints']['max_drawdown']}`，"
        f"`WorstMonth >= {report['constraints']['min_worst_month_return']}`。"
    )
    lines.append("")
    lines.append("## 最优参数（鲁棒性优先）")
    for key in ["short_weekly", "long_biweekly", "long_monthly"]:
        section = report["results"][key]
        lines.append(f"### {key}")
        lines.append(f"- 频率: {section['frequency']}")
        lines.append(f"- 鲁棒最小年化收益: {section['robust_min_ann_return']:.4f}")
        bm = section["best_eval"]["full_metrics"]
        lines.append(
            f"- Base: ann={bm['ann_return']:.4f}, sharpe={bm['sharpe']:.4f}, "
            f"maxdd={bm['max_drawdown']:.4f}, cost_share={bm['cost_share']:.4f}"
        )
        if section["line_type"] == "long":
            lines.append(
                f"- 趋势挖掘KPI: capture={bm.get('start_capture_rate', 0.0):.4f}, "
                f"false_start={bm.get('false_start_rate', 0.0):.4f}, "
                f"avg_lead_days={bm.get('avg_lead_days', 0.0):.2f}, "
                f"start_signals={int(bm.get('n_start_signals', 0))}"
            )
            lines.append(
                f"- 四态机统计: obs={int(bm.get('state_days_obs', 0))}, "
                f"confirm={int(bm.get('state_days_confirm', 0))}, "
                f"hold={int(bm.get('state_days_hold', 0))}, "
                f"derisk={int(bm.get('state_days_derisk', 0))}, "
                f"avg_confirm_lead_periods={bm.get('avg_confirm_lead_periods', 0.0):.2f}, "
                f"add_on_trades={int(bm.get('add_on_trades_count', 0))}"
            )
            trans = bm.get("transition_counts", {}) or {}
            lines.append("- 状态转移: " + ", ".join([f"{k}={int(v)}" for k, v in trans.items()]))
        wf = section["best_eval"]["walk_forward"]
        lines.append(
            f"- Walk-forward: folds={wf['fold_count']}, mean_ann={wf['mean_ann_return']:.4f}, "
            f"worst_fold_ann={wf['worst_fold_ann_return']:.4f}"
        )
        stg = section.get("stages", {})
        if stg:
            lines.append(
                f"- 优化阶段计数: stage1={stg.get('stage1_random_samples')}, "
                f"stage2={stg.get('stage2_tpe_iterations')}, "
                f"stage3={stg.get('stage3_walk_forward_count')}, "
                f"stage4={stg.get('stage4_pressure_count')}"
            )
        lines.append("- 参数:")
        for k, v in section["best_params"].items():
            lines.append(f"  - {k}: {v}")
        if section["line_type"] == "long":
            lines.append("- 主题诊断:")
            for theme, td in (section.get("theme_diagnostics", {}) or {}).items():
                lines.append(
                    f"  - {theme}: capture_rate={td.get('capture_rate', 0.0):.4f}, "
                    f"false_start_rate={td.get('false_start_rate', 0.0):.4f}, "
                    f"avg_lead_periods={td.get('avg_lead_periods', 0.0):.2f}, "
                    f"contribution_pnl={td.get('contribution_pnl', 0.0):.4f}"
                )
        lines.append("")

    long_pick = report["recommended_long_line"]
    lines.append("## 长线频率建议")
    lines.append(f"- 推荐线: `{long_pick}`")
    lines.append("")
    lines.append("## 压力测试摘要")
    for key in ["short_weekly", "long_biweekly", "long_monthly"]:
        scen = report["results"][key]["scenario_metrics"]
        lines.append(f"### {key}")
        for s_name, m in scen.items():
            lines.append(
                f"- {s_name}: ann={m['ann_return']:.4f}, maxdd={m['max_drawdown']:.4f}, "
                f"cost_share={m['cost_share']:.4f}"
            )
        lines.append("")

    lines.append("## 无后效性检查")
    nl = report.get("validations", {}).get("no_lookahead", {})
    lines.append(f"- overall_passed: {bool(nl.get('passed', False))}")
    for ck, cv in (nl.get("checks", {}) or {}).items():
        lines.append(f"- {ck}: {cv}")
    lines.append("")

    lines.append("## 基线对照与验收")
    bc = report.get("baseline_comparison", {})
    lines.append(f"- baseline_path: {bc.get('baseline_path', '')}")
    lines.append(f"- baseline_found: {bool(bc.get('baseline_found', False))}")
    rec = bc.get("recommended_line_acceptance", {})
    if rec:
        lines.append(f"- 推荐线: {rec.get('line', '')} | passed: {bool(rec.get('passed', False))}")
        for k, v in (rec.get("criteria", {}) or {}).items():
            lines.append(f"  - {k}: {bool(v)}")
    for lk, lv in (bc.get("line_comparisons", {}) or {}).items():
        cur = lv.get("current", {})
        base = lv.get("baseline", {})
        dlt = lv.get("delta", {})
        ann_ratio = dlt.get("ann_return_ratio", None)
        ann_ratio_txt = f"{float(ann_ratio):.4f}" if ann_ratio is not None else "NA"
        lines.append(
            f"- {lk}: ann={cur.get('ann_return', 0.0):.4f} vs {base.get('ann_return', 0.0):.4f}, "
            f"robust_min={cur.get('robust_min_ann_return', 0.0):.4f} vs {base.get('robust_min_ann_return', 0.0):.4f}, "
            f"maxdd_abs={cur.get('max_drawdown_abs', 0.0):.4f} vs {base.get('max_drawdown_abs', 0.0):.4f}, "
            f"cost_share={cur.get('cost_share', 0.0):.4f} vs {base.get('cost_share', 0.0):.4f}, "
            f"ann_ratio={ann_ratio_txt}"
        )
    lines.append("")

    lines.append("## 备注")
    lines.append("- 回测样本依赖本地数据库覆盖；建议持续扩展到 5~8 年以增强稳健性。")
    return "\n".join(lines)


def write_optimized_params(path: Path, report: dict[str, Any]) -> None:
    payload = {
        "generated_at": report["generated_at"],
        "market": report["market"],
        "short_weekly": report["results"]["short_weekly"]["best_params"],
        "long_biweekly": report["results"]["long_biweekly"]["best_params"],
        "long_monthly": report["results"]["long_monthly"]["best_params"],
        "recommended_long_line": report["recommended_long_line"],
        "constraints": report["constraints"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    search_cfg = load_search_space(Path(args.search_space))
    loaded = load_config()
    cfg = loaded.config

    market = str(search_cfg["data"]["market"])
    db_path = ROOT / str(search_cfg["data"]["db_path"])
    opt_cfg = search_cfg.get("optimization", {})

    print("[1/6] load market data ...")
    if bool(search_cfg["data"].get("use_config_whitelist", True)):
        universe_file = Path(cfg.market.universe_files.a)
        if not universe_file.is_absolute():
            universe_file = ROOT / universe_file
    else:
        universe_file_cfg = search_cfg["data"].get("universe_file")
        universe_file = (ROOT / str(universe_file_cfg)) if universe_file_cfg else None

    whitelist_sector_count = 0
    if universe_file is not None and universe_file.exists():
        uni_df = pd.read_csv(universe_file)
        if "market" in uni_df.columns:
            uni_df = uni_df[uni_df["market"].astype(str).str.upper() == market.upper()]
        whitelist_sector_count = int(uni_df["sector_id"].astype(str).dropna().nunique()) if "sector_id" in uni_df.columns else 0

    sector_map_df, price_df, fundamental_df, trade_dates = load_market_data(
        db_path=db_path,
        market=market,
        universe_file=universe_file,
    )
    sector_theme_map = build_theme_sector_map(sector_map_df)
    if len(trade_dates) < int(search_cfg["data"]["min_history_days"]):
        raise RuntimeError(
            f"insufficient trade dates: {len(trade_dates)} < {int(search_cfg['data']['min_history_days'])}"
        )

    print("[2/6] build rebalance schedules ...")
    short_decisions = choose_rebalance_dates(trade_dates, "weekly")
    long_bi_decisions = choose_rebalance_dates(trade_dates, "biweekly")
    long_m_decisions = choose_rebalance_dates(trade_dates, "monthly")
    signal_dates = sorted(set(short_decisions + long_bi_decisions + long_m_decisions))

    print("[3/6] build sector price panels ...")
    sector_price_panels = build_sector_price_panels(price_df=price_df, sector_map_df=sector_map_df)

    print("[4/6] generate/load signal panel ...")
    panel_df = generate_signal_panel(
        cfg=cfg,
        market=market,
        sector_map_df=sector_map_df,
        price_df=price_df,
        fundamental_df=fundamental_df,
        trade_dates=signal_dates,
        cache_path=Path(args.signal_cache),
        force_refresh=args.force_refresh_signals,
        price_lookback_days=int(search_cfg["data"].get("signal_price_lookback_days", 0) or 0),
    )
    panel_by_date = {d: g.reset_index(drop=True) for d, g in panel_df.groupby("trade_date")}

    short_decisions = [d for d in short_decisions if d in panel_by_date]
    long_bi_decisions = [d for d in long_bi_decisions if d in panel_by_date]
    long_m_decisions = [d for d in long_m_decisions if d in panel_by_date]

    base_cost = CostModel(**search_cfg["cost_model"]["base"])
    stress_costs = {
        k: CostModel(**v)
        for k, v in search_cfg["cost_model"].items()
        if k != "base"
    }
    constraints = search_cfg["meta"]["hard_constraints"]
    wf_cfg = search_cfg["walk_forward"]

    print("[5/6] optimize short/long lines ...")
    short_res = optimize_line(
        line_name="short_weekly",
        line_space=search_cfg["backtest"]["short"],
        decisions=short_decisions,
        alt_decisions=None,
        trade_dates=trade_dates,
        signal_by_date=panel_by_date,
        sector_price_panels=sector_price_panels,
        base_cost=base_cost,
        stress_cost_models=stress_costs,
        constraints=constraints,
        wf_cfg=wf_cfg,
        opt_cfg=opt_cfg,
        rng=rng,
        sector_theme_map=None,
    )

    long_bi_res = optimize_line(
        line_name="long_biweekly",
        line_space=search_cfg["backtest"]["long_biweekly"],
        decisions=long_bi_decisions,
        alt_decisions=long_m_decisions,
        trade_dates=trade_dates,
        signal_by_date=panel_by_date,
        sector_price_panels=sector_price_panels,
        base_cost=base_cost,
        stress_cost_models=stress_costs,
        constraints=constraints,
        wf_cfg=wf_cfg,
        opt_cfg=opt_cfg,
        rng=rng,
        sector_theme_map=sector_theme_map,
    )

    long_m_res = optimize_line(
        line_name="long_monthly",
        line_space=search_cfg["backtest"]["long_monthly"],
        decisions=long_m_decisions,
        alt_decisions=long_bi_decisions,
        trade_dates=trade_dates,
        signal_by_date=panel_by_date,
        sector_price_panels=sector_price_panels,
        base_cost=base_cost,
        stress_cost_models=stress_costs,
        constraints=constraints,
        wf_cfg=wf_cfg,
        opt_cfg=opt_cfg,
        rng=rng,
        sector_theme_map=sector_theme_map,
    )

    recommended_long = (
        "long_biweekly"
        if long_bi_res["robust_min_ann_return"] >= long_m_res["robust_min_ann_return"]
        else "long_monthly"
    )

    report = {
        "generated_at": datetime.now().isoformat(),
        "market": market,
        "dataset": {
            "start_date": min(trade_dates).isoformat(),
            "end_date": max(trade_dates).isoformat(),
            "n_trade_dates": int(len(trade_dates)),
            "n_signal_dates": int(len(signal_dates)),
            "whitelist_sector_count": int(whitelist_sector_count),
            "n_sectors": int(sector_map_df["sector_id"].nunique()),
            "n_symbols": int(sector_map_df["symbol"].nunique()),
            "signal_rows": int(len(panel_df)),
            "theme_mapped_sector_count": int(sum(1 for v in sector_theme_map.values() if v)),
            "n_periods_short": max(len(short_decisions) - 1, 0),
            "n_periods_long_biweekly": max(len(long_bi_decisions) - 1, 0),
            "n_periods_long_monthly": max(len(long_m_decisions) - 1, 0),
        },
        "constraints": constraints,
        "walk_forward_target": wf_cfg,
        "cost_model": {k: asdict(CostModel(**v)) for k, v in search_cfg["cost_model"].items()},
        "results": {
            "short_weekly": short_res,
            "long_biweekly": long_bi_res,
            "long_monthly": long_m_res,
        },
        "recommended_long_line": recommended_long,
    }
    no_lookahead = validate_no_lookahead(panel_df=panel_df, results=report["results"], trade_dates=trade_dates)
    report["validations"] = {"no_lookahead": no_lookahead}
    baseline_cmp = compare_against_baseline(
        report=report,
        baseline_path=Path(args.baseline_json),
        no_lookahead_passed=bool(no_lookahead["passed"]),
    )
    report["baseline_comparison"] = baseline_cmp
    report["recommended_long_line"] = select_recommended_long_line(report=report, baseline_comparison=baseline_cmp)
    report["baseline_comparison"] = compare_against_baseline(
        report=report,
        baseline_path=Path(args.baseline_json),
        no_lookahead_passed=bool(no_lookahead["passed"]),
    )

    print("[6/6] write reports and optimized params ...")
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_params = Path(args.output_params)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(report), encoding="utf-8")
    write_optimized_params(out_params, report)

    print("Done.")
    print(f"JSON report: {out_json}")
    print(f"Markdown report: {out_md}")
    print(f"Optimized params: {out_params}")


if __name__ == "__main__":
    main()
