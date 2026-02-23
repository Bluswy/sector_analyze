#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AppConfig, load_config
from app.providers import MarketDataProvider
from app.strategy_engine import StrategyEngine


@dataclass
class CostModel:
    commission_bps: float
    slippage_bps: float
    stamp_tax_sell_bps: float

    @property
    def one_way_bps(self) -> float:
        return self.commission_bps + self.slippage_bps


@dataclass
class BacktestResult:
    market: str
    blend_short: float
    daily: pd.DataFrame
    metrics: dict[str, Any]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run 2-year rolling backtest with transaction costs + rolling OOS validation, "
            "and verify A-share/LongPort API availability."
        )
    )
    p.add_argument("--market", default="A", choices=["A", "HK", "US"])
    p.add_argument("--end-date", default="auto", help="YYYY-MM-DD or auto")
    p.add_argument("--years", type=int, default=2)
    p.add_argument("--max-sectors", type=int, default=8)
    p.add_argument("--max-symbols-per-sector", type=int, default=5)
    p.add_argument("--top-sectors", type=int, default=5)
    p.add_argument("--top-stocks", type=int, default=5)
    p.add_argument("--blend-grid", default="0.3,0.5,0.7")
    p.add_argument("--oos-window-days", type=int, default=252)
    p.add_argument("--commission-bps", type=float, default=3.0)
    p.add_argument("--slippage-bps", type=float, default=5.0)
    p.add_argument("--stamp-tax-sell-bps", type=float, default=10.0)
    p.add_argument("--output-json", default="docs/BACKTEST_VALIDATION_REPORT.json")
    return p.parse_args()


def resolve_end_date(provider: MarketDataProvider, market: str, end_date_arg: str) -> date:
    if end_date_arg == "auto":
        return provider.latest_trade_date(market, date.today())
    return date.fromisoformat(end_date_arg)


def verify_tushare_a(cfg: AppConfig) -> dict[str, Any]:
    import tushare as ts

    pro = ts.pro_api(cfg.credentials.tushare.token)
    start = (date.today() - timedelta(days=30)).strftime("%Y%m%d")
    end = date.today().strftime("%Y%m%d")

    checks: dict[str, Any] = {}

    def wrap(name: str, fn):
        try:
            value = fn()
            checks[name] = {"ok": True, "detail": value}
            return value
        except Exception as exc:
            checks[name] = {"ok": False, "error": str(exc)}
            return None

    cal = wrap("trade_cal", lambda: int(len(pro.trade_cal(start_date=start, end_date=end))))
    sec = wrap("ths_index_A", lambda: int(len(pro.ths_index(exchange="A"))))

    sector_id = None
    symbol = None
    if checks.get("ths_index_A", {}).get("ok"):
        sec_df = pro.ths_index(exchange="A")
        if sec_df is not None and not sec_df.empty:
            sector_id = str(sec_df.iloc[0].get("ts_code") or sec_df.iloc[0].get("index_code") or sec_df.iloc[0].get("code"))

    if sector_id:
        mem = wrap(f"ths_member_{sector_id}", lambda: int(len(pro.ths_member(ts_code=sector_id))))
        mem_df = pro.ths_member(ts_code=sector_id)
        if mem_df is not None and not mem_df.empty:
            symbol = str(mem_df.iloc[0].get("con_code") or mem_df.iloc[0].get("ts_code") or mem_df.iloc[0].get("code"))
    else:
        checks["ths_member"] = {"ok": False, "error": "no sector id available"}

    if symbol:
        wrap(f"daily_{symbol}", lambda: int(len(pro.daily(ts_code=symbol, start_date=start, end_date=end))))
        wrap(
            f"daily_basic_{symbol}",
            lambda: int(len(pro.daily_basic(ts_code=symbol, start_date=start, end_date=end))),
        )
    else:
        checks["daily"] = {"ok": False, "error": "no symbol available"}

    checks["summary_ok"] = bool(all(v.get("ok") for k, v in checks.items() if isinstance(v, dict)))
    checks["trade_cal_rows"] = cal
    checks["ths_index_rows"] = sec
    return checks


def verify_longport_hk_us(cfg: AppConfig) -> dict[str, Any]:
    from longport import openapi

    out: dict[str, Any] = {}
    qc = openapi.QuoteContext(
        openapi.Config(
            cfg.credentials.longport.app_key,
            cfg.credentials.longport.app_secret,
            cfg.credentials.longport.access_token,
            enable_print_quote_packages=False,
        )
    )

    begin = date.today() - timedelta(days=14)
    end = date.today()

    def wrap(name: str, fn):
        try:
            value = fn()
            out[name] = {"ok": True, "detail": value}
            return value
        except Exception as exc:
            out[name] = {"ok": False, "error": str(exc)}
            return None

    hk_days = wrap(
        "trading_days_hk",
        lambda: int(len(qc.trading_days(openapi.Market.HK, begin, end).trading_days)),
    )
    us_days = wrap(
        "trading_days_us",
        lambda: int(len(qc.trading_days(openapi.Market.US, begin, end).trading_days)),
    )

    def candle_probe(symbol: str) -> dict[str, Any]:
        errors = []
        for forward in (False, True):
            try:
                rows = qc.history_candlesticks_by_offset(
                    symbol,
                    openapi.Period.Day,
                    openapi.AdjustType.NoAdjust,
                    forward,
                    5,
                )
                if len(rows) > 0:
                    return {"rows": int(len(rows)), "forward": bool(forward)}
                errors.append(f"forward={forward}: empty")
            except Exception as exc:
                errors.append(f"forward={forward}: {exc}")
        raise RuntimeError("; ".join(errors))

    hk_ks = wrap("history_candles_700_HK", lambda: candle_probe("700.HK"))
    us_ks = wrap("history_candles_AAPL_US", lambda: candle_probe("AAPL.US"))

    wrap(
        "calc_indexes_hk_us",
        lambda: int(
            len(
                qc.calc_indexes(
                    ["700.HK", "AAPL.US"],
                    [openapi.CalcIndex.TurnoverRate, openapi.CalcIndex.PeTtmRatio],
                )
            )
        ),
    )

    out["summary_ok"] = bool(all(v.get("ok") for k, v in out.items() if isinstance(v, dict)))
    out["hk_trading_days_rows"] = hk_days
    out["us_trading_days_rows"] = us_days
    out["hk_candle_rows"] = hk_ks.get("rows") if isinstance(hk_ks, dict) else None
    out["us_candle_rows"] = us_ks.get("rows") if isinstance(us_ks, dict) else None
    return out


def fetch_dataset(
    provider: MarketDataProvider,
    cfg: AppConfig,
    market: str,
    start_date: date,
    end_date: date,
    max_sectors: int,
    max_symbols_per_sector: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg.refresh.max_sectors = max_sectors
    cfg.refresh.max_symbols_per_sector = max_symbols_per_sector
    cfg.refresh.use_synthetic_fallback = False

    sector_rows = provider.fetch_sector_universe(market, max_symbols_per_sector)
    if not sector_rows:
        raise RuntimeError(f"empty sector universe for market={market}")
    sector_map_df = pd.DataFrame(sector_rows).drop_duplicates(subset=["market", "sector_id", "symbol"])

    symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
    history_start = start_date - timedelta(days=260)

    all_price_rows: list[dict[str, Any]] = []
    for idx, symbol in enumerate(symbols, start=1):
        rows = provider.fetch_symbol_history(market, symbol, history_start, end_date)
        all_price_rows.extend(rows)
        if idx % 20 == 0:
            print(f"[fetch] market={market} symbol_progress={idx}/{len(symbols)}")

    if not all_price_rows:
        raise RuntimeError(f"no price history fetched for market={market}")

    price_df = pd.DataFrame(all_price_rows).drop_duplicates(subset=["market", "symbol", "trade_date"])
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"]).dt.date
    price_df = price_df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)

    fundamental_rows: list[dict[str, Any]] = []
    for symbol in symbols:
        f = provider.fetch_fundamental_latest(market, symbol, end_date)
        if f:
            fundamental_rows.append(f)
    fundamental_df = pd.DataFrame(fundamental_rows)
    if not fundamental_df.empty:
        fundamental_df["trade_date"] = pd.to_datetime(fundamental_df["trade_date"]).dt.date

    return sector_map_df, price_df, fundamental_df


def holdings_from_strategy(
    sector_rows: list[dict[str, Any]],
    stock_rows: list[dict[str, Any]],
    top_sectors: int,
    top_stocks: int,
) -> dict[str, float]:
    top_sector_ids = [r["sector_id"] for r in sorted(sector_rows, key=lambda x: x["rank"])[:top_sectors]]
    picks: list[str] = []
    for sid in top_sector_ids:
        sec_stocks = [r for r in stock_rows if r["sector_id"] == sid]
        sec_stocks = sorted(sec_stocks, key=lambda x: x["rank"])[:top_stocks]
        picks.extend([r["symbol"] for r in sec_stocks])

    picks = [p for p in picks if p]
    if not picks:
        return {}
    w = 1.0 / len(picks)
    return {s: w for s in picks}


def calc_cost(prev_w: dict[str, float], new_w: dict[str, float], cost: CostModel) -> tuple[float, float, float]:
    symbols = set(prev_w) | set(new_w)
    turnover = 0.0
    sell_turnover = 0.0
    for s in symbols:
        prev = prev_w.get(s, 0.0)
        new = new_w.get(s, 0.0)
        turnover += abs(new - prev)
        sell_turnover += max(prev - new, 0.0)

    fee = turnover * (cost.one_way_bps / 10000.0)
    stamp = sell_turnover * (cost.stamp_tax_sell_bps / 10000.0)
    return fee + stamp, turnover, sell_turnover


def simulate_market(
    cfg: AppConfig,
    market: str,
    sector_map_df: pd.DataFrame,
    price_df: pd.DataFrame,
    fundamental_df: pd.DataFrame,
    trade_dates: list[date],
    top_sectors: int,
    top_stocks: int,
    blend_short: float,
    cost_model: CostModel,
) -> BacktestResult:
    cfg_bt = copy.deepcopy(cfg)
    cfg_bt.strategy.trend.score_blend.short_term = blend_short
    cfg_bt.strategy.trend.score_blend.long_term = 1.0 - blend_short
    engine = StrategyEngine(cfg_bt)

    close_pivot = (
        price_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
        .sort_index()
    )

    rows: list[dict[str, Any]] = []
    prev_weights: dict[str, float] = {}

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]
        price_slice = price_df[price_df["trade_date"] <= t]

        result = engine.run(
            market=market,
            trade_date=t,
            sector_map_df=sector_map_df,
            price_df=price_slice,
            fundamental_df=fundamental_df,
            news_input_rows=[],
        )
        if not result.sector_rows or not result.stock_rows:
            rows.append(
                {
                    "trade_date": t.isoformat(),
                    "next_trade_date": t_next.isoformat(),
                    "gross_return": 0.0,
                    "net_return": 0.0,
                    "cost": 0.0,
                    "turnover": 0.0,
                    "sell_turnover": 0.0,
                    "n_holdings": 0,
                }
            )
            prev_weights = {}
            continue

        target_weights = holdings_from_strategy(
            result.sector_rows,
            result.stock_rows,
            top_sectors=top_sectors,
            top_stocks=top_stocks,
        )

        # keep only symbols with both t and t+1 close, then renormalize.
        priced_weights: dict[str, float] = {}
        for sym, w in target_weights.items():
            c1 = close_pivot.at[t, sym] if (t in close_pivot.index and sym in close_pivot.columns) else np.nan
            c2 = close_pivot.at[t_next, sym] if (t_next in close_pivot.index and sym in close_pivot.columns) else np.nan
            if pd.notna(c1) and pd.notna(c2) and float(c1) > 0:
                priced_weights[sym] = w

        if priced_weights:
            sw = sum(priced_weights.values())
            if sw > 0:
                priced_weights = {k: v / sw for k, v in priced_weights.items()}
        else:
            priced_weights = {}

        gross = 0.0
        for sym, w in priced_weights.items():
            c1 = float(close_pivot.at[t, sym])
            c2 = float(close_pivot.at[t_next, sym])
            gross += w * (c2 / c1 - 1.0)

        cost, turnover, sell_turnover = calc_cost(prev_weights, priced_weights, cost_model)
        net = gross - cost

        rows.append(
            {
                "trade_date": t.isoformat(),
                "next_trade_date": t_next.isoformat(),
                "gross_return": float(gross),
                "net_return": float(net),
                "cost": float(cost),
                "turnover": float(turnover),
                "sell_turnover": float(sell_turnover),
                "n_holdings": int(len(priced_weights)),
            }
        )
        prev_weights = priced_weights

    daily = pd.DataFrame(rows)
    metrics = summarize_returns(daily["net_return"].values.tolist())
    metrics["avg_turnover"] = float(daily["turnover"].mean()) if not daily.empty else 0.0
    metrics["avg_cost"] = float(daily["cost"].mean()) if not daily.empty else 0.0
    metrics["n_days"] = int(len(daily))
    return BacktestResult(market=market, blend_short=blend_short, daily=daily, metrics=metrics)


def summarize_returns(rets: list[float]) -> dict[str, float]:
    if not rets:
        return {
            "cum_return": 0.0,
            "ann_return": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "daily_mean": 0.0,
            "daily_std": 0.0,
        }
    arr = np.array(rets, dtype=float)
    curve = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(curve)
    drawdown = curve / np.maximum(peak, 1e-12) - 1.0
    n = len(arr)
    cum = float(curve[-1] - 1.0)
    ann = float(curve[-1] ** (252.0 / max(n, 1)) - 1.0)
    vol = float(np.std(arr, ddof=0) * np.sqrt(252.0))
    sharpe = float((np.mean(arr) * 252.0) / max(vol, 1e-12))
    return {
        "cum_return": cum,
        "ann_return": ann,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": float(np.min(drawdown)),
        "win_rate": float(np.mean(arr > 0)),
        "daily_mean": float(np.mean(arr)),
        "daily_std": float(np.std(arr, ddof=0)),
    }


def rolling_oos_validation(
    candidates: dict[float, BacktestResult],
    oos_window_days: int,
) -> dict[str, Any]:
    if not candidates:
        return {"oos_daily": [], "oos_metrics": summarize_returns([]), "window_days": oos_window_days}

    blend_keys = sorted(candidates.keys())
    base = candidates[blend_keys[0]].daily.copy()
    base = base.reset_index(drop=True)
    n = len(base)
    if n == 0:
        return {"oos_daily": [], "oos_metrics": summarize_returns([]), "window_days": oos_window_days}

    ret_map = {b: candidates[b].daily["net_return"].values for b in blend_keys}
    benchmark_like = {b: candidates[b].daily["gross_return"].values for b in blend_keys}
    oos_rows = []
    start_idx = min(max(oos_window_days, 20), n - 1) if n > 1 else 0

    for i in range(start_idx, n):
        # choose parameter based on previous rolling window performance (strictly out-of-sample).
        best_b = None
        best_score = -1e18
        for b in blend_keys:
            window = ret_map[b][i - oos_window_days : i] if i - oos_window_days >= 0 else ret_map[b][:i]
            score = np.prod(1.0 + window) - 1.0 if len(window) else -1e9
            if score > best_score:
                best_score = float(score)
                best_b = b

        assert best_b is not None
        oos_rows.append(
            {
                "trade_date": base.at[i, "trade_date"],
                "next_trade_date": base.at[i, "next_trade_date"],
                "selected_blend_short": float(best_b),
                "net_return": float(ret_map[best_b][i]),
                "gross_return": float(benchmark_like[best_b][i]),
                "cost": float(base.at[i, "cost"]),
                "turnover": float(base.at[i, "turnover"]),
            }
        )

    oos_df = pd.DataFrame(oos_rows)
    oos_metrics = summarize_returns(oos_df["net_return"].values.tolist() if not oos_df.empty else [])
    oos_metrics["n_days"] = int(len(oos_df))
    return {
        "oos_daily": oos_df.to_dict(orient="records"),
        "oos_metrics": oos_metrics,
        "window_days": oos_window_days,
    }


def build_equal_weight_benchmark(price_df: pd.DataFrame, trade_dates: list[date]) -> dict[str, Any]:
    close_pivot = (
        price_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
        .sort_index()
    )
    bench = []
    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]
        if t not in close_pivot.index or t_next not in close_pivot.index:
            continue
        c1 = close_pivot.loc[t]
        c2 = close_pivot.loc[t_next]
        valid = (c1 > 0) & c1.notna() & c2.notna()
        if valid.sum() == 0:
            bench.append(0.0)
            continue
        ret = (c2[valid] / c1[valid] - 1.0).mean()
        bench.append(float(ret))
    return summarize_returns(bench)


def main() -> None:
    args = parse_args()
    loaded = load_config()
    cfg = loaded.config

    provider = MarketDataProvider(cfg)

    print("[1/4] Verifying A-share Tushare interfaces...")
    a_iface = verify_tushare_a(cfg)
    print("A-share interface summary_ok=", a_iface.get("summary_ok"))

    print("[2/4] Verifying LongPort HK/US interfaces...")
    longport_iface = verify_longport_hk_us(cfg)
    print("LongPort interface summary_ok=", longport_iface.get("summary_ok"))

    market = args.market
    end_date = resolve_end_date(provider, market, args.end_date)
    start_date = end_date - timedelta(days=365 * args.years)
    print(f"[3/4] Fetching dataset market={market} start={start_date} end={end_date} ...")
    sector_map_df, price_df, fundamental_df = fetch_dataset(
        provider=provider,
        cfg=cfg,
        market=market,
        start_date=start_date,
        end_date=end_date,
        max_sectors=args.max_sectors,
        max_symbols_per_sector=args.max_symbols_per_sector,
    )
    print(
        f"dataset: sectors={sector_map_df['sector_id'].nunique()} symbols={sector_map_df['symbol'].nunique()} "
        f"price_rows={len(price_df)} fundamentals={len(fundamental_df)}"
    )

    trade_dates = sorted([d for d in price_df["trade_date"].unique().tolist() if start_date <= d <= end_date])
    min_required_days = max(120, int(180 * args.years))
    if len(trade_dates) < min_required_days:
        raise RuntimeError(
            f"insufficient trade dates for requested years={args.years}: "
            f"{len(trade_dates)} < {min_required_days}"
        )

    blend_grid = sorted({float(x.strip()) for x in args.blend_grid.split(",") if x.strip()})
    for b in blend_grid:
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"invalid blend weight {b}; expected [0,1]")

    cost_model = CostModel(
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        stamp_tax_sell_bps=args.stamp_tax_sell_bps,
    )

    print("[4/4] Running rolling backtests for blend candidates ...")
    candidate_results: dict[float, BacktestResult] = {}
    for b in blend_grid:
        print(f"  - simulate blend_short={b:.2f}")
        result = simulate_market(
            cfg=cfg,
            market=market,
            sector_map_df=sector_map_df,
            price_df=price_df,
            fundamental_df=fundamental_df,
            trade_dates=trade_dates,
            top_sectors=args.top_sectors,
            top_stocks=args.top_stocks,
            blend_short=b,
            cost_model=cost_model,
        )
        candidate_results[b] = result

    # In-sample / out-of-sample split: first year IS, second year OOS.
    split_idx = len(trade_dates) // 2
    split_date = trade_dates[split_idx]

    is_scores: dict[float, float] = {}
    for b, res in candidate_results.items():
        is_df = res.daily[pd.to_datetime(res.daily["trade_date"]).dt.date < split_date]
        is_scores[b] = summarize_returns(is_df["net_return"].tolist())["cum_return"] if not is_df.empty else -1e9
    best_b = max(is_scores, key=is_scores.get)

    chosen = candidate_results[best_b]
    oos_df = chosen.daily[pd.to_datetime(chosen.daily["trade_date"]).dt.date >= split_date].copy()
    oos_metrics = summarize_returns(oos_df["net_return"].tolist() if not oos_df.empty else [])
    oos_metrics["n_days"] = int(len(oos_df))

    rolling_oos = rolling_oos_validation(candidate_results, oos_window_days=args.oos_window_days)
    benchmark_metrics = build_equal_weight_benchmark(price_df, trade_dates)

    report = {
        "generated_at": datetime.now().isoformat(),
        "market": market,
        "range": {"start_date": start_date.isoformat(), "end_date": end_date.isoformat()},
        "dataset": {
            "n_sectors": int(sector_map_df["sector_id"].nunique()),
            "n_symbols": int(sector_map_df["symbol"].nunique()),
            "n_price_rows": int(len(price_df)),
            "n_trade_dates": int(len(trade_dates)),
        },
        "cost_model_bps": {
            "commission_bps": cost_model.commission_bps,
            "slippage_bps": cost_model.slippage_bps,
            "stamp_tax_sell_bps": cost_model.stamp_tax_sell_bps,
        },
        "api_validation": {
            "tushare_a": a_iface,
            "longport_hk_us": longport_iface,
        },
        "parameter_search": {
            "blend_grid": blend_grid,
            "in_sample_cum_return": {str(k): float(v) for k, v in is_scores.items()},
            "best_blend_short": float(best_b),
            "best_blend_long": float(1.0 - best_b),
            "split_date": split_date.isoformat(),
        },
        "backtest_results": {
            "candidates": {
                str(b): {
                    "metrics_full_period": res.metrics,
                }
                for b, res in candidate_results.items()
            },
            "selected_full_period": chosen.metrics,
            "selected_oos": oos_metrics,
            "rolling_oos_walk_forward": rolling_oos["oos_metrics"],
            "benchmark_equal_weight": benchmark_metrics,
        },
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Validation Summary ===")
    print("Tushare A API ok:", a_iface.get("summary_ok"))
    print("LongPort HK/US API ok:", longport_iface.get("summary_ok"))
    print("Best blend short/long:", best_b, 1.0 - best_b)
    print("Selected OOS cum return:", round(oos_metrics.get("cum_return", 0.0), 6))
    print("Rolling OOS cum return:", round(rolling_oos["oos_metrics"].get("cum_return", 0.0), 6))
    print("Benchmark cum return:", round(benchmark_metrics.get("cum_return", 0.0), 6))
    print("Report written to:", out_path)


if __name__ == "__main__":
    main()
