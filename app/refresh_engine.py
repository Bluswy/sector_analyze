from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import time
import traceback
from typing import Any
from uuid import uuid4

import pandas as pd

from app.config import AppConfig
from app.providers import MarketDataProvider
from app.repository import Repository
from app.strategy_engine import StrategyEngine


class RefreshEngine:
    def __init__(
        self,
        config: AppConfig,
        repository: Repository,
        provider: MarketDataProvider,
        strategy: StrategyEngine,
    ):
        self.cfg = config
        self.repo = repository
        self.provider = provider
        self.strategy = strategy

    def refresh_daily(
        self,
        as_of_date: date | None = None,
        markets: list[str] | None = None,
        skip_if_exists: bool = True,
    ) -> dict[str, Any]:
        run_start = time.perf_counter()
        query_date = as_of_date or date.today()
        target_markets = markets or self.cfg.refresh.enabled_markets
        run_id = uuid4().hex[:16]
        log_id = self.repo.start_refresh_log(run_id, query_date.isoformat(), target_markets)

        summary: dict[str, Any] = {
            "run_id": run_id,
            "query_date": query_date.isoformat(),
            "markets": {},
        }
        failed_markets: list[str] = []

        try:
            cleanup_start = time.perf_counter()
            cleanup = self.repo.purge_legacy_synthetic_data()
            cleanup_ms = round((time.perf_counter() - cleanup_start) * 1000, 2)
            summary["cleanup"] = cleanup

            for market in target_markets:
                market_query_date = as_of_date or self.provider.market_local_date(market)
                try:
                    market_result = self._refresh_market(market, market_query_date, skip_if_exists=skip_if_exists)
                except Exception as exc:
                    failed_markets.append(market)
                    market_result = {
                        "status": "failed",
                        "query_date": market_query_date.isoformat(),
                        "error": str(exc),
                        "traceback": traceback.format_exc().splitlines()[-10:],
                    }
                summary["markets"][market] = market_result

            summary["status"] = "success"
            summary["timing_ms"] = {
                "cleanup": cleanup_ms,
                "total": round((time.perf_counter() - run_start) * 1000, 2),
            }

            if failed_markets:
                summary["failed_markets"] = failed_markets
                msg = f"refresh completed with market failures: {','.join(failed_markets)}"
            else:
                msg = "refresh completed"

            self.repo.finish_refresh_log(log_id, "success", msg)
            return summary
        except Exception as exc:
            msg = f"refresh failed: {exc}"
            self.repo.finish_refresh_log(log_id, "failed", msg + "\n" + traceback.format_exc())
            summary["status"] = "failed"
            summary["error"] = msg
            summary["timing_ms"] = {"total": round((time.perf_counter() - run_start) * 1000, 2)}
            return summary

    def _refresh_market(self, market: str, query_date: date, skip_if_exists: bool) -> dict[str, Any]:
        market_start = time.perf_counter()
        timing: dict[str, float] = {}

        def mark(stage: str, stage_start: float) -> None:
            timing[stage] = round((time.perf_counter() - stage_start) * 1000, 2)

        def build_result(**kwargs: Any) -> dict[str, Any]:
            out = dict(kwargs)
            out["timing_ms"] = dict(timing)
            out["timing_ms"]["total"] = round((time.perf_counter() - market_start) * 1000, 2)
            return out

        stage_start = time.perf_counter()
        date_ctx = self.provider.resolve_refresh_trade_date(market, query_date)
        mark("resolve_trade_date", stage_start)
        effective_trade_date = date_ctx["effective_trade_date"]

        stage_start = time.perf_counter()
        candidate_rows = self.provider.fetch_sector_candidates(market)
        self.repo.replace_sector_universe_catalog(market, candidate_rows)
        mark("load_sector_candidates", stage_start)

        stage_start = time.perf_counter()
        has_snapshot = self.repo.has_strategy_snapshot(market, effective_trade_date)
        mark("check_snapshot", stage_start)

        if skip_if_exists and has_snapshot:
            return build_result(
                status="skipped",
                query_date=query_date.isoformat(),
                effective_trade_date=effective_trade_date.isoformat(),
                market_timezone=str(date_ctx["market_timezone"]),
                used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
                skipped=True,
                reason="latest_trade_day_already_refreshed",
                sector_count=len(candidate_rows),
                sector_score_rows=0,
                stock_score_rows=0,
                news_rows=0,
            )

        max_symbols_per_sector = self.cfg.refresh.max_symbols_per_sector
        stage_start = time.perf_counter()
        universe_rows = self.provider.fetch_sector_universe(market, max_symbols_per_sector)
        self.repo.upsert_sector_map(universe_rows)
        mark("load_sector_universe", stage_start)

        stage_start = time.perf_counter()
        pruned = self.repo.prune_scores_after_trade_date(market, effective_trade_date)
        mark("prune_future_scores", stage_start)
        lookback_start = effective_trade_date - timedelta(days=self.cfg.refresh.lookback_days)

        sector_map_df = pd.DataFrame(universe_rows)
        if sector_map_df.empty:
            return build_result(
                status="success",
                query_date=query_date.isoformat(),
                effective_trade_date=effective_trade_date.isoformat(),
                market_timezone=str(date_ctx["market_timezone"]),
                used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
                sector_count=0,
                symbol_count=0,
                price_rows_upserted=0,
                score_rows=0,
                pruned_future_scores=pruned,
            )

        stage_start = time.perf_counter()
        symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
        latest_dates = self.repo.latest_price_dates(market, symbols)
        mark("load_latest_symbol_dates", stage_start)

        worker_count = max(1, int(getattr(self.cfg.refresh, "parallel_workers", 6)))
        if market == "A":
            worker_count = min(worker_count, 4)

        price_rows_upserted = 0
        fund_rows: list[dict[str, Any]] = []
        price_buffer: list[dict[str, Any]] = []
        price_flush_threshold = 20000

        def fetch_symbol(symbol: str) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
            latest = latest_dates.get(symbol)
            fetch_start = lookback_start if latest is None else max(lookback_start, latest + timedelta(days=1))
            rows: list[dict[str, Any]] = []
            if fetch_start <= effective_trade_date:
                rows = self.provider.fetch_symbol_history(market, symbol, fetch_start, effective_trade_date) or []
            funda = self.provider.fetch_fundamental_latest(market, symbol, effective_trade_date)
            return rows, funda

        stage_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix=f"refresh-{market}") as pool:
            future_map = {pool.submit(fetch_symbol, symbol): symbol for symbol in symbols}
            for fut in as_completed(future_map):
                rows, funda = fut.result()
                if rows:
                    price_buffer.extend(rows)
                    price_rows_upserted += len(rows)
                    if len(price_buffer) >= price_flush_threshold:
                        self.repo.upsert_price_rows(price_buffer)
                        price_buffer = []
                if funda:
                    fund_rows.append(funda)
        if price_buffer:
            self.repo.upsert_price_rows(price_buffer)
        mark("fetch_and_upsert_symbol_data", stage_start)

        stage_start = time.perf_counter()
        self.repo.upsert_fundamental_rows(fund_rows)
        mark("upsert_fundamentals", stage_start)

        stage_start = time.perf_counter()
        price_df = self.repo.load_price_history(market, symbols, lookback_start, effective_trade_date)
        funda_df = self.repo.load_latest_fundamental(market, symbols, effective_trade_date)
        mark("load_model_inputs", stage_start)

        if price_df.empty:
            return build_result(
                status="success",
                query_date=query_date.isoformat(),
                effective_trade_date=effective_trade_date.isoformat(),
                market_timezone=str(date_ctx["market_timezone"]),
                used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
                sector_count=int(sector_map_df["sector_id"].nunique()),
                symbol_count=len(symbols),
                price_rows_upserted=price_rows_upserted,
                fundamental_rows_upserted=len(fund_rows),
                sector_score_rows=0,
                stock_score_rows=0,
                news_rows=0,
                warning="no price data available from real providers",
                pruned_future_scores=pruned,
            )

        stage_start = time.perf_counter()
        available_symbols = set(price_df["symbol"].dropna().unique().tolist())
        sector_map_df = sector_map_df[sector_map_df["symbol"].isin(available_symbols)].copy()
        mark("filter_untradable_symbols", stage_start)
        if sector_map_df.empty:
            return build_result(
                status="success",
                query_date=query_date.isoformat(),
                effective_trade_date=effective_trade_date.isoformat(),
                market_timezone=str(date_ctx["market_timezone"]),
                used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
                sector_count=0,
                symbol_count=0,
                price_rows_upserted=price_rows_upserted,
                fundamental_rows_upserted=len(fund_rows),
                sector_score_rows=0,
                stock_score_rows=0,
                news_rows=0,
                warning="no sector constituents with valid price history",
                pruned_future_scores=pruned,
            )

        stage_start = time.perf_counter()
        min_symbols = self.cfg.strategy.sector_selection.min_symbols_per_sector
        symbol_count_by_sector = sector_map_df.groupby("sector_id")["symbol"].nunique()
        valid_sector_ids = symbol_count_by_sector[symbol_count_by_sector >= min_symbols].index.tolist()
        sector_map_df = sector_map_df[sector_map_df["sector_id"].isin(valid_sector_ids)].copy()
        mark("filter_sparse_sectors", stage_start)
        if sector_map_df.empty:
            return build_result(
                status="success",
                query_date=query_date.isoformat(),
                effective_trade_date=effective_trade_date.isoformat(),
                market_timezone=str(date_ctx["market_timezone"]),
                used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
                sector_count=0,
                symbol_count=0,
                price_rows_upserted=price_rows_upserted,
                fundamental_rows_upserted=len(fund_rows),
                sector_score_rows=0,
                stock_score_rows=0,
                news_rows=0,
                warning=f"no sectors have at least {min_symbols} tradable symbols",
                pruned_future_scores=pruned,
            )

        symbols = sorted(sector_map_df["symbol"].dropna().unique().tolist())
        price_df = price_df[price_df["symbol"].isin(symbols)].copy()
        if not funda_df.empty:
            funda_df = funda_df[funda_df["symbol"].isin(symbols)].copy()

        stage_start = time.perf_counter()
        sector_names = sorted(sector_map_df["sector_name"].dropna().unique().tolist())
        news_rows = self.provider.fetch_news_candidates(
            market,
            effective_trade_date,
            self.cfg.strategy.news_f6.lookback_days,
            sector_names,
        )
        mark("fetch_news_candidates", stage_start)

        stage_start = time.perf_counter()
        strategy_result = self.strategy.run(
            market=market,
            trade_date=effective_trade_date,
            sector_map_df=sector_map_df,
            price_df=price_df,
            fundamental_df=funda_df,
            news_input_rows=news_rows,
        )
        mark("strategy_run", stage_start)

        stage_start = time.perf_counter()
        self.repo.replace_sector_scores(market, effective_trade_date, strategy_result.sector_rows)
        self.repo.replace_stock_scores(market, effective_trade_date, strategy_result.stock_rows)
        self.repo.upsert_news_items(strategy_result.news_item_rows)
        self.repo.replace_sector_news(market, effective_trade_date, strategy_result.sector_news_rows)
        mark("persist_strategy_outputs", stage_start)

        return build_result(
            status="success",
            query_date=query_date.isoformat(),
            effective_trade_date=effective_trade_date.isoformat(),
            market_timezone=str(date_ctx["market_timezone"]),
            used_previous_trade_day=bool(date_ctx["used_previous_trade_day"]),
            sector_count=int(sector_map_df["sector_id"].nunique()),
            symbol_count=len(symbols),
            price_rows_upserted=price_rows_upserted,
            fundamental_rows_upserted=len(fund_rows),
            sector_score_rows=len(strategy_result.sector_rows),
            stock_score_rows=len(strategy_result.stock_rows),
            news_rows=len(strategy_result.news_item_rows),
            news_candidate_rows=len(news_rows),
            pruned_future_scores=pruned,
        )
