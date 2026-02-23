from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from app.config import LoadedConfig
from app.providers import MarketDataProvider
from app.models import (
    ConfigVersionResponse,
    Market,
    MarketSnapshot,
    SectorFactorBreakdown,
    SectorItem,
    SectorNewsItem,
    SectorNewsResponse,
    SectorTopResponse,
    Sentiment,
    SnapshotResponse,
    SignalLabel,
    SourceType,
    TopSectorTrendItem,
    TopSectorTrendResponse,
    SectorTrendPoint,
    StockFactorBreakdown,
    StockItem,
    StockTrendPoint,
    StockTopResponse,
)
from app.refresh_engine import RefreshEngine
from app.repository import Repository


class MonitorService:
    def __init__(
        self,
        loaded_config: LoadedConfig,
        repository: Repository,
        provider: MarketDataProvider,
        refresh_engine: RefreshEngine,
    ):
        self.loaded = loaded_config
        self.config = loaded_config.config
        self.repo = repository
        self.provider = provider
        self.refresh_engine = refresh_engine

    def snapshot(self, as_of: date | None) -> SnapshotResponse:
        query_date = as_of or date.today()
        markets: list[MarketSnapshot] = []
        for market in [Market.A, Market.HK, Market.US]:
            effective = self.repo.get_latest_trade_date(market.value, query_date)
            if effective is None:
                effective = self.provider.latest_trade_date(market.value, query_date)
                markets.append(
                    MarketSnapshot(
                        market=market,
                        effective_trade_date=effective.isoformat(),
                        top_sectors=[],
                    )
                )
                continue

            all_sector_rows = self._load_ranked_sector_rows(
                market=market.value,
                trade_date=effective,
                limit=max(self.config.dashboard.top_sector_limit, 200),
                rank_by_heat=False,
            )
            sector_rows = self._select_dual_horizon_rows(
                all_sector_rows,
                self.config.dashboard.top_sector_limit,
            )
            sector_ids = [str(row["sector_id"]) for row in sector_rows]
            sector_trends = self._load_sector_trends(
                market=market.value,
                sector_ids=sector_ids,
                end_trade_date=effective,
                lookback_days=60,
            )
            sector_items = [
                self._to_sector_item(
                    market,
                    row,
                    effective,
                    forced_rank=idx + 1,
                    trend_rows=sector_trends.get(str(row["sector_id"]), []),
                )
                for idx, row in enumerate(sector_rows)
            ]
            for sec in sector_items:
                news_rows = self.repo.get_sector_news(
                    market.value,
                    effective,
                    sec.sector_id,
                    min(self.config.dashboard.sector_news_limit, self.config.strategy.news_f6.per_sector_max_news),
                )
                sec.sector_news = [self._to_news_item(market, sec.sector_id, n) for n in news_rows]
                sec.news_reasons = self._build_news_reasons(news_rows)

            markets.append(
                MarketSnapshot(
                    market=market,
                    effective_trade_date=effective.isoformat(),
                    top_sectors=sector_items,
                )
            )

        return SnapshotResponse(as_of_date=query_date.isoformat(), markets=markets)

    def top_sectors(self, market: Market, as_of: date | None, limit: int | None) -> SectorTopResponse:
        query_date = as_of or date.today()
        effective = self.repo.get_latest_trade_date(market.value, query_date)
        if effective is None:
            effective = self.provider.latest_trade_date(market.value, query_date)
            return SectorTopResponse(market=market, effective_trade_date=effective.isoformat(), sectors=[])

        capped = self._cap_limit(limit, self.config.strategy.v2.top_default_limit)
        all_rows = self._load_ranked_sector_rows(
            market.value,
            effective,
            max(capped, 200),
            rank_by_heat=False,
        )
        rows = self._select_dual_horizon_rows(all_rows, capped)
        sector_ids = [str(row["sector_id"]) for row in rows]
        sector_trends = self._load_sector_trends(market.value, sector_ids, effective, lookback_days=60)
        sectors = [
            self._to_sector_item(
                market,
                row,
                effective,
                forced_rank=idx + 1,
                trend_rows=sector_trends.get(str(row["sector_id"]), []),
            )
            for idx, row in enumerate(rows)
        ]
        for sec in sectors:
            news_rows = self.repo.get_sector_news(market.value, effective, sec.sector_id, 3)
            sec.news_reasons = self._build_news_reasons(news_rows)
        return SectorTopResponse(market=market, effective_trade_date=effective.isoformat(), sectors=sectors)

    def hot_sectors(self, market: Market, as_of: date | None, limit: int | None) -> SectorTopResponse:
        query_date = as_of or date.today()
        effective = self.repo.get_latest_trade_date(market.value, query_date)
        if effective is None:
            effective = self.provider.latest_trade_date(market.value, query_date)
            return SectorTopResponse(market=market, effective_trade_date=effective.isoformat(), sectors=[])

        capped = self._cap_limit(limit, self.config.strategy.v2.top_default_limit)
        raw_rows = self._load_ranked_sector_rows(
            market.value,
            effective,
            capped,
            rank_by_heat=True,
            entry_min=self.config.strategy.v2.entry_min,
        )
        sector_ids = [str(row["sector_id"]) for row in raw_rows]
        sector_trends = self._load_sector_trends(market.value, sector_ids, effective, lookback_days=60)
        sectors = [
            self._to_sector_item(
                market,
                row,
                effective,
                idx + 1,
                trend_rows=sector_trends.get(str(row["sector_id"]), []),
            )
            for idx, row in enumerate(raw_rows)
        ]
        for sec in sectors:
            news_rows = self.repo.get_sector_news(market.value, effective, sec.sector_id, 3)
            sec.news_reasons = self._build_news_reasons(news_rows)
        return SectorTopResponse(market=market, effective_trade_date=effective.isoformat(), sectors=sectors)

    def top_sector_trends(
        self,
        market: Market,
        as_of: date | None,
        limit: int | None,
        lookback_days: int | None,
    ) -> TopSectorTrendResponse:
        query_date = as_of or date.today()
        effective = self.repo.get_latest_trade_date(market.value, query_date)
        if effective is None:
            effective = self.provider.latest_trade_date(market.value, query_date)
            return TopSectorTrendResponse(
                market=market,
                effective_trade_date=effective.isoformat(),
                lookback_days=self._cap_limit(lookback_days, 180),
                sectors=[],
            )

        capped = self._cap_limit(limit, self.config.dashboard.top_sector_limit)
        lookback = self._cap_limit(lookback_days, 180)
        all_rows = self._load_ranked_sector_rows(
            market.value,
            effective,
            max(capped, 200),
            rank_by_heat=False,
        )
        top_rows = self._select_dual_horizon_rows(all_rows, capped)
        sector_ids = [str(r["sector_id"]) for r in top_rows]
        trend_rows_by_sector = self._load_sector_trends(
            market=market.value,
            sector_ids=sector_ids,
            end_trade_date=effective,
            lookback_days=lookback,
        )

        sectors: list[TopSectorTrendItem] = []
        for idx, row in enumerate(top_rows):
            sid = str(row["sector_id"])
            trend_rows = trend_rows_by_sector.get(sid, [])
            trend_points = self._to_sector_trend_points(trend_rows)
            sectors.append(
                TopSectorTrendItem(
                    sector_id=sid,
                    sector_name=str(row["sector_name"]),
                    rank=idx + 1,
                    return_1w=self._compute_return_pct(trend_rows, key="index_close", lookback_days=7),
                    return_1m=self._compute_return_pct(trend_rows, key="index_close", lookback_days=30),
                    trend_points=trend_points,
                )
            )

        return TopSectorTrendResponse(
            market=market,
            effective_trade_date=effective.isoformat(),
            lookback_days=lookback,
            sectors=sectors,
        )

    def top_stocks(
        self,
        market: Market,
        sector_id: str,
        as_of: date | None,
        limit: int | None,
    ) -> StockTopResponse:
        query_date = as_of or date.today()
        effective = self.repo.get_latest_trade_date(market.value, query_date)
        if effective is None:
            effective = self.provider.latest_trade_date(market.value, query_date)
            return StockTopResponse(
                market=market,
                effective_trade_date=effective.isoformat(),
                sector_id=sector_id,
                stocks=[],
            )

        capped = self._cap_limit(limit, self.config.dashboard.top_stock_limit)
        rows = self.repo.get_top_stocks(market.value, effective, sector_id, capped)
        symbols = [str(row["symbol"]) for row in rows]
        trend_map = self.repo.get_stock_price_trends(
            market=market.value,
            symbols=symbols,
            end_trade_date=effective,
            lookback_days=60,
        )
        stocks = [
            self._to_stock_item(market, row, effective, trend_rows=trend_map.get(str(row["symbol"]), []))
            for row in rows
        ]
        return StockTopResponse(
            market=market,
            effective_trade_date=effective.isoformat(),
            sector_id=sector_id,
            stocks=stocks,
        )

    def sector_news(
        self,
        market: Market,
        sector_id: str,
        as_of: date | None,
        limit: int | None,
        lookback_days: int | None,
    ) -> SectorNewsResponse:
        del lookback_days
        query_date = as_of or date.today()
        effective = self.repo.get_latest_trade_date(market.value, query_date)
        if effective is None:
            effective = self.provider.latest_trade_date(market.value, query_date)
            return SectorNewsResponse(
                market=market,
                effective_trade_date=effective.isoformat(),
                sector_id=sector_id,
                news=[],
            )

        max_limit = min(
            self.config.dashboard.sector_news_limit,
            self.config.strategy.news_f6.per_sector_max_news,
        )
        capped = self._cap_limit(limit, max_limit)
        rows = self.repo.get_sector_news(market.value, effective, sector_id, capped)
        return SectorNewsResponse(
            market=market,
            effective_trade_date=effective.isoformat(),
            sector_id=sector_id,
            news=[self._to_news_item(market, sector_id, r) for r in rows],
        )

    def refresh_daily(self, as_of: date | None, market: Market | None, force: bool = False) -> dict[str, Any]:
        markets = [market.value] if market else self.config.refresh.enabled_markets
        return self.refresh_engine.refresh_daily(
            as_of_date=as_of,
            markets=markets,
            skip_if_exists=not force,
        )

    def config_version(self) -> ConfigVersionResponse:
        return ConfigVersionResponse(
            loaded_at=self.loaded.loaded_at,
            config_hash=self.loaded.config_hash,
            auth_mode=self.config.api.auth_mode,
            hk_us_fundamental_mode=self.config.data_source.hk_us_fundamental_mode,
            limits={
                "top_sector_limit": self.config.dashboard.top_sector_limit,
                "top_stock_limit": self.config.dashboard.top_stock_limit,
                "sector_news_limit": min(
                    self.config.dashboard.sector_news_limit,
                    self.config.strategy.news_f6.per_sector_max_news,
                ),
            },
            notes=[
                "Thresholds are configuration-driven from YAML at startup.",
                "Cross-environment output consistency is not guaranteed.",
                "Config changes require service restart.",
                "Call POST /api/v1/refresh/daily to update latest trade-day data.",
            ],
        )

    def _to_sector_item(
        self,
        market: Market,
        row: dict[str, Any],
        trade_date: date,
        forced_rank: int | None = None,
        trend_rows: list[dict[str, Any]] | None = None,
    ) -> SectorItem:
        trend_rows = trend_rows or []
        return SectorItem(
            market=market,
            trade_date=trade_date.isoformat(),
            sector_id=row["sector_id"],
            sector_name=row["sector_name"],
            rank=int(forced_rank if forced_rank is not None else row["rank"]),
            short_term_rank=int(row.get("short_rank", row["rank"])),
            long_term_rank=int(row.get("long_rank", row["rank"])),
            sector_score=float(row["sector_score"]),
            short_term_score=float(row.get("short_term_score", row["sector_score"])),
            long_term_score=float(row.get("long_term_score", row["sector_score"])),
            strength_score=float(row.get("strength_score", row["sector_score"])),
            entry_score=float(row.get("entry_score", 0.0)),
            composite_score=float(row.get("composite_score", row["sector_score"])),
            short_tag=str(row.get("short_tag") or "可持有"),
            long_tag=str(row.get("long_tag") or "可持有"),
            hot_score=float(row.get("hot_score", row.get("heat_score", 0.0))),
            p_trend=float(row.get("p_trend", 0.0)),
            p_rot=float(row.get("p_rot", 0.0)),
            p_turb=float(row.get("p_turb", 0.0)),
            pen_crowd=float(row.get("pen_crowd", 1.0)),
            pen_gate=float(row.get("pen_gate", 1.0)),
            pen_mom=float(row.get("pen_mom", 1.0)),
            strength_rank=int(row.get("strength_rank", row.get("rank", 0))),
            composite_rank=int(row.get("composite_rank", row.get("rank", 0))),
            return_1w=self._compute_return_pct(trend_rows, key="index_close", lookback_days=7),
            return_1m=self._compute_return_pct(trend_rows, key="index_close", lookback_days=30),
            factor_breakdown=SectorFactorBreakdown(
                f1=float(row["f1"]),
                f2=float(row["f2"]),
                f3=float(row["f3"]),
                f4=float(row["f4"]),
                f5=float(row["f5"]),
                f6=float(row["f6"]),
            ),
            heat_score=float(row.get("heat_score", row.get("hot_score", 0.0))),
            selection_reasons=self._build_sector_selection_reasons(row),
            news_reasons=[],
            sector_news=[],
        )

    def _to_stock_item(
        self,
        market: Market,
        row: dict[str, Any],
        trade_date: date,
        trend_rows: list[dict[str, Any]] | None = None,
    ) -> StockItem:
        trend_rows = trend_rows or []
        return StockItem(
            market=market,
            trade_date=trade_date.isoformat(),
            sector_id=row["sector_id"],
            symbol=row["symbol"],
            name=row.get("symbol_name") or row["symbol"],
            stock_score=float(row["stock_score"]),
            signal_label=SignalLabel(row["signal_label"]),
            return_1w=self._compute_return_pct(trend_rows, key="close", lookback_days=7),
            return_1m=self._compute_return_pct(trend_rows, key="close", lookback_days=30),
            trend_points=self._to_stock_trend_points(trend_rows),
            score_breakdown=StockFactorBreakdown(
                s1=float(row["s1"]),
                s2=float(row["s2"]),
                s3=float(row["s3"]),
                s4=float(row["s4"]),
                s5=float(row["s5"]),
            ),
            signal_reasons=self._build_stock_signal_reasons(row),
        )

    def _to_news_item(self, market: Market, sector_id: str, row: dict[str, Any]) -> SectorNewsItem:
        sentiment = row.get("sentiment_label", "neutral")
        if sentiment not in {"positive", "negative", "neutral"}:
            sentiment = "neutral"

        source_type = row.get("source_type", "rss")
        if source_type not in {"exchange", "regulatory", "rss"}:
            source_type = "rss"

        return SectorNewsItem(
            news_id=row["news_id"],
            market=market,
            sector_id=sector_id,
            title=row.get("title") or "",
            summary=row.get("summary") or "",
            source=row.get("source") or "",
            source_type=SourceType(source_type),
            published_at=row.get("published_at") or "",
            url=row.get("url") or "",
            relevance_score=float(row.get("relevance_score") or 0),
            quality_score=float(row.get("quality_score") or 0),
            sentiment=Sentiment(sentiment),
            why_related=row.get("why_related") or "",
            related_tickers=[],
        )

    @staticmethod
    def _cap_limit(requested: int | None, max_limit: int) -> int:
        if requested is None:
            return max_limit
        if requested < 1:
            return 1
        return min(requested, max_limit)

    def _load_ranked_sector_rows(
        self,
        market: str,
        trade_date: date,
        limit: int,
        rank_by_heat: bool,
        entry_min: float | None = None,
    ) -> list[dict[str, Any]]:
        fetch_limit = max(limit * 20, 200) if market == Market.A.value else max(limit * 4, limit)
        rows = self.repo.get_top_sectors(market, trade_date, fetch_limit)
        allowed_ids = self._allowed_sector_ids(market)
        if allowed_ids is not None:
            rows = [r for r in rows if str(r.get("sector_id") or "") in allowed_ids]
        if rank_by_heat:
            if entry_min is not None:
                rows = [r for r in rows if float(r.get("entry_score") or 0.0) >= float(entry_min)]
            rows.sort(key=lambda x: float(x.get("heat_score") or 0.0), reverse=True)
        else:
            rows.sort(key=lambda x: int(x.get("rank") or 10**9))
        return rows[:limit]

    @staticmethod
    def _select_dual_horizon_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if not rows or limit <= 0:
            return []
        per_side = min(5, max(1, limit // 2))
        short_top = sorted(rows, key=lambda x: int(x.get("short_rank") or 10**9))[:per_side]
        long_top = sorted(rows, key=lambda x: int(x.get("long_rank") or 10**9))[:per_side]
        fallback = sorted(rows, key=lambda x: int(x.get("rank") or 10**9))
        picked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for group in [short_top, long_top, fallback]:
            for row in group:
                sid = str(row.get("sector_id") or "")
                if not sid or sid in seen:
                    continue
                picked.append(row)
                seen.add(sid)
                if len(picked) >= limit:
                    return picked
        return picked

    def _allowed_sector_ids(self, market: str) -> set[str] | None:
        if market != Market.A.value:
            return None
        file_ids = self._load_a_allowlist_from_file()
        if file_ids:
            return file_ids
        return self.repo.get_sector_universe_catalog_ids(market)

    def _load_a_allowlist_from_file(self) -> set[str]:
        csv_path_raw = (self.config.market.universe_files.a or "").strip()
        if not csv_path_raw:
            return set()
        csv_path = Path(csv_path_raw).expanduser()
        if not csv_path.is_absolute():
            csv_path = Path.cwd() / csv_path
        if not csv_path.exists():
            return set()
        out: set[str] = set()
        try:
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    sid = str((row or {}).get("sector_id") or "").strip()
                    if sid:
                        out.add(sid)
        except Exception:
            return set()
        return out

    def _load_sector_trends(
        self,
        market: str,
        sector_ids: list[str],
        end_trade_date: date,
        lookback_days: int,
    ) -> dict[str, list[dict[str, Any]]]:
        # Read-side APIs should serve from persisted database only.
        return self.repo.get_sector_price_trends(
            market=market,
            sector_ids=sector_ids,
            end_trade_date=end_trade_date,
            lookback_days=lookback_days,
        )

    def _to_sector_trend_points(self, trend_rows: list[dict[str, Any]]) -> list[SectorTrendPoint]:
        if not trend_rows:
            return []
        base = float(trend_rows[0]["index_close"])
        base = base if abs(base) > 1e-12 else 1.0
        points: list[SectorTrendPoint] = []
        for row in trend_rows:
            close = float(row["index_close"])
            points.append(
                SectorTrendPoint(
                    trade_date=str(row["trade_date"]),
                    index_close=close,
                    change_pct_from_start=((close / base) - 1.0) * 100.0,
                )
            )
        return points

    def _to_stock_trend_points(self, trend_rows: list[dict[str, Any]]) -> list[StockTrendPoint]:
        if not trend_rows:
            return []
        base = float(trend_rows[0]["close"])
        base = base if abs(base) > 1e-12 else 1.0
        points: list[StockTrendPoint] = []
        for row in trend_rows:
            close = float(row["close"])
            points.append(
                StockTrendPoint(
                    trade_date=str(row["trade_date"]),
                    close=close,
                    change_pct_from_start=((close / base) - 1.0) * 100.0,
                )
            )
        return points

    def _compute_return_pct(self, trend_rows: list[dict[str, Any]], key: str, lookback_days: int) -> float | None:
        if not trend_rows:
            return None
        last = trend_rows[-1]
        last_val = float(last.get(key) or 0.0)
        if abs(last_val) <= 1e-12:
            return None
        last_date = date.fromisoformat(str(last["trade_date"]))
        cutoff = last_date - timedelta(days=lookback_days)
        anchor = None
        for row in trend_rows:
            trade_date = date.fromisoformat(str(row["trade_date"]))
            if trade_date <= cutoff:
                anchor = row
            else:
                break
        if anchor is None:
            anchor = trend_rows[0]
        anchor_val = float(anchor.get(key) or 0.0)
        if abs(anchor_val) <= 1e-12:
            return None
        return ((last_val / anchor_val) - 1.0) * 100.0

    def _build_sector_selection_reasons(self, row: dict[str, Any]) -> list[str]:
        short_score = float(row.get("short_term_score") or 0.0)
        long_score = float(row.get("long_term_score") or 0.0)
        reason_candidates = [
            ("短期景气度较强", short_score),
            ("长期景气度较强", long_score),
            ("趋势强度(F1)延续", float(row.get("f1") or 0)),
            ("资金活跃度(F2)提升", float(row.get("f2") or 0)),
            ("结构广度(F3)扩散", float(row.get("f3") or 0)),
            ("基本面景气(F4)支撑", float(row.get("f4") or 0)),
            ("风险惩罚(F5)受控", max(0.0, -float(row.get("f5") or 0))),
        ]
        reason_candidates.sort(key=lambda x: x[1], reverse=True)
        reasons = [name for name, score in reason_candidates[:3] if score > 0]
        return reasons[:3]

    @staticmethod
    def _build_news_reasons(news_rows: list[dict[str, Any]]) -> list[str]:
        if not news_rows:
            return ["近窗内缺少高相关高质量消息，F6贡献有限"]
        reasons = []
        for item in news_rows[:3]:
            source = item.get("source") or "unknown"
            rel = float(item.get("relevance_score") or 0.0)
            q = float(item.get("quality_score") or 0.0)
            title = (item.get("title") or "").strip()
            title = title if len(title) <= 28 else f"{title[:28]}..."
            reasons.append(f"{source} | {title} (rel={rel:.2f}, q={q:.2f})")
        return reasons

    def _build_stock_signal_reasons(self, row: dict[str, Any]) -> list[str]:
        label = row.get("signal_label")
        reasons = [
            f"评分={float(row.get('stock_score') or 0):.1f}",
            f"短线规则命中={int(row.get('short_rules_hit') or 0)}/{self.config.strategy.signals.short_term.need_rules_hit}",
            f"中线规则命中={int(row.get('long_rules_hit') or 0)}/{self.config.strategy.signals.long_term.need_rules_hit}",
        ]

        if label == SignalLabel.SHORT_BUY.value:
            reasons.append("趋势与量能结构满足短线买点条件")
        elif label == SignalLabel.LONG_BUY.value:
            reasons.append("趋势+估值+基本面满足中长线条件")
        elif label == SignalLabel.REDUCE.value:
            reasons.append("强度下降，建议控制仓位")
        elif label == SignalLabel.SELL.value:
            reasons.append("分数低且风险占优，触发卖点")
        else:
            reasons.append("分数处于观察区间，等待确认")
        return reasons[:3]
