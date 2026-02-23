from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import httpx

from app.config import AppConfig

LOGGER = logging.getLogger(__name__)
SECTOR_PROXY_PREFIX = "SECTOR_IDX::"
MARKET_TZ_MAP: dict[str, str] = {
    "A": "Asia/Shanghai",
    "HK": "Asia/Hong_Kong",
    "US": "America/New_York",
}
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
HKEX_TITLE_SEARCH_URL = "https://www1.hkexnews.hk/search/titleSearchServlet.do"
SEC_EDGAR_ATOM_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&count=120&output=atom"


class MarketDataProvider:
    def __init__(self, config: AppConfig):
        self.cfg = config
        self._tushare = self._init_tushare()
        self._longport_ctx = self._init_longport()

    def latest_trade_date(self, market: str, as_of: date) -> date:
        dt = self._latest_trade_date_tushare(market, as_of)
        if dt is not None:
            return dt

        dt = self._latest_trade_date_longport(market, as_of)
        if dt is not None:
            return dt

        raise RuntimeError(f"failed to resolve latest trade date with real data providers market={market}")

    def market_timezone(self, market: str) -> str:
        return MARKET_TZ_MAP.get(market, self.cfg.app.timezone)

    def market_local_date(self, market: str) -> date:
        tz_name = self.market_timezone(market)
        try:
            tz = ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            LOGGER.warning("zoneinfo not found tz=%s fallback=UTC", tz_name)
            tz = timezone.utc
        return datetime.now(tz).date()

    def resolve_refresh_trade_date(self, market: str, reference_date: date | None = None) -> dict[str, Any]:
        ref_date = reference_date or self.market_local_date(market)
        latest_on_ref = self.latest_trade_date(market, ref_date)
        is_reference_trade_day = latest_on_ref == ref_date

        if is_reference_trade_day:
            effective = self.latest_trade_date(market, ref_date - timedelta(days=1))
            used_previous_trade_day = True
        else:
            effective = latest_on_ref
            used_previous_trade_day = False

        return {
            "market": market,
            "reference_date": ref_date,
            "effective_trade_date": effective,
            "is_reference_trade_day": is_reference_trade_day,
            "used_previous_trade_day": used_previous_trade_day,
            "market_timezone": self.market_timezone(market),
            "market_local_date": self.market_local_date(market),
        }

    def fetch_sector_universe(self, market: str, max_symbols_per_sector: int) -> list[dict[str, str]]:
        rows = self._fetch_sector_universe_tushare(market, max_symbols_per_sector)
        if not rows:
            LOGGER.warning("empty sector universe from real data source market=%s", market)
        return rows

    def fetch_sector_candidates(self, market: str) -> list[dict[str, str]]:
        if market == "A":
            catalog = self._load_a_sector_catalog()
            if not catalog:
                LOGGER.warning("A-share sector candidate catalog is empty from csv.universe_files.a")
                return []
            return [
                {
                    "market": market,
                    "sector_id": item["sector_id"],
                    "sector_name": item["sector_name"],
                    "source": "csv.universe_files.a",
                }
                for item in catalog
            ]

        if self._tushare is None:
            return []
        try:
            sec_df = self._tushare.ths_index(exchange=market)
        except Exception as exc:
            LOGGER.warning("ths_index fetch failed market=%s err=%s", market, exc)
            return []
        if sec_df is None or sec_df.empty:
            return []

        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for _, row in sec_df.iterrows():
            sector_id = str(first_of(row, ["ts_code", "index_code", "code"]) or "")
            sector_name = str(first_of(row, ["name", "sector_name", "index_name"]) or sector_id)
            if not sector_id or sector_id in seen:
                continue
            seen.add(sector_id)
            rows.append(
                {
                    "market": market,
                    "sector_id": sector_id,
                    "sector_name": sector_name,
                    "source": "ths_index",
                }
            )
        return rows

    def fetch_symbol_history(self, market: str, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        if symbol.startswith(SECTOR_PROXY_PREFIX):
            sector_id = symbol.replace(SECTOR_PROXY_PREFIX, "", 1)
            return self._fetch_sector_proxy_price_history(market, sector_id, symbol, start, end)
        if market in {"HK", "US"}:
            return self._fetch_symbol_history_longport(market, symbol, start, end)

        rows = self._fetch_symbol_history_tushare(market, symbol, start, end)
        return rows

    def fetch_sector_index_history(
        self,
        market: str,
        sector_id: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        rows = self._fetch_sector_index_history_tushare(market, sector_id, start, end)
        return rows

    def fetch_fundamental_latest(self, market: str, symbol: str, as_of: date) -> dict[str, Any] | None:
        if market != "A":
            return None
        return self._fetch_fundamental_tushare(symbol, as_of)

    def fetch_news_candidates(
        self,
        market: str,
        trade_date: date,
        lookback_days: int,
        sectors: list[str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        tasks: list[tuple[str, Any]] = [("rss", lambda: self._fetch_news_rss(market, trade_date, lookback_days))]
        if self.cfg.news_sources.enable_exchange_scrapers:
            tasks.append(
                ("exchange", lambda: self._fetch_exchange_announcements(market, trade_date, lookback_days, sectors))
            )

        with ThreadPoolExecutor(max_workers=min(2, len(tasks)), thread_name_prefix=f"news-{market}") as pool:
            fut_map = {pool.submit(fn): name for name, fn in tasks}
            for fut in as_completed(fut_map):
                source_name = fut_map[fut]
                try:
                    rows.extend(fut.result() or [])
                except Exception as exc:
                    LOGGER.warning("%s news crawl failed market=%s err=%s", source_name, market, exc)
        return dedupe_news_rows(rows)

    def _init_tushare(self):
        try:
            import tushare as ts

            return ts.pro_api(self.cfg.credentials.tushare.token)
        except Exception as exc:
            LOGGER.warning("tushare init failed err=%s", exc)
            return None

    def _init_longport(self):
        try:
            from longport import openapi

            cfg = openapi.Config(
                self.cfg.credentials.longport.app_key,
                self.cfg.credentials.longport.app_secret,
                self.cfg.credentials.longport.access_token,
                enable_print_quote_packages=False,
            )
            return openapi.QuoteContext(cfg)
        except Exception as exc:
            LOGGER.warning("longport init failed err=%s", exc)
            return None

    def _latest_trade_date_tushare(self, market: str, as_of: date) -> date | None:
        if self._tushare is None:
            return None
        start = (as_of - timedelta(days=30)).strftime("%Y%m%d")
        end = as_of.strftime("%Y%m%d")
        try:
            if market == "A":
                df = self._tushare.trade_cal(exchange="", start_date=start, end_date=end)
            elif market == "HK":
                df = self._tushare.hk_tradecal(start_date=start, end_date=end)
            else:
                df = self._tushare.us_tradecal(start_date=start, end_date=end)
            if df is None or df.empty:
                return None
            col_open = "is_open" if "is_open" in df.columns else "is_trading"
            open_df = df[df[col_open] == 1]
            if open_df.empty:
                return None
            cal_col = "cal_date" if "cal_date" in open_df.columns else "trade_date"
            d = str(open_df[cal_col].max())
            return parse_date_str(d)
        except Exception as exc:
            LOGGER.warning("trade cal fetch failed market=%s err=%s", market, exc)
            return None

    def _latest_trade_date_longport(self, market: str, as_of: date) -> date | None:
        if self._longport_ctx is None:
            return None
        if market not in {"HK", "US"}:
            return None
        try:
            from longport import openapi

            mkt = openapi.Market.HK if market == "HK" else openapi.Market.US
            days = self._longport_ctx.trading_days(mkt, as_of - timedelta(days=30), as_of)
            trade_days = list(getattr(days, "trading_days", []) or [])
            if not trade_days:
                return None
            return max(trade_days)
        except Exception as exc:
            LOGGER.warning("longport trading_days failed market=%s err=%s", market, exc)
            return None

    def _fetch_sector_universe_tushare(self, market: str, max_symbols_per_sector: int) -> list[dict[str, str]]:
        if self._tushare is None:
            return []

        out: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        sector_catalog: list[dict[str, str]] = []
        try:
            if market == "A":
                sector_catalog = self._load_a_sector_catalog()
                if not sector_catalog:
                    LOGGER.warning("A-share sector universe csv is empty, skip refreshing market=A")
                    return []
            else:
                sec_df = self._tushare.ths_index(exchange=market)
                if sec_df is None or sec_df.empty:
                    return []
                sec_df = sec_df.copy()
                if "count" in sec_df.columns:
                    sec_df["count"] = pd.to_numeric(sec_df["count"], errors="coerce").fillna(0)
                    sec_df = sec_df.sort_values("count", ascending=False)
                for _, row in sec_df.iterrows():
                    sector_id = str(first_of(row, ["ts_code", "index_code", "code"]) or "")
                    sector_name = str(first_of(row, ["name", "sector_name", "index_name"]) or sector_id)
                    if not sector_id:
                        continue
                    sector_catalog.append({"sector_id": sector_id, "sector_name": sector_name})

            max_valid_sectors = int(self.cfg.refresh.max_sectors)
            if market in {"HK", "US"}:
                max_valid_sectors = 0
            valid_sector_count = 0
            for row in sector_catalog:
                sector_id = str(row.get("sector_id") or "")
                sector_name = str(row.get("sector_name") or sector_id)
                if not sector_id:
                    continue
                try:
                    mem_df = self._tushare.ths_member(ts_code=sector_id)
                except Exception as exc:
                    LOGGER.debug("ths_member failed sector_id=%s market=%s err=%s", sector_id, market, exc)
                    mem_df = pd.DataFrame()

                if mem_df is None:
                    mem_df = pd.DataFrame()

                sector_rows: list[dict[str, str]] = []
                if not mem_df.empty:
                    for _, m in mem_df.iterrows():
                        raw_symbol = str(first_of(m, ["con_code", "ts_code", "code"]) or "")
                        symbol = normalize_member_symbol(market, raw_symbol)
                        if not symbol:
                            continue
                        key = (sector_id, symbol)
                        if key in seen:
                            continue
                        seen.add(key)
                        symbol_name = str(first_of(m, ["con_name", "name", "stock_name"]) or symbol)
                        sector_rows.append(
                            {
                                "market": market,
                                "sector_id": sector_id,
                                "sector_name": sector_name,
                                "symbol": symbol,
                                "symbol_name": symbol_name,
                            }
                        )
                        if max_symbols_per_sector > 0 and len(sector_rows) >= max_symbols_per_sector:
                            break

                # HK/US must keep full ths_index sectors in analysis universe.
                # If member mapping is unavailable, fall back to sector index proxy symbol.
                if not sector_rows and market in {"HK", "US"}:
                    proxy_symbol = f"{SECTOR_PROXY_PREFIX}{sector_id}"
                    key = (sector_id, proxy_symbol)
                    if key not in seen:
                        seen.add(key)
                        sector_rows.append(
                            {
                                "market": market,
                                "sector_id": sector_id,
                                "sector_name": sector_name,
                                "symbol": proxy_symbol,
                                "symbol_name": f"{sector_name}(指数代理)",
                            }
                        )

                if not sector_rows:
                    continue

                out.extend(sector_rows)
                valid_sector_count += 1
                if max_valid_sectors > 0 and valid_sector_count >= max_valid_sectors:
                    break
        except Exception as exc:
            LOGGER.warning("ths_index/ths_member failed market=%s err=%s", market, exc)
            return []

        return out

    def _load_a_sector_catalog(self) -> list[dict[str, str]]:
        csv_path_raw = (self.cfg.market.universe_files.a or "").strip()
        if not csv_path_raw:
            return []
        csv_path = Path(csv_path_raw).expanduser()
        if not csv_path.is_absolute():
            csv_path = Path.cwd() / csv_path
        if not csv_path.exists():
            LOGGER.warning("A-share sector whitelist file not found path=%s", csv_path)
            return []
        try:
            df = pd.read_csv(csv_path)
            if "sector_id" not in df.columns:
                LOGGER.warning("A-share sector whitelist missing sector_id column path=%s", csv_path)
                return []
            if "market" in df.columns:
                df = df[df["market"].astype(str).str.upper() == "A"]
            if "sector_name" not in df.columns:
                df["sector_name"] = df["sector_id"]
            out: list[dict[str, str]] = []
            seen: set[str] = set()
            for _, row in df.iterrows():
                sector_id = str(row.get("sector_id") or "").strip()
                if not sector_id or sector_id in seen:
                    continue
                seen.add(sector_id)
                sector_name = str(row.get("sector_name") or sector_id).strip() or sector_id
                out.append({"sector_id": sector_id, "sector_name": sector_name})
            if not out:
                LOGGER.warning("A-share sector whitelist is empty path=%s", csv_path)
                return []
            return out
        except Exception as exc:
            LOGGER.warning("failed to read A-share sector whitelist path=%s err=%s", csv_path, exc)
            return []

    def _fetch_sector_proxy_price_history(
        self,
        market: str,
        sector_id: str,
        proxy_symbol: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        rows = self._fetch_sector_index_history_tushare(market, sector_id, start, end)
        if not rows:
            return []
        out: list[dict[str, Any]] = []
        for row in rows:
            close = float(row["index_close"])
            out.append(
                {
                    "market": market,
                    "symbol": proxy_symbol,
                    "trade_date": row["trade_date"],
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": float("nan"),
                    "amount": float("nan"),
                    "turnover_rate": float("nan"),
                    "pe_ttm": float("nan"),
                    "pb": float("nan"),
                    "total_market_value": float("nan"),
                    "source": "tushare.ths_daily_proxy",
                }
            )
        return out

    def _fetch_symbol_history_tushare(self, market: str, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        if self._tushare is None:
            return []
        if market != "A":
            return []

        start_s = start.strftime("%Y%m%d")
        end_s = end.strftime("%Y%m%d")
        try:
            ts_symbol = to_tushare_symbol(market, symbol)
            if not ts_symbol:
                return []

            df = self._tushare.daily(ts_code=ts_symbol, start_date=start_s, end_date=end_s)
            if df is None or df.empty:
                return []

            try:
                basic = self._tushare.daily_basic(
                    ts_code=ts_symbol,
                    start_date=start_s,
                    end_date=end_s,
                    fields="ts_code,trade_date,turnover_rate,pe_ttm,pb,total_mv",
                )
                if basic is not None and not basic.empty:
                    on_cols = [c for c in ["ts_code", "trade_date"] if c in df.columns and c in basic.columns]
                    if on_cols:
                        df = df.merge(basic, on=on_cols, how="left")
            except Exception as exc:
                LOGGER.debug("daily_basic fetch skipped symbol=%s err=%s", ts_symbol, exc)

            df = normalize_price_df(df)
            if df.empty:
                return []

            rows: list[dict[str, Any]] = []
            for _, r in df.iterrows():
                rows.append(
                    {
                        "market": market,
                        "symbol": symbol,
                        "trade_date": r["trade_date"].isoformat(),
                        "open": to_float(r.get("open")),
                        "high": to_float(r.get("high")),
                        "low": to_float(r.get("low")),
                        "close": to_float(r.get("close")),
                        "volume": to_float(r.get("volume")),
                        "amount": to_float(r.get("amount")),
                        "turnover_rate": to_float(r.get("turnover_rate")),
                        "pe_ttm": to_float(r.get("pe_ttm")),
                        "pb": to_float(r.get("pb")),
                        "total_market_value": to_float(r.get("total_market_value")),
                        "source": "tushare",
                    }
                )
            return rows
        except Exception as exc:
            LOGGER.warning(
                "history fetch failed market=%s symbol=%s start=%s end=%s err=%s",
                market,
                symbol,
                start,
                end,
                exc,
            )
            return []

    def _fetch_sector_index_history_tushare(
        self,
        market: str,
        sector_id: str,
        start: date,
        end: date,
    ) -> list[dict[str, Any]]:
        if self._tushare is None:
            return []
        if not sector_id:
            return []
        try:
            df = self._tushare.ths_daily(
                ts_code=sector_id,
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
            )
            if df is None or df.empty:
                return []
            if "trade_date" not in df.columns or "close" not in df.columns:
                return []
            x = df.copy()
            x["trade_date"] = x["trade_date"].apply(parse_date_str)
            x["close"] = pd.to_numeric(x["close"], errors="coerce")
            x = x.dropna(subset=["trade_date", "close"]).sort_values("trade_date")
            out: list[dict[str, Any]] = []
            for _, row in x.iterrows():
                out.append(
                    {
                        "market": market,
                        "sector_id": sector_id,
                        "trade_date": row["trade_date"].isoformat(),
                        "index_close": float(row["close"]),
                        "source": "tushare.ths_daily",
                    }
                )
            return out
        except Exception as exc:
            LOGGER.debug("ths_daily fetch failed market=%s sector_id=%s err=%s", market, sector_id, exc)
            return []

    def _fetch_symbol_history_longport(self, market: str, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        if self._longport_ctx is None:
            return []
        if market not in {"HK", "US"}:
            return []

        lp_symbol = to_longport_symbol(symbol)
        if not lp_symbol:
            return []

        try:
            from longport import openapi

            rows_raw: list[Any] = []
            count = max(90, min(1600, int((end - start).days * 2.0) + 60))
            end_dt = datetime.now(timezone.utc).replace(tzinfo=None)
            for forward in (False, True):
                try:
                    rows_raw = self._longport_ctx.history_candlesticks_by_offset(
                        lp_symbol,
                        openapi.Period.Day,
                        openapi.AdjustType.NoAdjust,
                        forward,
                        count,
                        end_dt,
                    )
                except Exception:
                    rows_raw = []
                if rows_raw:
                    break

            if not rows_raw:
                return []

            rows: list[dict[str, Any]] = []
            for bar in rows_raw:
                ts = getattr(bar, "timestamp", None)
                if ts is None:
                    continue
                trade_date = ts.date() if isinstance(ts, datetime) else parse_date_str(str(ts))
                if trade_date < start or trade_date > end:
                    continue

                close = to_float(getattr(bar, "close", None))
                volume = to_float(getattr(bar, "volume", None))
                turnover = to_float(getattr(bar, "turnover", None))
                amount = turnover
                if np.isnan(amount) and (not np.isnan(volume)) and (not np.isnan(close)):
                    amount = volume * close

                rows.append(
                    {
                        "market": market,
                        "symbol": symbol,
                        "trade_date": trade_date.isoformat(),
                        "open": to_float(getattr(bar, "open", None)),
                        "high": to_float(getattr(bar, "high", None)),
                        "low": to_float(getattr(bar, "low", None)),
                        "close": close,
                        "volume": volume,
                        "amount": amount,
                        "turnover_rate": float("nan"),
                        "pe_ttm": float("nan"),
                        "pb": float("nan"),
                        "total_market_value": float("nan"),
                        "source": "longport",
                    }
                )

            if not rows:
                return []

            rows.sort(key=lambda x: x["trade_date"])
            return self._enrich_latest_with_longport_indexes(lp_symbol, rows)
        except Exception as exc:
            LOGGER.warning(
                "longport history fetch failed market=%s symbol=%s lp_symbol=%s start=%s end=%s err=%s",
                market,
                symbol,
                lp_symbol,
                start,
                end,
                exc,
            )
            return []

    def _fetch_fundamental_tushare(self, symbol: str, as_of: date) -> dict[str, Any] | None:
        if self._tushare is None:
            return None
        end_s = as_of.strftime("%Y%m%d")
        start_s = (as_of - timedelta(days=550)).strftime("%Y%m%d")
        try:
            ts_symbol = to_tushare_symbol("A", symbol)
            if not ts_symbol:
                return None
            df = self._tushare.fina_indicator(ts_code=ts_symbol, start_date=start_s, end_date=end_s)
            if df is None or df.empty:
                return None
            row = df.sort_values("end_date", ascending=False).iloc[0]
            trade_date = parse_date_str(str(first_of(row, ["end_date", "ann_date", "trade_date", end_s])))
            return {
                "market": "A",
                "symbol": symbol,
                "trade_date": trade_date.isoformat(),
                "roe": to_float(first_of(row, ["roe", "roe_dt"])),
                "revenue_yoy": to_float(first_of(row, ["tr_yoy", "revenue_yoy"])),
                "netprofit_yoy": to_float(first_of(row, ["netprofit_yoy", "or_last_year"])),
                "grossprofit_margin": to_float(first_of(row, ["grossprofit_margin", "gross_margin"])),
                "debt_to_assets": to_float(first_of(row, ["debt_to_assets", "debt_to_eqt"])),
            }
        except Exception as exc:
            LOGGER.warning("fina_indicator fetch failed symbol=%s err=%s", symbol, exc)
            return None

    def _enrich_latest_with_longport_indexes(self, lp_symbol: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._longport_ctx is None or not rows:
            return rows
        try:
            from longport import openapi

            indexes = self._longport_ctx.calc_indexes(
                [lp_symbol],
                [
                    openapi.CalcIndex.TurnoverRate,
                    openapi.CalcIndex.PeTtmRatio,
                    openapi.CalcIndex.PbRatio,
                    openapi.CalcIndex.TotalMarketValue,
                ],
            )
            if not indexes:
                return rows

            idx = indexes[0]
            latest = rows[-1]
            latest["turnover_rate"] = fallback_num(getattr(idx, "turnover_rate", None), latest.get("turnover_rate"))
            latest["pe_ttm"] = fallback_num(getattr(idx, "pe_ttm_ratio", None), latest.get("pe_ttm"))
            latest["pb"] = fallback_num(getattr(idx, "pb_ratio", None), latest.get("pb"))
            latest["total_market_value"] = fallback_num(
                getattr(idx, "total_market_value", None), latest.get("total_market_value")
            )
            latest["source"] = "longport+calc_indexes"
            return rows
        except Exception as exc:
            LOGGER.debug("longport calc_indexes failed symbol=%s err=%s", lp_symbol, exc)
            return rows

    def _fetch_news_rss(self, market: str, trade_date: date, lookback_days: int) -> list[dict[str, Any]]:
        feeds = self.cfg.news_sources.rss_feeds
        if not feeds:
            return []
        try:
            import feedparser
        except Exception:
            return []

        min_dt = datetime.combine(trade_date - timedelta(days=lookback_days), datetime.min.time())
        max_items = int(self.cfg.news_sources.max_items_per_source)

        def fetch_one_feed(feed_url: str) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            with self._news_http_client() as client:
                try:
                    resp = client.get(feed_url)
                    resp.raise_for_status()
                    parsed = feedparser.parse(resp.content)
                except Exception as exc:
                    LOGGER.debug("rss fetch failed url=%s err=%s", feed_url, exc)
                    return out

            for e in parsed.entries[:max_items]:
                title = str(getattr(e, "title", "") or "")
                summary = str(getattr(e, "summary", "") or "")
                link = str(getattr(e, "link", "") or "")
                pub = getattr(e, "published", None) or getattr(e, "updated", None)
                dt = parse_datetime_any(pub)
                if dt is None:
                    dt = datetime.combine(trade_date, datetime.min.time())
                if dt < min_dt:
                    continue
                news_id = hashlib.sha256(f"{feed_url}|{title}|{link}|{dt.isoformat()}".encode("utf-8")).hexdigest()[:20]
                out.append(
                    {
                        "news_id": news_id,
                        "market": market,
                        "source": infer_source(feed_url, link),
                        "source_type": infer_source_type(feed_url, link),
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "published_at": dt.isoformat(),
                        "raw_payload": {"feed": feed_url},
                    }
                )
            return out

        all_rows: list[dict[str, Any]] = []
        worker_count = min(4, max(1, len(feeds)))
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix=f"rss-{market}") as pool:
            fut_map = {pool.submit(fetch_one_feed, feed_url): feed_url for feed_url in feeds}
            for fut in as_completed(fut_map):
                all_rows.extend(fut.result() or [])
        return all_rows

    def _fetch_exchange_announcements(
        self,
        market: str,
        trade_date: date,
        lookback_days: int,
        sectors: list[str],
    ) -> list[dict[str, Any]]:
        _ = sectors
        if market == "A":
            return self._fetch_news_cninfo(trade_date, lookback_days)
        if market == "HK":
            return self._fetch_news_hkex(trade_date, lookback_days)
        if market == "US":
            return self._fetch_news_sec_edgar(trade_date, lookback_days)
        return []

    def _fetch_news_cninfo(self, trade_date: date, lookback_days: int) -> list[dict[str, Any]]:
        min_dt = datetime.combine(trade_date - timedelta(days=lookback_days), datetime.min.time())
        start = (trade_date - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        end = trade_date.strftime("%Y-%m-%d")
        max_items = int(self.cfg.news_sources.max_items_per_source)
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
            "X-Requested-With": "XMLHttpRequest",
        }

        def fetch_column(column: str) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            form = {
                "pageNum": "1",
                "pageSize": str(max_items),
                "column": column,
                "tabName": "fulltext",
                "plate": "",
                "stock": "",
                "searchkey": "",
                "secid": "",
                "category": "",
                "trade": "",
                "seDate": f"{start}~{end}",
                "sortName": "",
                "sortType": "",
                "isHLtitle": "true",
            }
            with self._news_http_client(headers=headers) as client:
                try:
                    resp = client.post(CNINFO_QUERY_URL, data=form)
                    resp.raise_for_status()
                    payload = resp.json()
                except Exception as exc:
                    LOGGER.debug("cninfo crawl failed column=%s err=%s", column, exc)
                    return rows

            announcements = payload.get("announcements") or []
            for item in announcements[:max_items]:
                title_raw = str(item.get("announcementTitle") or "").strip()
                sec_code = str(item.get("secCode") or "").strip()
                sec_name = str(item.get("secName") or "").strip()
                if not title_raw:
                    continue
                dt = parse_cninfo_datetime(item.get("announcementTime"), trade_date)
                if dt < min_dt:
                    continue

                title_prefix = " ".join(p for p in [sec_code, sec_name] if p)
                title = f"{title_prefix} | {title_raw}" if title_prefix else title_raw
                summary = str(item.get("announcementTypeName") or item.get("announcementType") or "").strip()

                link = str(item.get("adjunctUrl") or "").strip()
                if link and not link.startswith("http"):
                    link = f"http://static.cninfo.com.cn/{link.lstrip('/')}"

                row_id = str(item.get("announcementId") or item.get("id") or "")
                news_id = hashlib.sha256(
                    f"cninfo|{row_id}|{sec_code}|{title_raw}|{link}|{dt.isoformat()}".encode("utf-8")
                ).hexdigest()[:20]
                rows.append(
                    {
                        "news_id": news_id,
                        "market": "A",
                        "source": "CNInfo",
                        "source_type": "exchange",
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "published_at": dt.isoformat(),
                        "raw_payload": {"column": column, "sec_code": sec_code, "sec_name": sec_name},
                    }
                )
            return rows

        all_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="cninfo") as pool:
            fut_map = {pool.submit(fetch_column, col): col for col in ("sse", "szse")}
            for fut in as_completed(fut_map):
                all_rows.extend(fut.result() or [])
        return all_rows

    def _fetch_news_hkex(self, trade_date: date, lookback_days: int) -> list[dict[str, Any]]:
        min_dt = datetime.combine(trade_date - timedelta(days=lookback_days), datetime.min.time())
        max_items = int(self.cfg.news_sources.max_items_per_source)
        params = {
            "sortDir": "1",
            "sortByOptions": "DateTime",
            "category": "0",
            "market": "SEHK",
            "stockId": "",
            "documentType": "-2",
            "fromDate": (trade_date - timedelta(days=lookback_days)).strftime("%Y-%m-%d"),
            "toDate": trade_date.strftime("%Y-%m-%d"),
            "title": "",
            "searchType": "1",
            "t1code": "",
            "t2Gcode": "",
            "t2code": "",
            "rowRange": str(max_items),
            "lang": "E",
        }
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www1.hkexnews.hk/search/titlesearch.xhtml?lang=en",
        }
        rows: list[dict[str, Any]] = []
        with self._news_http_client(headers=headers) as client:
            try:
                resp = client.get(HKEX_TITLE_SEARCH_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                LOGGER.debug("hkex crawl failed err=%s", exc)
                return []

        result_raw = payload.get("result") or "[]"
        try:
            results = json.loads(result_raw) if isinstance(result_raw, str) else result_raw
        except Exception:
            results = []

        for item in (results or [])[:max_items]:
            title_raw = str(item.get("TITLE") or "").strip()
            if not title_raw:
                continue
            stock_code = str(item.get("STOCK_CODE") or "").strip()
            stock_name = str(item.get("STOCK_NAME") or "").strip()
            dt = parse_hkex_datetime(item.get("DATE_TIME"), trade_date)
            if dt < min_dt:
                continue

            title_prefix = " ".join(p for p in [stock_code, stock_name] if p)
            title = f"{title_prefix} | {title_raw}" if title_prefix else title_raw
            summary = str(item.get("SHORT_TEXT") or "").strip()

            link = str(item.get("FILE_LINK") or "").strip()
            if link and not link.startswith("http"):
                link = f"https://www1.hkexnews.hk/{link.lstrip('/')}"

            row_id = str(item.get("NEWS_ID") or "")
            news_id = hashlib.sha256(
                f"hkex|{row_id}|{stock_code}|{title_raw}|{link}|{dt.isoformat()}".encode("utf-8")
            ).hexdigest()[:20]
            rows.append(
                {
                    "news_id": news_id,
                    "market": "HK",
                    "source": "HKEXnews",
                    "source_type": "exchange",
                    "title": title,
                    "summary": summary,
                    "url": link,
                    "published_at": dt.isoformat(),
                    "raw_payload": {"stock_code": stock_code, "stock_name": stock_name},
                }
            )
        return rows

    def _fetch_news_sec_edgar(self, trade_date: date, lookback_days: int) -> list[dict[str, Any]]:
        min_dt = datetime.combine(trade_date - timedelta(days=lookback_days), datetime.min.time())
        max_items = int(self.cfg.news_sources.max_items_per_source)
        headers = {
            "User-Agent": self.cfg.news_sources.sec_user_agent,
            "Accept": "application/atom+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        try:
            import feedparser
        except Exception:
            return []

        rows: list[dict[str, Any]] = []
        with self._news_http_client(headers=headers) as client:
            try:
                resp = client.get(SEC_EDGAR_ATOM_URL)
                resp.raise_for_status()
                parsed = feedparser.parse(resp.content)
            except Exception as exc:
                LOGGER.debug("sec edgar crawl failed err=%s", exc)
                return []

        for e in parsed.entries[:max_items]:
            title = str(getattr(e, "title", "") or "").strip()
            summary = str(getattr(e, "summary", "") or "").strip()
            link = str(getattr(e, "link", "") or "").strip()
            pub = getattr(e, "published", None) or getattr(e, "updated", None)
            dt = parse_datetime_any(pub)
            if dt is None:
                dt = datetime.combine(trade_date, datetime.min.time())
            if dt < min_dt:
                continue
            news_id = hashlib.sha256(f"sec|{title}|{link}|{dt.isoformat()}".encode("utf-8")).hexdigest()[:20]
            rows.append(
                {
                    "news_id": news_id,
                    "market": "US",
                    "source": "SEC EDGAR",
                    "source_type": "regulatory",
                    "title": title,
                    "summary": summary,
                    "url": link,
                    "published_at": dt.isoformat(),
                    "raw_payload": {"feed": SEC_EDGAR_ATOM_URL},
                }
            )
        return rows

    def _news_http_client(self, headers: dict[str, str] | None = None) -> httpx.Client:
        timeout = float(self.cfg.news_sources.request_timeout_sec)
        default_headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
        }
        if headers:
            default_headers.update(headers)
        return httpx.Client(timeout=timeout, follow_redirects=True, headers=default_headers)


def parse_date_str(value: str) -> date:
    s = str(value).strip()
    if not s:
        return date.today()
    if len(s) == 8 and s.isdigit():
        return datetime.strptime(s, "%Y%m%d").date()
    if "-" in s:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    return date.today()


def parse_datetime_any(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    fmts = [
        "%a, %d %b %Y %H:%M:%S %z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]
    for fmt in fmts:
        try:
            parsed = datetime.strptime(text[: len(fmt)], fmt)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        except Exception:
            pass
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except Exception:
        return None


def parse_cninfo_datetime(value: Any, fallback_date: date) -> datetime:
    if value is None:
        return datetime.combine(fallback_date, datetime.min.time())
    try:
        x = int(value)
        if x > 10_000_000_000:
            x = int(x / 1000)
        return datetime.fromtimestamp(x)
    except Exception:
        pass
    dt = parse_datetime_any(value)
    if dt is not None:
        return dt
    return datetime.combine(fallback_date, datetime.min.time())


def parse_hkex_datetime(value: Any, fallback_date: date) -> datetime:
    text = str(value or "").strip()
    if not text:
        return datetime.combine(fallback_date, datetime.min.time())
    for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except Exception:
            continue
    dt = parse_datetime_any(text)
    if dt is not None:
        return dt
    return datetime.combine(fallback_date, datetime.min.time())


def dedupe_news_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        market = str(row.get("market") or "")
        source = str(row.get("source") or "")
        title = str(row.get("title") or "")
        url = str(row.get("url") or "")
        published_at = str(row.get("published_at") or "")
        key = hashlib.sha256(f"{market}|{source}|{title}|{url}|{published_at}".encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    out.sort(key=lambda x: str(x.get("published_at") or ""), reverse=True)
    return out


def normalize_price_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()

    col_map = {
        "vol": "volume",
        "amount": "amount",
        "trade_date": "trade_date",
        "total_mv": "total_market_value",
    }
    for k, v in col_map.items():
        if k in x.columns and v not in x.columns:
            x[v] = x[k]

    for c in ["open", "high", "low", "close", "volume", "amount", "turnover_rate", "pe_ttm", "pb", "total_market_value"]:
        if c not in x.columns:
            x[c] = np.nan

    if "trade_date" not in x.columns:
        return pd.DataFrame()
    x["trade_date"] = x["trade_date"].apply(parse_date_str)
    x = x.sort_values("trade_date")
    x = x[["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "pe_ttm", "pb", "total_market_value"]]
    return x


def first_of(row: Any, names: list[str]) -> Any:
    for n in names:
        if n in row and pd.notna(row[n]):
            return row[n]
    return None


def to_float(v: Any) -> float:
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def fallback_num(primary: Any, secondary: Any) -> float:
    p = to_float(primary)
    if not np.isnan(p):
        return p
    s = to_float(secondary)
    if not np.isnan(s):
        return s
    return float("nan")


def infer_source(feed_url: str, link: str) -> str:
    target = (link or feed_url or "").lower()
    if "hkex" in target:
        return "HKEXnews"
    if "sec.gov" in target:
        return "SEC EDGAR"
    if "cninfo" in target:
        return "CNInfo"

    domain = urlparse(link or feed_url or "").netloc.lower()
    if "reuters" in domain:
        return "Reuters"
    if "bloomberg" in domain:
        return "Bloomberg"
    if "cnbc" in domain:
        return "CNBC"
    if "wsj" in domain:
        return "WSJ"
    if "ft.com" in domain:
        return "FT"
    if domain:
        return domain
    return "RSS"


def infer_source_type(feed_url: str, link: str) -> str:
    target = (link or feed_url or "").lower()
    if "hkex" in target or "cninfo" in target:
        return "exchange"
    if "sec.gov" in target:
        return "regulatory"
    return "rss"


def normalize_member_symbol(market: str, raw_symbol: str) -> str | None:
    symbol = (raw_symbol or "").strip().upper()
    if not symbol:
        return None

    if market == "A":
        if "." in symbol:
            code, exch = symbol.rsplit(".", 1)
            if exch in {"SH", "SZ", "BJ"} and code:
                return f"{code}.{exch}"
            return None
        if symbol.isdigit() and len(symbol) == 6:
            exch = "SH" if symbol.startswith(("6", "9")) else "SZ"
            return f"{symbol}.{exch}"
        return None

    if market == "HK":
        code = symbol.rsplit(".", 1)[0] if "." in symbol else symbol
        try:
            code = str(int(code))
        except Exception:
            code = code.lstrip("0") or code
        return f"{code}.HK" if code else None

    if market == "US":
        code = symbol.rsplit(".", 1)[0] if "." in symbol else symbol
        code = code.replace("/", ".")
        if not code:
            return None
        return f"{code}.US"

    return None


def to_tushare_symbol(market: str, symbol: str) -> str | None:
    if market == "A":
        normalized = normalize_member_symbol(market, symbol)
        return normalized
    return symbol


def to_longport_symbol(symbol: str) -> str | None:
    clean = (symbol or "").strip().upper()
    if not clean or "." not in clean:
        return None

    code, exch = clean.rsplit(".", 1)
    if exch == "HK":
        try:
            code = str(int(code))
        except Exception:
            code = code.lstrip("0") or code
        return f"{code}.HK" if code else None

    if exch == "US":
        return f"{code}.US" if code else None

    if exch in {"SH", "SZ"}:
        return f"{code}.{exch}" if code else None

    if exch in {"N", "O", "A", "AMEX", "NYSE", "NASDAQ", "ARCA"}:
        return f"{code}.US" if code else None

    return None
