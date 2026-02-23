from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
from typing import Any

import pandas as pd

from app.db import Database, utc_now_str


@dataclass
class RefreshLog:
    run_id: str
    started_at: str
    as_of_date: str | None
    markets: str
    status: str
    message: str


class Repository:
    def __init__(self, db: Database):
        self.db = db

    def start_refresh_log(self, run_id: str, as_of_date: str | None, markets: list[str]) -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO refresh_job_log(run_id, started_at, as_of_date, markets, status, message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, utc_now_str(), as_of_date, ",".join(markets), "running", ""),
            )
            return int(cur.lastrowid)

    def purge_legacy_synthetic_data(self) -> dict[str, int]:
        with self.db.connect() as conn:
            before = conn.execute(
                "SELECT COUNT(*) AS c FROM price_daily WHERE source='synthetic'"
            ).fetchone()
            deleted_price = int(before["c"] if before and before["c"] is not None else 0)
            conn.execute("DELETE FROM price_daily WHERE source='synthetic'")
            deleted_news = 0
            try:
                deleted_news = conn.execute(
                    "DELETE FROM news_item WHERE json_extract(raw_payload, '$.offline') = 1"
                ).rowcount
            except Exception:
                deleted_news = 0
        return {
            "price_rows_deleted": deleted_price,
            "news_rows_deleted": int(deleted_news if deleted_news is not None else 0),
        }

    def prune_scores_after_trade_date(self, market: str, trade_date: date) -> dict[str, int]:
        cutoff = trade_date.isoformat()
        deleted: dict[str, int] = {}
        with self.db.connect() as conn:
            for table in ["sector_score_daily", "stock_score_daily", "sector_news_daily"]:
                cnt_row = conn.execute(
                    f"SELECT COUNT(*) AS c FROM {table} WHERE market=? AND trade_date>?",
                    (market, cutoff),
                ).fetchone()
                cnt = int(cnt_row["c"] if cnt_row and cnt_row["c"] is not None else 0)
                if cnt > 0:
                    conn.execute(
                        f"DELETE FROM {table} WHERE market=? AND trade_date>?",
                        (market, cutoff),
                    )
                deleted[table] = cnt
        return deleted

    def finish_refresh_log(self, log_id: int, status: str, message: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE refresh_job_log
                SET finished_at=?, status=?, message=?
                WHERE id=?
                """,
                (utc_now_str(), status, message, log_id),
            )

    def upsert_sector_map(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = utc_now_str()
        with self.db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO sector_map(market, sector_id, sector_name, symbol, symbol_name, updated_at)
                VALUES (:market, :sector_id, :sector_name, :symbol, :symbol_name, :updated_at)
                ON CONFLICT(market, sector_id, symbol)
                DO UPDATE SET
                  sector_name=excluded.sector_name,
                  symbol_name=excluded.symbol_name,
                  updated_at=excluded.updated_at
                """,
                [{**r, "updated_at": now} for r in rows],
            )

    def replace_sector_universe_catalog(self, market: str, rows: list[dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM sector_universe_catalog WHERE market=?", (market,))
            if not rows:
                return
            now = utc_now_str()
            payload = []
            for row in rows:
                payload.append(
                    {
                        "market": market,
                        "sector_id": str(row["sector_id"]),
                        "sector_name": str(row["sector_name"]),
                        "source": str(row.get("source") or "strategy_universe"),
                        "updated_at": now,
                    }
                )
            conn.executemany(
                """
                INSERT INTO sector_universe_catalog(market,sector_id,sector_name,source,updated_at)
                VALUES (:market,:sector_id,:sector_name,:source,:updated_at)
                """,
                payload,
            )

    def get_sector_map(self, market: str) -> pd.DataFrame:
        with self.db.connect() as conn:
            df = pd.read_sql_query(
                "SELECT market, sector_id, sector_name, symbol, symbol_name FROM sector_map WHERE market=?",
                conn,
                params=(market,),
            )
        return df

    def get_sector_universe_catalog_ids(self, market: str) -> set[str]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT sector_id FROM sector_universe_catalog WHERE market=?",
                (market,),
            ).fetchall()
        return {str(r["sector_id"]) for r in rows}

    def get_sector_score_ids_for_date(self, market: str, trade_date: date) -> set[str]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT sector_id FROM sector_score_daily WHERE market=? AND trade_date=?",
                (market, trade_date.isoformat()),
            ).fetchall()
        return {str(r["sector_id"]) for r in rows}

    def latest_price_date(self, market: str, symbol: str) -> date | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT MAX(trade_date) as d FROM price_daily WHERE market=? AND symbol=?",
                (market, symbol),
            ).fetchone()
        if row is None or row["d"] is None:
            return None
        return date.fromisoformat(row["d"])

    def latest_price_dates(self, market: str, symbols: list[str]) -> dict[str, date]:
        if not symbols:
            return {}
        placeholders = ",".join(["?"] * len(symbols))
        params: list[Any] = [market, *symbols]
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT symbol, MAX(trade_date) AS d
                FROM price_daily
                WHERE market=? AND symbol IN ({placeholders})
                GROUP BY symbol
                """,
                params,
            ).fetchall()
        out: dict[str, date] = {}
        for row in rows:
            d = row["d"]
            if d:
                out[str(row["symbol"])] = date.fromisoformat(str(d))
        return out

    def upsert_price_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = utc_now_str()
        payload = [{**r, "updated_at": now} for r in rows]
        with self.db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO price_daily(
                  market,symbol,trade_date,open,high,low,close,volume,amount,
                  turnover_rate,pe_ttm,pb,total_market_value,source,updated_at
                )
                VALUES (
                  :market,:symbol,:trade_date,:open,:high,:low,:close,:volume,:amount,
                  :turnover_rate,:pe_ttm,:pb,:total_market_value,:source,:updated_at
                )
                ON CONFLICT(market, symbol, trade_date)
                DO UPDATE SET
                  open=excluded.open,
                  high=excluded.high,
                  low=excluded.low,
                  close=excluded.close,
                  volume=excluded.volume,
                  amount=excluded.amount,
                  turnover_rate=excluded.turnover_rate,
                  pe_ttm=excluded.pe_ttm,
                  pb=excluded.pb,
                  total_market_value=excluded.total_market_value,
                  source=excluded.source,
                  updated_at=excluded.updated_at
                """,
                payload,
            )

    def load_price_history(
        self,
        market: str,
        symbols: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame()
        placeholders = ",".join(["?"] * len(symbols))
        params: list[Any] = [market, *symbols, start_date.isoformat(), end_date.isoformat()]
        query = (
            "SELECT market,symbol,trade_date,open,high,low,close,volume,amount,turnover_rate,pe_ttm,pb,total_market_value "
            "FROM price_daily "
            f"WHERE market=? AND symbol IN ({placeholders}) AND trade_date>=? AND trade_date<=? "
            "ORDER BY symbol, trade_date"
        )
        with self.db.connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
        return df

    def upsert_fundamental_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = utc_now_str()
        with self.db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO fundamental_daily(
                  market,symbol,trade_date,roe,revenue_yoy,netprofit_yoy,grossprofit_margin,debt_to_assets,updated_at
                )
                VALUES (
                  :market,:symbol,:trade_date,:roe,:revenue_yoy,:netprofit_yoy,:grossprofit_margin,:debt_to_assets,:updated_at
                )
                ON CONFLICT(market, symbol, trade_date)
                DO UPDATE SET
                  roe=excluded.roe,
                  revenue_yoy=excluded.revenue_yoy,
                  netprofit_yoy=excluded.netprofit_yoy,
                  grossprofit_margin=excluded.grossprofit_margin,
                  debt_to_assets=excluded.debt_to_assets,
                  updated_at=excluded.updated_at
                """,
                [{**r, "updated_at": now} for r in rows],
            )

    def load_latest_fundamental(self, market: str, symbols: list[str], as_of_date: date) -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame()
        placeholders = ",".join(["?"] * len(symbols))
        params = [market, *symbols, as_of_date.isoformat()]
        query = (
            "SELECT f1.market, f1.symbol, f1.trade_date, f1.roe, f1.revenue_yoy, f1.netprofit_yoy, "
            "f1.grossprofit_margin, f1.debt_to_assets "
            "FROM fundamental_daily f1 "
            "JOIN ("
            "  SELECT market, symbol, MAX(trade_date) AS max_trade_date "
            "  FROM fundamental_daily "
            f"  WHERE market=? AND symbol IN ({placeholders}) AND trade_date<=? "
            "  GROUP BY market, symbol"
            ") f2 "
            "ON f1.market=f2.market AND f1.symbol=f2.symbol AND f1.trade_date=f2.max_trade_date"
        )
        with self.db.connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
        return df

    def replace_sector_scores(self, market: str, trade_date: date, rows: list[dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "DELETE FROM sector_score_daily WHERE market=? AND trade_date=?",
                (market, trade_date.isoformat()),
            )
            if not rows:
                return
            now = utc_now_str()
            conn.executemany(
                """
                INSERT INTO sector_score_daily(
                  market,trade_date,sector_id,sector_name,rank,short_rank,long_rank,sector_score,short_term_score,long_term_score,
                  heat_score,strength_score,entry_score,composite_score,short_tag,long_tag,hot_score,
                  p_trend,p_rot,p_turb,pen_crowd,pen_gate,pen_mom,strength_rank,composite_rank,
                  f1,f2,f3,f4,f5,f6,rumor_penalty,updated_at
                ) VALUES (
                  :market,:trade_date,:sector_id,:sector_name,:rank,:short_rank,:long_rank,:sector_score,:short_term_score,:long_term_score,
                  :heat_score,:strength_score,:entry_score,:composite_score,:short_tag,:long_tag,:hot_score,
                  :p_trend,:p_rot,:p_turb,:pen_crowd,:pen_gate,:pen_mom,:strength_rank,:composite_rank,
                  :f1,:f2,:f3,:f4,:f5,:f6,:rumor_penalty,:updated_at
                )
                """,
                [{**r, "updated_at": now, "market": market, "trade_date": trade_date.isoformat()} for r in rows],
            )

    def replace_stock_scores(self, market: str, trade_date: date, rows: list[dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "DELETE FROM stock_score_daily WHERE market=? AND trade_date=?",
                (market, trade_date.isoformat()),
            )
            if not rows:
                return
            now = utc_now_str()
            conn.executemany(
                """
                INSERT INTO stock_score_daily(
                  market,trade_date,sector_id,symbol,symbol_name,rank,stock_score,signal_label,
                  s1,s2,s3,s4,s5,t1,t2,t3,t4,t5,short_rules_hit,long_rules_hit,updated_at
                ) VALUES (
                  :market,:trade_date,:sector_id,:symbol,:symbol_name,:rank,:stock_score,:signal_label,
                  :s1,:s2,:s3,:s4,:s5,:t1,:t2,:t3,:t4,:t5,:short_rules_hit,:long_rules_hit,:updated_at
                )
                """,
                [{**r, "updated_at": now, "market": market, "trade_date": trade_date.isoformat()} for r in rows],
            )

    def upsert_news_items(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = utc_now_str()
        with self.db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_item(
                  news_id,market,source,source_type,title,summary,url,published_at,
                  sentiment,event_alpha,src_weight,novelty,decay,raw_payload,created_at
                ) VALUES (
                  :news_id,:market,:source,:source_type,:title,:summary,:url,:published_at,
                  :sentiment,:event_alpha,:src_weight,:novelty,:decay,:raw_payload,:created_at
                )
                ON CONFLICT(news_id)
                DO UPDATE SET
                  market=excluded.market,
                  source=excluded.source,
                  source_type=excluded.source_type,
                  title=excluded.title,
                  summary=excluded.summary,
                  url=excluded.url,
                  published_at=excluded.published_at,
                  sentiment=excluded.sentiment,
                  event_alpha=excluded.event_alpha,
                  src_weight=excluded.src_weight,
                  novelty=excluded.novelty,
                  decay=excluded.decay,
                  raw_payload=excluded.raw_payload,
                  created_at=excluded.created_at
                """,
                [{**r, "created_at": now, "raw_payload": json.dumps(r.get("raw_payload") or {}, ensure_ascii=False)} for r in rows],
            )

    def replace_sector_news(self, market: str, trade_date: date, rows: list[dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "DELETE FROM sector_news_daily WHERE market=? AND trade_date=?",
                (market, trade_date.isoformat()),
            )
            if not rows:
                return
            now = utc_now_str()
            conn.executemany(
                """
                INSERT INTO sector_news_daily(
                  market,trade_date,sector_id,news_id,relevance_score,quality_score,impact,
                  sentiment_label,why_related,rank,created_at
                ) VALUES (
                  :market,:trade_date,:sector_id,:news_id,:relevance_score,:quality_score,:impact,
                  :sentiment_label,:why_related,:rank,:created_at
                )
                """,
                [{**r, "market": market, "trade_date": trade_date.isoformat(), "created_at": now} for r in rows],
            )

    def get_latest_trade_date(self, market: str, query_date: date) -> date | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT MAX(trade_date) AS d FROM sector_score_daily WHERE market=? AND trade_date<=?",
                (market, query_date.isoformat()),
            ).fetchone()
        if row is None or row["d"] is None:
            return None
        return date.fromisoformat(row["d"])

    def has_strategy_snapshot(self, market: str, trade_date: date) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM sector_score_daily WHERE market=? AND trade_date=?",
                (market, trade_date.isoformat()),
            ).fetchone()
        return bool(row and int(row["c"] or 0) > 0)

    def get_top_sectors(self, market: str, trade_date: date, limit: int) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT market,trade_date,sector_id,sector_name,rank,short_rank,long_rank,sector_score,short_term_score,long_term_score,
                       heat_score,strength_score,entry_score,composite_score,short_tag,long_tag,hot_score,
                       p_trend,p_rot,p_turb,pen_crowd,pen_gate,pen_mom,strength_rank,composite_rank,
                       f1,f2,f3,f4,f5,f6,rumor_penalty
                FROM sector_score_daily
                WHERE market=? AND trade_date=?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (market, trade_date.isoformat(), limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sector_score_trends(
        self,
        market: str,
        sector_ids: list[str],
        end_trade_date: date,
        lookback_days: int,
    ) -> dict[str, list[dict[str, Any]]]:
        if not sector_ids:
            return {}
        start_trade_date = end_trade_date - timedelta(days=max(lookback_days, 1) - 1)
        placeholders = ",".join(["?"] * len(sector_ids))
        params: list[Any] = [market, start_trade_date.isoformat(), end_trade_date.isoformat(), *sector_ids]
        query = (
            "SELECT sector_id, sector_name, trade_date, sector_score, short_term_score, long_term_score "
            "FROM sector_score_daily "
            f"WHERE market=? AND trade_date>=? AND trade_date<=? AND sector_id IN ({placeholders}) "
            "ORDER BY trade_date ASC"
        )
        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sector_ids}
        for row in rows:
            sid = str(row["sector_id"])
            out.setdefault(sid, []).append(dict(row))
        return out

    def get_sector_price_trends(
        self,
        market: str,
        sector_ids: list[str],
        end_trade_date: date,
        lookback_days: int,
    ) -> dict[str, list[dict[str, Any]]]:
        if not sector_ids:
            return {}
        trading_lookback = max(lookback_days, 1)
        # Fetch a wider calendar range to retain enough trading-day points.
        start_trade_date = end_trade_date - timedelta(days=max(trading_lookback * 2, trading_lookback))
        placeholders = ",".join(["?"] * len(sector_ids))
        params: list[Any] = [market, start_trade_date.isoformat(), end_trade_date.isoformat(), *sector_ids]
        query = (
            "SELECT sm.sector_id, pd.trade_date, AVG(pd.close) AS index_close "
            "FROM sector_map sm "
            "JOIN price_daily pd ON sm.market=pd.market AND sm.symbol=pd.symbol "
            f"WHERE sm.market=? AND pd.trade_date>=? AND pd.trade_date<=? AND sm.sector_id IN ({placeholders}) "
            "AND pd.close IS NOT NULL "
            "GROUP BY sm.sector_id, pd.trade_date "
            "ORDER BY pd.trade_date ASC"
        )
        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()

        out: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sector_ids}
        for row in rows:
            sid = str(row["sector_id"])
            out.setdefault(sid, []).append(
                {
                    "sector_id": sid,
                    "trade_date": str(row["trade_date"]),
                    "index_close": float(row["index_close"]),
                }
            )
        for sid in list(out.keys()):
            out[sid] = out[sid][-trading_lookback:]
        return out

    def get_stock_price_trends(
        self,
        market: str,
        symbols: list[str],
        end_trade_date: date,
        lookback_days: int,
    ) -> dict[str, list[dict[str, Any]]]:
        if not symbols:
            return {}
        trading_lookback = max(lookback_days, 1)
        start_trade_date = end_trade_date - timedelta(days=max(trading_lookback * 2, trading_lookback))
        placeholders = ",".join(["?"] * len(symbols))
        params: list[Any] = [market, start_trade_date.isoformat(), end_trade_date.isoformat(), *symbols]
        query = (
            "SELECT symbol, trade_date, close "
            "FROM price_daily "
            f"WHERE market=? AND trade_date>=? AND trade_date<=? AND symbol IN ({placeholders}) "
            "AND close IS NOT NULL "
            "ORDER BY trade_date ASC"
        )
        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()

        out: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in symbols}
        for row in rows:
            symbol = str(row["symbol"])
            out.setdefault(symbol, []).append(
                {
                    "symbol": symbol,
                    "trade_date": str(row["trade_date"]),
                    "close": float(row["close"]),
                }
            )
        for symbol in list(out.keys()):
            out[symbol] = out[symbol][-trading_lookback:]
        return out

    def get_top_stocks(self, market: str, trade_date: date, sector_id: str, limit: int) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT market,trade_date,sector_id,symbol,symbol_name,rank,stock_score,signal_label,
                       s1,s2,s3,s4,s5,t1,t2,t3,t4,t5,short_rules_hit,long_rules_hit
                FROM stock_score_daily
                WHERE market=? AND trade_date=? AND sector_id=?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (market, trade_date.isoformat(), sector_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sector_news(self, market: str, trade_date: date, sector_id: str, limit: int) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT sn.market,sn.trade_date,sn.sector_id,sn.news_id,sn.relevance_score,sn.quality_score,
                       sn.impact,sn.sentiment_label,sn.why_related,sn.rank,
                       n.source,n.source_type,n.title,n.summary,n.url,n.published_at
                FROM sector_news_daily sn
                JOIN news_item n ON sn.news_id=n.news_id
                WHERE sn.market=? AND sn.trade_date=? AND sn.sector_id=?
                ORDER BY sn.rank ASC
                LIMIT ?
                """,
                (market, trade_date.isoformat(), sector_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_markets_snapshot(self, query_date: date, per_market_limit: int) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for market in ["A", "HK", "US"]:
            td = self.get_latest_trade_date(market, query_date)
            if td is None:
                out[market] = []
                continue
            out[market] = self.get_top_sectors(market, td, per_market_limit)
        return out
