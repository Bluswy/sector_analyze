from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3
from pathlib import Path


DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS price_daily (
      market TEXT NOT NULL,
      symbol TEXT NOT NULL,
      trade_date TEXT NOT NULL,
      open REAL,
      high REAL,
      low REAL,
      close REAL,
      volume REAL,
      amount REAL,
      turnover_rate REAL,
      pe_ttm REAL,
      pb REAL,
      total_market_value REAL,
      source TEXT,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, symbol, trade_date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sector_map (
      market TEXT NOT NULL,
      sector_id TEXT NOT NULL,
      sector_name TEXT NOT NULL,
      symbol TEXT NOT NULL,
      symbol_name TEXT,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, sector_id, symbol)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fundamental_daily (
      market TEXT NOT NULL,
      symbol TEXT NOT NULL,
      trade_date TEXT NOT NULL,
      roe REAL,
      revenue_yoy REAL,
      netprofit_yoy REAL,
      grossprofit_margin REAL,
      debt_to_assets REAL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, symbol, trade_date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sector_score_daily (
      market TEXT NOT NULL,
      trade_date TEXT NOT NULL,
      sector_id TEXT NOT NULL,
      sector_name TEXT NOT NULL,
      rank INTEGER NOT NULL,
      short_rank INTEGER NOT NULL DEFAULT 0,
      long_rank INTEGER NOT NULL DEFAULT 0,
      sector_score REAL NOT NULL,
      short_term_score REAL NOT NULL DEFAULT 0,
      long_term_score REAL NOT NULL DEFAULT 0,
      heat_score REAL NOT NULL,
      strength_score REAL NOT NULL DEFAULT 0,
      entry_score REAL NOT NULL DEFAULT 0,
      composite_score REAL NOT NULL DEFAULT 0,
      short_tag TEXT NOT NULL DEFAULT '可持有',
      long_tag TEXT NOT NULL DEFAULT '可持有',
      hot_score REAL NOT NULL DEFAULT 0,
      p_trend REAL NOT NULL DEFAULT 0,
      p_rot REAL NOT NULL DEFAULT 0,
      p_turb REAL NOT NULL DEFAULT 0,
      pen_crowd REAL NOT NULL DEFAULT 1,
      pen_gate REAL NOT NULL DEFAULT 1,
      pen_mom REAL NOT NULL DEFAULT 1,
      strength_rank INTEGER NOT NULL DEFAULT 0,
      composite_rank INTEGER NOT NULL DEFAULT 0,
      f1 REAL NOT NULL,
      f2 REAL NOT NULL,
      f3 REAL NOT NULL,
      f4 REAL NOT NULL,
      f5 REAL NOT NULL,
      f6 REAL NOT NULL,
      rumor_penalty REAL NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, trade_date, sector_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stock_score_daily (
      market TEXT NOT NULL,
      trade_date TEXT NOT NULL,
      sector_id TEXT NOT NULL,
      symbol TEXT NOT NULL,
      symbol_name TEXT,
      rank INTEGER NOT NULL,
      stock_score REAL NOT NULL,
      signal_label TEXT NOT NULL,
      s1 REAL NOT NULL,
      s2 REAL NOT NULL,
      s3 REAL NOT NULL,
      s4 REAL NOT NULL,
      s5 REAL NOT NULL,
      t1 REAL NOT NULL,
      t2 REAL NOT NULL,
      t3 REAL NOT NULL,
      t4 REAL NOT NULL,
      t5 REAL NOT NULL,
      short_rules_hit INTEGER NOT NULL,
      long_rules_hit INTEGER NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, trade_date, sector_id, symbol)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS news_item (
      news_id TEXT PRIMARY KEY,
      market TEXT NOT NULL,
      source TEXT NOT NULL,
      source_type TEXT NOT NULL,
      title TEXT NOT NULL,
      summary TEXT,
      url TEXT,
      published_at TEXT NOT NULL,
      sentiment REAL NOT NULL,
      event_alpha REAL NOT NULL,
      src_weight REAL NOT NULL,
      novelty REAL NOT NULL,
      decay REAL NOT NULL,
      raw_payload TEXT,
      created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sector_news_daily (
      market TEXT NOT NULL,
      trade_date TEXT NOT NULL,
      sector_id TEXT NOT NULL,
      news_id TEXT NOT NULL,
      relevance_score REAL NOT NULL,
      quality_score REAL NOT NULL,
      impact REAL NOT NULL,
      sentiment_label TEXT NOT NULL,
      why_related TEXT NOT NULL,
      rank INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      PRIMARY KEY (market, trade_date, sector_id, news_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS refresh_job_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL,
      started_at TEXT NOT NULL,
      finished_at TEXT,
      as_of_date TEXT,
      markets TEXT,
      status TEXT NOT NULL,
      message TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sector_universe_catalog (
      market TEXT NOT NULL,
      sector_id TEXT NOT NULL,
      sector_name TEXT NOT NULL,
      source TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (market, sector_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_price_daily_mkt_date ON price_daily(market, trade_date)",
    "CREATE INDEX IF NOT EXISTS idx_sector_score_mkt_date ON sector_score_daily(market, trade_date)",
    "CREATE INDEX IF NOT EXISTS idx_stock_score_mkt_date ON stock_score_daily(market, trade_date)",
    "CREATE INDEX IF NOT EXISTS idx_sector_news_mkt_date ON sector_news_daily(market, trade_date)",
    "CREATE INDEX IF NOT EXISTS idx_sector_universe_catalog_mkt ON sector_universe_catalog(market)",
]

COLUMN_MIGRATIONS: dict[str, dict[str, str]] = {
    "sector_score_daily": {
        "short_rank": "INTEGER NOT NULL DEFAULT 0",
        "long_rank": "INTEGER NOT NULL DEFAULT 0",
        "short_term_score": "REAL NOT NULL DEFAULT 0",
        "long_term_score": "REAL NOT NULL DEFAULT 0",
        "strength_score": "REAL NOT NULL DEFAULT 0",
        "entry_score": "REAL NOT NULL DEFAULT 0",
        "composite_score": "REAL NOT NULL DEFAULT 0",
        "short_tag": "TEXT NOT NULL DEFAULT '可持有'",
        "long_tag": "TEXT NOT NULL DEFAULT '可持有'",
        "hot_score": "REAL NOT NULL DEFAULT 0",
        "p_trend": "REAL NOT NULL DEFAULT 0",
        "p_rot": "REAL NOT NULL DEFAULT 0",
        "p_turb": "REAL NOT NULL DEFAULT 0",
        "pen_crowd": "REAL NOT NULL DEFAULT 1",
        "pen_gate": "REAL NOT NULL DEFAULT 1",
        "pen_mom": "REAL NOT NULL DEFAULT 1",
        "strength_rank": "INTEGER NOT NULL DEFAULT 0",
        "composite_rank": "INTEGER NOT NULL DEFAULT 0",
    },
}

SECTOR_SCORE_REDUNDANT_COLUMNS = {
    "action",
    "target_weight",
    "is_trade_tag",
    "exit_signal",
    "exit_signal_count",
    "trend_state",
    "short_term_trend_state",
    "long_term_trend_state",
}

SECTOR_SCORE_COLUMNS_V2 = [
    "market",
    "trade_date",
    "sector_id",
    "sector_name",
    "rank",
    "short_rank",
    "long_rank",
    "sector_score",
    "short_term_score",
    "long_term_score",
    "heat_score",
    "strength_score",
    "entry_score",
    "composite_score",
    "short_tag",
    "long_tag",
    "hot_score",
    "p_trend",
    "p_rot",
    "p_turb",
    "pen_crowd",
    "pen_gate",
    "pen_mom",
    "strength_rank",
    "composite_rank",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "rumor_penalty",
    "updated_at",
]

SECTOR_SCORE_DDL_V2 = """
CREATE TABLE sector_score_daily (
  market TEXT NOT NULL,
  trade_date TEXT NOT NULL,
  sector_id TEXT NOT NULL,
  sector_name TEXT NOT NULL,
  rank INTEGER NOT NULL,
  short_rank INTEGER NOT NULL DEFAULT 0,
  long_rank INTEGER NOT NULL DEFAULT 0,
  sector_score REAL NOT NULL,
  short_term_score REAL NOT NULL DEFAULT 0,
  long_term_score REAL NOT NULL DEFAULT 0,
  heat_score REAL NOT NULL,
  strength_score REAL NOT NULL DEFAULT 0,
  entry_score REAL NOT NULL DEFAULT 0,
  composite_score REAL NOT NULL DEFAULT 0,
  short_tag TEXT NOT NULL DEFAULT '可持有',
  long_tag TEXT NOT NULL DEFAULT '可持有',
  hot_score REAL NOT NULL DEFAULT 0,
  p_trend REAL NOT NULL DEFAULT 0,
  p_rot REAL NOT NULL DEFAULT 0,
  p_turb REAL NOT NULL DEFAULT 0,
  pen_crowd REAL NOT NULL DEFAULT 1,
  pen_gate REAL NOT NULL DEFAULT 1,
  pen_mom REAL NOT NULL DEFAULT 1,
  strength_rank INTEGER NOT NULL DEFAULT 0,
  composite_rank INTEGER NOT NULL DEFAULT 0,
  f1 REAL NOT NULL,
  f2 REAL NOT NULL,
  f3 REAL NOT NULL,
  f4 REAL NOT NULL,
  f5 REAL NOT NULL,
  f6 REAL NOT NULL,
  rumor_penalty REAL NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (market, trade_date, sector_id)
)
"""


class Database:
    def __init__(self, sqlite_path: str):
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connect() as conn:
            for ddl in DDL_STATEMENTS:
                conn.execute(ddl)
            self._apply_column_migrations(conn)

    def _apply_column_migrations(self, conn: sqlite3.Connection) -> None:
        for table, columns in COLUMN_MIGRATIONS.items():
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if exists is None:
                continue

            existing_cols = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in columns.items():
                if col_name in existing_cols:
                    continue
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
        self._cleanup_sector_score_schema(conn)

    def _cleanup_sector_score_schema(self, conn: sqlite3.Connection) -> None:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sector_score_daily'",
        ).fetchone()
        if exists is None:
            return

        cols = [str(row["name"]) for row in conn.execute("PRAGMA table_info(sector_score_daily)").fetchall()]
        if not (set(cols) & SECTOR_SCORE_REDUNDANT_COLUMNS):
            return

        conn.execute("ALTER TABLE sector_score_daily RENAME TO sector_score_daily_legacy")
        conn.execute(SECTOR_SCORE_DDL_V2)
        common_cols = [col for col in SECTOR_SCORE_COLUMNS_V2 if col in cols]
        col_csv = ",".join(common_cols)
        conn.execute(
            f"INSERT INTO sector_score_daily ({col_csv}) SELECT {col_csv} FROM sector_score_daily_legacy"
        )
        conn.execute("DROP TABLE sector_score_daily_legacy")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sector_score_mkt_date ON sector_score_daily(market, trade_date)")



def utc_now_str() -> str:
    return datetime.now(timezone.utc).isoformat()
