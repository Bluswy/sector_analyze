from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Market(str, Enum):
    A = "A"
    HK = "HK"
    US = "US"


class SourceType(str, Enum):
    EXCHANGE = "exchange"
    REGULATORY = "regulatory"
    RSS = "rss"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class SignalLabel(str, Enum):
    SHORT_BUY = "短线买点"
    LONG_BUY = "中长线买点"
    WATCH = "观察"
    REDUCE = "减仓"
    SELL = "卖点"


class SectorFactorBreakdown(StrictModel):
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float


class StockFactorBreakdown(StrictModel):
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float


class SectorNewsItem(StrictModel):
    news_id: str
    market: Market
    sector_id: str
    title: str
    summary: str
    source: str
    source_type: SourceType
    published_at: str
    url: str
    relevance_score: float = Field(ge=0, le=1)
    quality_score: float = Field(ge=0, le=1)
    sentiment: Sentiment
    why_related: str
    related_tickers: list[str]


class StockItem(StrictModel):
    market: Market
    trade_date: str
    sector_id: str
    symbol: str
    name: str
    stock_score: float
    signal_label: SignalLabel
    score_breakdown: StockFactorBreakdown
    return_1w: float | None = None
    return_1m: float | None = None
    trend_points: list["StockTrendPoint"] = Field(default_factory=list)
    signal_reasons: list[str] = Field(default_factory=list)


class SectorItem(StrictModel):
    market: Market
    trade_date: str
    sector_id: str
    sector_name: str
    rank: int
    sector_score: float
    factor_breakdown: SectorFactorBreakdown
    heat_score: float
    short_term_score: float
    long_term_score: float
    strength_score: float = 0.0
    entry_score: float = 0.0
    composite_score: float = 0.0
    short_tag: str = "可持有"
    long_tag: str = "可持有"
    hot_score: float = 0.0
    p_trend: float = 0.0
    p_rot: float = 0.0
    p_turb: float = 0.0
    pen_crowd: float = 1.0
    pen_gate: float = 1.0
    pen_mom: float = 1.0
    strength_rank: int = 0
    composite_rank: int = 0
    return_1w: float | None = None
    return_1m: float | None = None
    short_term_rank: int
    long_term_rank: int
    selection_reasons: list[str] = Field(default_factory=list)
    news_reasons: list[str] = Field(default_factory=list)
    sector_news: list[SectorNewsItem] = Field(default_factory=list)


class MarketSnapshot(StrictModel):
    market: Market
    effective_trade_date: str
    top_sectors: list[SectorItem]


class SnapshotResponse(StrictModel):
    as_of_date: str
    markets: list[MarketSnapshot]


class SectorTopResponse(StrictModel):
    market: Market
    effective_trade_date: str
    sectors: list[SectorItem]


class SectorTrendPoint(StrictModel):
    trade_date: str
    index_close: float
    change_pct_from_start: float


class TopSectorTrendItem(StrictModel):
    sector_id: str
    sector_name: str
    rank: int
    return_1w: float | None = None
    return_1m: float | None = None
    trend_points: list[SectorTrendPoint]


class StockTrendPoint(StrictModel):
    trade_date: str
    close: float
    change_pct_from_start: float


class TopSectorTrendResponse(StrictModel):
    market: Market
    effective_trade_date: str
    lookback_days: int
    sectors: list[TopSectorTrendItem]


class StockTopResponse(StrictModel):
    market: Market
    effective_trade_date: str
    sector_id: str
    stocks: list[StockItem]


class SectorNewsResponse(StrictModel):
    market: Market
    effective_trade_date: str
    sector_id: str
    news: list[SectorNewsItem]


class ConfigVersionResponse(StrictModel):
    loaded_at: str
    config_hash: str
    auth_mode: str
    hk_us_fundamental_mode: str
    limits: dict[str, int]
    notes: list[str]


class ErrorResponse(StrictModel):
    detail: str


class RefreshJobStartResponse(StrictModel):
    job_id: str
    status: str
    query_date: str
    markets: list[str]
    created_at: str


class RefreshJobStatusResponse(StrictModel):
    job_id: str
    status: str
    query_date: str
    markets: list[str]
    created_at: str
    updated_at: str
    result: dict | None = None
    error: str | None = None
