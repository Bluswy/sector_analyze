from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

LOGGER = logging.getLogger(__name__)
EPSILON = 1e-6
_PLACEHOLDER_TOKENS = ("YOUR_", "SET_ME", "PLACEHOLDER", "CHANGEME")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_sum_to_one(values: list[float], label: str) -> None:
    total = sum(values)
    if abs(total - 1.0) > EPSILON:
        raise ValueError(f"{label} weights must sum to 1.0, got {total}")


class AppSection(StrictModel):
    env: str = "dev"
    timezone: str = "Asia/Shanghai"
    log_level: str = "INFO"


class TushareCredentials(StrictModel):
    token: str

    @field_validator("token")
    @classmethod
    def validate_token(cls, value: str) -> str:
        if _is_placeholder(value):
            raise ValueError("tushare token must be a real secret")
        return value


class LongportCredentials(StrictModel):
    app_key: str
    app_secret: str
    access_token: str

    @field_validator("app_key", "app_secret", "access_token")
    @classmethod
    def validate_secret(cls, value: str) -> str:
        if _is_placeholder(value):
            raise ValueError("longport secrets must be real secrets")
        return value


class CredentialsSection(StrictModel):
    tushare: TushareCredentials
    longport: LongportCredentials


class DataSourceSection(StrictModel):
    use_akshare: bool = False
    price_primary: str = "tushare"
    price_secondary: str = "longport"
    hk_us_fundamental_mode: str = "neutralized"

    @model_validator(mode="after")
    def validate_flags(self) -> "DataSourceSection":
        if self.use_akshare:
            raise ValueError("AKShare is disabled by policy and must remain false")
        if self.hk_us_fundamental_mode != "neutralized":
            raise ValueError("hk_us_fundamental_mode must be 'neutralized'")
        return self


class TradeCalendarSection(StrictModel):
    a: str
    hk: str
    us: str


class LiquidityFilterSection(StrictModel):
    a_amount_p20_min: float = Field(ge=0)
    hk_turnover_20d_min: float = Field(ge=0)
    us_turnover_20d_min: float = Field(ge=0)


class MarketUniverseFiles(StrictModel):
    a: str = "data/exports/sector_lists/A_ths_index_all_for_analysis.csv"


class MarketSection(StrictModel):
    trade_calendar: TradeCalendarSection
    liquidity_filter: LiquidityFilterSection
    universe_files: MarketUniverseFiles = Field(default_factory=MarketUniverseFiles)


class TrendWeights(StrictModel):
    t1: float
    t2: float
    t3: float
    t4: float
    t5: float

    @model_validator(mode="after")
    def validate_weight_sum(self) -> "TrendWeights":
        _validate_sum_to_one([self.t1, self.t2, self.t3, self.t4, self.t5], "trend t_weights")
        return self


class TrendGate(StrictModel):
    ret20_excess_threshold: float
    penalty_if_negative: float = Field(ge=0, le=1)


class HorizonBlendWeights(StrictModel):
    short_term: float = 0.50
    long_term: float = 0.50

    @model_validator(mode="after")
    def validate_sum(self) -> "HorizonBlendWeights":
        _validate_sum_to_one([self.short_term, self.long_term], "trend score_blend")
        return self


class TrendSection(StrictModel):
    ma_windows: list[int]
    short_ma_windows: list[int] = Field(default_factory=lambda: [5, 10])
    min_history_days: int = Field(default=85, ge=30, le=500)
    slope_lookback: int = Field(gt=0)
    short_slope_lookback: int = Field(default=3, gt=0)
    align_window: int = Field(gt=0)
    adx_window: int = Field(gt=0)
    bb_window: int = Field(gt=0)
    short_bb_window: int = Field(default=10, gt=0)
    bb_change_lookback: int = Field(gt=0)
    short_bb_change_lookback: int = Field(default=10, gt=0)
    cross_lookback: int = Field(gt=0)
    short_cross_lookback: int = Field(default=5, gt=0)
    cross_decay: float = Field(gt=0, le=1)
    short_ret_excess_window: int = Field(default=5, gt=0)
    long_ret_excess_window: int = Field(default=20, gt=0)
    t_weights: TrendWeights
    score_blend: HorizonBlendWeights = Field(default_factory=HorizonBlendWeights)
    trend_gate: TrendGate

    @field_validator("ma_windows")
    @classmethod
    def validate_ma_windows(cls, value: list[int]) -> list[int]:
        if len(value) != 3:
            raise ValueError("ma_windows must contain exactly 3 values")
        if sorted(value) != value:
            raise ValueError("ma_windows must be ascending")
        return value

    @field_validator("short_ma_windows")
    @classmethod
    def validate_short_ma_windows(cls, value: list[int]) -> list[int]:
        if len(value) != 2:
            raise ValueError("short_ma_windows must contain exactly 2 values")
        if sorted(value) != value:
            raise ValueError("short_ma_windows must be ascending")
        return value


class SectorScoreWeights(StrictModel):
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float

    @model_validator(mode="after")
    def validate_weight_sum(self) -> "SectorScoreWeights":
        if self.f5 > 0:
            raise ValueError("f5 must be non-positive")
        _validate_sum_to_one(
            [self.f1, self.f2, self.f3, self.f4, self.f6, abs(self.f5)],
            "sector_score absolute",
        )
        return self


class SectorScoreSection(StrictModel):
    weights: SectorScoreWeights


class StockScoreWeights(StrictModel):
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float

    @model_validator(mode="after")
    def validate_weight_sum(self) -> "StockScoreWeights":
        if self.s5 > 0:
            raise ValueError("s5 must be non-positive")
        _validate_sum_to_one(
            [self.s1, self.s2, self.s3, self.s4, abs(self.s5)],
            "stock_score absolute",
        )
        return self


class StockScoreSection(StrictModel):
    weights: StockScoreWeights


class SectorF2Components(StrictModel):
    turnover_weight: float = 0.40
    amount_growth_weight: float = 0.40
    cap_flow_weight: float = 0.20

    @model_validator(mode="after")
    def validate_weights(self) -> "SectorF2Components":
        _validate_sum_to_one(
            [self.turnover_weight, self.amount_growth_weight, self.cap_flow_weight],
            "sector_f2_components",
        )
        return self


class SectorF3Components(StrictModel):
    up_ratio_weight: float = 0.30
    above_ma20_weight: float = 0.25
    above_ma60_weight: float = 0.25
    near_high_weight: float = 0.20

    @model_validator(mode="after")
    def validate_weights(self) -> "SectorF3Components":
        _validate_sum_to_one(
            [self.up_ratio_weight, self.above_ma20_weight, self.above_ma60_weight, self.near_high_weight],
            "sector_f3_components",
        )
        return self


class SectorF4Components(StrictModel):
    roe_weight: float = 0.30
    revenue_yoy_weight: float = 0.25
    netprofit_yoy_weight: float = 0.25
    gross_margin_weight: float = 0.20

    @model_validator(mode="after")
    def validate_weights(self) -> "SectorF4Components":
        _validate_sum_to_one(
            [self.roe_weight, self.revenue_yoy_weight, self.netprofit_yoy_weight, self.gross_margin_weight],
            "sector_f4_components",
        )
        return self


class SectorF5Components(StrictModel):
    vol20_weight: float = 0.50
    drawdown_weight: float = 0.35
    downside_skew_weight: float = 0.15

    @model_validator(mode="after")
    def validate_weights(self) -> "SectorF5Components":
        _validate_sum_to_one(
            [self.vol20_weight, self.drawdown_weight, self.downside_skew_weight],
            "sector_f5_components",
        )
        return self


class SectorFactorComponents(StrictModel):
    f2: SectorF2Components = Field(default_factory=SectorF2Components)
    f3: SectorF3Components = Field(default_factory=SectorF3Components)
    f4: SectorF4Components = Field(default_factory=SectorF4Components)
    f5: SectorF5Components = Field(default_factory=SectorF5Components)


class StockS1Components(StrictModel):
    ret5_excess_weight: float = 0.40
    ret20_excess_weight: float = 0.30
    ret60_excess_weight: float = 0.20
    alpha_accel_weight: float = 0.10

    @model_validator(mode="after")
    def validate_weights(self) -> "StockS1Components":
        _validate_sum_to_one(
            [
                self.ret5_excess_weight,
                self.ret20_excess_weight,
                self.ret60_excess_weight,
                self.alpha_accel_weight,
            ],
            "stock_s1_components",
        )
        return self


class StockS2Components(StrictModel):
    volume_ratio_weight: float = 0.40
    turnover_rate_weight: float = 0.35
    amount_trend_weight: float = 0.25

    @model_validator(mode="after")
    def validate_weights(self) -> "StockS2Components":
        _validate_sum_to_one(
            [self.volume_ratio_weight, self.turnover_rate_weight, self.amount_trend_weight],
            "stock_s2_components",
        )
        return self


class StockS3Components(StrictModel):
    revenue_yoy_weight: float = 0.30
    netprofit_yoy_weight: float = 0.30
    roe_weight: float = 0.25
    gross_margin_minus_debt_weight: float = 0.15

    @model_validator(mode="after")
    def validate_weights(self) -> "StockS3Components":
        _validate_sum_to_one(
            [
                self.revenue_yoy_weight,
                self.netprofit_yoy_weight,
                self.roe_weight,
                self.gross_margin_minus_debt_weight,
            ],
            "stock_s3_components",
        )
        return self


class StockS4Components(StrictModel):
    pe_penalty_weight: float = 0.65
    pb_penalty_weight: float = 0.35

    @model_validator(mode="after")
    def validate_weights(self) -> "StockS4Components":
        _validate_sum_to_one([self.pe_penalty_weight, self.pb_penalty_weight], "stock_s4_components")
        return self


class StockS5Components(StrictModel):
    vol20_weight: float = 0.55
    drawdown_weight: float = 0.35
    downside_skew_weight: float = 0.10

    @model_validator(mode="after")
    def validate_weights(self) -> "StockS5Components":
        _validate_sum_to_one(
            [self.vol20_weight, self.drawdown_weight, self.downside_skew_weight],
            "stock_s5_components",
        )
        return self


class StockFactorComponents(StrictModel):
    s1: StockS1Components = Field(default_factory=StockS1Components)
    s2: StockS2Components = Field(default_factory=StockS2Components)
    s3: StockS3Components = Field(default_factory=StockS3Components)
    s4: StockS4Components = Field(default_factory=StockS4Components)
    s5: StockS5Components = Field(default_factory=StockS5Components)


class TrendLabelSection(StrictModel):
    up_threshold: float = 0.15
    down_threshold: float = -0.15

    @model_validator(mode="after")
    def validate_threshold_order(self) -> "TrendLabelSection":
        if self.down_threshold >= self.up_threshold:
            raise ValueError("trend label thresholds must satisfy down_threshold < up_threshold")
        return self


class SignalShortTerm(StrictModel):
    need_rules_hit: int = Field(ge=1)
    volume_ratio_min: float = Field(gt=0)
    sector_top_pct_max: float = Field(default=0.20, gt=0, le=1)
    trend_positive_min_count: int = Field(default=2, ge=1, le=5)
    relative_strength_window_days: int = Field(default=5, ge=1, le=60)
    require_f6_positive: bool = True
    rumor_penalty_quantile_max: float = Field(default=0.50, ge=0, le=1)


class SignalLongTerm(StrictModel):
    need_rules_hit: int = Field(ge=1)
    valuation_quantile_max: float = Field(ge=0, le=1)
    sector_top_pct_max: float = Field(default=0.30, gt=0, le=1)
    trend_positive_min_count: int = Field(default=3, ge=1, le=5)
    require_price_ma_bullish: bool = True
    require_revenue_profit_positive: bool = True
    require_roe_positive: bool = True
    require_f6_positive: bool = True


class SignalLabels(StrictModel):
    short_buy_min: float
    long_buy_min: float
    watch_min: float
    reduce_min: float

    @model_validator(mode="after")
    def validate_order(self) -> "SignalLabels":
        if not (
            self.short_buy_min > self.long_buy_min > self.watch_min > self.reduce_min
        ):
            raise ValueError(
                "labels must satisfy short_buy_min > long_buy_min > watch_min > reduce_min"
            )
        return self


class SignalsSection(StrictModel):
    short_term: SignalShortTerm
    long_term: SignalLongTerm
    labels: SignalLabels


class NewsScoreWeights(StrictModel):
    impact_1d: float
    impact_3d: float
    impact_7d: float
    buzz: float
    disagreement: float
    rumor_penalty: float


class NewsSourceWeights(StrictModel):
    exchange: float = Field(ge=0, le=1)
    regulatory: float = Field(ge=0, le=1)
    rss_major: float = Field(ge=0, le=1)
    rss_other: float = Field(ge=0, le=1)


class NewsF6Section(StrictModel):
    enabled: bool = True
    lookback_days: int = Field(ge=1, le=30)
    decay_tau_hours: int = Field(ge=1, le=240)
    relevance_min: float = Field(ge=0, le=1)
    quality_min: float = Field(ge=0, le=1)
    per_sector_max_news: int = Field(ge=1, le=10)
    score_weights: NewsScoreWeights
    source_weight: NewsSourceWeights


class SectorSelectionSection(StrictModel):
    min_symbols_per_sector: int = Field(default=1, ge=1, le=20)
    trend_gate_min_count: int = Field(default=3, ge=1, le=5)
    trend_gate_fail_penalty: float = Field(default=0.75, ge=0, le=1)
    align_ratio_min_short: float = Field(default=0.55, ge=0, le=1)
    align_ratio_min_long: float = Field(default=0.60, ge=0, le=1)
    adx_min: float = Field(default=23, ge=0)
    bb_expand_min: float = 0.0
    crowding_penalty_weight: float = Field(default=0.15, ge=0, le=2)
    crowding_warn_threshold: float = Field(default=0.85, ge=0, le=1)
    crowding_hard_stop_threshold: float = Field(default=0.92, ge=0, le=1)
    crowding_hard_stop_penalty: float = Field(default=0.70, ge=0, le=1)
    entry_rank_pct: float = Field(default=0.20, gt=0, le=1)
    breadth_min: float = Field(default=0.55, ge=0, le=1)
    flow_min: float = Field(default=0.50, ge=0, le=1)

    @model_validator(mode="after")
    def validate_thresholds(self) -> "SectorSelectionSection":
        if self.crowding_warn_threshold > self.crowding_hard_stop_threshold:
            raise ValueError("crowding_warn_threshold must be <= crowding_hard_stop_threshold")
        return self


class RegimeScoreWeights(StrictModel):
    trend_strength: float = 0.35
    breadth: float = 0.25
    vol_inv: float = 0.20
    rot_inv: float = 0.20

    @model_validator(mode="after")
    def validate_sum(self) -> "RegimeScoreWeights":
        _validate_sum_to_one(
            [self.trend_strength, self.breadth, self.vol_inv, self.rot_inv],
            "regime score weights",
        )
        return self


class RegimeBlend(StrictModel):
    short_term: float
    long_term: float

    @model_validator(mode="after")
    def validate_sum(self) -> "RegimeBlend":
        _validate_sum_to_one([self.short_term, self.long_term], "regime blend")
        return self


class RegimeBlendByState(StrictModel):
    trend: RegimeBlend = Field(default_factory=lambda: RegimeBlend(short_term=0.65, long_term=0.35))
    rotation: RegimeBlend = Field(default_factory=lambda: RegimeBlend(short_term=0.50, long_term=0.50))
    turbulence: RegimeBlend = Field(default_factory=lambda: RegimeBlend(short_term=0.30, long_term=0.70))


class RegimeThresholds(StrictModel):
    trend_min: float = 0.62
    rotation_min: float = 0.42

    @model_validator(mode="after")
    def validate_order(self) -> "RegimeThresholds":
        if self.rotation_min >= self.trend_min:
            raise ValueError("regime thresholds must satisfy rotation_min < trend_min")
        return self


class RegimeSection(StrictModel):
    enabled: bool = True
    rotation_speed_cap: float = Field(default=1.0, gt=0)
    turbulence_score_penalty: float = Field(default=0.90, ge=0, le=1)
    score_delta_lookback: int = Field(default=5, ge=1, le=20)
    require_score_delta_positive: bool = True
    score_delta_penalty: float = Field(default=0.90, ge=0, le=1)
    score_weights: RegimeScoreWeights = Field(default_factory=RegimeScoreWeights)
    thresholds: RegimeThresholds = Field(default_factory=RegimeThresholds)
    blend_by_state: RegimeBlendByState = Field(default_factory=RegimeBlendByState)


class V2StrengthWeights(StrictModel):
    f1: float = 0.30
    f2: float = 0.18
    f3: float = 0.18
    f4: float = 0.20
    f6: float = 0.14
    f5: float = -0.10

    @model_validator(mode="after")
    def validate_weights(self) -> "V2StrengthWeights":
        if self.f5 > 0:
            raise ValueError("v2.strength_weights.f5 must be non-positive")
        _validate_sum_to_one(
            [self.f1, self.f2, self.f3, self.f4, self.f6],
            "v2 strength positive",
        )
        return self


class V2EntryWeights(StrictModel):
    confirm_excess_slope: float = 0.45
    confirm_f3_slope: float = 0.35
    confirm_f2_consistency: float = 0.20
    maturity_dist_high: float = 0.60
    maturity_trend_age: float = 0.40
    risk_f5: float = 0.65
    risk_crowding: float = 0.35
    maturity_penalty: float = Field(default=0.70, ge=0, le=2)

    @model_validator(mode="after")
    def validate_weights(self) -> "V2EntryWeights":
        _validate_sum_to_one(
            [self.confirm_excess_slope, self.confirm_f3_slope, self.confirm_f2_consistency],
            "v2 entry confirm",
        )
        _validate_sum_to_one(
            [self.maturity_dist_high, self.maturity_trend_age],
            "v2 entry maturity",
        )
        _validate_sum_to_one(
            [self.risk_f5, self.risk_crowding],
            "v2 entry risk",
        )
        return self


class V2SoftPenalty(StrictModel):
    crowd_center: float = Field(default=0.88, ge=0, le=1)
    crowd_sigmoid_k: float = Field(default=12.0, gt=0)
    crowd_base: float = Field(default=0.70, ge=0, le=1)
    crowd_span: float = Field(default=0.30, ge=0, le=1)
    gate_base: float = Field(default=0.85, ge=0, le=1)
    gate_span: float = Field(default=0.15, ge=0, le=1)
    mom_sigmoid_k: float = Field(default=8.0, gt=0)
    mom_base: float = Field(default=0.85, ge=0, le=1)
    mom_span: float = Field(default=0.15, ge=0, le=1)

    @model_validator(mode="after")
    def validate_sum(self) -> "V2SoftPenalty":
        _validate_sum_to_one([self.crowd_base, self.crowd_span], "v2 soft crowd")
        _validate_sum_to_one([self.gate_base, self.gate_span], "v2 soft gate")
        _validate_sum_to_one([self.mom_base, self.mom_span], "v2 soft mom")
        return self


class V2ExitSection(StrictModel):
    enabled: bool = True
    need_conditions: int = Field(default=2, ge=1, le=4)
    entry_trigger: float = -0.30
    crowding_delta_threshold: float = Field(default=0.10, ge=-1, le=1)


class V2Section(StrictModel):
    candidate_top_m: int = Field(default=15, ge=1, le=200)
    entry_top_n: int = Field(default=8, ge=1, le=200)
    entry_min: float = -0.20
    top_default_limit: int = Field(default=10, ge=1, le=20)
    composite_entry_weight: float = Field(default=0.40, ge=0, le=2)
    confirmation_coef: float = Field(default=1.20, gt=0)
    confirmation_bias: float = 0.50
    regime_sigmoid_k: float = Field(default=16.0, gt=0)
    regime_trend_center: float = 0.62
    regime_turb_center: float = 0.42
    hot_f2_weight: float = 0.55
    hot_f6_weight: float = 0.25
    hot_confirm_weight: float = 0.20
    strength_weights: V2StrengthWeights = Field(default_factory=V2StrengthWeights)
    entry_weights: V2EntryWeights = Field(default_factory=V2EntryWeights)
    soft_penalty: V2SoftPenalty = Field(default_factory=V2SoftPenalty)
    exit: V2ExitSection = Field(default_factory=V2ExitSection)

    @model_validator(mode="after")
    def validate_hot_weights(self) -> "V2Section":
        _validate_sum_to_one(
            [self.hot_f2_weight, self.hot_f6_weight, self.hot_confirm_weight],
            "v2 hot weights",
        )
        if self.entry_top_n > self.candidate_top_m:
            raise ValueError("v2.entry_top_n must be <= v2.candidate_top_m")
        return self


class StrategySection(StrictModel):
    trend: TrendSection
    sector_score: SectorScoreSection
    stock_score: StockScoreSection
    sector_factor_components: SectorFactorComponents = Field(default_factory=SectorFactorComponents)
    stock_factor_components: StockFactorComponents = Field(default_factory=StockFactorComponents)
    trend_labels: TrendLabelSection = Field(default_factory=TrendLabelSection)
    signals: SignalsSection
    news_f6: NewsF6Section
    sector_selection: SectorSelectionSection = Field(default_factory=SectorSelectionSection)
    regime: RegimeSection = Field(default_factory=RegimeSection)
    v2: V2Section = Field(default_factory=V2Section)


class ApiSection(StrictModel):
    host: str = "0.0.0.0"
    port: int = Field(ge=1, le=65535)
    base_path: str = "/api/v1"
    auth_mode: str = "internal_none"

    @model_validator(mode="after")
    def validate_auth(self) -> "ApiSection":
        if self.auth_mode != "internal_none":
            raise ValueError("auth_mode must remain 'internal_none' in this phase")
        if not self.base_path.startswith("/"):
            raise ValueError("base_path must start with '/'")
        return self


class DashboardSection(StrictModel):
    enabled: bool = True
    default_market: str = "A"
    top_sector_limit: int = Field(default=10, ge=1, le=20)
    top_stock_limit: int = Field(ge=1, le=20)
    sector_news_limit: int = Field(ge=1, le=10)

    @field_validator("default_market")
    @classmethod
    def validate_market(cls, value: str) -> str:
        if value not in {"A", "HK", "US"}:
            raise ValueError("default_market must be one of A/HK/US")
        return value


class StorageSection(StrictModel):
    sqlite_path: str = "data/sector_monitor.db"


class RefreshSection(StrictModel):
    enabled_markets: list[str] = ["A", "HK", "US"]
    lookback_days: int = Field(default=220, ge=130, le=500)
    max_sectors: int = Field(default=0, ge=0, le=2000)
    max_symbols_per_sector: int = Field(default=20, ge=5, le=100)
    parallel_workers: int = Field(default=6, ge=1, le=32)
    use_synthetic_fallback: bool = False

    @field_validator("enabled_markets")
    @classmethod
    def validate_markets(cls, value: list[str]) -> list[str]:
        allowed = {"A", "HK", "US"}
        unique = []
        for item in value:
            if item not in allowed:
                raise ValueError(f"unsupported market: {item}")
            if item not in unique:
                unique.append(item)
        if not unique:
            raise ValueError("enabled_markets must not be empty")
        return unique

    @field_validator("use_synthetic_fallback")
    @classmethod
    def validate_no_synthetic(cls, value: bool) -> bool:
        if value:
            raise ValueError("synthetic fallback is disabled; all data must come from real providers")
        return value


class NewsSourceSection(StrictModel):
    rss_feeds: list[str] = []
    enable_exchange_scrapers: bool = True
    request_timeout_sec: float = Field(default=12.0, ge=1.0, le=60.0)
    max_items_per_source: int = Field(default=120, ge=10, le=500)
    sec_user_agent: str = "sector-analyze/1.0 (contact: support@example.com)"

    @field_validator("sec_user_agent")
    @classmethod
    def validate_sec_user_agent(cls, value: str) -> str:
        clean = (value or "").strip()
        if not clean:
            raise ValueError("sec_user_agent must not be empty")
        return clean


class AppConfig(StrictModel):
    app: AppSection
    credentials: CredentialsSection
    data_source: DataSourceSection
    market: MarketSection
    strategy: StrategySection
    api: ApiSection
    dashboard: DashboardSection
    storage: StorageSection = Field(default_factory=StorageSection)
    refresh: RefreshSection = Field(default_factory=RefreshSection)
    news_sources: NewsSourceSection = Field(default_factory=NewsSourceSection)


@dataclass(frozen=True)
class LoadedConfig:
    config: AppConfig
    loaded_at: str
    config_hash: str


def get_default_config_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "config"


def load_config(config_dir: Path | None = None) -> LoadedConfig:
    dir_path = config_dir or get_default_config_dir()
    example_path = dir_path / "config.example.yaml"
    local_path = dir_path / "config.local.yaml"

    if not example_path.exists():
        raise FileNotFoundError(f"missing config template file: {example_path}")
    if not local_path.exists():
        raise FileNotFoundError(
            f"missing required local config file: {local_path}; create it from config.example.yaml"
        )

    example_data = _load_yaml(example_path)
    local_data = _load_yaml(local_path)
    merged = _deep_merge(example_data, local_data)

    try:
        cfg = AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise ValueError(f"invalid configuration: {exc}") from exc

    loaded_at = datetime.now(timezone.utc).isoformat()
    config_hash = hashlib.sha256(
        json.dumps(cfg.model_dump(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    LOGGER.info(
        "configuration loaded hash=%s env=%s fundamental_mode=%s tushare_token=%s longport_app_key=%s db=%s",
        config_hash[:12],
        cfg.app.env,
        cfg.data_source.hk_us_fundamental_mode,
        mask_secret(cfg.credentials.tushare.token),
        mask_secret(cfg.credentials.longport.app_key),
        cfg.storage.sqlite_path,
    )

    return LoadedConfig(config=cfg, loaded_at=loaded_at, config_hash=config_hash)


def mask_secret(value: str) -> str:
    if len(value) <= 4:
        return "****"
    return f"{value[:2]}***{value[-2:]}"


def _is_placeholder(value: str) -> bool:
    clean = (value or "").strip()
    if not clean:
        return True
    upper = clean.upper()
    return any(token in upper for token in _PLACEHOLDER_TOKENS)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML at {path} must define a mapping at root")
    return loaded


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
