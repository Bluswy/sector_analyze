from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from app.config import AppConfig

EPSILON = 1e-9
TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")

POSITIVE_WORDS = {
    "beat",
    "upgrade",
    "growth",
    "policy support",
    "record",
    "accelerate",
    "improve",
    "raise guidance",
    "订单",
    "增长",
    "上调",
    "突破",
    "中标",
    "增持",
    "景气",
    "超预期",
}
SECTOR_PROXY_PREFIX = "SECTOR_IDX::"
NEGATIVE_WORDS = {
    "miss",
    "downgrade",
    "lawsuit",
    "fraud",
    "delay",
    "cuts",
    "regulatory risk",
    "investigation",
    "亏损",
    "下调",
    "诉讼",
    "处罚",
    "爆雷",
    "违约",
    "减持",
    "不及预期",
}

MAJOR_RSS_HINTS = {
    "reuters",
    "bloomberg",
    "wsj",
    "ft",
    "cnbc",
    "caixin",
    "yicai",
    "cls",
    "xinhua",
}


@dataclass
class StrategyResult:
    sector_rows: list[dict[str, Any]]
    stock_rows: list[dict[str, Any]]
    news_item_rows: list[dict[str, Any]]
    sector_news_rows: list[dict[str, Any]]


class StrategyEngine:
    def __init__(self, config: AppConfig):
        self.cfg = config

    def run(
        self,
        market: str,
        trade_date: date,
        sector_map_df: pd.DataFrame,
        price_df: pd.DataFrame,
        fundamental_df: pd.DataFrame,
        news_input_rows: list[dict[str, Any]],
    ) -> StrategyResult:
        if sector_map_df.empty or price_df.empty:
            return StrategyResult([], [], [], [])

        price_df = price_df.copy()
        price_df["trade_date"] = pd.to_datetime(price_df["trade_date"]).dt.date

        symbol_name_map = {
            (row["sector_id"], row["symbol"]): row.get("symbol_name") or row["symbol"]
            for _, row in sector_map_df.iterrows()
        }
        sector_name_map = (
            sector_map_df[["sector_id", "sector_name"]]
            .drop_duplicates()
            .set_index("sector_id")["sector_name"]
            .to_dict()
        )

        metrics_by_symbol = self._compute_symbol_metrics(price_df)
        sector_feature_rows = self._compute_sector_features(
            market=market,
            trade_date=trade_date,
            sector_map_df=sector_map_df,
            price_df=price_df,
            fundamental_df=fundamental_df,
            metrics_by_symbol=metrics_by_symbol,
            sector_name_map=sector_name_map,
            news_input_rows=news_input_rows,
        )

        if not sector_feature_rows:
            return StrategyResult([], [], [], [])

        sector_df = pd.DataFrame(sector_feature_rows)

        sector_df["turnover_pct"] = rank_pct_01(sector_df["turnover_latest_raw"])
        sector_df["ret_short_pct"] = rank_pct_01(sector_df["ret_short_excess_raw"])
        sector_df["flow_pct"] = rank_pct_01(sector_df["flow_proxy_raw"])
        sector_df["breadth_pct"] = rank_pct_01(sector_df["f3_raw"])
        sector_df["score_delta_5d_pct"] = rank_pct_01(sector_df["score_delta_5d_raw"])
        sector_df["score_delta_5d_z"] = robust_zscore(sector_df["score_delta_5d_raw"])
        sector_df["crowding_raw"] = (
            0.35 * sector_df["turnover_pct"]
            + 0.30 * sector_df["ret_short_pct"]
            + 0.20 * sector_df["flow_pct"]
            + 0.15 * sector_df["breadth_pct"]
        ).clip(lower=0.0, upper=1.0)
        sector_df["crowding_pct"] = rank_pct_01(sector_df["crowding_raw"])
        sector_df["crowding_prev_pct"] = rank_pct_01(sector_df["crowding_prev_raw"])
        sector_df["crowding_pct_5d_chg"] = sector_df["crowding_pct"] - sector_df["crowding_prev_pct"]

        sector_df["f5_raw"] = sector_df["f5_raw"] + 0.15 * sector_df["crowding_raw"]

        short_t_cols = [f"short_t{i}_raw" for i in range(1, 6)]
        long_t_cols = [f"long_t{i}_raw" for i in range(1, 6)]
        for col in short_t_cols + long_t_cols:
            sector_df[col.replace("_raw", "_z")] = robust_zscore(sector_df[col])

        tw = self.cfg.strategy.trend.t_weights
        sector_df["f1_short"] = (
            tw.t1 * sector_df["short_t1_z"]
            + tw.t2 * sector_df["short_t2_z"]
            + tw.t3 * sector_df["short_t3_z"]
            + tw.t4 * sector_df["short_t4_z"]
            + tw.t5 * sector_df["short_t5_z"]
        )
        sector_df["f1_long"] = (
            tw.t1 * sector_df["long_t1_z"]
            + tw.t2 * sector_df["long_t2_z"]
            + tw.t3 * sector_df["long_t3_z"]
            + tw.t4 * sector_df["long_t4_z"]
            + tw.t5 * sector_df["long_t5_z"]
        )

        sector_df["f2"] = robust_zscore(sector_df["f2_raw"])
        sector_df["f3"] = robust_zscore(sector_df["f3_raw"])
        sector_df["f5"] = robust_zscore(sector_df["f5_raw"])
        sector_df["f6"] = 0.0
        if market == "A":
            f4_med = float(np.nanmedian(sector_df["f4_raw"].values)) if len(sector_df) else 0.0
            if np.isnan(f4_med):
                f4_med = 0.0
            sector_df["f4_raw"] = sector_df["f4_raw"].fillna(f4_med)
            sector_df["f4"] = robust_zscore(sector_df["f4_raw"])
        else:
            sector_df["f4"] = np.nan

        sector_df["f1"] = 0.5 * (sector_df["f1_short"] + sector_df["f1_long"])
        sector_df["R_base"] = sector_df["f5"]
        sector_df["R_crowd"] = robust_zscore(sector_df["crowding_pct"])
        sector_df["R_speed"] = robust_zscore(sector_df["crowding_pct_5d_chg"])
        sector_df["R"] = 0.75 * sector_df["R_base"] + 0.25 * sector_df["R_crowd"]
        sector_df["R_rank_pct"] = rank_pct_01(sector_df["R"])

        sector_df["SP_raw"] = 0.45 * sector_df["f1_short"] + 0.30 * sector_df["f2"] + 0.25 * sector_df["f3"]
        sector_df["SP"] = sector_df["SP_raw"] - 0.20 * sector_df["R_base"] - 0.10 * sector_df["R_crowd"]

        has_f4 = sector_df["f4"].notna()
        sector_df["LP_raw"] = np.where(
            has_f4,
            0.45 * sector_df["f1_long"] + 0.25 * sector_df["f3"] + 0.18 * sector_df["f2"] + 0.12 * sector_df["f4"],
            0.50 * sector_df["f1_long"] + 0.28 * sector_df["f3"] + 0.22 * sector_df["f2"],
        )
        sector_df["LP"] = sector_df["LP_raw"] - 0.15 * sector_df["R_base"] - 0.05 * sector_df["R_crowd"]

        sector_df["excess_slope_5d_z"] = robust_zscore(sector_df["excess_slope_5d_raw"])
        sector_df["f3_slope_5d_z"] = robust_zscore(sector_df["f3_slope_5d_raw"])
        sector_df["f2_consistency_z"] = robust_zscore(sector_df["flow_consistency_raw"])
        sector_df["confirm_score"] = (
            0.45 * sector_df["excess_slope_5d_z"]
            + 0.35 * sector_df["f3_slope_5d_z"]
            + 0.20 * sector_df["f2_consistency_z"]
        )
        sector_df["dist_to_high_20d_pct"] = rank_pct_01(sector_df["dist_to_high_20d_raw"])
        sector_df["trend_age_pct"] = rank_pct_01(sector_df["trend_age_raw"])
        sector_df["weakening_cnt"] = (
            (sector_df["excess_slope_5d_z"] < 0).astype(int)
            + (sector_df["f3_slope_5d_z"] < 0).astype(int)
            + (sector_df["f2_consistency_z"] < 0).astype(int)
        )
        sector_df["weak_gate"] = sigmoid(1.5 * (sector_df["weakening_cnt"] - 0.5))
        sector_df["maturity_score"] = 0.60 * sector_df["dist_to_high_20d_pct"] + 0.40 * sector_df["trend_age_pct"]
        sector_df["maturity_pen"] = sector_df["maturity_score"] * (0.35 + 0.65 * sector_df["weak_gate"])
        sector_df["risk_cost"] = 0.65 * sector_df["R_base"] + 0.35 * sector_df["crowding_pct"]
        sector_df["T"] = sector_df["confirm_score"] - 0.55 * sector_df["maturity_pen"] - sector_df["risk_cost"]

        sector_df["short_term_score"] = sector_df["SP"]
        sector_df["long_term_score"] = sector_df["LP"]
        sector_df["strength_score"] = sector_df["LP"]
        sector_df["entry_score"] = sector_df["T"]
        sector_df["composite_score"] = 0.55 * sector_df["LP"] + 0.45 * sector_df["SP"]
        sector_df["heat_score"] = 0.60 * minmax_01(sector_df["SP"]) + 0.40 * minmax_01(sector_df["T"])
        sector_df["hot_score"] = sector_df["heat_score"]

        short_rank_map = sector_df[["sector_id", "SP"]].sort_values("SP", ascending=False).reset_index(drop=True)
        short_rank_map["short_rank"] = np.arange(1, len(short_rank_map) + 1)
        short_rank_map["short_market_pct_rank"] = short_rank_map["short_rank"] / len(short_rank_map)
        short_rank_dict = short_rank_map.set_index("sector_id")["short_rank"].to_dict()
        short_pct_rank_dict = short_rank_map.set_index("sector_id")["short_market_pct_rank"].to_dict()

        long_rank_map = sector_df[["sector_id", "LP"]].sort_values("LP", ascending=False).reset_index(drop=True)
        long_rank_map["long_rank"] = np.arange(1, len(long_rank_map) + 1)
        long_rank_map["long_market_pct_rank"] = long_rank_map["long_rank"] / len(long_rank_map)
        long_rank_dict = long_rank_map.set_index("sector_id")["long_rank"].to_dict()
        long_pct_rank_dict = long_rank_map.set_index("sector_id")["long_market_pct_rank"].to_dict()

        strength_rank_map = sector_df[["sector_id", "LP"]].sort_values("LP", ascending=False).reset_index(drop=True)
        strength_rank_map["strength_rank"] = np.arange(1, len(strength_rank_map) + 1)
        strength_rank_dict = strength_rank_map.set_index("sector_id")["strength_rank"].to_dict()
        composite_rank_map = (
            sector_df[["sector_id", "composite_score"]]
            .sort_values("composite_score", ascending=False)
            .reset_index(drop=True)
        )
        composite_rank_map["composite_rank"] = np.arange(1, len(composite_rank_map) + 1)
        composite_rank_dict = composite_rank_map.set_index("sector_id")["composite_rank"].to_dict()

        sector_df["strength_rank"] = sector_df["sector_id"].map(strength_rank_dict).astype(int)
        sector_df["composite_rank"] = sector_df["sector_id"].map(composite_rank_dict).astype(int)
        sector_df["rank"] = sector_df["short_rank"] = sector_df["sector_id"].map(short_rank_dict).astype(int)
        sector_df["market_pct_rank"] = sector_df["rank"] / len(sector_df)
        sector_df["long_rank"] = sector_df["sector_id"].map(long_rank_dict).astype(int)
        sector_df["short_market_pct_rank"] = sector_df["sector_id"].map(short_pct_rank_dict)
        sector_df["long_market_pct_rank"] = sector_df["sector_id"].map(long_pct_rank_dict)
        sector_df["t_rank_good_pct"] = rank_pct_01(sector_df["T"])
        sector_df["sp_delta_5d"] = sector_df["score_delta_5d_raw"]
        sector_df["lp_delta_10d"] = sector_df["ret_long_excess_raw"] - sector_df["ret_short_excess_raw"]

        short_sell = (
            ((sector_df["short_market_pct_rank"] > 0.65) & (sector_df["sp_delta_5d"] < 0))
            | ((sector_df["f3_slope_5d_z"] < 0) & (sector_df["f3"] < 0))
            | (sector_df["crowding_pct"] > 0.93)
            | ((sector_df["crowding_pct_5d_chg"] > 0.10) & (sector_df["R_rank_pct"] > 0.85))
            | ((sector_df["f1_short"] < 0) & (sector_df["excess_slope_5d_z"] < 0))
        )
        short_buy = (
            (sector_df["short_market_pct_rank"] <= 0.20)
            & ((sector_df["T"] >= 0.0) | (sector_df["t_rank_good_pct"] >= 0.65))
            & (sector_df["crowding_pct"] <= 0.88)
            & (sector_df["crowding_pct_5d_chg"] <= 0.08)
            & (sector_df["R_rank_pct"] <= 0.75)
        )
        sector_df["short_tag"] = np.where(
            short_sell,
            "可卖出",
            np.where(short_buy, "可买入", np.where(sector_df["short_market_pct_rank"] <= 0.45, "可持有", "可卖出")),
        )

        long_sell = (
            ((sector_df["long_market_pct_rank"] > 0.65) & (sector_df["lp_delta_10d"] < 0))
            | ((sector_df["f3_slope_5d_z"] < 0) & (sector_df["f3"] < 0))
            | (sector_df["R_rank_pct"] > 0.90)
            | ((sector_df["f1_long"] < 0) & (sector_df["long_t2_z"] < 0))
        )
        long_buy = (
            (sector_df["long_market_pct_rank"] <= 0.25)
            & (sector_df["f3"] >= 0)
            & (rank_pct_01(sector_df["f2"]) >= 0.35)
            & (sector_df["R_rank_pct"] <= 0.80)
            & (sector_df["crowding_pct"] <= 0.92)
            & (sector_df["T"] > -0.5)
        )
        sector_df["long_tag"] = np.where(
            long_sell,
            "可卖出",
            np.where(long_buy, "可买入", np.where(sector_df["long_market_pct_rank"] <= 0.55, "可持有", "可卖出")),
        )
        sector_df["action"] = sector_df["short_tag"]
        sector_df["is_trade_tag"] = (sector_df["action"] == "可买入").astype(int)

        base_w_short = (0.6 * sigmoid(sector_df["SP"]) + 0.4 * sigmoid(sector_df["T"])).clip(lower=0.05, upper=0.25)
        risk_scale_short = 1.0 - 0.35 * sigmoid(sector_df["R"])
        crowd_scale_short = 1.0 - 0.25 * sigmoid(12.0 * (sector_df["crowding_pct"] - 0.88))
        sector_df["target_weight_short"] = (base_w_short * risk_scale_short * crowd_scale_short).clip(lower=0.0, upper=0.25)

        base_w_long = (0.7 * sigmoid(sector_df["LP"]) + 0.3 * sigmoid(sector_df["T"])).clip(lower=0.05, upper=0.25)
        risk_scale_long = 1.0 - 0.25 * sigmoid(sector_df["R"])
        crowd_scale_long = 1.0 - 0.15 * sigmoid(12.0 * (sector_df["crowding_pct"] - 0.90))
        sector_df["target_weight_long"] = (base_w_long * risk_scale_long * crowd_scale_long).clip(lower=0.0, upper=0.25)
        sector_df["target_weight"] = np.maximum(sector_df["target_weight_short"], sector_df["target_weight_long"])

        short_exit_count = (
            (sector_df["f1_short"] < 0).astype(int)
            + (((sector_df["sp_delta_5d"] < 0) & (sector_df["short_market_pct_rank"] > 0.55)).astype(int))
            + (sector_df["T"] < -0.3).astype(int)
            + (sector_df["crowding_pct_5d_chg"] > 0.10).astype(int)
            + (sector_df["R_rank_pct"] > 0.85).astype(int)
        )
        r_base_p80 = float(sector_df["R_base"].quantile(0.80)) if len(sector_df) else 0.0
        long_exit_count = (
            (sector_df["f1_long"] < 0).astype(int)
            + (((sector_df["lp_delta_10d"] < 0) & (sector_df["long_market_pct_rank"] > 0.60)).astype(int))
            + (sector_df["f3_slope_5d_z"] < 0).astype(int)
            + (sector_df["R_rank_pct"] > 0.90).astype(int)
            + (sector_df["R_base"] > r_base_p80).astype(int)
        )
        sector_df["exit_signal_count"] = np.maximum(short_exit_count, long_exit_count).astype(int)
        sector_df["exit_signal"] = np.where(
            sector_df["exit_signal_count"] >= 3,
            "卖出",
            np.where(sector_df["exit_signal_count"] >= 2, "预警", "持有"),
        )
        sector_df["pen_crowd"] = 1.0
        sector_df["pen_gate"] = 1.0
        sector_df["pen_mom"] = 1.0

        regime_state = "双景气"
        regime_score = 0.0
        p_trend = 0.0
        p_rot = 1.0
        p_turb = 0.0

        sector_df = sector_df.sort_values("rank", ascending=True).reset_index(drop=True)
        up_thr = self.cfg.strategy.trend_labels.up_threshold
        down_thr = self.cfg.strategy.trend_labels.down_threshold
        sector_df["trend_state"] = sector_df["f1"].apply(
            lambda x: "up" if x > up_thr else ("down" if x < down_thr else "flat")
        )
        sector_df["short_trend_state"] = sector_df["f1_short"].apply(
            lambda x: "up" if x > up_thr else ("down" if x < down_thr else "flat")
        )
        sector_df["long_trend_state"] = sector_df["f1_long"].apply(
            lambda x: "up" if x > up_thr else ("down" if x < down_thr else "flat")
        )

        sector_rows = [
            {
                "sector_id": row["sector_id"],
                "sector_name": row["sector_name"],
                "rank": int(row["rank"]),
                "short_rank": int(row["short_rank"]),
                "long_rank": int(row["long_rank"]),
                "sector_score": float(round(row["strength_score"], 6)),
                "short_term_score": float(round(row["SP"], 6)),
                "long_term_score": float(round(row["LP"], 6)),
                "heat_score": float(round(row["hot_score"], 6)),
                "strength_score": float(round(row["strength_score"], 6)),
                "entry_score": float(round(row["entry_score"], 6)),
                "composite_score": float(round(row["composite_score"], 6)),
                "action": str(row["action"]),
                "short_tag": str(row["short_tag"]),
                "long_tag": str(row["long_tag"]),
                "target_weight": float(round(row["target_weight"], 6)),
                "hot_score": float(round(row["hot_score"], 6)),
                "is_trade_tag": int(row["is_trade_tag"]),
                "exit_signal": str(row["exit_signal"]),
                "exit_signal_count": int(row["exit_signal_count"]),
                "p_trend": float(round(p_trend, 6)),
                "p_rot": float(round(p_rot, 6)),
                "p_turb": float(round(p_turb, 6)),
                "pen_crowd": float(round(row["pen_crowd"], 6)),
                "pen_gate": float(round(row["pen_gate"], 6)),
                "pen_mom": float(round(row["pen_mom"], 6)),
                "strength_rank": int(row["strength_rank"]),
                "composite_rank": int(row["composite_rank"]),
                "trend_state": row["trend_state"],
                "short_term_trend_state": row["short_trend_state"],
                "long_term_trend_state": row["long_trend_state"],
                "f1": float(round(row["f1"], 6)),
                "f2": float(round(row["f2"], 6)),
                "f3": float(round(row["f3"], 6)),
                "f4": float(round(safe(row["f4"]), 6)),
                "f5": float(round(row["f5"], 6)),
                "f6": 0.0,
                "rumor_penalty": float(round(row["rumor_penalty_raw"], 6)),
                "crowding": float(round(row["crowding_raw"], 6)),
                "short_trend_gate_count": int(row["short_trend_gate_count"]),
                "long_trend_gate_count": int(row["long_trend_gate_count"]),
                "score_delta_5d": float(round(row["score_delta_5d_raw"], 6)),
                "regime_state": regime_state,
                "regime_score": float(round(regime_score, 6)),
            }
            for _, row in sector_df.iterrows()
        ]

        sector_rank_map = sector_df.set_index("sector_id")["rank"].to_dict()
        sector_pct_map = sector_df.set_index("sector_id")["market_pct_rank"].to_dict()
        short_sector_pct_map = sector_df.set_index("sector_id")["short_market_pct_rank"].to_dict()
        long_sector_pct_map = sector_df.set_index("sector_id")["long_market_pct_rank"].to_dict()
        sector_f6_map = {str(k): 0.0 for k in sector_df["sector_id"].tolist()}
        sector_crowding_map = sector_df.set_index("sector_id")["crowding_raw"].to_dict()
        rumor_map = sector_df.set_index("sector_id")["rumor_penalty_raw"].to_dict()
        rumor_median = float(np.nanmedian(sector_df["rumor_penalty_raw"].values)) if len(sector_df) else 0.0

        stock_rows = self._compute_stock_scores(
            market=market,
            trade_date=trade_date,
            sector_map_df=sector_map_df,
            metrics_by_symbol=metrics_by_symbol,
            fundamental_df=fundamental_df,
            symbol_name_map=symbol_name_map,
            sector_rank_map=sector_rank_map,
            sector_pct_map=sector_pct_map,
            short_sector_pct_map=short_sector_pct_map,
            long_sector_pct_map=long_sector_pct_map,
            sector_f6_map=sector_f6_map,
            sector_crowding_map=sector_crowding_map,
            rumor_map=rumor_map,
            rumor_median=rumor_median,
            regime_state=regime_state,
        )

        news_item_rows, sector_news_rows = self._materialize_news_rows(
            trade_date=trade_date,
            sector_news_map=sector_df.set_index("sector_id")["mapped_news"].to_dict(),
            sector_rows=sector_rows,
        )

        return StrategyResult(
            sector_rows=sector_rows,
            stock_rows=stock_rows,
            news_item_rows=news_item_rows,
            sector_news_rows=sector_news_rows,
        )

    def _compute_symbol_metrics(self, price_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        metrics: dict[str, dict[str, Any]] = {}
        short_fast_w, short_mid_w = self.cfg.strategy.trend.short_ma_windows
        long_fast_w, long_mid_w, long_slow_w = self.cfg.strategy.trend.ma_windows
        min_history_days = self.cfg.strategy.trend.min_history_days
        for symbol, sdf in price_df.groupby("symbol"):
            sdf = sdf.sort_values("trade_date").copy()
            min_required = max(
                min_history_days,
                long_slow_w + self.cfg.strategy.trend.bb_change_lookback + 5,
                short_mid_w + self.cfg.strategy.trend.short_bb_change_lookback + 5,
            )
            if len(sdf) < min_required:
                continue
            close = sdf["close"].astype(float)
            high = sdf["high"].astype(float)
            low = sdf["low"].astype(float)
            volume = sdf["volume"].astype(float)
            amount = sdf["amount"].astype(float)

            ma_short_fast = close.rolling(short_fast_w).mean()
            ma_short_mid = close.rolling(short_mid_w).mean()
            ma_long_fast = close.rolling(long_fast_w).mean()
            ma_long_mid = close.rolling(long_mid_w).mean()
            ma_long_slow = close.rolling(long_slow_w).mean()

            short_slope_lb = self.cfg.strategy.trend.short_slope_lookback
            short_t1 = float(
                (ma_short_fast.iloc[-1] - ma_short_fast.shift(short_slope_lb).iloc[-1]) / short_slope_lb
            )
            short_align_bool = (ma_short_fast > ma_short_mid).astype(float)
            short_t2 = float(short_align_bool.tail(self.cfg.strategy.trend.align_window).mean())

            long_slope_lb = self.cfg.strategy.trend.slope_lookback
            long_t1 = float(
                (ma_long_fast.iloc[-1] - ma_long_fast.shift(long_slope_lb).iloc[-1]) / long_slope_lb
            )
            long_align_bool = ((ma_long_fast > ma_long_mid) & (ma_long_mid > ma_long_slow)).astype(float)
            long_t2 = float(long_align_bool.tail(self.cfg.strategy.trend.align_window).mean())

            adx, plus_di, minus_di = compute_adx(high, low, close, self.cfg.strategy.trend.adx_window)
            t3 = float(adx.iloc[-1] * np.sign(plus_di.iloc[-1] - minus_di.iloc[-1])) if not np.isnan(adx.iloc[-1]) else 0.0

            short_std = close.rolling(self.cfg.strategy.trend.short_bb_window).std(ddof=0)
            short_upper = ma_short_mid + 2 * short_std
            short_lower = ma_short_mid - 2 * short_std
            short_bb_width = (short_upper - short_lower) / (ma_short_mid.replace(0, np.nan))
            short_bb_prev = short_bb_width.shift(self.cfg.strategy.trend.short_bb_change_lookback)
            short_t4 = float(
                ((short_bb_width.iloc[-1] - short_bb_prev.iloc[-1]) / max(abs(short_bb_prev.iloc[-1]), EPSILON))
            ) if not np.isnan(short_bb_width.iloc[-1]) else 0.0

            long_std = close.rolling(self.cfg.strategy.trend.bb_window).std(ddof=0)
            long_upper = ma_long_fast + 2 * long_std
            long_lower = ma_long_fast - 2 * long_std
            long_bb_width = (long_upper - long_lower) / (ma_long_fast.replace(0, np.nan))
            long_bb_prev = long_bb_width.shift(self.cfg.strategy.trend.bb_change_lookback)
            long_t4 = float(
                ((long_bb_width.iloc[-1] - long_bb_prev.iloc[-1]) / max(abs(long_bb_prev.iloc[-1]), EPSILON))
            ) if not np.isnan(long_bb_width.iloc[-1]) else 0.0

            short_cross_cond = (
                (close > ma_short_fast)
                & (close.shift(1) <= ma_short_fast.shift(1))
                & (ma_short_fast > ma_short_mid)
            ).astype(float)
            long_cross_cond = (
                (close > ma_long_fast)
                & (close.shift(1) <= ma_long_fast.shift(1))
                & (ma_long_fast > ma_long_mid)
            ).astype(float)
            decay = self.cfg.strategy.trend.cross_decay
            short_weights = np.array([decay**i for i in range(self.cfg.strategy.trend.short_cross_lookback)])
            short_recent_cross = short_cross_cond.tail(self.cfg.strategy.trend.short_cross_lookback).values[::-1]
            if len(short_recent_cross) < len(short_weights):
                short_recent_cross = np.pad(short_recent_cross, (0, len(short_weights) - len(short_recent_cross)))
            short_t5 = float(np.dot(short_recent_cross, short_weights))

            long_weights = np.array([decay**i for i in range(self.cfg.strategy.trend.cross_lookback)])
            long_recent_cross = long_cross_cond.tail(self.cfg.strategy.trend.cross_lookback).values[::-1]
            if len(long_recent_cross) < len(long_weights):
                long_recent_cross = np.pad(long_recent_cross, (0, len(long_weights) - len(long_recent_cross)))
            long_t5 = float(np.dot(long_recent_cross, long_weights))

            ret = close.pct_change().fillna(0)
            ret5 = float(close.iloc[-1] / close.iloc[-6] - 1) if len(close) > 6 else 0.0
            ret10 = float(close.iloc[-1] / close.iloc[-11] - 1) if len(close) > 11 else ret5
            ret20 = float(close.iloc[-1] / close.iloc[-21] - 1) if len(close) > 21 else 0.0
            ret30 = float(close.iloc[-1] / close.iloc[-31] - 1) if len(close) > 31 else ret20
            ret60 = float(close.iloc[-1] / close.iloc[-61] - 1) if len(close) > 61 else 0.0

            vol20 = float(ret.tail(20).std(ddof=0))
            peak20 = close.tail(20).cummax()
            dd20 = ((close.tail(20) / peak20) - 1.0).min()
            drawdown20 = float(abs(dd20))
            neg_ret = ret.tail(20)
            downside = neg_ret[neg_ret < 0]
            downside_skew = float(abs(downside.skew())) if len(downside) > 2 and not np.isnan(downside.skew()) else 0.0

            volume_ratio = float(volume.iloc[-1] / max(volume.tail(20).mean(), EPSILON))
            amount_trend = float(amount.tail(5).mean() / max(amount.tail(20).mean(), EPSILON) - 1)

            metrics[symbol] = {
                "trade_date": sdf["trade_date"].iloc[-1],
                "close": float(close.iloc[-1]),
                "ma_short_fast": float(ma_short_fast.iloc[-1]),
                "ma_short_mid": float(ma_short_mid.iloc[-1]),
                "ma_long_fast": float(ma_long_fast.iloc[-1]),
                "ma_long_mid": float(ma_long_mid.iloc[-1]),
                "ma_long_slow": float(ma_long_slow.iloc[-1]),
                "t1_raw": short_t1,
                "t2_raw": short_t2,
                "t3_raw": t3,
                "t4_raw": short_t4,
                "t5_raw": short_t5,
                "t1_long_raw": long_t1,
                "t2_long_raw": long_t2,
                "t3_long_raw": t3,
                "t4_long_raw": long_t4,
                "t5_long_raw": long_t5,
                "ret1": float(ret.iloc[-1]),
                "ret5": ret5,
                "ret10": ret10,
                "ret20": ret20,
                "ret30": ret30,
                "ret60": ret60,
                "vol20": vol20,
                "drawdown20": drawdown20,
                "downside_skew": downside_skew,
                "volume_ratio": volume_ratio,
                "amount_trend": amount_trend,
                "turnover_rate": float(sdf["turnover_rate"].iloc[-1]) if "turnover_rate" in sdf else 0.0,
                "pe_ttm": float(sdf["pe_ttm"].iloc[-1]) if "pe_ttm" in sdf else np.nan,
                "pb": float(sdf["pb"].iloc[-1]) if "pb" in sdf else np.nan,
            }

        return metrics

    def _compute_sector_features(
        self,
        market: str,
        trade_date: date,
        sector_map_df: pd.DataFrame,
        price_df: pd.DataFrame,
        fundamental_df: pd.DataFrame,
        metrics_by_symbol: dict[str, dict[str, Any]],
        sector_name_map: dict[str, str],
        news_input_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        fundamentals = fundamental_df.copy() if not fundamental_df.empty else pd.DataFrame()

        sector_news_map = self._score_news_by_sector(
            market=market,
            trade_date=trade_date,
            sector_map_df=sector_map_df,
            sector_name_map=sector_name_map,
            news_input_rows=news_input_rows,
        )
        short_fast_w, short_mid_w = self.cfg.strategy.trend.short_ma_windows
        long_fast_w, long_mid_w, long_slow_w = self.cfg.strategy.trend.ma_windows
        min_symbols = self.cfg.strategy.sector_selection.min_symbols_per_sector
        min_history_days = self.cfg.strategy.trend.min_history_days

        market_close = (
            price_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
            .sort_index()
        )
        market_ret = market_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        market_eq_ret = market_ret.mean(axis=1).fillna(0.0)
        market_amount = (
            price_df.groupby("trade_date")["amount"].sum(min_count=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )

        for sector_id, sdf in sector_map_df.groupby("sector_id"):
            symbols = [s for s in sdf["symbol"].unique().tolist() if s in metrics_by_symbol]
            if len(symbols) < min_symbols:
                continue

            sector_name = sector_name_map.get(sector_id, sector_id)
            sector_ret_df = price_df[price_df["symbol"].isin(symbols)].copy()
            sector_ret_df = sector_ret_df.sort_values(["trade_date", "symbol"])
            pivot_close = sector_ret_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last").sort_index()
            pivot_amount = sector_ret_df.pivot_table(index="trade_date", columns="symbol", values="amount", aggfunc="last").sort_index()
            pivot_turnover = sector_ret_df.pivot_table(index="trade_date", columns="symbol", values="turnover_rate", aggfunc="last").sort_index()
            pivot_mkt_val = sector_ret_df.pivot_table(index="trade_date", columns="symbol", values="total_market_value", aggfunc="last").sort_index()

            min_required = max(
                min_history_days,
                long_slow_w + self.cfg.strategy.trend.bb_change_lookback + 5,
                short_mid_w + self.cfg.strategy.trend.short_bb_change_lookback + 5,
            )
            if pivot_close.shape[0] < min_required:
                continue

            stock_ret = pivot_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            sector_ret = stock_ret.mean(axis=1)
            sector_close = (1.0 + sector_ret).cumprod()
            bench_ret = market_eq_ret.reindex(sector_ret.index).fillna(0.0)
            excess_ret = sector_ret - bench_ret
            excess_curve = (1.0 + excess_ret).cumprod()

            ma_short_fast = sector_close.rolling(short_fast_w).mean()
            ma_short_mid = sector_close.rolling(short_mid_w).mean()
            ma_long_fast = sector_close.rolling(long_fast_w).mean()
            ma_long_mid = sector_close.rolling(long_mid_w).mean()
            ma_long_slow = sector_close.rolling(long_slow_w).mean()

            short_t1_raw = float(
                (
                    ma_short_fast.iloc[-1]
                    - ma_short_fast.shift(self.cfg.strategy.trend.short_slope_lookback).iloc[-1]
                )
                / self.cfg.strategy.trend.short_slope_lookback
            )
            short_align_bool = (ma_short_fast > ma_short_mid).astype(float)
            short_t2_raw = float(short_align_bool.tail(self.cfg.strategy.trend.align_window).mean())

            long_t1_raw = float(
                (
                    ma_long_fast.iloc[-1]
                    - ma_long_fast.shift(self.cfg.strategy.trend.slope_lookback).iloc[-1]
                )
                / self.cfg.strategy.trend.slope_lookback
            )
            long_align_bool = ((ma_long_fast > ma_long_mid) & (ma_long_mid > ma_long_slow)).astype(float)
            long_t2_raw = float(long_align_bool.tail(self.cfg.strategy.trend.align_window).mean())

            sector_high = sector_ret_df.groupby("trade_date")["high"].mean().reindex(sector_close.index)
            sector_low = sector_ret_df.groupby("trade_date")["low"].mean().reindex(sector_close.index)
            adx, plus_di, minus_di = compute_adx(sector_high, sector_low, sector_close, self.cfg.strategy.trend.adx_window)
            t3_raw = float(adx.iloc[-1] * np.sign(plus_di.iloc[-1] - minus_di.iloc[-1])) if not np.isnan(adx.iloc[-1]) else 0.0
            adx_last = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0.0
            di_bull = bool(plus_di.iloc[-1] > minus_di.iloc[-1])

            short_std = sector_close.rolling(self.cfg.strategy.trend.short_bb_window).std(ddof=0)
            short_upper = ma_short_mid + 2 * short_std
            short_lower = ma_short_mid - 2 * short_std
            short_bb_width = (short_upper - short_lower) / (ma_short_mid.replace(0, np.nan))
            short_bb_prev = short_bb_width.shift(self.cfg.strategy.trend.short_bb_change_lookback)
            short_t4_raw = float(
                ((short_bb_width.iloc[-1] - short_bb_prev.iloc[-1]) / max(abs(short_bb_prev.iloc[-1]), EPSILON))
            ) if not np.isnan(short_bb_width.iloc[-1]) else 0.0

            long_std = sector_close.rolling(self.cfg.strategy.trend.bb_window).std(ddof=0)
            long_upper = ma_long_fast + 2 * long_std
            long_lower = ma_long_fast - 2 * long_std
            long_bb_width = (long_upper - long_lower) / (ma_long_fast.replace(0, np.nan))
            long_bb_prev = long_bb_width.shift(self.cfg.strategy.trend.bb_change_lookback)
            long_t4_raw = float(
                ((long_bb_width.iloc[-1] - long_bb_prev.iloc[-1]) / max(abs(long_bb_prev.iloc[-1]), EPSILON))
            ) if not np.isnan(long_bb_width.iloc[-1]) else 0.0

            short_cross_cond = (
                (sector_close > ma_short_fast)
                & (sector_close.shift(1) <= ma_short_fast.shift(1))
                & (ma_short_fast > ma_short_mid)
            ).astype(float)
            long_cross_cond = (
                (sector_close > ma_long_fast)
                & (sector_close.shift(1) <= ma_long_fast.shift(1))
                & (ma_long_fast > ma_long_mid)
            ).astype(float)
            decay = self.cfg.strategy.trend.cross_decay
            short_weights = np.array([decay**i for i in range(self.cfg.strategy.trend.short_cross_lookback)])
            short_recent_cross = short_cross_cond.tail(self.cfg.strategy.trend.short_cross_lookback).values[::-1]
            if len(short_recent_cross) < len(short_weights):
                short_recent_cross = np.pad(short_recent_cross, (0, len(short_weights) - len(short_recent_cross)))
            short_t5_raw = float(np.dot(short_recent_cross, short_weights))

            long_weights = np.array([decay**i for i in range(self.cfg.strategy.trend.cross_lookback)])
            long_recent_cross = long_cross_cond.tail(self.cfg.strategy.trend.cross_lookback).values[::-1]
            if len(long_recent_cross) < len(long_weights):
                long_recent_cross = np.pad(long_recent_cross, (0, len(long_weights) - len(long_recent_cross)))
            long_t5_raw = float(np.dot(long_recent_cross, long_weights))

            short_ret_win = self.cfg.strategy.trend.short_ret_excess_window
            long_ret_win = self.cfg.strategy.trend.long_ret_excess_window
            ret_short_excess_raw = compute_window_return(excess_curve, short_ret_win)
            ret_long_excess_raw = compute_window_return(excess_curve, long_ret_win)
            score_delta_lb = self.cfg.strategy.regime.score_delta_lookback
            ret_short_prev = compute_window_return_with_offset(excess_curve, short_ret_win, score_delta_lb)
            score_delta_5d_raw = ret_short_excess_raw - ret_short_prev
            mom20_raw = compute_window_return(sector_close, 20)
            mom60_raw = compute_window_return(sector_close, 60)

            turnover_latest = float(np.nanmean(pivot_turnover.tail(1).values)) if not pivot_turnover.empty else 0.0
            turnover_prev = float(np.nanmean(pivot_turnover.shift(5).tail(1).values)) if not pivot_turnover.empty else 0.0

            amount_series = pivot_amount.sum(axis=1, min_count=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            amount_growth = float(amount_series.tail(5).mean() / max(amount_series.tail(20).mean(), EPSILON) - 1.0)
            amount_ratio = amount_series / amount_series.rolling(20).mean().replace(0, np.nan)
            flow_proxy_daily = (sector_ret * amount_ratio.fillna(1.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            flow_proxy = float(flow_proxy_daily.tail(5).mean())
            flow_prev = (
                float(flow_proxy_daily.iloc[-10:-5].mean())
                if len(flow_proxy_daily) >= 10
                else float(flow_proxy_daily.tail(5).mean())
            )
            flow_consistency = float((flow_proxy_daily.tail(5) > 0).mean())

            market_amount_aligned = market_amount.reindex(amount_series.index).replace(0, np.nan)
            amount_share = (amount_series / market_amount_aligned).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            amount_share_chg = (
                float(amount_share.iloc[-1] - amount_share.shift(5).iloc[-1]) if len(amount_share) > 5 else 0.0
            )
            f2_raw = (
                0.35 * amount_share_chg
                + 0.25 * amount_growth
                + 0.20 * flow_proxy
                + 0.20 * flow_consistency
            )

            latest_close = pivot_close.iloc[-1]
            eqw_daily = stock_ret.mean(axis=1)
            mv_aligned = pivot_mkt_val.reindex(index=stock_ret.index, columns=stock_ret.columns).fillna(0.0).clip(lower=0.0)
            weighted_ret = (stock_ret * mv_aligned).sum(axis=1)
            weight_sum = mv_aligned.sum(axis=1).replace(0.0, np.nan)
            vw_daily = (weighted_ret / weight_sum).fillna(eqw_daily)
            eqw_minus_vw_daily = (eqw_daily - vw_daily).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            eqw_minus_vw = float(eqw_minus_vw_daily.tail(5).mean())

            high20 = pivot_close.rolling(20).max().iloc[-1]
            low20 = pivot_close.rolling(20).min().iloc[-1]
            new_high_ratio = float((latest_close >= high20 * 0.999).mean())
            new_low_ratio = float((latest_close <= low20 * 1.001).mean())
            newhigh_balance = new_high_ratio - new_low_ratio

            ret5_each = (pivot_close.iloc[-1] / pivot_close.shift(5).iloc[-1] - 1.0).replace([np.inf, -np.inf], np.nan)
            abs_ret5 = ret5_each.abs().dropna()
            top_contrib = float(abs_ret5.nlargest(5).sum() / max(abs_ret5.sum(), EPSILON)) if not abs_ret5.empty else 0.0
            f3_raw = 0.40 * eqw_minus_vw + 0.35 * newhigh_balance - 0.25 * top_contrib

            dist_to_high = ((high20 - latest_close) / high20.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            dist_to_high = dist_to_high.clip(lower=0.0, upper=1.0).fillna(1.0)
            dist_to_high_20d_raw = float((1.0 - dist_to_high).mean())
            trend_age_raw = 0
            for flag in (ma_short_fast > ma_short_mid).fillna(False).astype(bool).iloc[::-1]:
                if bool(flag):
                    trend_age_raw += 1
                else:
                    break

            excess_slope_5d_raw = linear_slope(excess_curve, 5)
            f3_slope_5d_raw = linear_slope(eqw_minus_vw_daily, 5)
            confirm_price_raw = compute_window_return(excess_curve, 3)
            confirm_flow_raw = float(amount_series.tail(3).mean() / max(amount_series.tail(15).mean(), EPSILON) - 1.0)

            breadth_prev = float((stock_ret.iloc[-6] > 0).mean()) if len(stock_ret) > 6 else float((stock_ret.iloc[-1] > 0).mean())
            crowding_prev_raw = (
                0.35 * safe(turnover_prev)
                + 0.30 * ret_short_prev
                + 0.20 * flow_prev
                + 0.15 * breadth_prev
            )

            fcfg = self.cfg.strategy.sector_factor_components
            if market in {"HK", "US"}:
                f4_raw = float("nan")
            else:
                if fundamentals.empty:
                    f4_raw = float("nan")
                else:
                    fdf = fundamentals[fundamentals["symbol"].isin(symbols)]
                    if fdf.empty:
                        f4_raw = float("nan")
                    else:
                        f4_raw = float(
                            fcfg.f4.roe_weight * np.nanmean(fdf.get("roe", pd.Series(dtype=float)))
                            + fcfg.f4.revenue_yoy_weight * np.nanmean(fdf.get("revenue_yoy", pd.Series(dtype=float)))
                            + fcfg.f4.netprofit_yoy_weight * np.nanmean(fdf.get("netprofit_yoy", pd.Series(dtype=float)))
                            + fcfg.f4.gross_margin_weight * np.nanmean(fdf.get("grossprofit_margin", pd.Series(dtype=float)))
                        )

            vol20 = float(sector_ret.tail(20).std(ddof=0))
            peak20 = sector_close.tail(20).cummax()
            drawdown20 = float(abs(((sector_close.tail(20) / peak20) - 1).min()))
            downside = sector_ret.tail(20)
            downside_skew = float(abs(downside[downside < 0].skew())) if len(downside[downside < 0]) > 2 and not np.isnan(downside[downside < 0].skew()) else 0.0
            f5_raw = (
                fcfg.f5.vol20_weight * vol20
                + fcfg.f5.drawdown_weight * drawdown20
                + fcfg.f5.downside_skew_weight * downside_skew
            )

            news_metrics = sector_news_map.get(sector_id, self._empty_news_bucket())
            f6_raw = 0.0

            short_trend_gate_count = int(
                sum(
                    [
                        short_t1_raw > 0,
                        short_t2_raw >= self.cfg.strategy.sector_selection.align_ratio_min_short,
                        adx_last >= self.cfg.strategy.sector_selection.adx_min and di_bull,
                        short_t4_raw >= self.cfg.strategy.sector_selection.bb_expand_min,
                        short_t5_raw > 0,
                    ]
                )
            )
            long_trend_gate_count = int(
                sum(
                    [
                        long_t1_raw > 0,
                        long_t2_raw >= self.cfg.strategy.sector_selection.align_ratio_min_long,
                        adx_last >= self.cfg.strategy.sector_selection.adx_min and di_bull,
                        long_t4_raw >= self.cfg.strategy.sector_selection.bb_expand_min,
                        long_t5_raw > 0,
                    ]
                )
            )

            out.append(
                {
                    "sector_id": sector_id,
                    "sector_name": sector_name,
                    "symbols": symbols,
                    "short_t1_raw": short_t1_raw,
                    "short_t2_raw": short_t2_raw,
                    "short_t3_raw": t3_raw,
                    "short_t4_raw": short_t4_raw,
                    "short_t5_raw": short_t5_raw,
                    "long_t1_raw": long_t1_raw,
                    "long_t2_raw": long_t2_raw,
                    "long_t3_raw": t3_raw,
                    "long_t4_raw": long_t4_raw,
                    "long_t5_raw": long_t5_raw,
                    "ret_short_excess_raw": ret_short_excess_raw,
                    "ret_long_excess_raw": ret_long_excess_raw,
                    "score_delta_5d_raw": score_delta_5d_raw,
                    "mom20_raw": mom20_raw,
                    "mom60_raw": mom60_raw,
                    "f2_raw": f2_raw,
                    "f3_raw": f3_raw,
                    "f4_raw": f4_raw,
                    "f5_raw": f5_raw,
                    "f6_raw": f6_raw,
                    "turnover_latest_raw": turnover_latest,
                    "flow_proxy_raw": flow_proxy,
                    "flow_consistency_raw": flow_consistency,
                    "amount_share_chg_raw": amount_share_chg,
                    "eqw_minus_vw_raw": eqw_minus_vw,
                    "newhigh_balance_raw": newhigh_balance,
                    "top_contrib_raw": top_contrib,
                    "confirm_price_raw": confirm_price_raw,
                    "confirm_flow_raw": confirm_flow_raw,
                    "excess_slope_5d_raw": excess_slope_5d_raw,
                    "f3_slope_5d_raw": f3_slope_5d_raw,
                    "dist_to_high_20d_raw": dist_to_high_20d_raw,
                    "trend_age_raw": float(trend_age_raw),
                    "crowding_prev_raw": crowding_prev_raw,
                    "short_trend_gate_count": short_trend_gate_count,
                    "long_trend_gate_count": long_trend_gate_count,
                    "rumor_penalty_raw": news_metrics["rumor_penalty"],
                    "mapped_news": news_metrics["rows"],
                }
            )

        return out

    def _compute_stock_scores(
        self,
        market: str,
        trade_date: date,
        sector_map_df: pd.DataFrame,
        metrics_by_symbol: dict[str, dict[str, Any]],
        fundamental_df: pd.DataFrame,
        symbol_name_map: dict[tuple[str, str], str],
        sector_rank_map: dict[str, int],
        sector_pct_map: dict[str, float],
        short_sector_pct_map: dict[str, float],
        long_sector_pct_map: dict[str, float],
        sector_f6_map: dict[str, float],
        sector_crowding_map: dict[str, float],
        rumor_map: dict[str, float],
        rumor_median: float,
        regime_state: str,
    ) -> list[dict[str, Any]]:
        stock_rows: list[dict[str, Any]] = []
        labels = self.cfg.strategy.signals.labels
        short_cfg = self.cfg.strategy.signals.short_term
        long_cfg = self.cfg.strategy.signals.long_term
        weights = self.cfg.strategy.stock_score.weights
        comp = self.cfg.strategy.stock_factor_components

        fundamentals = (
            fundamental_df.set_index("symbol") if not fundamental_df.empty and "symbol" in fundamental_df.columns else pd.DataFrame()
        )
        _ = rumor_map
        _ = rumor_median

        for sector_id, sdf in sector_map_df.groupby("sector_id"):
            symbols = [
                s
                for s in sdf["symbol"].unique().tolist()
                if s in metrics_by_symbol and not str(s).startswith(SECTOR_PROXY_PREFIX)
            ]
            if len(symbols) < self.cfg.strategy.sector_selection.min_symbols_per_sector:
                continue

            sector_metrics = [metrics_by_symbol[s] for s in symbols]
            sector_ret5 = np.nanmean([m["ret5"] for m in sector_metrics])
            sector_ret10 = np.nanmean([m["ret10"] for m in sector_metrics])
            sector_ret20 = np.nanmean([m["ret20"] for m in sector_metrics])
            sector_ret30 = np.nanmean([m["ret30"] for m in sector_metrics])
            sector_ret60 = np.nanmean([m["ret60"] for m in sector_metrics])
            sector_ret_by_window = {
                5: sector_ret5,
                10: sector_ret10,
                20: sector_ret20,
                30: sector_ret30,
                60: sector_ret60,
            }

            rows = []
            for symbol in symbols:
                m = metrics_by_symbol[symbol]
                alpha5 = m["ret5"] - sector_ret5
                alpha20 = m["ret20"] - sector_ret20
                alpha60 = m["ret60"] - sector_ret60
                alpha_accel = alpha5 - alpha20
                s1_raw = (
                    comp.s1.ret5_excess_weight * alpha5
                    + comp.s1.ret20_excess_weight * alpha20
                    + comp.s1.ret60_excess_weight * alpha60
                    + comp.s1.alpha_accel_weight * alpha_accel
                )
                s2_raw = (
                    comp.s2.volume_ratio_weight * m["volume_ratio"]
                    + comp.s2.turnover_rate_weight * m["turnover_rate"]
                    + comp.s2.amount_trend_weight * m["amount_trend"]
                )

                if market in {"HK", "US"} and self.cfg.data_source.hk_us_fundamental_mode == "neutralized":
                    s3_raw = 0.0
                    revenue_yoy = np.nan
                    netprofit_yoy = np.nan
                    roe = np.nan
                    grossprofit_margin = np.nan
                else:
                    if fundamentals.empty or symbol not in fundamentals.index:
                        s3_raw = 0.0
                        revenue_yoy = np.nan
                        netprofit_yoy = np.nan
                        roe = np.nan
                        grossprofit_margin = np.nan
                    else:
                        f = fundamentals.loc[symbol]
                        revenue_yoy = to_float(f.get("revenue_yoy"))
                        netprofit_yoy = to_float(f.get("netprofit_yoy"))
                        roe = to_float(f.get("roe"))
                        grossprofit_margin = to_float(f.get("grossprofit_margin"))
                        debt = to_float(f.get("debt_to_assets"))
                        s3_raw = (
                            comp.s3.revenue_yoy_weight * safe(revenue_yoy)
                            + comp.s3.netprofit_yoy_weight * safe(netprofit_yoy)
                            + comp.s3.roe_weight * safe(roe)
                            + comp.s3.gross_margin_minus_debt_weight * (safe(grossprofit_margin) - safe(debt))
                        )

                # Lower valuation score when PE/PB too high.
                pe = safe(m.get("pe_ttm"))
                pb = safe(m.get("pb"))
                valuation_penalty = comp.s4.pe_penalty_weight * pe + comp.s4.pb_penalty_weight * pb
                s4_raw = -valuation_penalty

                s5_raw = (
                    comp.s5.vol20_weight * m["vol20"]
                    + comp.s5.drawdown_weight * m["drawdown20"]
                    + comp.s5.downside_skew_weight * m["downside_skew"]
                )

                rows.append(
                    {
                        "sector_id": sector_id,
                        "symbol": symbol,
                        "symbol_name": symbol_name_map.get((sector_id, symbol), symbol),
                        "s1_raw": s1_raw,
                        "s2_raw": s2_raw,
                        "s3_raw": s3_raw,
                        "s4_raw": s4_raw,
                        "s5_raw": s5_raw,
                        "t1_raw": m["t1_raw"],
                        "t2_raw": m["t2_raw"],
                        "t3_raw": m["t3_raw"],
                        "t4_raw": m["t4_raw"],
                        "t5_raw": m["t5_raw"],
                        "close": m["close"],
                        "ma_long_fast": m["ma_long_fast"],
                        "ma_long_mid": m["ma_long_mid"],
                        "ma_long_slow": m["ma_long_slow"],
                        "ret5": m["ret5"],
                        "ret10": m["ret10"],
                        "ret20": m["ret20"],
                        "ret30": m["ret30"],
                        "ret60": m["ret60"],
                        "volume_ratio": m["volume_ratio"],
                        "trend_gate_count": int(
                            sum(
                                [
                                    m["t1_raw"] > 0,
                                    m["t2_raw"] >= 0.60,
                                    m["t3_raw"] > 0,
                                    m["t4_raw"] > 0,
                                    m["t5_raw"] > 0,
                                ]
                            )
                        ),
                        "valuation_penalty_raw": valuation_penalty,
                        "revenue_yoy": revenue_yoy,
                        "netprofit_yoy": netprofit_yoy,
                        "roe": roe,
                        "grossprofit_margin": grossprofit_margin,
                    }
                )

            sec_df = pd.DataFrame(rows)
            for col in ["s1_raw", "s2_raw", "s3_raw", "s4_raw", "s5_raw"]:
                sec_df[col.replace("_raw", "")] = robust_zscore(sec_df[col])

            sec_df["stock_score_z"] = (
                weights.s1 * sec_df["s1"]
                + weights.s2 * sec_df["s2"]
                + weights.s3 * sec_df["s3"]
                + weights.s4 * sec_df["s4"]
                + weights.s5 * sec_df["s5"]
            )
            sec_df["stock_score"] = np.clip((sec_df["stock_score_z"] + 1.0) * 50.0, 0.0, 100.0)
            sec_df = sec_df.sort_values("stock_score", ascending=False).reset_index(drop=True)
            sec_df["rank"] = np.arange(1, len(sec_df) + 1)
            sec_df["role"] = "breakout"
            leader_metric = 0.45 * sec_df["s3"] + 0.35 * sec_df["s1"] + 0.20 * sec_df["s2"] - 0.20 * sec_df["s5"]
            leader_idx = int(leader_metric.values.argmax()) if len(sec_df) else 0
            if len(sec_df):
                sec_df.loc[leader_idx, "role"] = "leader"

            for _, row in sec_df.iterrows():
                short_sector_pct = float(short_sector_pct_map.get(sector_id, 1.0))
                long_sector_pct = float(long_sector_pct_map.get(sector_id, 1.0))
                sector_crowding = float(sector_crowding_map.get(sector_id, 0.0))

                rs_window = short_cfg.relative_strength_window_days
                sector_ret_base = sector_ret_by_window.get(rs_window, sector_ret5)
                stock_ret_base = relative_ret_by_window(row, rs_window)
                relative_strength_positive = (stock_ret_base - sector_ret_base) > 0
                trend_gate_count = int(row.get("trend_gate_count") or 0)
                required_short_trend = max(short_cfg.trend_positive_min_count, 2)

                short_rules = [
                    short_sector_pct <= short_cfg.sector_top_pct_max,
                    trend_gate_count >= required_short_trend,
                    relative_strength_positive,
                    row["volume_ratio"] >= short_cfg.volume_ratio_min,
                    sector_crowding <= self.cfg.strategy.sector_selection.crowding_warn_threshold,
                ]
                short_hit = int(sum(short_rules))

                roe_ok = safe(row["roe"]) > 0
                rev_ok = safe(row["revenue_yoy"]) > 0
                np_ok = safe(row["netprofit_yoy"]) > 0
                valuation_q = percentile_rank(
                    sec_df["valuation_penalty_raw"],
                    row["valuation_penalty_raw"],
                    higher_better=False,
                )
                long_rules = [
                    (not long_cfg.require_price_ma_bullish)
                    or (
                        row["close"] > row["ma_long_fast"] > row["ma_long_mid"] > row["ma_long_slow"]
                    ),
                    long_sector_pct <= long_cfg.sector_top_pct_max,
                    (not long_cfg.require_revenue_profit_positive) or (rev_ok and np_ok),
                    (not long_cfg.require_roe_positive) or roe_ok,
                    valuation_q <= long_cfg.valuation_quantile_max,
                    trend_gate_count >= long_cfg.trend_positive_min_count,
                ]
                long_hit = int(sum(long_rules))
                short_bonus = 1 if row["role"] == "breakout" and row["t5_raw"] > 0 else 0
                long_bonus = 1 if row["role"] == "leader" and roe_ok and rev_ok and np_ok else 0
                if regime_state == "Turbulence":
                    short_bonus = 0
                short_hit_effective = short_hit + short_bonus
                long_hit_effective = long_hit + long_bonus

                score = float(row["stock_score"])
                if score >= labels.short_buy_min and short_hit_effective >= short_cfg.need_rules_hit:
                    signal = "短线买点"
                elif score >= labels.long_buy_min and long_hit_effective >= long_cfg.need_rules_hit:
                    signal = "中长线买点"
                elif score >= labels.watch_min:
                    signal = "观察"
                elif score >= labels.reduce_min:
                    signal = "减仓"
                else:
                    signal = "卖点"

                stock_rows.append(
                    {
                        "sector_id": sector_id,
                        "symbol": row["symbol"],
                        "symbol_name": row["symbol_name"],
                        "rank": int(row["rank"]),
                        "stock_score": float(round(score, 6)),
                        "signal_label": signal,
                        "s1": float(round(row["s1"], 6)),
                        "s2": float(round(row["s2"], 6)),
                        "s3": float(round(row["s3"], 6)),
                        "s4": float(round(row["s4"], 6)),
                        "s5": float(round(row["s5"], 6)),
                        "t1": float(round(row["t1_raw"], 6)),
                        "t2": float(round(row["t2_raw"], 6)),
                        "t3": float(round(row["t3_raw"], 6)),
                        "t4": float(round(row["t4_raw"], 6)),
                        "t5": float(round(row["t5_raw"], 6)),
                        "short_rules_hit": short_hit_effective,
                        "long_rules_hit": long_hit_effective,
                        "trend_gate_count": trend_gate_count,
                        "role": row["role"],
                    }
                )

        stock_rows.sort(key=lambda x: (x["sector_id"], x["rank"]))
        return stock_rows

    def _materialize_news_rows(
        self,
        trade_date: date,
        sector_news_map: dict[str, list[dict[str, Any]]],
        sector_rows: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        news_items: dict[str, dict[str, Any]] = {}
        sector_news_rows: list[dict[str, Any]] = []

        max_news = min(self.cfg.dashboard.sector_news_limit, self.cfg.strategy.news_f6.per_sector_max_news)

        for sector in sector_rows:
            sector_id = sector["sector_id"]
            items = sector_news_map.get(sector_id, [])
            items = sorted(items, key=lambda x: (x["relevance_score"] + x["quality_score"], x["published_at"]), reverse=True)
            dedup_items: list[dict[str, Any]] = []
            seen_news_ids: set[str] = set()
            seen_news_keys: set[str] = set()
            for row in items:
                news_id = str(row.get("news_id") or "")
                if not news_id:
                    continue
                dedupe_key = news_dedupe_key(row)
                if news_id in seen_news_ids or dedupe_key in seen_news_keys:
                    continue
                seen_news_ids.add(news_id)
                seen_news_keys.add(dedupe_key)
                dedup_items.append(row)
                if len(dedup_items) >= max_news:
                    break

            for rank, row in enumerate(dedup_items, start=1):
                news_items[row["news_id"]] = {
                    "news_id": row["news_id"],
                    "market": row["market"],
                    "source": row["source"],
                    "source_type": row["source_type"],
                    "title": row["title"],
                    "summary": row["summary"],
                    "url": row["url"],
                    "published_at": row["published_at"],
                    "sentiment": row["sentiment"],
                    "event_alpha": row["event_alpha"],
                    "src_weight": row["src_weight"],
                    "novelty": row["novelty"],
                    "decay": row["decay"],
                    "raw_payload": row.get("raw_payload", {}),
                }

                sector_news_rows.append(
                    {
                        "sector_id": sector_id,
                        "news_id": row["news_id"],
                        "relevance_score": float(round(row["relevance_score"], 6)),
                        "quality_score": float(round(row["quality_score"], 6)),
                        "impact": float(round(row["impact"], 6)),
                        "sentiment_label": sentiment_label(row["sentiment"]),
                        "why_related": row["why_related"],
                        "rank": rank,
                    }
                )

        return list(news_items.values()), sector_news_rows

    def _score_news_by_sector(
        self,
        market: str,
        trade_date: date,
        sector_map_df: pd.DataFrame,
        sector_name_map: dict[str, str],
        news_input_rows: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if not self.cfg.strategy.news_f6.enabled:
            return {k: self._empty_news_bucket() for k in sector_name_map}

        lookback_days = self.cfg.strategy.news_f6.lookback_days
        start_date = trade_date - timedelta(days=lookback_days)

        filtered_news = []
        for row in news_input_rows:
            pub_dt = parse_dt(row.get("published_at"))
            if pub_dt is None:
                continue
            if pub_dt.date() < start_date or pub_dt.date() > trade_date:
                continue
            row = row.copy()
            row["published_at"] = pub_dt.isoformat()
            if "sentiment" not in row or row["sentiment"] is None:
                row["sentiment"] = lexical_sentiment(row.get("title", "") + " " + row.get("summary", ""))
            if "event_alpha" not in row or row["event_alpha"] is None:
                row["event_alpha"] = lexical_event_alpha(row.get("title", "") + " " + row.get("summary", ""))
            filtered_news.append(row)

        filtered_news = attach_novelty(filtered_news)

        if not filtered_news:
            return {k: self._empty_news_bucket() for k in sector_name_map}

        prepared_news: list[tuple[dict[str, Any], str, set[str]]] = []
        for n in filtered_news:
            text = (n.get("title", "") + " " + n.get("summary", "")).lower()
            prepared_news.append((n, text, tokenize(text)))

        symbol_name_lookup = (
            sector_map_df[["sector_id", "symbol", "symbol_name"]]
            .fillna("")
            .groupby("sector_id")
            .agg({"symbol": list, "symbol_name": list})
            .to_dict(orient="index")
        )

        bucket: dict[str, dict[str, Any]] = {}
        for sector_id, sector_name in sector_name_map.items():
            kw = {sector_name.lower()}
            info = symbol_name_lookup.get(sector_id, {"symbol": [], "symbol_name": []})
            for sym in info.get("symbol", [])[:20]:
                kw.add(str(sym).lower())
            for nm in info.get("symbol_name", [])[:20]:
                if nm:
                    kw.add(str(nm).lower())
            kw_tokens = set()
            for k in kw:
                kw_tokens.update(tokenize(k))

            scored_rows = []
            for n, text, text_tokens in prepared_news:
                entity_score = entity_match_score(text, kw)
                semantic_score = semantic_similarity_tokens(text_tokens, kw_tokens)
                relevance = 0.6 * entity_score + 0.4 * semantic_score

                src_type = n.get("source_type", "rss")
                src_weight = source_weight(src_type, n.get("source"), self.cfg)
                novelty = float(np.clip(n.get("novelty", 1.0), 0.0, 1.0))
                pub_dt = parse_dt(n.get("published_at"))
                if pub_dt is None:
                    continue
                hours = max(0.0, (datetime.combine(trade_date, datetime.min.time()) - pub_dt).total_seconds() / 3600.0)
                decay = math.exp(-hours / max(self.cfg.strategy.news_f6.decay_tau_hours, 1))
                sentiment = float(n.get("sentiment", 0.0))
                event_alpha = float(n.get("event_alpha", 0.0))
                impact = relevance * src_weight * novelty * decay * (0.6 * sentiment + 0.4 * event_alpha)
                quality = src_weight * novelty * decay

                scored_rows.append(
                    {
                        "news_id": n.get("news_id"),
                        "market": market,
                        "source": n.get("source", "rss"),
                        "source_type": src_type,
                        "title": n.get("title", ""),
                        "summary": n.get("summary", ""),
                        "url": n.get("url", ""),
                        "published_at": n.get("published_at"),
                        "sentiment": sentiment,
                        "event_alpha": event_alpha,
                        "src_weight": src_weight,
                        "novelty": novelty,
                        "decay": decay,
                        "raw_payload": n,
                        "relevance_score": relevance,
                        "quality_score": quality,
                        "impact": impact,
                        "why_related": explain_relation(entity_score, semantic_score),
                    }
                )

            rows = [
                r
                for r in scored_rows
                if r["relevance_score"] >= self.cfg.strategy.news_f6.relevance_min
                and r["quality_score"] >= self.cfg.strategy.news_f6.quality_min
            ]
            rows = dedupe_news_candidates(rows)

            if not rows:
                bucket[sector_id] = self._empty_news_bucket()
                continue

            one_day = [r for r in rows if age_days(trade_date, r["published_at"]) <= 1]
            three_day = [r for r in rows if age_days(trade_date, r["published_at"]) <= 3]
            seven_day = [r for r in rows if age_days(trade_date, r["published_at"]) <= 7]

            impact_1d = sum(r["impact"] for r in one_day)
            impact_3d = sum(r["impact"] for r in three_day)
            impact_7d = sum(r["impact"] for r in seven_day)
            buzz = math.log(1 + len(one_day))
            disagreement = float(np.std([r["sentiment"] for r in one_day], ddof=0)) if len(one_day) > 1 else 0.0
            rumor_penalty = float(
                np.mean([1.0 if r["src_weight"] < 0.7 else 0.0 for r in one_day])
            ) if one_day else 0.0

            sw = self.cfg.strategy.news_f6.score_weights
            f6_raw = (
                sw.impact_1d * impact_1d
                + sw.impact_3d * impact_3d
                + sw.impact_7d * impact_7d
                + sw.buzz * buzz
                + sw.disagreement * disagreement
                + sw.rumor_penalty * rumor_penalty
            )

            bucket[sector_id] = {
                "f6_raw": f6_raw,
                "impact_1d": impact_1d,
                "impact_3d": impact_3d,
                "impact_7d": impact_7d,
                "buzz": buzz,
                "disagreement": disagreement,
                "rumor_penalty": rumor_penalty,
                "rows": rows,
            }

        for sector_id in sector_name_map:
            if sector_id not in bucket:
                bucket[sector_id] = self._empty_news_bucket()

        return bucket

    def _infer_regime_probabilities(self, sector_df: pd.DataFrame) -> dict[str, float | str]:
        cfg = self.cfg.strategy.regime
        if sector_df.empty:
            return {"state": "Turbulence", "score": 0.0, "p_trend": 0.0, "p_rot": 0.0, "p_turb": 1.0}
        if not cfg.enabled:
            return {"state": "Rotation", "score": 0.0, "p_trend": 0.0, "p_rot": 1.0, "p_turb": 0.0}

        trend_strength = float(rank_pct_01(sector_df["f1_short"]).mean())
        breadth = float(np.clip(sector_df["breadth_pct"].mean(), 0.0, 1.0))
        crowding = float(np.clip(sector_df["crowding_raw"].mean(), 0.0, 1.0))
        rotation_speed = float(np.nanmean(np.abs(sector_df["score_delta_5d_raw"])))
        speed_norm = min(rotation_speed / max(cfg.rotation_speed_cap, EPSILON), 1.0)

        vol_inv = max(0.0, 1.0 - crowding)
        rot_inv = max(0.0, 1.0 - speed_norm)

        w = cfg.score_weights
        score = (
            w.trend_strength * trend_strength
            + w.breadth * breadth
            + w.vol_inv * vol_inv
            + w.rot_inv * rot_inv
        )
        v2 = self.cfg.strategy.v2
        p_trend = float(sigmoid(v2.regime_sigmoid_k * (score - v2.regime_trend_center)))
        p_turb = float(sigmoid(v2.regime_sigmoid_k * (v2.regime_turb_center - score)))
        p_rot = max(0.0, 1.0 - p_trend - p_turb)
        total = p_trend + p_rot + p_turb
        if total > EPSILON:
            p_trend /= total
            p_rot /= total
            p_turb /= total
        else:
            p_trend, p_rot, p_turb = 0.0, 1.0, 0.0
        if p_turb >= p_trend and p_turb >= p_rot:
            state = "Turbulence"
        elif p_trend >= p_rot:
            state = "Trend"
        else:
            state = "Rotation"
        return {
            "state": state,
            "score": float(score),
            "p_trend": float(p_trend),
            "p_rot": float(p_rot),
            "p_turb": float(p_turb),
        }

    def _infer_regime_state(self, sector_df: pd.DataFrame) -> tuple[str, float]:
        regime = self._infer_regime_probabilities(sector_df)
        return str(regime["state"]), float(regime["score"])

    @staticmethod
    def _empty_news_bucket() -> dict[str, Any]:
        return {
            "f6_raw": 0.0,
            "impact_1d": 0.0,
            "impact_3d": 0.0,
            "impact_7d": 0.0,
            "buzz": 0.0,
            "disagreement": 0.0,
            "rumor_penalty": 0.0,
            "rows": [],
        }


def safe(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def sigmoid(value: Any):
    clipped = np.clip(np.asarray(value, dtype=float), -50.0, 50.0)
    out = 1.0 / (1.0 + np.exp(-clipped))
    if isinstance(value, pd.Series):
        return pd.Series(out, index=value.index)
    if np.isscalar(value):
        return float(out)
    return out


def linear_slope(series: pd.Series, lookback: int) -> float:
    s = pd.Series(series).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    need = max(int(lookback), 2)
    if len(s) < need:
        return 0.0
    y = s.tail(need).values
    x = np.arange(len(y), dtype=float)
    if np.nanstd(y) < EPSILON:
        return 0.0
    try:
        return float(np.polyfit(x, y, 1)[0])
    except Exception:
        return 0.0


def to_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def robust_zscore(series: pd.Series) -> pd.Series:
    s = pd.Series(series).astype(float).replace([np.inf, -np.inf], np.nan)
    if s.isna().all():
        return pd.Series(np.zeros(len(s)), index=s.index)
    med = float(np.nanmedian(s.values))
    mad = float(np.nanmedian(np.abs(s.values - med)))
    if mad > EPSILON:
        scale = 1.4826 * mad
        clipped = s.clip(med - 3 * scale, med + 3 * scale)
    else:
        clipped = s.copy()
    mean = float(np.nanmean(clipped.values))
    std = float(np.nanstd(clipped.values))
    if std < EPSILON:
        return pd.Series(np.zeros(len(s)), index=s.index)
    z = (clipped - mean) / std
    return z.fillna(0.0)


def minmax_01(series: pd.Series) -> pd.Series:
    s = pd.Series(series).astype(float)
    min_v = s.min()
    max_v = s.max()
    if max_v - min_v < EPSILON:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return (s - min_v) / (max_v - min_v)


def rank_pct_01(series: pd.Series) -> pd.Series:
    s = pd.Series(series).astype(float)
    if s.empty:
        return s
    rank = s.rank(method="average", pct=True).fillna(0.5)
    return rank.clip(lower=0.0, upper=1.0)


def percentile_rank(series: pd.Series, value: float, higher_better: bool) -> float:
    s = pd.Series(series).astype(float).dropna()
    if s.empty:
        return 0.5
    if higher_better:
        return float((s > value).mean())
    return float((s < value).mean())


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int):
    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = (high - low).abs()
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).rolling(period).sum() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).rolling(period).sum() / atr.replace(0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(period).mean().fillna(0.0)
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def source_weight(source_type: str, source: str | None, cfg: AppConfig) -> float:
    st = (source_type or "rss").lower()
    if st == "exchange":
        return cfg.strategy.news_f6.source_weight.exchange
    if st == "regulatory":
        return cfg.strategy.news_f6.source_weight.regulatory
    if st == "rss_other":
        return cfg.strategy.news_f6.source_weight.rss_other
    if st == "rss_major":
        return cfg.strategy.news_f6.source_weight.rss_major
    src = (source or "").lower()
    if any(k in src for k in MAJOR_RSS_HINTS):
        return cfg.strategy.news_f6.source_weight.rss_major
    return cfg.strategy.news_f6.source_weight.rss_other


def lexical_sentiment(text: str) -> float:
    lower = text.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in lower)
    neg = sum(1 for w in NEGATIVE_WORDS if w in lower)
    if pos == 0 and neg == 0:
        return 0.0
    return max(-1.0, min(1.0, (pos - neg) / max(pos + neg, 1)))


def lexical_event_alpha(text: str) -> float:
    lower = text.lower()
    pos_event = ["guidance", "order", "approval", "policy", "upgraded", "中标", "获批", "增持", "回购"]
    neg_event = ["lawsuit", "investigation", "downgrade", "risk", "处罚", "诉讼", "减持", "违约"]
    pos = sum(1 for w in pos_event if w in lower)
    neg = sum(1 for w in neg_event if w in lower)
    if pos == 0 and neg == 0:
        return 0.0
    return max(-1.0, min(1.0, (pos - neg) / max(pos + neg, 1)))


def tokenize(text: str) -> set[str]:
    return {m.group(0).lower() for m in TOKEN_RE.finditer(text or "")}


def entity_match_score(text: str, keywords: set[str]) -> float:
    if not keywords:
        return 0.0
    matched = sum(1 for k in keywords if k and k in text)
    return min(1.0, matched / max(1, min(len(keywords), 12)))


def semantic_similarity(text: str, keywords: set[str]) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    kw_tokens = set()
    for k in keywords:
        kw_tokens.update(tokenize(k))
    return semantic_similarity_tokens(tokens, kw_tokens)


def semantic_similarity_tokens(tokens: set[str], kw_tokens: set[str]) -> float:
    if not kw_tokens:
        return 0.0
    inter = len(tokens & kw_tokens)
    union = len(tokens | kw_tokens)
    return inter / union if union > 0 else 0.0


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / union if union > 0 else 0.0


def attach_novelty(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows

    enriched: list[dict[str, Any]] = []
    seen_tokens: list[set[str]] = []
    sorted_rows = sorted(rows, key=lambda x: str(x.get("published_at", "")))
    for raw in sorted_rows:
        row = raw.copy()
        text = f"{row.get('title', '')} {row.get('summary', '')}"
        current_tokens = tokenize(text)
        provided = row.get("novelty")
        if provided is not None:
            try:
                row["novelty"] = float(np.clip(float(provided), 0.0, 1.0))
            except Exception:
                row["novelty"] = None
        else:
            row["novelty"] = None

        if row["novelty"] is None:
            max_sim = 0.0
            for prev_tokens in seen_tokens[-300:]:
                max_sim = max(max_sim, jaccard_similarity(current_tokens, prev_tokens))
            row["novelty"] = float(np.clip(1.0 - max_sim, 0.0, 1.0))

        seen_tokens.append(current_tokens)
        enriched.append(row)
    return enriched


def news_dedupe_key(row: dict[str, Any]) -> str:
    source = str(row.get("source") or "").strip().lower()
    title = " ".join(str(row.get("title") or "").strip().lower().split())
    url = str(row.get("url") or "").strip().rstrip("/").lower()
    dt = parse_dt(row.get("published_at"))
    day = dt.date().isoformat() if dt is not None else str(row.get("published_at") or "")[:10]
    anchor = url or title
    return f"{source}|{anchor}|{day}"


def dedupe_news_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    ordered = sorted(
        rows,
        key=lambda x: (
            float(x.get("impact", 0.0)),
            float(x.get("relevance_score", 0.0)) + float(x.get("quality_score", 0.0)),
            str(x.get("published_at", "")),
        ),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in ordered:
        key = news_dedupe_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def explain_relation(entity_score: float, semantic_score: float) -> str:
    if entity_score >= 0.7 and semantic_score >= 0.4:
        return "Strong ticker/theme overlap with the sector."
    if entity_score >= 0.6:
        return "Mentioned key constituents in this sector."
    if semantic_score >= 0.35:
        return "Semantic match with sector theme keywords."
    return "Weak thematic relation; kept due to aggregate relevance threshold."


def relative_ret_by_window(row: pd.Series, window_days: int) -> float:
    if window_days <= 5:
        return safe(row.get("ret5"))
    if window_days <= 10:
        return safe(row.get("ret10"))
    if window_days <= 20:
        return safe(row.get("ret20"))
    if window_days <= 30:
        return safe(row.get("ret30"))
    return safe(row.get("ret60"))


def compute_window_return(series: pd.Series, window_days: int) -> float:
    if window_days <= 0:
        return 0.0
    if len(series) <= window_days:
        return 0.0
    base = series.iloc[-(window_days + 1)]
    current = series.iloc[-1]
    if abs(base) < EPSILON:
        return 0.0
    return float(current / base - 1.0)


def compute_window_return_with_offset(series: pd.Series, window_days: int, offset_days: int) -> float:
    if window_days <= 0 or offset_days <= 0:
        return 0.0
    need = window_days + offset_days
    if len(series) <= need:
        return 0.0
    current_idx = len(series) - 1 - offset_days
    base_idx = current_idx - window_days
    if current_idx < 0 or base_idx < 0:
        return 0.0
    current = series.iloc[current_idx]
    base = series.iloc[base_idx]
    if abs(base) < EPSILON:
        return 0.0
    return float(current / base - 1.0)


def parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    for fmt in [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]:
        try:
            return datetime.strptime(text[:19], fmt)
        except Exception:
            pass
    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def age_days(trade_date: date, published_at: str) -> int:
    dt = parse_dt(published_at)
    if dt is None:
        return 999
    return max(0, (trade_date - dt.date()).days)


def sentiment_label(value: float) -> str:
    if value > 0.15:
        return "positive"
    if value < -0.15:
        return "negative"
    return "neutral"
