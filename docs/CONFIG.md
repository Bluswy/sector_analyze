# Configuration Guide

## Files
- `config/config.example.yaml`: committed defaults and structure.
- `config/config.local.yaml`: local secrets and environment override (gitignored).

## Load Order
1. `config/config.example.yaml`
2. `config/config.local.yaml` (overrides)

`config.local.yaml` is required. Service startup fails if the file is missing.

## Security
- Never commit real secrets.
- The service masks secrets in logs.
- `GET /api/v1/meta/config-version` exposes only hash and non-sensitive runtime mode.

## Core Policies
- `data_source.use_akshare` must be `false`.
- `data_source.hk_us_fundamental_mode` is `neutralized` until permissions are available.
- All strategy weights/thresholds are loaded from YAML at startup.
- Strategy sub-component weights are also configurable:
  - `strategy.sector_factor_components` (`F2/F3/F4/F5` internals)
  - `strategy.stock_factor_components` (`S1/S2/S3/S4/S5` internals)
  - `strategy.signals.short_term` and `strategy.signals.long_term` thresholds
  - `strategy.regime` (Trend/Rotation/Turbulence state thresholds + state-specific short/long blend)
- Sector trend now has dual horizons:
  - `strategy.trend.short_ma_windows` (default `[5, 10]`)
  - `strategy.trend.ma_windows` for long horizon (default `[20, 30, 60]`)
  - `strategy.trend.min_history_days` controls minimum bars required for indicator stability.
  - `strategy.trend.score_blend` controls composite score mix.
- Sector candidate pool controls:
  - `strategy.sector_selection.min_symbols_per_sector` sets minimum tradable constituents needed per sector.
  - `refresh.max_sectors=0` means no cap and will attempt all available sectors from provider.
  - `refresh.max_symbols_per_sector` controls per-sector constituent fetch size.
- News source controls:
  - `news_sources.enable_exchange_scrapers` enables exchange announcement crawling (CNInfo / HKEXnews / SEC EDGAR).
  - `news_sources.request_timeout_sec` sets per-request timeout.
  - `news_sources.max_items_per_source` caps per-source fetch size.
  - `news_sources.sec_user_agent` is used when requesting SEC EDGAR feeds.
- Config changes require service restart.

## Persistence
- SQLite database path is configured by `storage.sqlite_path`.
- Refresh is incremental by market/symbol, not full daily reload.
- `refresh.max_sectors` limits per-market sector universe pull size for each refresh batch.

## Refresh
- Trigger manually: `POST /api/v1/refresh/daily`
- Optional params:
  - `market`: `A|HK|US`
  - `date`: `YYYY-MM-DD`
- `refresh.use_synthetic_fallback` must stay `false`; startup validation blocks synthetic/mock mode.
- For one-time backfill with explicit scope controls, use:
```bash
python scripts/backfill_full_universe.py --markets A,HK,US --max-sectors 30 --max-symbols-per-sector 8
```
`max-sectors=0` means no sector cap and may take significantly longer on first run.

- For THS full-sector listing + target-sector selection + backfill:
```bash
python scripts/select_ths_sectors_and_backfill.py --markets A,HK,US --target-sectors 500 --max-symbols-per-sector 8
```
This will save full/dedup/selected sector lists under `data/ths_sector_catalog/<timestamp>/`.

## Run
```bash
uvicorn app.main:app --reload
```

## Validate
- `GET /api/v1/meta/config-version`
- `POST /api/v1/refresh/daily`
- `GET /api/v1/snapshot`

## Response Explainability
- Sector responses include:
  - `selection_reasons` (top 3 strategy-driven reasons)
  - `news_reasons` (top 3 message-driven reasons)
- Stock responses include:
  - `signal_reasons` (label explanation for buy/watch/reduce/sell)
