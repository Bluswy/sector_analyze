from __future__ import annotations

from datetime import date
import logging
from pathlib import Path

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.config import load_config
from app.db import Database
from app.models import (
    ConfigVersionResponse,
    Market,
    RefreshJobStartResponse,
    RefreshJobStatusResponse,
    SectorNewsResponse,
    SectorTopResponse,
    SnapshotResponse,
    StockTopResponse,
    TopSectorTrendResponse,
)
from app.providers import MarketDataProvider
from app.refresh_engine import RefreshEngine
from app.refresh_tasks import RefreshTaskManager
from app.repository import Repository
from app.service import MonitorService
from app.strategy_engine import StrategyEngine


def create_app(config_dir: Path | None = None) -> FastAPI:
    loaded = load_config(config_dir)
    cfg = loaded.config

    logging.basicConfig(level=getattr(logging, cfg.app.log_level.upper(), logging.INFO))

    db = Database(cfg.storage.sqlite_path)
    repo = Repository(db)
    provider = MarketDataProvider(cfg)
    strategy = StrategyEngine(cfg)
    refresh_engine = RefreshEngine(cfg, repo, provider, strategy)
    service = MonitorService(loaded, repo, provider, refresh_engine)
    refresh_tasks = RefreshTaskManager(service)

    app = FastAPI(
        title="Sector Analyze API",
        version="0.2.0",
        description=(
            "Unified API for A/HK/US sector monitoring. "
            "All thresholds are config-driven from YAML and may vary across environments."
        ),
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )

    app.state.loaded_config = loaded
    app.state.service = service
    app.state.refresh_tasks = refresh_tasks

    base_path = cfg.api.base_path.rstrip("/")
    router = APIRouter(prefix=base_path)

    @router.get("/snapshot", response_model=SnapshotResponse, tags=["snapshot"])
    def get_snapshot(date_value: date | None = Query(default=None, alias="date")) -> SnapshotResponse:
        return service.snapshot(date_value)

    @router.get("/markets/{market}/sectors/top", response_model=SectorTopResponse, tags=["sector"])
    def get_top_sectors(
        market: Market,
        date_value: date | None = Query(default=None, alias="date"),
        limit: int | None = Query(default=None, ge=1),
    ) -> SectorTopResponse:
        return service.top_sectors(market, date_value, limit)

    @router.get("/markets/{market}/sectors/hot", response_model=SectorTopResponse, tags=["sector"])
    def get_hot_sectors(
        market: Market,
        date_value: date | None = Query(default=None, alias="date"),
        limit: int | None = Query(default=None, ge=1),
    ) -> SectorTopResponse:
        return service.hot_sectors(market, date_value, limit)

    @router.get(
        "/markets/{market}/sectors/top/trends",
        response_model=TopSectorTrendResponse,
        tags=["sector"],
    )
    def get_top_sector_trends(
        market: Market,
        date_value: date | None = Query(default=None, alias="date"),
        limit: int | None = Query(default=None, ge=1),
        lookback_days: int | None = Query(default=60, ge=1, le=365),
    ) -> TopSectorTrendResponse:
        return service.top_sector_trends(market, date_value, limit, lookback_days)

    @router.get(
        "/markets/{market}/sectors/{sector_id}/stocks/top",
        response_model=StockTopResponse,
        tags=["stock"],
    )
    def get_top_stocks(
        market: Market,
        sector_id: str,
        date_value: date | None = Query(default=None, alias="date"),
        limit: int | None = Query(default=None, ge=1),
    ) -> StockTopResponse:
        return service.top_stocks(market, sector_id, date_value, limit)

    @router.get(
        "/markets/{market}/sectors/{sector_id}/news",
        response_model=SectorNewsResponse,
        tags=["news"],
    )
    def get_sector_news(
        market: Market,
        sector_id: str,
        date_value: date | None = Query(default=None, alias="date"),
        limit: int | None = Query(default=None, ge=1),
        lookback_days: int | None = Query(default=None, ge=1, le=30),
    ) -> SectorNewsResponse:
        return service.sector_news(market, sector_id, date_value, limit, lookback_days)

    @router.post("/refresh/daily", tags=["refresh"])
    def refresh_daily(
        date_value: date | None = Query(default=None, alias="date"),
        market: Market | None = Query(default=None),
        force: bool = Query(default=False),
    ) -> dict:
        return service.refresh_daily(date_value, market, force=force)

    @router.post("/refresh/daily/async", response_model=RefreshJobStartResponse, tags=["refresh"])
    def refresh_daily_async(
        date_value: date | None = Query(default=None, alias="date"),
        market: Market | None = Query(default=None),
        force: bool = Query(default=False),
    ) -> RefreshJobStartResponse:
        job = refresh_tasks.submit(as_of=date_value, market=market, force=force)
        return RefreshJobStartResponse(
            job_id=job.job_id,
            status=job.status,
            query_date=job.query_date,
            markets=job.markets,
            created_at=job.created_at,
        )

    @router.get("/refresh/jobs/{job_id}", response_model=RefreshJobStatusResponse, tags=["refresh"])
    def refresh_job_status(job_id: str) -> RefreshJobStatusResponse:
        job = refresh_tasks.get(job_id)
        if job is None:
            return RefreshJobStatusResponse(
                job_id=job_id,
                status="not_found",
                query_date="",
                markets=[],
                created_at="",
                updated_at="",
                result=None,
                error="job not found",
            )
        return RefreshJobStatusResponse(
            job_id=job.job_id,
            status=job.status,
            query_date=job.query_date,
            markets=job.markets,
            created_at=job.created_at,
            updated_at=job.updated_at,
            result=job.result,
            error=job.error,
        )

    @router.get("/meta/config-version", response_model=ConfigVersionResponse, tags=["meta"])
    def get_config_version() -> ConfigVersionResponse:
        return service.config_version()

    @router.get("/meta/trading-date", tags=["meta"])
    def get_effective_trading_date(
        market: Market,
        date_value: date | None = Query(default=None, alias="date"),
    ) -> dict[str, object]:
        query_date = date_value or provider.market_local_date(market.value)
        date_ctx = provider.resolve_refresh_trade_date(market.value, query_date)
        effective_date = date_ctx["effective_trade_date"]
        has_snapshot = repo.has_strategy_snapshot(market.value, effective_date)
        return {
            "market": market.value,
            "query_date": query_date.isoformat(),
            "effective_trade_date": effective_date.isoformat(),
            "market_timezone": str(date_ctx["market_timezone"]),
            "market_local_date": str(date_ctx["market_local_date"].isoformat()),
            "is_query_trade_day": bool(date_ctx["is_reference_trade_day"]),
            "used_previous_trade_day": bool(date_ctx["used_previous_trade_day"]),
            "has_strategy_snapshot": has_snapshot,
            "refresh_enabled": (not has_snapshot),
        }

    @router.get("/openapi.json", include_in_schema=False)
    def openapi_json() -> JSONResponse:
        return JSONResponse(app.openapi())

    app.include_router(router)

    templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard(request: Request):
        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "api_base_path": base_path,
                "default_market": cfg.dashboard.default_market,
            },
        )

    @app.get("/docs", include_in_schema=False)
    def docs() -> HTMLResponse:
        return get_swagger_ui_html(
            openapi_url=f"{base_path}/openapi.json",
            title="Sector Analyze API Docs",
        )

    return app


app = create_app()
