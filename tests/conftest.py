"""A fake argdex server for tests: canned responses over httpx.MockTransport."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from typing import Any

import httpx
import polars as pl
import pytest

API_KEY = "ahk_test_0123456789abcdef"

BAR_COLUMNS = [
    {"name": "symbol", "type": "string", "nullable": False, "description": "Symbol"},
    {"name": "date", "type": "date", "nullable": False, "description": "Trading day"},
    {"name": "open", "type": "float64", "nullable": True},
    {"name": "close", "type": "float64", "nullable": True},
    {"name": "volume", "type": "float64", "nullable": True},
]

LIVE_BAR_COLUMNS = [
    {"name": "symbol", "type": "string", "nullable": False},
    {"name": "ts", "type": "timestamp_ms", "nullable": False},
    {"name": "open", "type": "float64", "nullable": True},
    {"name": "high", "type": "float64", "nullable": True},
    {"name": "low", "type": "float64", "nullable": True},
    {"name": "close", "type": "float64", "nullable": True},
    {"name": "volume", "type": "float64", "nullable": True},
    {"name": "final", "type": "bool", "nullable": False},
    {"name": "published_at", "type": "timestamp_ms", "nullable": False},
]

CATALOG: dict[str, Any] = {
    "datasets": [
        {
            "code": "kr.stocks.ohlcv_1d",
            "summary": "Korean stock daily bars",
            "description": "...",
            "path": "/v1/kr/stocks/ohlcv_1d",
            "permission": "kr.stocks.ohlcv_1d",
            "shape": "timeseries",
            "key": "symbol",
            "time": "date",
            "granted": True,
            "columns": BAR_COLUMNS,
        },
        {
            "code": "us.stocks.free_float",
            "summary": "US free float",
            "description": "...",
            "path": "/v1/us/stocks/free_float",
            "permission": "us.stocks.free_float",
            "shape": "asof",
            "key": "symbol",
            "time": "date",
            "known": "known_date",
            "granted": False,
            "columns": [
                {"name": "symbol", "type": "string", "nullable": False},
                {"name": "date", "type": "date", "nullable": False},
                {"name": "known_date", "type": "date", "nullable": False},
                {"name": "free_float", "type": "int64", "nullable": True},
            ],
        },
        {
            "code": "live.qnt.ohlcv_1m",
            "summary": "Live 1-minute bars",
            "description": "...",
            "path": "/v1/live",
            "permission": "live.qnt.ohlcv_1m",
            "shape": "live",
            "key": "symbol",
            "time": "ts",
            "all_symbols": True,
            "granted": True,
            "columns": LIVE_BAR_COLUMNS,
        },
        {
            "code": "live.qnt.ohlcv_5m",
            "summary": "Live 5-minute bars",
            "description": "...",
            "path": "/v1/live",
            "permission": "live.qnt.ohlcv_5m",
            "shape": "live",
            "key": "symbol",
            "time": "ts",
            "granted": True,
            "columns": LIVE_BAR_COLUMNS,
        },
    ]
}

WHOAMI = {"user_id": 2, "username": "alice", "api_key_id": 7, "permissions": ["kr", "live.qnt"]}

Handler = Callable[[httpx.Request], httpx.Response]


def json_response(status: int, body: Any, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        content=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )


def api_error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return json_response(status, {"error": {"code": code, "message": message}}, headers)


class FakeServer:
    """Routes requests by path to handlers and records every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.routes: dict[str, Handler] = {
            "/v1/datasets": lambda _: json_response(200, CATALOG),
            "/v1/whoami": lambda _: json_response(200, WHOAMI),
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self.routes.get(request.url.path)
        if handler is None:
            return api_error(404, "not_found", "resource not found")
        return handler(request)

    def calls(self, path: str) -> int:
        return sum(r.url.path == path for r in self.requests)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own ARGDEX_* settings out of the tests."""
    monkeypatch.delenv("ARGDEX_API_KEY", raising=False)
    monkeypatch.delenv("ARGDEX_BASE_URL", raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


ARROW = "application/vnd.apache.arrow.stream"


def arrow_response(frame: pl.DataFrame, cursor: str | None = None) -> httpx.Response:
    buf = io.BytesIO()
    frame.write_ipc_stream(buf, compression="zstd")
    headers = {"Content-Type": ARROW}
    if cursor is not None:
        headers["Argdex-Next-Cursor"] = cursor
    return httpx.Response(200, content=buf.getvalue(), headers=headers)


class FakeDataset:
    """Serves a frame like the server serves a dataset: filters, order, cursor pages.

    Like Postgres under a linguistic collation, it orders keys ignoring case,
    so tests can tell the client's own ordering from the server's.
    """

    def __init__(
        self, frame: pl.DataFrame, key: str = "symbol", time: str = "date", *, as_of: bool = False
    ) -> None:
        self.frame = frame
        self.key = key
        self.time = time
        self.as_of = as_of
        self.params: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Accept"] == ARROW
        p = dict(request.url.params)
        self.params.append(p)
        f = self.frame
        keys = p.get(self.key + "s", "").split(",") if self.key + "s" in p else []
        if keys:
            f = f.filter(pl.col(self.key).is_in(keys))
        day = pl.col(self.time).cast(pl.String)
        if self.as_of and "known_at" in p:
            f = f.filter(pl.col("known_date").cast(pl.String) <= p["known_at"])
        if self.as_of and "date" in p:
            # Per key, the value in effect on that day; the server refuses sort here.
            if "sort" in p:
                return api_error(400, "invalid_request", "sort applies to from/to")
            f = f.filter(day <= p["date"]).sort(self.time).group_by(self.key).last()
            return arrow_response(f.sort(pl.col(self.key).str.to_lowercase()).select(self.frame.columns))
        if "date" in p:
            f = f.filter(day == p["date"])
        if "from" in p:
            f = f.filter(day >= p["from"])
        if "to" in p:
            f = f.filter(day <= p["to"])
        desc = p.get("sort") == "desc"
        folded = pl.col(self.key).str.to_lowercase()
        if keys:
            f = f.sort([folded, pl.col(self.time)], descending=[False, desc])
        else:
            f = f.sort([pl.col(self.time), folded], descending=[desc, False])
        offset = int(p.get("cursor", "0"))
        limit = int(p.get("limit", "5000"))
        page = f.slice(offset, limit)
        more = offset + limit < f.height
        return arrow_response(page, str(offset + limit) if more else None)
