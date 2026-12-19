from __future__ import annotations

import copy
from typing import Any

import polars as pl
import pytest

import argdex
from argdex import _client

from .conftest import API_KEY, CATALOG, FakeServer, json_response


def client(server: FakeServer) -> argdex.Client:
    return argdex.Client(API_KEY, transport=server.transport())


def test_whoami(server: FakeServer) -> None:
    with client(server) as c:
        info = c.whoami()
    assert info == argdex.KeyInfo(user_id=2, username="alice", api_key_id=7, permissions=("kr", "live.qnt"))


def test_datasets(server: FakeServer) -> None:
    with client(server) as c:
        datasets = c.datasets()
    assert [d.code for d in datasets] == [
        "kr.stocks.ohlcv_1d",
        "us.stocks.free_float",
        "live.qnt.ohlcv_1m",
        "live.qnt.ohlcv_5m",
    ]
    bars, free_float, live, live_5m = datasets
    assert bars.shape == argdex.Shape.TIMESERIES
    assert bars.granted
    assert not bars.is_live
    assert bars.known is None
    assert free_float.shape == argdex.Shape.ASOF
    assert free_float.known == "known_date"
    assert not free_float.granted
    assert live.is_live
    assert live.all_symbols
    assert not live_5m.all_symbols


def test_schema_types() -> None:
    with argdex.Client(API_KEY, transport=FakeServer().transport()) as c:
        assert c.dataset("kr.stocks.ohlcv_1d").schema == pl.Schema(
            {
                "symbol": pl.String,
                "date": pl.Date,
                "open": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )
        assert c.dataset("us.stocks.free_float").schema["free_float"] == pl.Int64
        assert c.dataset("live.qnt.ohlcv_1m").schema["ts"] == pl.Datetime("ms", "UTC")


def test_server_additions_load(server: FakeServer) -> None:
    """Fields, shapes and column types this version does not know still load."""
    catalog: dict[str, Any] = copy.deepcopy(CATALOG)
    entry = catalog["datasets"][0]
    entry["shape"] = "orderbook"
    entry["new_field"] = {"anything": 1}
    entry["columns"].append({"name": "levels", "type": "decimal128", "nullable": True, "extra": True})
    server.routes["/v1/datasets"] = lambda _: json_response(200, catalog)
    with client(server) as c:
        d = c.dataset("kr.stocks.ohlcv_1d")
    assert d.shape == "orderbook"
    assert d.columns[-1].type == "decimal128"
    with pytest.raises(argdex.ArgdexError, match="upgrade"):
        _ = d.schema


def test_dataset_lookup_is_cached(server: FakeServer) -> None:
    with client(server) as c:
        for _ in range(3):
            assert c.dataset("kr.stocks.ohlcv_1d").code == "kr.stocks.ohlcv_1d"
    assert server.calls("/v1/datasets") == 1


def test_unknown_dataset_suggests(server: FakeServer) -> None:
    with client(server) as c, pytest.raises(argdex.UnknownDatasetError) as info:
        c.dataset("kr.stock.ohlcv_1d")
    assert info.value.code == "kr.stock.ohlcv_1d"
    assert info.value.suggestions[0] == "kr.stocks.ohlcv_1d"
    assert "did you mean 'kr.stocks.ohlcv_1d'" in str(info.value)


def test_unknown_dataset_refreshes_the_catalog(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset added to the server after the catalog was cached is found."""
    with client(server) as c:
        c.dataset("kr.stocks.ohlcv_1d")

        # Within the refresh interval, a miss does not refetch.
        with pytest.raises(argdex.UnknownDatasetError):
            c.dataset("kr.stocks.new_1d")
        assert server.calls("/v1/datasets") == 1

        catalog: dict[str, Any] = copy.deepcopy(CATALOG)
        added = copy.deepcopy(catalog["datasets"][0])
        added["code"] = "kr.stocks.new_1d"
        catalog["datasets"].append(added)
        server.routes["/v1/datasets"] = lambda _: json_response(200, catalog)
        monkeypatch.setattr(_client, "_CATALOG_REFRESH_INTERVAL", 0.0)

        assert c.dataset("kr.stocks.new_1d").code == "kr.stocks.new_1d"
    assert server.calls("/v1/datasets") == 2


def test_datasets_refreshes_the_cache(server: FakeServer) -> None:
    with client(server) as c:
        c.datasets()
        c.dataset("kr.stocks.ohlcv_1d")
    assert server.calls("/v1/datasets") == 1


@pytest.mark.anyio
async def test_async_client(server: FakeServer) -> None:
    async with argdex.AsyncClient(API_KEY, transport=server.transport()) as c:
        assert (await c.whoami()).username == "alice"
        assert len(await c.datasets()) == 4
        assert (await c.dataset("live.qnt.ohlcv_1m")).is_live
        with pytest.raises(argdex.UnknownDatasetError):
            await c.dataset("nope.nope.nope")
    assert server.calls("/v1/datasets") == 1
