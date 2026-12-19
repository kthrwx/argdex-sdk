from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import polars as pl
import pytest

import argdex

from .conftest import API_KEY, FakeDataset, FakeServer, json_response

BARS_PATH = "/v1/kr/stocks/ohlcv_1d"
FLOAT_PATH = "/v1/us/stocks/free_float"
D = dt.date

BAR_SCHEMA = pl.Schema(
    {"symbol": pl.String, "date": pl.Date, "open": pl.Float64, "close": pl.Float64, "volume": pl.Float64}
)


def bars(symbols: list[str], days: list[dt.date]) -> pl.DataFrame:
    rows = [
        {"symbol": s, "date": d, "open": float(i), "close": float(i) + 0.5, "volume": None if i % 3 else 1.0}
        for i, (s, d) in enumerate((s, d) for s in symbols for d in days)
    ]
    return pl.DataFrame(rows, schema=BAR_SCHEMA)


DAYS = [D(2026, 12, 9), D(2026, 12, 10), D(2026, 12, 11)]


@pytest.fixture
def data(server: FakeServer) -> FakeDataset:
    fake = FakeDataset(bars(["005930", "000660", "0101N0"], DAYS))
    server.routes[BARS_PATH] = fake
    return fake


@pytest.fixture
def client(server: FakeServer) -> argdex.Client:
    return argdex.Client(API_KEY, transport=server.transport())


def test_get_one_symbol(client: argdex.Client, data: FakeDataset) -> None:
    df = client.get("kr.stocks.ohlcv_1d", "005930", start="2026-12-10")
    assert df.schema == BAR_SCHEMA
    assert df["date"].to_list() == DAYS[1:]
    assert df["symbol"].unique().to_list() == ["005930"]
    assert data.params == [{"from": "2026-12-10", "symbols": "005930", "limit": "50000"}]


def test_parameters_map_to_the_api(client: argdex.Client, data: FakeDataset) -> None:
    client.get("kr.stocks.ohlcv_1d", ["005930", "000660", "005930"], start=D(2026, 1, 2), end=D(2026, 12, 31))
    client.get("kr.stocks.ohlcv_1d", date=dt.datetime(2026, 12, 11), sort="desc", page_size=10)
    assert data.params == [
        {
            "from": "2026-01-02",
            "to": "2026-12-31",
            "symbols": "005930,000660",
            "limit": "50000",
        },
        {"sort": "desc", "date": "2026-12-11", "limit": "10"},
    ]


def test_pages_are_followed_and_joined(client: argdex.Client, data: FakeDataset) -> None:
    df = client.get("kr.stocks.ohlcv_1d", ["005930", "000660"], page_size=4)
    assert df.height == 6
    assert [p.get("cursor") for p in data.params] == [None, "4"]


def test_order_is_bytewise_whatever_the_server_collation(server: FakeServer) -> None:
    # The server sorts ignoring case (abc before ABD); the client by bytes.
    server.routes[BARS_PATH] = FakeDataset(bars(["abc", "ABD", "ABC"], DAYS[:1]))
    with argdex.Client(API_KEY, transport=server.transport()) as c:
        with_keys = c.get("kr.stocks.ohlcv_1d", ["abc", "ABD", "ABC"])
        cross_section = c.get("kr.stocks.ohlcv_1d", date="2026-12-09")
    assert with_keys["symbol"].to_list() == ["ABC", "ABD", "abc"]
    assert cross_section["symbol"].to_list() == ["ABC", "ABD", "abc"]


def test_descending_dates(client: argdex.Client, data: FakeDataset) -> None:
    df = client.get("kr.stocks.ohlcv_1d", ["005930", "000660"], sort="desc")
    assert df.select("symbol", "date").rows() == [
        ("000660", D(2026, 12, 11)), ("000660", D(2026, 12, 10)), ("000660", D(2026, 12, 9)),
        ("005930", D(2026, 12, 11)), ("005930", D(2026, 12, 10)), ("005930", D(2026, 12, 9)),
    ]  # fmt: skip
    df = client.get("kr.stocks.ohlcv_1d", start="2026-12-10", sort="desc")
    assert df["date"].to_list() == [D(2026, 12, 11)] * 3 + [D(2026, 12, 10)] * 3


def test_many_symbols_are_chunked(server: FakeServer) -> None:
    symbols = [f"S{i:03d}" for i in range(250)]
    data = FakeDataset(bars(symbols, DAYS[:1]))
    server.routes[BARS_PATH] = data
    with argdex.Client(API_KEY, transport=server.transport()) as c:
        df = c.get("kr.stocks.ohlcv_1d", reversed(symbols))
    assert [len(p["symbols"].split(",")) for p in data.params] == [100, 100, 50]
    assert df["symbol"].to_list() == symbols


def test_limit(client: argdex.Client, data: FakeDataset) -> None:
    df = client.get("kr.stocks.ohlcv_1d", "005930", sort="desc", limit=2)
    assert df["date"].to_list() == [D(2026, 12, 11), D(2026, 12, 10)]
    data.params.clear()
    df = client.get("kr.stocks.ohlcv_1d", ["005930", "000660"], limit=3, page_size=2)
    assert df.height == 3
    assert [p["limit"] for p in data.params] == ["2", "1"]


def test_empty_result_keeps_the_schema(client: argdex.Client, data: FakeDataset) -> None:
    df = client.get("kr.stocks.ohlcv_1d", "ZZZZZZ")
    assert df.is_empty()
    assert df.schema == BAR_SCHEMA


def test_nullable_integers_stay_exact(server: FakeServer) -> None:
    big = 9007199254740993  # above 2**53
    frame = pl.DataFrame(
        {"symbol": ["A", "A"], "date": DAYS[:2], "known_date": DAYS[:2], "free_float": [big, None]},
        schema={"symbol": pl.String, "date": pl.Date, "known_date": pl.Date, "free_float": pl.Int64},
    )
    server.routes[FLOAT_PATH] = FakeDataset(frame)
    with argdex.Client(API_KEY, transport=server.transport()) as c:
        df = c.get("us.stocks.free_float", "A", known_at="2026-12-31")
    assert df["free_float"].dtype == pl.Int64
    assert df["free_float"].to_list() == [big, None]

    pdf = argdex.to_pandas(df)
    assert str(pdf["free_float"].dtype) == "int64[pyarrow]"
    assert pdf["free_float"].iloc[0] == big


def test_as_of_date_query_is_one_row_per_symbol(server: FakeServer) -> None:
    # B: 100 from 12-09, revised to 110 for 12-10 but only known on 12-11.
    frame = pl.DataFrame(
        {
            "symbol": ["B", "B", "A"],
            "date": [D(2026, 12, 9), D(2026, 12, 10), D(2026, 12, 9)],
            "known_date": [D(2026, 12, 9), D(2026, 12, 11), D(2026, 12, 9)],
            "free_float": [100, 110, 5],
        },
        schema={"symbol": pl.String, "date": pl.Date, "known_date": pl.Date, "free_float": pl.Int64},
    )
    data = FakeDataset(frame, as_of=True)
    server.routes[FLOAT_PATH] = data
    with argdex.Client(API_KEY, transport=server.transport()) as c:
        then = c.get("us.stocks.free_float", ["B", "A"], date="2026-12-10", known_at="2026-12-10")
        now = c.get("us.stocks.free_float", ["B", "A"], date="2026-12-10")
        with pytest.raises(ValueError, match="one row per symbol"):
            c.get("us.stocks.free_float", "A", date="2026-12-10", sort="desc")
    assert data.params[0] == {
        "date": "2026-12-10",
        "known_at": "2026-12-10",
        "symbols": "B,A",
        "limit": "50000",
    }
    assert then.select("symbol", "free_float").rows() == [("A", 5), ("B", 100)]  # what was known then
    assert now.select("symbol", "free_float").rows() == [("A", 5), ("B", 110)]  # look-ahead


def test_iter_pages(client: argdex.Client, data: FakeDataset) -> None:
    pages = list(client.iter_pages("kr.stocks.ohlcv_1d", date="2026-12-11", page_size=2))
    assert [p.height for p in pages] == [2, 1]


def test_iter_pages_checks_arguments_at_once(client: argdex.Client, data: FakeDataset) -> None:
    with pytest.raises(ValueError, match="not both"):
        client.iter_pages("kr.stocks.ohlcv_1d", date="2026-12-11", start="2026-12-01")
    assert data.params == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "pass symbols, date, or start/end"),
        ({"symbols": "A", "date": "2026-12-11", "end": "2026-12-11"}, "not both"),
        ({"symbols": "A", "start": "2026-12-11", "end": "2026-12-01"}, "after end"),
        ({"symbols": "A", "known_at": "2026-12-11"}, "as-of datasets"),
        ({"symbols": "A", "sort": "up"}, "sort"),
        ({"symbols": "A", "limit": 0}, "limit"),
        ({"symbols": [f"S{i}" for i in range(101)], "limit": 5}, "chunks"),
        ({"symbols": "A", "page_size": 50_001}, "page_size"),
        ({"symbols": "A,B"}, "invalid symbol"),
        ({"symbols": []}, "empty"),
        ({"symbols": "A", "start": "2026-1-2"}, "YYYY-MM-DD"),
        ({"symbols": "A", "start": "2026-02-30"}, "YYYY-MM-DD"),
        ({"symbols": "A", "start": "20260102"}, "YYYY-MM-DD"),
        ({"symbols": "A", "start": dt.datetime(2026, 1, 2, 9, 30)}, "moment"),
        ({"symbols": "A", "start": dt.datetime(2026, 1, 2, tzinfo=dt.UTC)}, "moment"),
    ],
)
def test_invalid_arguments(
    client: argdex.Client, data: FakeDataset, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        client.get("kr.stocks.ohlcv_1d", **kwargs)
    assert data.params == []


def test_live_streams_are_not_fetched(client: argdex.Client) -> None:
    with pytest.raises(ValueError, match="live"):
        client.get("live.qnt.ohlcv_1m", "BTCUSDT")


def test_unknown_dataset(client: argdex.Client) -> None:
    with pytest.raises(argdex.UnknownDatasetError, match="did you mean"):
        client.get("kr.stocks.ohlcv_1", "005930")


def test_a_json_answer_is_an_error(client: argdex.Client, server: FakeServer) -> None:
    server.routes[BARS_PATH] = lambda _: json_response(200, {"results": []})
    with pytest.raises(argdex.ArgdexError, match="expected an Arrow response"):
        client.get("kr.stocks.ohlcv_1d", "005930")


def test_api_errors_pass_through(client: argdex.Client, server: FakeServer) -> None:
    server.routes[BARS_PATH] = lambda _: json_response(
        403, {"error": {"code": "forbidden", "message": "api key lacks permission kr.stocks.ohlcv_1d"}}
    )
    with pytest.raises(argdex.PermissionDeniedError, match="lacks permission"):
        client.get("kr.stocks.ohlcv_1d", "005930")


# --- async -------------------------------------------------------------------


@pytest.mark.anyio
async def test_async_get_matches_sync(server: FakeServer) -> None:
    symbols = [f"S{i:03d}" for i in range(250)]
    data = FakeDataset(bars(symbols, DAYS))
    server.routes[BARS_PATH] = data
    with argdex.Client(API_KEY, transport=server.transport()) as c:
        want = c.get("kr.stocks.ohlcv_1d", symbols, page_size=100)
    async with argdex.AsyncClient(API_KEY, transport=server.transport()) as ac:
        got = await ac.get("kr.stocks.ohlcv_1d", symbols, page_size=100)
        pages = [p async for p in ac.iter_pages("kr.stocks.ohlcv_1d", symbols[:3], page_size=4)]
    assert got.equals(want)
    assert got.height == 750
    assert [p.height for p in pages] == [4, 4, 1]


@pytest.mark.anyio
async def test_async_chunk_errors_are_not_grouped(server: FakeServer) -> None:
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if "S150" in request.url.params.get("symbols", ""):
            return json_response(400, {"error": {"code": "invalid_request", "message": "bad chunk"}})
        return FakeDataset(bars(["S000"], DAYS))(request)

    server.routes[BARS_PATH] = flaky
    async with argdex.AsyncClient(API_KEY, transport=server.transport()) as ac:
        with pytest.raises(argdex.BadRequestError, match="bad chunk"):
            await ac.get("kr.stocks.ohlcv_1d", [f"S{i:03d}" for i in range(250)])
