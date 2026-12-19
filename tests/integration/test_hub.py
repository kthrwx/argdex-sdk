"""Integration tests against a running argdex server.

Skipped unless ARGDEX_TEST_API_KEY is set (ARGDEX_TEST_BASE_URL picks the
server). They check contracts, not values, so they hold for
any data: every column has its catalogued type, a query gives the same rows
however it is split into chunks and pages, and as-of data respects known_at.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
from collections.abc import Iterator

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import argdex

KEY = os.environ.get("ARGDEX_TEST_API_KEY", "")
BASE_URL = os.environ.get("ARGDEX_TEST_BASE_URL") or None

pytestmark = pytest.mark.skipif(not KEY, reason="ARGDEX_TEST_API_KEY not set")

DAILY = ("kr.stocks.ohlcv_1d", "us.stocks.ohlcv_1d")
"""Datasets with many symbols a day, for chunking; the first granted is used."""


@pytest.fixture(scope="module")
def client() -> Iterator[argdex.Client]:
    with argdex.Client(KEY, base_url=BASE_URL) as c:
        yield c


def granted(client: argdex.Client, code: str) -> argdex.Dataset:
    d = client.dataset(code)
    if not d.granted:
        pytest.skip(f"the key lacks {code}")
    return d


def latest(client: argdex.Client, d: argdex.Dataset) -> pl.DataFrame:
    """Recent rows of a dataset, latest first; the whole history if there are none lately."""
    for start in (dt.date.today() - dt.timedelta(days=60), dt.date(1990, 1, 1)):
        df = client.get(d.code, start=start, sort="desc", limit=500)
        if not df.is_empty():
            return df
    pytest.fail(f"{d.code} has no rows")


def busiest_day(client: argdex.Client) -> tuple[argdex.Dataset, dt.date, pl.DataFrame]:
    for code in DAILY:
        d = client.dataset(code)
        if d.granted:
            day = latest(client, d)[d.time][0]
            return d, day, client.get(code, date=day)
    pytest.skip("the key lacks every dataset of " + ", ".join(DAILY))


def test_whoami(client: argdex.Client) -> None:
    me = client.whoami()
    assert me.permissions


def test_every_dataset_has_its_catalogued_types(client: argdex.Client) -> None:
    datasets = [d for d in client.datasets() if d.granted and not d.is_live]
    if not datasets:
        pytest.skip("the key grants no REST dataset")
    for d in datasets:
        df = latest(client, d)
        assert df.schema == d.schema, d.code
        assert df[d.time].is_sorted(descending=True), d.code


def test_chunks_give_the_same_rows(client: argdex.Client) -> None:
    d, day, whole = busiest_day(client)
    symbols = whole[d.key].to_list()
    assert symbols == sorted(symbols), "rows are ordered by symbol, bytewise"
    if len(symbols) <= 100:
        pytest.skip(f"{d.code} has only {len(symbols)} symbols on {day}")
    # Reversed: the result's order must not depend on the request's.
    assert_frame_equal(client.get(d.code, symbols[::-1], date=day), whole)


def test_pages_give_the_same_rows(client: argdex.Client) -> None:
    d, day, whole = busiest_day(client)
    pages = list(client.iter_pages(d.code, date=day, page_size=97))
    assert all(p.height <= 97 for p in pages)
    assert_frame_equal(pl.concat(pages), whole)
    assert_frame_equal(client.get(d.code, date=day, page_size=97), whole)
    assert_frame_equal(client.get(d.code, date=day, limit=150, page_size=97), whole.head(150))


def test_async_matches_sync(client: argdex.Client) -> None:
    d, day, whole = busiest_day(client)
    symbols = whole[d.key].to_list()

    async def fetch() -> pl.DataFrame:
        async with argdex.AsyncClient(KEY, base_url=BASE_URL) as c:
            return await c.get(d.code, symbols, date=day)

    assert_frame_equal(asyncio.run(fetch()), whole)


def test_known_at_hides_later_revisions(client: argdex.Client) -> None:
    asof = [d for d in client.datasets() if d.granted and d.shape == argdex.Shape.ASOF]
    if not asof:
        pytest.skip("the key grants no as-of dataset")
    for d in asof:
        assert d.known is not None
        day = latest(client, d)[d.time][0]
        now = client.get(d.code, date=day)
        then = client.get(d.code, date=day, known_at=day)
        for df in (now, then):
            assert df[d.key].is_unique().all(), f"{d.code}: one row per {d.key}"
        assert (then[d.known] <= day).all(), d.code
        assert (now[d.time] <= day).all(), d.code


def test_errors(client: argdex.Client) -> None:
    with pytest.raises(argdex.UnknownDatasetError):
        client.get("no.such.dataset", "X", start="2026-01-01")
    with (
        argdex.Client("ahk_not_a_real_key_000000", base_url=BASE_URL) as bad,
        pytest.raises(argdex.AuthenticationError),
    ):
        bad.whoami()


def test_live(client: argdex.Client) -> None:
    streams = [d for d in client.datasets() if d.granted and d.is_live]
    if not streams:
        pytest.skip("the key grants no live stream")
    d = next((s for s in streams if s.all_symbols), None)
    if d is None:
        pytest.skip("no live stream takes '*'")

    async def first_row() -> argdex.LiveRow:
        async with argdex.AsyncClient(KEY, base_url=BASE_URL) as c:
            try:
                live = c.live(reconnect=False)
                await live.connect()
            except argdex.ServerError as exc:
                if exc.code == "live_unavailable":
                    pytest.skip("live streams are not enabled on the server")
                raise
            async with live:
                await live.subscribe(d.code, "*")
                return await asyncio.wait_for(anext(live), 120)

    row = asyncio.run(first_row())
    assert row.stream == d.code
    assert set(row.data) == set(d.schema)
    assert row.time.tzinfo is dt.UTC
    assert argdex.rows_to_polars([row]).schema == d.schema
