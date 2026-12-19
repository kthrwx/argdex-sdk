from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import AsyncIterator

import polars as pl
import pytest

import argdex
from argdex import _live

from .conftest import API_KEY, FakeServer
from .live_server import FakeLiveServer, bar

M1 = "live.qnt.ohlcv_1m"
M5 = "live.qnt.ohlcv_5m"
T0 = dt.datetime(2025, 12, 16, tzinfo=dt.UTC)  # bar(minute=0).ts

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def fast_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_live, "RECONNECT_BASE", 0.01)


@pytest.fixture
async def hub() -> AsyncIterator[FakeLiveServer]:
    async with FakeLiveServer() as server:
        yield server


def client(hub: FakeLiveServer, key: str = API_KEY) -> argdex.AsyncClient:
    return argdex.AsyncClient(key, base_url=hub.base_url, transport=FakeServer().transport())


async def next_row(live: argdex.AsyncLive) -> argdex.LiveRow:
    return await asyncio.wait_for(anext(live), 3)


async def nothing_more(live: argdex.AsyncLive) -> None:
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(live), 0.2)


async def test_subscribe_and_receive(hub: FakeLiveServer) -> None:
    await hub.publish(M1, bar("BTCUSDT", 0, 100.0))  # before subscribing: the snapshot
    statuses: list[argdex.LiveStatus] = []
    async with client(hub) as c, c.live(on_status=statuses.append) as live:
        assert live.permissions == ("live",)
        await live.subscribe(M1, ["BTCUSDT", "ETHUSDT"])
        assert live.topics == (f"{M1}@BTCUSDT", f"{M1}@ETHUSDT")

        snap = await next_row(live)
        assert (snap.stream, snap.symbol, snap.time, snap.snapshot) == (M1, "BTCUSDT", T0, True)

        await hub.publish(M1, bar("ETHUSDT", 1, 5.5, final=True))
        await hub.publish(M1, bar("XRPUSDT", 1, 1.0))  # not subscribed
        row = await next_row(live)
        assert (row.symbol, row.snapshot, row["close"], row["final"]) == ("ETHUSDT", False, 5.5, True)
        assert row.time == T0 + dt.timedelta(minutes=1)
        assert row["published_at"] == row.time + dt.timedelta(milliseconds=1234)
        assert row["volume"] is None
        await nothing_more(live)
    assert [s.kind for s in statuses] == ["connected"]


async def test_snapshot_can_be_skipped(hub: FakeLiveServer) -> None:
    await hub.publish(M1, bar("BTCUSDT", 0, 100.0))
    async with client(hub) as c, c.live() as live:
        await live.subscribe(M1, "BTCUSDT", snapshot=False)
        await nothing_more(live)
        await hub.publish(M1, bar("BTCUSDT", 1, 101.0))
        assert not (await next_row(live)).snapshot


async def test_all_symbols(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        await live.subscribe(M1, "*")
        await hub.publish(M1, bar("NEWCOIN", 0, 1.0))
        assert (await next_row(live)).symbol == "NEWCOIN"
        with pytest.raises(ValueError, match="by symbol only"):
            await live.subscribe(M5, "*")


async def test_refused_topics_subscribe_nothing(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        with pytest.raises(argdex.SubscriptionError) as info:
            await live.subscribe(M1, ["BTCUSDT", "bad!symbol"])
        assert info.value.errors == ((f"{M1}@bad!symbol", "bad_request", "invalid symbol"),)
        assert live.topics == ()
        await hub.wait_for(lambda: any(r["op"] == "unsubscribe" for r in hub.received))
        await hub.publish(M1, bar("BTCUSDT", 0, 1.0))
        await nothing_more(live)

        hub.forbidden.add(M5)
        with pytest.raises(argdex.SubscriptionError, match="forbidden"):
            await live.subscribe(M5, "BTCUSDT")


async def test_unknown_or_rest_dataset(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        with pytest.raises(argdex.UnknownDatasetError):
            await live.subscribe("live.qnt.ohlcv_2m", "BTCUSDT")
        with pytest.raises(ValueError, match="not a live stream"):
            await live.subscribe("kr.stocks.ohlcv_1d", "005930")


async def test_unsubscribe(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        await live.subscribe(M1, ["BTCUSDT", "ETHUSDT"])
        await live.unsubscribe(M1, "BTCUSDT")
        assert live.topics == (f"{M1}@ETHUSDT",)
        await hub.publish(M1, bar("BTCUSDT", 0, 1.0))
        await hub.publish(M1, bar("ETHUSDT", 0, 2.0))
        assert (await next_row(live)).symbol == "ETHUSDT"


@pytest.mark.parametrize(("code", "lag"), [(1001, False), (1011, False), (1008, True)])
async def test_reconnects_and_resubscribes(hub: FakeLiveServer, code: int, lag: bool) -> None:
    statuses: list[argdex.LiveStatus] = []
    async with client(hub) as c, c.live(on_status=statuses.append) as live:
        await live.subscribe(M1, "BTCUSDT")
        await hub.publish(M1, bar("BTCUSDT", 0, 100.0))
        assert not (await next_row(live)).snapshot

        await hub.close_all(code, "server restarting", lag=lag)
        await hub.wait_for(lambda: hub.connects == 2 and hub.connections)
        await hub.wait_for(lambda: statuses[-1].kind == "reconnected")
        # The row delivered before is not repeated by the new snapshot...
        await nothing_more(live)

        # ...but one missed while away arrives as a snapshot, then updates flow.
        hub.latest[M1]["BTCUSDT"] = bar("BTCUSDT", 1, 101.0)  # published while away
        await hub.close_all(1001)
        missed = await next_row(live)
        assert (missed.snapshot, missed["close"]) == (True, 101.0)
        await hub.publish(M1, bar("BTCUSDT", 2, 102.0))
        assert (await next_row(live))["close"] == 102.0

    kinds = [s.kind for s in statuses]
    assert kinds[:3] == ["connected", "disconnected", "reconnected"]
    assert ("fell behind" in statuses[1].message) is lag


async def test_revoked_key_ends_iteration(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        await live.subscribe(M1, "BTCUSDT")
        await hub.close_all(1008, "api key revoked or expired")
        with pytest.raises(argdex.LiveError, match="revoked"):
            await next_row(live)
        with pytest.raises(argdex.LiveError):
            await next_row(live)  # and stays ended


async def test_no_reconnect(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live(reconnect=False) as live:
        await hub.close_all(1001)
        with pytest.raises(argdex.LiveError, match="reconnect=False"):
            await next_row(live)


async def test_revoked_permission_drops_the_topic(hub: FakeLiveServer) -> None:
    statuses: list[argdex.LiveStatus] = []
    async with client(hub) as c, c.live(on_status=statuses.append) as live:
        await live.subscribe(M1, ["BTCUSDT", "ETHUSDT"])
        await hub.revoke(f"{M1}@BTCUSDT")
        await hub.wait_for(lambda: statuses[-1].kind == "revoked")
        assert statuses[-1].topics == (f"{M1}@BTCUSDT",)
        assert live.topics == (f"{M1}@ETHUSDT",)


async def test_bad_key(hub: FakeLiveServer) -> None:
    async with client(hub, key="ahk_wrong_key_123") as c:
        with pytest.raises(argdex.AuthenticationError):
            await c.live().connect()


async def test_too_many_connections(hub: FakeLiveServer) -> None:
    hub.refuse_with = 1013
    async with client(hub) as c:
        with pytest.raises(argdex.LiveError, match="refused"):
            await c.live().connect()


async def test_server_unreachable() -> None:
    async with argdex.AsyncClient(
        API_KEY, base_url="http://127.0.0.1:9", transport=FakeServer().transport()
    ) as c:
        with pytest.raises(argdex.APIConnectionError):
            await c.live().connect()


async def test_close_ends_iteration(hub: FakeLiveServer) -> None:
    async with client(hub) as c:
        live = c.live()
        await live.connect()
        await live.subscribe(M1, "BTCUSDT")
        await hub.publish(M1, bar("BTCUSDT", 0, 1.0))
        await hub.wait_for(lambda: live._queue.qsize() == 1)
        await live.close()
        assert (await next_row(live)).symbol == "BTCUSDT"  # received before closing
        with pytest.raises(StopAsyncIteration):
            await anext(live)


async def test_rows_to_polars(hub: FakeLiveServer) -> None:
    async with client(hub) as c, c.live() as live:
        await live.subscribe(M1, "*")
        for minute in range(3):
            await hub.publish(M1, bar("BTCUSDT", minute, 100.0 + minute))
        rows = [await next_row(live) for _ in range(3)]
    df = argdex.rows_to_polars(rows)
    assert df.schema["ts"] == pl.Datetime("ms", "UTC")
    assert df["close"].to_list() == [100.0, 101.0, 102.0]
    assert df["ts"][0] == T0
    with pytest.raises(ValueError, match="no rows"):
        argdex.rows_to_polars([])


async def test_blocking_live(hub: FakeLiveServer) -> None:
    await hub.publish(M1, bar("BTCUSDT", 0, 100.0))

    def run() -> list[argdex.LiveRow]:
        with (
            argdex.Client(API_KEY, base_url=hub.base_url, transport=FakeServer().transport()) as c,
            c.live() as live,
        ):
            live.subscribe(M1, "BTCUSDT")
            first = next(live)
            asyncio.run_coroutine_threadsafe(hub.publish(M1, bar("BTCUSDT", 1, 101.0)), loop).result()
            return [first, next(live)]

    loop = asyncio.get_running_loop()
    rows = await asyncio.to_thread(run)
    assert [(r.snapshot, r["close"]) for r in rows] == [(True, 100.0), (False, 101.0)]
