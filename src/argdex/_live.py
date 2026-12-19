"""Live streams over one WebSocket (``GET /v1/live``).

:class:`AsyncLive` holds the protocol, subscriptions and reconnection;
:class:`Live` runs it on a background event loop for blocking code.

Rows are delivered in the order the server sends them, each one: the client
drops none. A consumer slower than the stream makes the client stop reading
the socket; the server then reports the connection as lagging and closes it,
and the client reconnects and resubscribes (``on_status`` tells). The server
itself may skip intermediate versions of a row (same symbol and time) for a
slow connection; the last version always arrives.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
import random
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Literal, Self

import httpx
import msgspec
import polars as pl
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

from ._config import Settings
from ._http import USER_AGENT, error_from_response
from .catalog import ColumnType, Dataset
from .errors import (
    APIConnectionError,
    ArgdexError,
    AuthenticationError,
    LiveError,
    PermissionDeniedError,
    SubscriptionError,
)

__all__ = ["AsyncLive", "Live", "LiveRow", "LiveStatus", "rows_to_polars"]

log = logging.getLogger("argdex")

LIVE_PATH = "/v1/live"
ALL_SYMBOLS = "*"
TOPIC_SEP = "@"

READY_TIMEOUT = 10.0
"""Seconds to wait for the server's ready message after connecting."""
MAX_PENDING_ROWS = 100_000
"""Rows waiting for the consumer before the client stops reading the socket."""
MAX_MESSAGE_BYTES = 64 << 20
"""A snapshot of every symbol of a stream comes in one message."""
RECONNECT_BASE = 0.5
RECONNECT_MAX = 30.0

# Close codes of the server.
_GOING_AWAY = 1001  # restart; reconnect
_POLICY = 1008  # bad or revoked key, or after "lag"
_TRY_AGAIN_LATER = 1013  # too many connections for the key

_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


def _instant(ms: int) -> dt.datetime:
    """A Unix millisecond time as an exact UTC datetime."""
    return _EPOCH + dt.timedelta(milliseconds=ms)


@dataclass(frozen=True, slots=True)
class LiveRow:
    """One row of a live stream.

    Attributes:
        stream: The stream code, such as ``"live.qnt.ohlcv_1m"``.
        symbol: The row's symbol.
        time: The row's time (its ``ts``; a bar's start), UTC.
        snapshot: Whether the row is the latest known one sent on
            subscribing or reconnecting, rather than a new update. It may be
            old: a symbol that stopped trading keeps its last row.
        data: Every column of the row, by name. ``timestamp_ms`` columns are
            UTC datetimes; the others are as the server sent them.
        dataset: The stream's catalog entry.

    ``row["close"]`` reads a column. Rows with the same symbol and time are
    versions of one row, such as a bar updated until it closes; for bars,
    ``row["final"]`` is true on the last version.
    """

    stream: str
    symbol: str
    time: dt.datetime
    snapshot: bool
    data: Mapping[str, Any]
    dataset: Dataset = field(repr=False, compare=False)

    def __getitem__(self, column: str) -> Any:
        return self.data[column]


StatusKind = Literal["connected", "disconnected", "reconnected", "revoked"]


@dataclass(frozen=True, slots=True)
class LiveStatus:
    """A change of the live connection, passed to ``on_status``.

    Attributes:
        kind: ``"connected"`` (first connection), ``"disconnected"`` (rows
            may be missed until ``"reconnected"``), ``"reconnected"``
            (subscriptions restored; their latest rows follow as snapshots),
            or ``"revoked"`` (the key lost the permission of ``topics``,
            which are no longer subscribed).
        message: Why, in words.
        topics: The topics concerned, for ``"revoked"``.
    """

    kind: StatusKind
    message: str = ""
    topics: tuple[str, ...] = ()


def rows_to_polars(rows: Iterable[LiveRow]) -> pl.DataFrame:
    """Collect rows of one stream into a DataFrame typed as the stream's columns."""
    rows = list(rows)
    if not rows:
        raise ValueError("no rows: the stream, and so the columns, are unknown")
    dataset = rows[0].dataset
    if any(r.stream != dataset.code for r in rows):
        raise ValueError("rows of several streams; convert each stream on its own")
    schema = dataset.schema
    return pl.DataFrame([{c: r.data.get(c) for c in schema} for r in rows], schema=schema, orient="row")


# --- protocol -----------------------------------------------------------------


class _Message(msgspec.Struct, kw_only=True):
    op: str
    id: int = 0
    stream: str = ""
    rows: list[dict[str, Any]] = msgspec.field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    topics: list[str] = msgspec.field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    topic: str = ""
    code: str = ""
    message: str = ""
    permissions: list[str] = msgspec.field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]


_decoder = msgspec.json.Decoder(_Message)
_encoder = msgspec.json.Encoder()


@dataclass(slots=True)
class _Topic:
    topic: str
    stream: str
    symbol: str  # or ALL_SYMBOLS
    snapshot: bool


@dataclass(slots=True)
class _Request:
    """A subscribe or unsubscribe request waiting for the server's answer."""

    op: str
    topics: list[_Topic]
    future: asyncio.Future[None]
    internal: bool = False  # a resubscription after reconnecting
    accepted: list[str] | None = None
    errors: list[tuple[str, str, str]] = field(default_factory=list[tuple[str, str, str]])


class _End:
    """Ends iteration: with an error, or cleanly (close)."""

    def __init__(self, error: BaseException | None) -> None:
        self.error = error


def _live_url(base_url: str) -> str:
    scheme, rest = base_url.split("://", 1)
    return ("wss" if scheme == "https" else "ws") + "://" + rest + LIVE_PATH


class AsyncLive:
    """A live connection: subscribe to topics, then iterate rows.

    Made by :meth:`AsyncClient.live`; use it as an async context manager::

        async with client.live() as live:
            await live.subscribe("live.qnt.ohlcv_1m", ["BTCUSDT", "ETHUSDT"])
            async for row in live:
                if row["final"]:
                    print(row.symbol, row.time, row["close"])

    It reconnects by itself after a server restart, a network failure or
    falling behind, resubscribes, and reports it through ``on_status``.
    Iteration raises :class:`LiveError` when the connection cannot resume
    (a revoked key), and ends after :meth:`close`.
    """

    def __init__(
        self,
        settings: Settings,
        lookup: Callable[[str], Awaitable[Dataset]],
        *,
        on_status: Callable[[LiveStatus], object] | None = None,
        reconnect: bool = True,
    ) -> None:
        self._settings = settings
        self._lookup = lookup
        self._on_status = on_status
        self._reconnect = reconnect

        self._ws: ClientConnection | None = None
        self._runner: asyncio.Task[None] | None = None
        self._connected = asyncio.Event()
        self._closing = False
        self._lagged = False
        self._permissions: tuple[str, ...] = ()

        self._topics: dict[str, _Topic] = {}
        self._streams: dict[str, Dataset] = {}
        self._requests: dict[int, _Request] = {}
        self._next_id = 0
        self._send_lock = asyncio.Lock()

        self._queue: asyncio.Queue[LiveRow | _End] = asyncio.Queue()
        self._space = asyncio.Event()
        self._last: dict[tuple[str, str], Mapping[str, Any]] = {}

    # -- lifecycle ---------------------------------------------------------------

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.close()

    async def connect(self) -> None:
        """Connect and wait until the server is ready. Done by ``async with``.

        Raises:
            AuthenticationError: The API key is invalid.
            LiveError: The server refused the connection (live streams
                disabled, too many connections for the key).
            APIConnectionError: The server could not be reached.
        """
        if self._runner is not None:
            raise RuntimeError("already connected")
        ws = await self._open()
        self._status(LiveStatus("connected", "ready"))
        self._runner = asyncio.create_task(self._run(ws), name="argdex-live")

    async def close(self) -> None:
        """Close the connection; iteration ends after the rows already received."""
        if self._closing:
            return
        self._closing = True
        if self._runner is not None:
            self._runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._runner
        if self._ws is not None:
            await self._ws.close()
        self._fail_requests(LiveError("the connection was closed"))
        self._queue.put_nowait(_End(None))

    @property
    def topics(self) -> tuple[str, ...]:
        """The subscribed topics, ``<stream>@<symbol>``."""
        return tuple(self._topics)

    @property
    def permissions(self) -> tuple[str, ...]:
        """The API key's live permissions, as the server reported on connecting."""
        return self._permissions

    # -- subscriptions -------------------------------------------------------------

    async def subscribe(self, stream: str, symbols: str | Iterable[str], *, snapshot: bool = True) -> None:
        """Subscribe to symbols of a stream.

        Args:
            stream: The stream code, such as ``"live.qnt.ohlcv_1m"``.
            symbols: Symbols, case-sensitive; ``"*"`` for every symbol,
                including later ones, where the stream allows it
                (``Dataset.all_symbols``).
            snapshot: Deliver each symbol's latest row first, marked
                ``snapshot``. Also applies after reconnecting.

        Raises:
            SubscriptionError: The server refused some topics (for example
                ``forbidden``: the key lacks the stream's permission). None
                of the topics is subscribed then.
            UnknownDatasetError: No such stream.
        """
        dataset = await self._lookup(stream)
        if not dataset.is_live:
            raise ValueError(f"{stream} is not a live stream; fetch it with client.get()")
        wanted = _symbols(symbols)
        if ALL_SYMBOLS in wanted and not dataset.all_symbols:
            raise ValueError(f"{stream} is subscribed to by symbol only; '*' is not allowed")
        self._streams[stream] = dataset
        topics = [
            _Topic(f"{stream}{TOPIC_SEP}{s}", stream, s, snapshot)
            for s in wanted
            if f"{stream}{TOPIC_SEP}{s}" not in self._topics
        ]
        if topics:
            await self._request("subscribe", topics)

    async def unsubscribe(self, stream: str, symbols: str | Iterable[str]) -> None:
        """Stop receiving symbols of a stream. Rows already received are still delivered."""
        names = [f"{stream}{TOPIC_SEP}{s}" for s in _symbols(symbols)]
        topics = [self._topics.pop(n) for n in names if n in self._topics]
        if topics:
            await self._request("unsubscribe", topics)

    async def _request(self, op: str, topics: list[_Topic], *, internal: bool = False) -> None:
        if not internal:
            await self._wait_connected()
        self._next_id += 1
        request = _Request(op, topics, asyncio.get_running_loop().create_future(), internal)
        self._requests[self._next_id] = request
        await self._send({"op": op, "id": self._next_id, "topics": [t.topic for t in topics]})
        await request.future

    async def _wait_connected(self) -> None:
        if self._closing:
            raise LiveError("the connection is closed")
        if not self._connected.is_set():
            runner = self._runner
            if runner is None:
                raise RuntimeError("not connected: use 'async with client.live() as live'")
            waiter = asyncio.ensure_future(self._connected.wait())
            await asyncio.wait({waiter, runner}, return_when=asyncio.FIRST_COMPLETED)
            if not waiter.done():
                waiter.cancel()
                raise LiveError("the connection ended")

    async def _send(self, message: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            raise LiveError("not connected")
        async with self._send_lock:
            try:
                await ws.send(_encoder.encode(message).decode())
            except ConnectionClosed as exc:
                raise LiveError("the connection was lost; try again") from exc

    # -- iteration -----------------------------------------------------------------

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> LiveRow:
        item = await self._queue.get()
        self._space.set()
        if isinstance(item, _End):
            self._queue.put_nowait(item)  # every later call ends too
            if item.error is not None:
                raise item.error
            raise StopAsyncIteration
        return item

    async def _deliver(self, row: LiveRow) -> None:
        while self._queue.qsize() >= MAX_PENDING_ROWS:
            self._space.clear()
            await self._space.wait()
        self._queue.put_nowait(row)

    # -- connection ----------------------------------------------------------------

    async def _open(self) -> ClientConnection:
        """Connect and read the ready message."""
        try:
            ws = await connect(
                _live_url(self._settings.base_url),
                additional_headers={"Authorization": f"Bearer {self._settings.api_key}"},
                user_agent_header=USER_AGENT,
                open_timeout=self._settings.timeout,
                max_size=MAX_MESSAGE_BYTES,
                ping_interval=20,
                ping_timeout=20,
            )
        except InvalidStatus as exc:
            r = exc.response
            raise error_from_response(
                httpx.Response(
                    r.status_code, headers=list(r.headers.raw_items()), content=bytes(r.body or b"")
                )
            ) from exc
        except (OSError, TimeoutError, InvalidHandshake) as exc:
            raise APIConnectionError(f"live connection failed: {exc!r}") from exc

        try:
            raw = await asyncio.wait_for(ws.recv(), READY_TIMEOUT)
        except ConnectionClosed as exc:
            raise _refusal(exc) from exc
        except TimeoutError as exc:
            await ws.close()
            raise LiveError("the server did not get ready") from exc
        message = _decoder.decode(raw)
        if message.op != "ready":
            await ws.close()
            raise LiveError(f"expected the server's ready message, got {message.op!r}")
        self._permissions = tuple(message.permissions)
        self._ws = ws
        self._lagged = False
        self._connected.set()
        return ws

    async def _run(self, ws: ClientConnection) -> None:
        """Read the connection; when it drops, reconnect and resubscribe, until closed or failed."""
        reader: asyncio.Task[ArgdexError | None] | None = None
        try:
            restored = False
            while True:
                reader = asyncio.create_task(self._read(ws))
                if restored:
                    try:
                        await self._resubscribe()
                    except LiveError:
                        pass  # lost again: the reader has seen it
                    else:
                        self._status(LiveStatus("reconnected", f"{len(self._topics)} topics restored"))
                error = await reader
                if error is not None:
                    raise error
                if not self._reconnect:
                    raise LiveError("disconnected, and reconnect=False")
                ws = await self._reopen()
                restored = True
        except ArgdexError as exc:
            self._connected.clear()
            self._fail_requests(exc)
            self._queue.put_nowait(_End(exc))
        finally:
            if reader is not None and not reader.done():
                reader.cancel()

    async def _read(self, ws: ClientConnection) -> ArgdexError | None:
        """Handle messages until the connection closes; the error that ends it for good, if any."""
        try:
            while True:
                await self._handle(_decoder.decode(await ws.recv()))
        except ConnectionClosed as exc:
            self._connected.clear()
            self._ws = None
            self._fail_requests(LiveError("the connection was lost before the server answered; try again"))
            code = exc.rcvd.code if exc.rcvd is not None else None
            reason = exc.rcvd.reason if exc.rcvd is not None else str(exc)
            if code == _POLICY and not self._lagged:
                return LiveError(f"the server ended the connection: {reason or 'policy violation'}")
            why = "fell behind the stream" if self._lagged else reason or f"code {code}"
            self._status(LiveStatus("disconnected", why))
            return None

    async def _reopen(self) -> ClientConnection:
        """Connect again, with backoff, until it works or cannot."""
        attempt = 0
        while True:
            delay = min(RECONNECT_MAX, RECONNECT_BASE * 2**attempt) * random.uniform(0.5, 1.0)  # noqa: S311
            await asyncio.sleep(delay)
            try:
                return await self._open()
            except (AuthenticationError, PermissionDeniedError):
                raise
            except ArgdexError as exc:
                log.warning("live reconnect failed (%s); retrying", exc)
                attempt = min(attempt + 1, 16)

    async def _resubscribe(self) -> None:
        for snapshot in (True, False):
            topics = [t for t in self._topics.values() if t.snapshot is snapshot]
            if topics:
                await self._request("subscribe", topics, internal=True)

    def _fail_requests(self, error: BaseException) -> None:
        for request in self._requests.values():
            if not request.future.done():
                request.future.set_exception(error)
                request.future.exception()  # retrieved: no "never retrieved" warning
        self._requests.clear()

    def _status(self, status: LiveStatus) -> None:
        log.info("live %s: %s", status.kind, status.message)
        if self._on_status is not None:
            try:
                self._on_status(status)
            except Exception:
                log.exception("on_status raised")

    # -- messages ------------------------------------------------------------------

    async def _handle(self, m: _Message) -> None:
        match m.op:
            case "data" | "snapshot":
                await self._rows(m)
            case "subscribed" if (request := self._requests.get(m.id)) is not None:
                request.accepted = m.topics
                await self._settle(m.id, request)
            case "unsubscribed" if (request := self._requests.pop(m.id, None)) is not None:
                if not request.future.done():
                    request.future.set_result(None)
            case "error":
                await self._error(m)
            case "lag":
                self._lagged = True
            case _:
                pass  # replies to requests already given up, and later additions to the protocol

    async def _error(self, m: _Message) -> None:
        request = self._requests.get(m.id) if m.id else None
        if request is not None:
            request.errors.append((m.topic, m.code, m.message))
            if not m.topic:  # the whole request was refused
                request.accepted = request.accepted or []
            await self._settle(m.id, request)
        elif m.code == "revoked":
            self._topics.pop(m.topic, None)
            self._status(LiveStatus("revoked", m.message, (m.topic,)))
        else:
            log.warning("live error: %s: %s %s", m.code, m.topic, m.message)

    async def _settle(self, request_id: int, request: _Request) -> None:
        """Finish a subscribe request once the reply and every refusal arrived.

        The server answers a subscription with the accepted topics, then one
        error per refused topic, then the snapshots: once settled here, the
        snapshots meet the final set of topics.
        """
        if request.accepted is None:
            return
        refused = {t for t, _, _ in request.errors}
        if len(request.accepted) + len(refused) < len(request.topics) and "" not in refused:
            return  # more refusals to come
        del self._requests[request_id]
        accepted = set(request.accepted)
        if request.internal:
            # Resubscribing: refused topics are lost (a permission revoked meanwhile).
            for t in request.topics:
                if t.topic not in accepted:
                    self._topics.pop(t.topic, None)
            if lost := tuple(t.topic for t in request.topics if t.topic not in accepted):
                self._status(LiveStatus("revoked", "refused on reconnecting", lost))
            request.future.set_result(None)
            return
        if request.errors:
            # All or nothing: take back the topics the server did accept.
            if accepted:
                self._next_id += 1
                await self._send({"op": "unsubscribe", "id": self._next_id, "topics": sorted(accepted)})
            request.future.set_exception(SubscriptionError(request.errors))
            return
        for t in request.topics:
            self._topics[t.topic] = t
        request.future.set_result(None)

    async def _rows(self, m: _Message) -> None:
        dataset = self._streams.get(m.stream)
        if dataset is None:
            return
        snapshot = m.op == "snapshot"
        stamps = [c.name for c in dataset.columns if c.type == ColumnType.TIMESTAMP_MS]
        for raw in m.rows:
            symbol = raw.get(dataset.key)
            if not isinstance(symbol, str):
                continue
            matching = [
                t
                for name in (f"{m.stream}{TOPIC_SEP}{symbol}", f"{m.stream}{TOPIC_SEP}{ALL_SYMBOLS}")
                if (t := self._topics.get(name)) is not None
            ]
            if not matching or (snapshot and not any(t.snapshot for t in matching)):
                continue
            data = dict(raw)
            for name in stamps:
                if isinstance(v := data.get(name), int):
                    data[name] = _instant(v)
            key = (m.stream, symbol)
            if snapshot and self._last.get(key) == data:
                continue  # already delivered before reconnecting
            self._last[key] = data
            time = data.get(dataset.time)
            if not isinstance(time, dt.datetime):
                continue
            await self._deliver(LiveRow(m.stream, symbol, time, snapshot, data, dataset))


def _symbols(symbols: str | Iterable[str]) -> list[str]:
    items = [symbols] if isinstance(symbols, str) else list(symbols)
    out: dict[str, None] = {}
    for s in items:
        s = s.strip()
        if not s or TOPIC_SEP in s or "," in s:
            raise ValueError(f"invalid symbol {s!r}")
        out[s] = None
    if not out:
        raise ValueError("symbols is empty")
    return list(out)


def _refusal(exc: ConnectionClosed) -> ArgdexError:
    """The error for a connection the server closed before it was ready."""
    code = exc.rcvd.code if exc.rcvd is not None else None
    reason = exc.rcvd.reason if exc.rcvd is not None else ""
    if code == _TRY_AGAIN_LATER:
        return LiveError(f"the server refused the connection: {reason or 'too many connections'}")
    if code == _POLICY:
        return AuthenticationError(401, "unauthorized", reason or "the API key was refused")
    return LiveError(f"the server closed the connection before it was ready: {reason or code}")


# --- blocking -------------------------------------------------------------------


class Live:
    """A live connection for blocking code; see :class:`AsyncLive`.

    Made by :meth:`Client.live`; use it as a context manager::

        with client.live() as live:
            live.subscribe("live.qnt.ohlcv_1m", ["BTCUSDT", "ETHUSDT"])
            for row in live:
                if row["final"]:
                    print(row.symbol, row.time, row["close"])

    The connection runs on a background thread, where ``on_status`` is
    called too.
    """

    def __init__(self, make: Callable[[], AsyncLive]) -> None:
        self._make = make
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._live: AsyncLive | None = None

    def _call[T](self, coro: Coroutine[Any, Any, T]) -> T:
        if self._loop is None:
            coro.close()
            raise RuntimeError("not connected: use 'with client.live() as live'")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def connect(self) -> None:
        """Connect and wait until the server is ready. Done by ``with``."""
        if self._loop is not None:
            raise RuntimeError("already connected")
        loop = asyncio.new_event_loop()
        self._loop = loop
        self._thread = threading.Thread(target=loop.run_forever, name="argdex-live", daemon=True)
        self._thread.start()

        async def start() -> AsyncLive:
            live = self._make()
            await live.connect()
            return live

        try:
            self._live = self._call(start())
        except BaseException:
            self._stop_loop()
            raise

    def close(self) -> None:
        """Close the connection and its thread."""
        if self._live is not None:
            self._call(self._live.close())
        self._stop_loop()

    def _stop_loop(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()
        self._loop = self._thread = None

    @property
    def topics(self) -> tuple[str, ...]:
        """The subscribed topics, ``<stream>@<symbol>``."""
        return self._async().topics

    @property
    def permissions(self) -> tuple[str, ...]:
        """The API key's live permissions, as the server reported on connecting."""
        return self._async().permissions

    def subscribe(self, stream: str, symbols: str | Iterable[str], *, snapshot: bool = True) -> None:
        """Subscribe to symbols of a stream; see :meth:`AsyncLive.subscribe`."""
        self._call(self._async().subscribe(stream, symbols, snapshot=snapshot))

    def unsubscribe(self, stream: str, symbols: str | Iterable[str]) -> None:
        """Stop receiving symbols of a stream; see :meth:`AsyncLive.unsubscribe`."""
        self._call(self._async().unsubscribe(stream, symbols))

    def __iter__(self) -> Iterator[LiveRow]:
        return self

    def __next__(self) -> LiveRow:
        live = self._async()

        async def step() -> LiveRow | None:
            try:
                return await anext(live)
            except StopAsyncIteration:
                return None

        row = self._call(step())
        if row is None:
            raise StopIteration
        return row

    def _async(self) -> AsyncLive:
        if self._live is None:
            raise RuntimeError("not connected: use 'with client.live() as live'")
        return self._live
