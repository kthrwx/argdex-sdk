"""The clients: :class:`Client` (blocking) and :class:`AsyncClient` (asyncio)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from types import TracebackType
from typing import Self

import httpx
import polars as pl

from . import _config
from ._http import AsyncTransport, SyncTransport
from ._live import AsyncLive, Live, LiveStatus
from ._query import ARROW, MAX_PAGE_SIZE, DateLike, Query, Sort, assemble, build, decode_page
from .catalog import Catalog, Dataset, KeyInfo, decode_datasets, decode_key_info
from .errors import UnknownDatasetError

__all__ = ["AsyncClient", "Client"]

# Concurrent requests of one AsyncClient.get over many symbols; the server
# rate-limits each key (10 requests a second by default).
_ASYNC_CONCURRENCY = 4


# A code missing from the cached catalog triggers a refresh, in case the
# server added the dataset since; at most this often.
_CATALOG_REFRESH_INTERVAL = 60.0


class _CatalogCache:
    """The last catalog fetched and when, shared logic of both clients."""

    def __init__(self) -> None:
        self.catalog: Catalog | None = None
        self.fetched_at = float("-inf")

    def set(self, datasets: tuple[Dataset, ...]) -> None:
        self.catalog = Catalog(datasets)
        self.fetched_at = time.monotonic()

    def lookup(self, code: str) -> Dataset | None:
        """Return the cached dataset, or None if the catalog should be fetched."""
        if self.catalog is not None and (d := self.catalog.get(code)) is not None:
            return d
        return None

    def unknown(self, code: str) -> UnknownDatasetError:
        """Return the error for a code missing from the catalog."""
        return (self.catalog or Catalog(())).unknown(code)

    def should_fetch(self) -> bool:
        return self.catalog is None or time.monotonic() - self.fetched_at >= _CATALOG_REFRESH_INTERVAL


class Client:
    """A blocking client for the argdex API.

    Args:
        api_key: The API key (``ahk_...``). Defaults to the ``ARGDEX_API_KEY``
            environment variable.
        base_url: The server. Defaults to ``ARGDEX_BASE_URL``, then the
            public server. Must be https, except to this machine.
        timeout: Seconds to wait for a response.
        max_retries: How many times a request is retried after a rate limit
            or a transient failure.
        transport: An ``httpx`` transport, to use a proxy or for testing.

    Use it as a context manager, or call :meth:`close`, to release its
    connections::

        with argdex.Client() as client:
            print(client.whoami())

    A client is safe to share between threads.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = _config.DEFAULT_TIMEOUT,
        max_retries: int = _config.DEFAULT_MAX_RETRIES,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = _config.resolve(api_key, base_url, timeout, max_retries)
        self._transport = SyncTransport(self._settings, transport)
        self._catalog = _CatalogCache()
        self._catalog_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Client(base_url={self._settings.base_url!r}, api_key={self._settings.masked_key!r})"

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release the client's connections."""
        self._transport.close()

    def whoami(self) -> KeyInfo:
        """Return the API key's owner and the permissions it holds now."""
        return decode_key_info(self._transport.get("/v1/whoami").content)

    def datasets(self) -> list[Dataset]:
        """Return every dataset and live stream the server serves.

        Each entry says whether this API key may use it (``granted``). The
        list is fetched from the server on every call.
        """
        datasets = decode_datasets(self._transport.get("/v1/datasets").content)
        with self._catalog_lock:
            self._catalog.set(datasets)
        return list(datasets)

    def dataset(self, code: str) -> Dataset:
        """Return the dataset with this code.

        Raises:
            UnknownDatasetError: The server serves no such dataset; the
                error suggests similar codes.
        """
        with self._catalog_lock:
            if (d := self._catalog.lookup(code)) is not None:
                return d
            if self._catalog.should_fetch():
                self._catalog.set(decode_datasets(self._transport.get("/v1/datasets").content))
                if (d := self._catalog.lookup(code)) is not None:
                    return d
            raise self._catalog.unknown(code)

    def get(
        self,
        dataset: str,
        symbols: str | Iterable[str] | None = None,
        *,
        date: DateLike | None = None,
        start: DateLike | None = None,
        end: DateLike | None = None,
        known_at: DateLike | None = None,
        sort: Sort = "asc",
        limit: int | None = None,
        page_size: int = MAX_PAGE_SIZE,
    ) -> pl.DataFrame:
        """Fetch rows of a dataset as a polars DataFrame.

        Args:
            dataset: The dataset code, such as ``"kr.stocks.ohlcv_1d"``; see
                :meth:`datasets`.
            symbols: One symbol or several (the dataset's key, usually
                ``symbol``). Case-sensitive. More than 100 are fetched in
                chunks of 100.
            date: One day. For a time series, the rows of that day; for an
                as-of dataset, per symbol the value in effect on that day.
            start: First day, inclusive.
            end: Last day, inclusive.
            known_at: As-of datasets only: use only values known by this
                day. **Pass it in backtests**: without it, values revised or
                published after the day leak into the past (look-ahead bias).
            sort: Date order, ``"asc"`` or ``"desc"``.
            limit: At most this many rows, in result order. Not with more
                than 100 symbols.
            page_size: Rows per request, up to 50,000.

        Give ``symbols``, ``date`` or ``start``/``end``; ``date`` excludes
        ``start``/``end``. Days are ``datetime.date`` or ``"YYYY-MM-DD"``,
        trading days in the exchange's local calendar.

        Returns:
            The rows, typed as the catalog declares (dates as ``Date``,
            instants as UTC ``Datetime``, nullable integers as ``Int64``),
            ordered by (symbol, date) when symbols are given and by
            (date, symbol) otherwise; an as-of ``date`` query has one row per
            symbol, ordered by symbol. No rows is an empty frame with the
            dataset's columns. :func:`argdex.to_pandas` converts it to
            pandas without losing integer precision.

        Raises:
            UnknownDatasetError: No such dataset.
            PermissionDeniedError: The API key lacks the dataset's permission.
            BadRequestError: The server rejected the query.
            QueryTimeoutError: The query was too slow; narrow it.
            ValueError: The arguments are invalid.

        Read the dataset's ``description`` (:meth:`dataset`) for its
        coverage and caveats, such as whether prices are adjusted.
        """
        q = build(
            self.dataset(dataset),
            symbols,
            date=date,
            start=start,
            end=end,
            known_at=known_at,
            sort=sort,
            limit=limit,
            page_size=page_size,
        )
        return assemble(q, [page for params in q.requests() for page in self._pages(q, params)])

    def iter_pages(
        self,
        dataset: str,
        symbols: str | Iterable[str] | None = None,
        *,
        date: DateLike | None = None,
        start: DateLike | None = None,
        end: DateLike | None = None,
        known_at: DateLike | None = None,
        sort: Sort = "asc",
        limit: int | None = None,
        page_size: int = MAX_PAGE_SIZE,
    ) -> Iterator[pl.DataFrame]:
        """Fetch rows of a dataset page by page, to process more than fits in memory.

        Takes the arguments of :meth:`get`. Each page is a DataFrame of at
        most ``page_size`` rows, in the server's order; with more than 100
        symbols, the pages of each chunk of 100 follow each other. Use
        :meth:`get` for one frame in a guaranteed order.
        """
        q = build(
            self.dataset(dataset),
            symbols,
            date=date,
            start=start,
            end=end,
            known_at=known_at,
            sort=sort,
            limit=limit,
            page_size=page_size,
        )
        # Arguments are checked now, pages fetched as they are iterated.
        return (page for params in q.requests() for page in self._pages(q, params))

    def _pages(self, q: Query, params: dict[str, str]) -> Iterator[pl.DataFrame]:
        """The pages of one request, following its cursor."""
        cursor: str | None = None
        fetched = 0
        while True:
            response = self._transport.get(
                q.dataset.path, q.page_params(params, cursor, fetched), accept=ARROW
            )
            page, cursor = decode_page(response)
            fetched += page.height
            yield page
            if cursor is None or q.done(fetched):
                return

    def live(
        self, *, on_status: Callable[[LiveStatus], object] | None = None, reconnect: bool = True
    ) -> Live:
        """Open a live stream connection, to use as a context manager.

        Args:
            on_status: Called with a :class:`LiveStatus` when the connection
                drops, comes back, or loses topics to a revoked permission;
                on the connection's background thread.
            reconnect: Reconnect and resubscribe when the connection drops.

        ::

            with client.live() as live:
                live.subscribe("live.qnt.ohlcv_1m", ["BTCUSDT", "ETHUSDT"])
                for row in live:
                    ...

        See :class:`argdex.Live`.
        """
        settings = self._settings

        def make() -> AsyncLive:
            return AsyncLive(
                settings,
                lambda code: asyncio.to_thread(self.dataset, code),
                on_status=on_status,
                reconnect=reconnect,
            )

        return Live(make)


class AsyncClient:
    """An asyncio client for the argdex API.

    Takes the same arguments as :class:`Client`; its methods are coroutines::

        async with argdex.AsyncClient() as client:
            print(await client.whoami())
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = _config.DEFAULT_TIMEOUT,
        max_retries: int = _config.DEFAULT_MAX_RETRIES,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = _config.resolve(api_key, base_url, timeout, max_retries)
        self._transport = AsyncTransport(self._settings, transport)
        self._catalog = _CatalogCache()
        self._catalog_lock = asyncio.Lock()

    def __repr__(self) -> str:
        return f"AsyncClient(base_url={self._settings.base_url!r}, api_key={self._settings.masked_key!r})"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the client's connections."""
        await self._transport.aclose()

    async def whoami(self) -> KeyInfo:
        """Return the API key's owner and the permissions it holds now."""
        return decode_key_info((await self._transport.get("/v1/whoami")).content)

    async def datasets(self) -> list[Dataset]:
        """Return every dataset and live stream the server serves; see :meth:`Client.datasets`."""
        datasets = decode_datasets((await self._transport.get("/v1/datasets")).content)
        async with self._catalog_lock:
            self._catalog.set(datasets)
        return list(datasets)

    async def dataset(self, code: str) -> Dataset:
        """Return the dataset with this code; see :meth:`Client.dataset`."""
        async with self._catalog_lock:
            if (d := self._catalog.lookup(code)) is not None:
                return d
            if self._catalog.should_fetch():
                self._catalog.set(decode_datasets((await self._transport.get("/v1/datasets")).content))
                if (d := self._catalog.lookup(code)) is not None:
                    return d
            raise self._catalog.unknown(code)

    async def get(
        self,
        dataset: str,
        symbols: str | Iterable[str] | None = None,
        *,
        date: DateLike | None = None,
        start: DateLike | None = None,
        end: DateLike | None = None,
        known_at: DateLike | None = None,
        sort: Sort = "asc",
        limit: int | None = None,
        page_size: int = MAX_PAGE_SIZE,
    ) -> pl.DataFrame:
        """Fetch rows of a dataset as a polars DataFrame.

        Args:
            dataset: The dataset code, such as ``"kr.stocks.ohlcv_1d"``; see
                :meth:`datasets`.
            symbols: One symbol or several (the dataset's key, usually
                ``symbol``). Case-sensitive. More than 100 are fetched in
                chunks of 100.
            date: One day. For a time series, the rows of that day; for an
                as-of dataset, per symbol the value in effect on that day.
            start: First day, inclusive.
            end: Last day, inclusive.
            known_at: As-of datasets only: use only values known by this
                day. **Pass it in backtests**: without it, values revised or
                published after the day leak into the past (look-ahead bias).
            sort: Date order, ``"asc"`` or ``"desc"``.
            limit: At most this many rows, in result order. Not with more
                than 100 symbols.
            page_size: Rows per request, up to 50,000.

        Give ``symbols``, ``date`` or ``start``/``end``; ``date`` excludes
        ``start``/``end``. Days are ``datetime.date`` or ``"YYYY-MM-DD"``,
        trading days in the exchange's local calendar.

        Returns:
            The rows, typed as the catalog declares (dates as ``Date``,
            instants as UTC ``Datetime``, nullable integers as ``Int64``),
            ordered by (symbol, date) when symbols are given and by
            (date, symbol) otherwise; an as-of ``date`` query has one row per
            symbol, ordered by symbol. No rows is an empty frame with the
            dataset's columns. :func:`argdex.to_pandas` converts it to
            pandas without losing integer precision.

        Raises:
            UnknownDatasetError: No such dataset.
            PermissionDeniedError: The API key lacks the dataset's permission.
            BadRequestError: The server rejected the query.
            QueryTimeoutError: The query was too slow; narrow it.
            ValueError: The arguments are invalid.

        Read the dataset's ``description`` (:meth:`dataset`) for its
        coverage and caveats, such as whether prices are adjusted.
        """
        q = build(
            await self.dataset(dataset),
            symbols,
            date=date,
            start=start,
            end=end,
            known_at=known_at,
            sort=sort,
            limit=limit,
            page_size=page_size,
        )
        requests = q.requests()
        if len(requests) == 1:
            return assemble(q, [page async for page in self._pages(q, requests[0])])

        # Chunks of symbols run concurrently, a few at a time.
        gate = asyncio.Semaphore(_ASYNC_CONCURRENCY)

        async def fetch(params: dict[str, str]) -> list[pl.DataFrame]:
            async with gate:
                return [page async for page in self._pages(q, params)]

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(fetch(params)) for params in requests]
        except ExceptionGroup as failed:
            # Raise what one chunk raised, as a single request would, not a group.
            raise failed.exceptions[0] from None
        return assemble(q, [page for task in tasks for page in task.result()])

    async def iter_pages(
        self,
        dataset: str,
        symbols: str | Iterable[str] | None = None,
        *,
        date: DateLike | None = None,
        start: DateLike | None = None,
        end: DateLike | None = None,
        known_at: DateLike | None = None,
        sort: Sort = "asc",
        limit: int | None = None,
        page_size: int = MAX_PAGE_SIZE,
    ) -> AsyncIterator[pl.DataFrame]:
        """Fetch rows of a dataset page by page, to process more than fits in memory.

        Takes the arguments of :meth:`get`. Each page is a DataFrame of at
        most ``page_size`` rows, in the server's order; with more than 100
        symbols, the pages of each chunk of 100 follow each other. Use
        :meth:`get` for one frame in a guaranteed order.
        """
        q = build(
            await self.dataset(dataset),
            symbols,
            date=date,
            start=start,
            end=end,
            known_at=known_at,
            sort=sort,
            limit=limit,
            page_size=page_size,
        )
        for params in q.requests():
            async for page in self._pages(q, params):
                yield page

    async def _pages(self, q: Query, params: dict[str, str]) -> AsyncIterator[pl.DataFrame]:
        """The pages of one request, following its cursor."""
        cursor: str | None = None
        fetched = 0
        while True:
            response = await self._transport.get(
                q.dataset.path, q.page_params(params, cursor, fetched), accept=ARROW
            )
            page, cursor = decode_page(response)
            fetched += page.height
            yield page
            if cursor is None or q.done(fetched):
                return

    def live(
        self, *, on_status: Callable[[LiveStatus], object] | None = None, reconnect: bool = True
    ) -> AsyncLive:
        """Open a live stream connection, to use as an async context manager.

        Takes the arguments of :meth:`Client.live`; ``on_status`` runs on the
        event loop.

        ::

            async with client.live() as live:
                await live.subscribe("live.qnt.ohlcv_1m", ["BTCUSDT", "ETHUSDT"])
                async for row in live:
                    ...

        See :class:`argdex.AsyncLive`.
        """
        return AsyncLive(self._settings, self.dataset, on_status=on_status, reconnect=reconnect)
