"""HTTP plumbing shared by the sync and async clients.

The logic that does not wait on the network (headers, turning a response
into an exception) is plain functions used by both transports, so the two
clients cannot drift apart.
"""

from __future__ import annotations

import asyncio
import email.utils
import itertools
import logging
import random
import time
from collections.abc import Mapping
from typing import Any

import httpx
import msgspec

from ._config import CONNECT_TIMEOUT, Settings
from ._version import __version__
from .errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ArgdexError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    QueryTimeoutError,
    RateLimitError,
    ServerError,
)

log = logging.getLogger("argdex")

USER_AGENT = f"argdex-python/{__version__}"
JSON = "application/json"

Params = Mapping[str, str]


def client_options(settings: Settings) -> dict[str, Any]:
    """Options for an ``httpx.Client`` or ``httpx.AsyncClient``."""
    return {
        "base_url": settings.base_url,
        "headers": {
            "Authorization": f"Bearer {settings.api_key}",
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "gzip",
        },
        "timeout": httpx.Timeout(settings.timeout, connect=CONNECT_TIMEOUT),
        # A redirect could carry the key elsewhere; the API never redirects.
        "follow_redirects": False,
    }


class _ErrorBody(msgspec.Struct):
    code: str
    message: str


class _ErrorResponse(msgspec.Struct):
    error: _ErrorBody


def error_from_response(response: httpx.Response) -> APIStatusError:
    """Build the exception for an error response, whose body has been read."""
    status = response.status_code
    try:
        body = msgspec.json.decode(response.content, type=_ErrorResponse).error
        code, message = body.code, body.message
    except msgspec.DecodeError:
        # Not an API error: a proxy or load balancer answered.
        code = f"http_{status}"
        message = response.reason_phrase or "unexpected response"
        if 300 <= status < 400:
            message = f"unexpected redirect to {response.headers.get('Location', '?')}; check base_url"

    match status:
        case 400:
            return BadRequestError(status, code, message)
        case 401:
            return AuthenticationError(status, code, message)
        case 403:
            return PermissionDeniedError(status, code, message)
        case 404:
            return NotFoundError(status, code, message)
        case 429:
            return RateLimitError(status, code, message, retry_after(response.headers))
        case 503 if code == "query_timeout":
            return QueryTimeoutError(status, code, message)
        case _ if status >= 500:
            return ServerError(status, code, message)
        case _:
            return APIStatusError(status, code, message)


def retry_after(headers: httpx.Headers) -> float | None:
    """Seconds to wait from a Retry-After header: delay seconds or an HTTP date."""
    value = headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(when.timestamp() - time.time(), 0.0)


def _connection_error(exc: httpx.HTTPError, path: str) -> APIConnectionError:
    if isinstance(exc, httpx.TimeoutException):
        return APITimeoutError(f"GET {path} timed out: {exc!r}")
    return APIConnectionError(f"GET {path} failed: {exc!r}")


# --- Retries ----------------------------------------------------------------
#
# Requests are GETs, safe to repeat. A failure is retried when repeating it
# may succeed: the server asked to slow down, a proxy or the network failed
# on the way. Failures that would repeat (a query too slow for the server,
# an internal error, a response too slow to arrive) are not.

MAX_RETRY_AFTER = 60.0
"""Longer waits asked by the server are not waited out: the error is raised."""
BACKOFF_BASE = 0.5
BACKOFF_MAX = 8.0

_RETRYABLE_NETWORK = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError)
_RETRYABLE_STATUS = frozenset({502, 503, 504})


def backoff(attempt: int) -> float:
    """Exponential backoff with jitter: about 0.5 s, 1 s, 2 s ... up to 8 s."""
    return min(BACKOFF_MAX, BACKOFF_BASE * 2**attempt) * random.uniform(0.5, 1.0)  # noqa: S311


def network_retry_delay(exc: httpx.HTTPError, attempt: int) -> float | None:
    """Seconds to wait before retrying after exc, or None to give up."""
    return backoff(attempt) if isinstance(exc, _RETRYABLE_NETWORK) else None


def status_retry_delay(error: APIStatusError, attempt: int) -> float | None:
    """Seconds to wait before retrying after an error response, or None to give up."""
    if isinstance(error, RateLimitError):
        wait = error.retry_after if error.retry_after is not None else backoff(attempt)
        return wait if wait <= MAX_RETRY_AFTER else None
    if isinstance(error, ServerError) and error.status_code in _RETRYABLE_STATUS:
        return backoff(attempt)
    return None


def _log_retry(path: str, error: ArgdexError, delay: float, attempt: int, retries: int) -> None:
    log.warning("GET %s failed (%s); retry %d/%d in %.1fs", path, error, attempt + 1, retries, delay)


class SyncTransport:
    """Sends requests with an ``httpx.Client``, retries, and raises API errors."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(**client_options(settings), transport=transport)
        self._retries = settings.max_retries

    def get(self, path: str, params: Params | None = None, accept: str = JSON) -> httpx.Response:
        """GET path and return the successful response, read in full."""
        for attempt in itertools.count():
            try:
                response = self._http.get(path, params=params, headers={"Accept": accept})
            except httpx.HTTPError as exc:
                error: ArgdexError = _connection_error(exc, path)
                delay = network_retry_delay(exc, attempt)
                if delay is None or attempt >= self._retries:
                    raise error from exc
            else:
                if response.is_success:
                    return response
                error = error_from_response(response)
                delay = status_retry_delay(error, attempt)
                if delay is None or attempt >= self._retries:
                    raise error
            _log_retry(path, error, delay, attempt, self._retries)
            sleep(delay)
        raise AssertionError("unreachable")

    def close(self) -> None:
        """Close the connection pool."""
        self._http.close()


class AsyncTransport:
    """Sends requests with an ``httpx.AsyncClient``, retries, and raises API errors."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(**client_options(settings), transport=transport)
        self._retries = settings.max_retries

    async def get(self, path: str, params: Params | None = None, accept: str = JSON) -> httpx.Response:
        """GET path and return the successful response, read in full."""
        for attempt in itertools.count():
            try:
                response = await self._http.get(path, params=params, headers={"Accept": accept})
            except httpx.HTTPError as exc:
                error: ArgdexError = _connection_error(exc, path)
                delay = network_retry_delay(exc, attempt)
                if delay is None or attempt >= self._retries:
                    raise error from exc
            else:
                if response.is_success:
                    return response
                error = error_from_response(response)
                delay = status_retry_delay(error, attempt)
                if delay is None or attempt >= self._retries:
                    raise error
            _log_retry(path, error, delay, attempt, self._retries)
            await async_sleep(delay)
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._http.aclose()


# Indirections, so tests can skip the waits.
sleep = time.sleep
async_sleep = asyncio.sleep
