from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

import argdex
from argdex import _http

from .conftest import API_KEY, WHOAMI, api_error, json_response

Respond = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the client's waits instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(_http, "sleep", recorded.append)

    async def async_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(_http, "async_sleep", async_sleep)
    return recorded


def scripted(*steps: Respond | Exception) -> tuple[httpx.MockTransport, list[int]]:
    """A transport answering each request with the next step; the last repeats."""
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        step = steps[min(calls[0], len(steps) - 1)]
        calls[0] += 1
        if isinstance(step, Exception):
            raise step
        return step(request)

    return httpx.MockTransport(handler), calls


def ok(_: httpx.Request) -> httpx.Response:
    return json_response(200, WHOAMI)


def status(code: int, error: str = "x", headers: dict[str, str] | None = None) -> Respond:
    return lambda _: api_error(code, error, "failed", headers)


def proxy(code: int) -> Respond:
    return lambda _: httpx.Response(code, text="<html>proxy</html>")


def test_rate_limit_waits_as_asked(waits: list[float]) -> None:
    transport, calls = scripted(status(429, "rate_limited", {"Retry-After": "2"}), ok)
    with argdex.Client(API_KEY, transport=transport) as c:
        assert c.whoami().username == "alice"
    assert calls[0] == 2
    assert waits == [2.0]


def test_rate_limit_longer_than_a_minute_is_raised(waits: list[float]) -> None:
    transport, calls = scripted(status(429, "rate_limited", {"Retry-After": "120"}), ok)
    with argdex.Client(API_KEY, transport=transport) as c, pytest.raises(argdex.RateLimitError):
        c.whoami()
    assert calls[0] == 1
    assert waits == []


@pytest.mark.parametrize("code", [502, 503, 504])
def test_gateway_failures_are_retried(waits: list[float], code: int) -> None:
    transport, calls = scripted(proxy(code), proxy(code), ok)
    with argdex.Client(API_KEY, transport=transport) as c:
        c.whoami()
    assert calls[0] == 3
    assert len(waits) == 2
    assert 0.25 <= waits[0] <= 0.5
    assert 0.5 <= waits[1] <= 1.0


def test_retries_are_bounded(waits: list[float]) -> None:
    transport, calls = scripted(proxy(502))
    with argdex.Client(API_KEY, transport=transport, max_retries=3) as c, pytest.raises(argdex.ServerError):
        c.whoami()
    assert calls[0] == 4
    assert len(waits) == 3


def test_no_retries(waits: list[float]) -> None:
    transport, calls = scripted(proxy(502), ok)
    with argdex.Client(API_KEY, transport=transport, max_retries=0) as c, pytest.raises(argdex.ServerError):
        c.whoami()
    assert calls[0] == 1


@pytest.mark.parametrize(
    "step",
    [
        status(500, "internal"),
        status(503, "query_timeout"),
        status(400, "invalid_request"),
        status(401, "unauthorized"),
        status(403, "forbidden"),
    ],
)
def test_lasting_failures_are_not_retried(waits: list[float], step: Respond) -> None:
    transport, calls = scripted(step, ok)
    with argdex.Client(API_KEY, transport=transport) as c, pytest.raises(argdex.APIStatusError):
        c.whoami()
    assert calls[0] == 1
    assert waits == []


def test_connection_failures_are_retried(waits: list[float]) -> None:
    transport, calls = scripted(httpx.ConnectError("refused"), httpx.RemoteProtocolError("reset"), ok)
    with argdex.Client(API_KEY, transport=transport) as c:
        c.whoami()
    assert calls[0] == 3


def test_read_timeouts_are_not_retried(waits: list[float]) -> None:
    transport, calls = scripted(httpx.ReadTimeout("slow"), ok)
    with argdex.Client(API_KEY, transport=transport) as c, pytest.raises(argdex.APITimeoutError):
        c.whoami()
    assert calls[0] == 1


def test_last_network_error_is_chained(waits: list[float]) -> None:
    transport, _ = scripted(httpx.ConnectError("refused"))
    with argdex.Client(API_KEY, transport=transport) as c, pytest.raises(argdex.APIConnectionError) as info:
        c.whoami()
    assert isinstance(info.value.__cause__, httpx.ConnectError)


@pytest.mark.anyio
async def test_async_retries(waits: list[float]) -> None:
    transport, calls = scripted(status(429, "rate_limited", {"Retry-After": "1"}), proxy(504), ok)
    async with argdex.AsyncClient(API_KEY, transport=transport) as c:
        assert (await c.whoami()).username == "alice"
    assert calls[0] == 3
    assert waits[0] == 1.0
