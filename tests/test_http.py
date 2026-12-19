from __future__ import annotations

import email.utils
import time

import httpx
import pytest

import argdex
from argdex._http import USER_AGENT, retry_after

from .conftest import API_KEY, FakeServer, api_error


def client(server: FakeServer) -> argdex.Client:
    # Error mapping only: retries are tested in test_retry.
    return argdex.Client(API_KEY, transport=server.transport(), max_retries=0)


def test_requests_carry_key_and_identity(server: FakeServer) -> None:
    with client(server) as c:
        c.whoami()
    (req,) = server.requests
    assert req.headers["Authorization"] == f"Bearer {API_KEY}"
    assert req.headers["User-Agent"] == USER_AGENT
    assert req.headers["Accept"] == "application/json"
    assert str(req.url) == "https://hub.kthrwx.com/v1/whoami"


@pytest.mark.parametrize(
    ("status", "code", "exc"),
    [
        (400, "invalid_request", argdex.BadRequestError),
        (401, "unauthorized", argdex.AuthenticationError),
        (403, "forbidden", argdex.PermissionDeniedError),
        (404, "not_found", argdex.NotFoundError),
        (429, "rate_limited", argdex.RateLimitError),
        (503, "query_timeout", argdex.QueryTimeoutError),
        (503, "live_unavailable", argdex.ServerError),
        (500, "internal", argdex.ServerError),
        (409, "conflict", argdex.APIStatusError),
    ],
)
def test_api_errors(server: FakeServer, status: int, code: str, exc: type[argdex.APIStatusError]) -> None:
    server.routes["/v1/whoami"] = lambda _: api_error(status, code, "it failed")
    with client(server) as c, pytest.raises(exc) as info:
        c.whoami()
    assert type(info.value) is exc
    assert (info.value.status_code, info.value.code, info.value.message) == (status, code, "it failed")
    assert isinstance(info.value, argdex.ArgdexError)


def test_rate_limit_carries_retry_after(server: FakeServer) -> None:
    server.routes["/v1/whoami"] = lambda _: api_error(429, "rate_limited", "slow down", {"Retry-After": "3"})
    with client(server) as c, pytest.raises(argdex.RateLimitError) as info:
        c.whoami()
    assert info.value.retry_after == 3


def test_error_that_is_not_from_the_api(server: FakeServer) -> None:
    server.routes["/v1/whoami"] = lambda _: httpx.Response(502, text="<html>Bad Gateway</html>")
    with client(server) as c, pytest.raises(argdex.ServerError) as info:
        c.whoami()
    assert info.value.code == "http_502"
    assert info.value.message == "Bad Gateway"


def test_redirects_are_not_followed(server: FakeServer) -> None:
    server.routes["/v1/whoami"] = lambda _: httpx.Response(302, headers={"Location": "https://evil.example/"})
    with client(server) as c, pytest.raises(argdex.APIStatusError, match=r"evil\.example") as info:
        c.whoami()
    assert info.value.status_code == 302
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("exc", "want"),
    [
        (httpx.ConnectError("refused"), argdex.APIConnectionError),
        (httpx.ReadTimeout("slow"), argdex.APITimeoutError),
    ],
)
def test_network_failures(exc: Exception, want: type[argdex.APIConnectionError]) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise exc

    with argdex.Client(API_KEY, transport=httpx.MockTransport(fail), max_retries=0) as c, pytest.raises(want):
        c.whoami()


def test_retry_after_forms() -> None:
    assert retry_after(httpx.Headers()) is None
    assert retry_after(httpx.Headers({"Retry-After": "2"})) == 2
    assert retry_after(httpx.Headers({"Retry-After": "-5"})) == 0
    assert retry_after(httpx.Headers({"Retry-After": "soon"})) is None
    later = email.utils.formatdate(time.time() + 30, usegmt=True)
    wait = retry_after(httpx.Headers({"Retry-After": later}))
    assert wait is not None
    assert 25 < wait <= 30
