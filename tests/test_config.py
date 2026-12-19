from __future__ import annotations

import pytest

import argdex
from argdex._config import DEFAULT_BASE_URL, resolve

from .conftest import API_KEY


def test_api_key_from_argument_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve(API_KEY, None, 1, 0).api_key == API_KEY
    monkeypatch.setenv("ARGDEX_API_KEY", "ahk_from_env")
    assert resolve(None, None, 1, 0).api_key == "ahk_from_env"
    assert resolve(API_KEY, None, 1, 0).api_key == API_KEY  # the argument wins


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_api_key(key: str | None) -> None:
    with pytest.raises(argdex.ConfigurationError, match="ARGDEX_API_KEY"):
        argdex.Client(key)


def test_api_key_with_inner_whitespace() -> None:
    with pytest.raises(argdex.ConfigurationError, match="whitespace"):
        resolve("ahk_abc def", None, 1, 0)


def test_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve(API_KEY, None, 1, 0).base_url == DEFAULT_BASE_URL
    monkeypatch.setenv("ARGDEX_BASE_URL", "https://example.com/")
    assert resolve(API_KEY, None, 1, 0).base_url == "https://example.com"
    assert resolve(API_KEY, "https://other.example/api/", 1, 0).base_url == "https://other.example/api"


@pytest.mark.parametrize("url", ["http://localhost:8090", "http://127.0.0.1:8090", "http://[::1]:8090"])
def test_plain_http_only_to_this_machine(url: str) -> None:
    assert resolve(API_KEY, url, 1, 0).base_url == url


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("http://hub.example.com", "unencrypted"),
        ("ftp://hub.example.com", "http"),
        ("hub.example.com", "http"),
        ("https://hub.example.com?x=1", "query"),
    ],
)
def test_invalid_base_url(url: str, match: str) -> None:
    with pytest.raises(argdex.ConfigurationError, match=match):
        resolve(API_KEY, url, 1, 0)


def test_invalid_numbers() -> None:
    with pytest.raises(argdex.ConfigurationError, match="timeout"):
        resolve(API_KEY, None, 0, 0)
    with pytest.raises(argdex.ConfigurationError, match="max_retries"):
        resolve(API_KEY, None, 1, -1)


def test_repr_hides_the_key() -> None:
    with argdex.Client(API_KEY) as client:
        text = repr(client)
    assert API_KEY not in text
    assert "ahk_test" in text
    assert API_KEY not in repr(resolve(API_KEY, None, 1, 0))
