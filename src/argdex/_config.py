"""Client settings: where they come from and how they are checked."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .errors import ConfigurationError

DEFAULT_BASE_URL = "https://hub.kthrwx.com"
API_KEY_ENV = "ARGDEX_API_KEY"
BASE_URL_ENV = "ARGDEX_BASE_URL"

# The server answers within its own limits (15 s per query, 60 s to write a
# response), so the read timeout waits for those; connecting should be fast.
DEFAULT_TIMEOUT = 65.0
CONNECT_TIMEOUT = 5.0
DEFAULT_MAX_RETRIES = 2


@dataclass(frozen=True, slots=True)
class Settings:
    """Resolved client settings."""

    api_key: str = field(repr=False)
    base_url: str
    timeout: float
    max_retries: int

    @property
    def masked_key(self) -> str:
        """The API key with all but its prefix hidden, for display."""
        return self.api_key[:8] + "…" if len(self.api_key) > 12 else "…"


def resolve(
    api_key: str | None,
    base_url: str | None,
    timeout: float,
    max_retries: int,
) -> Settings:
    """Combine arguments with the environment and check the result.

    Arguments win over environment variables; the base URL defaults to the
    public server.
    """
    key = (api_key if api_key is not None else os.environ.get(API_KEY_ENV, "")).strip()
    if not key:
        raise ConfigurationError(
            f"no API key: pass api_key=... or set {API_KEY_ENV}. Create a key in the argdex dashboard."
        )
    if any(c.isspace() for c in key):
        raise ConfigurationError("the API key contains whitespace; copy it again")

    url = (base_url if base_url is not None else os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).strip()
    _check_base_url(url)

    if timeout <= 0:
        raise ConfigurationError("timeout must be positive")
    if max_retries < 0:
        raise ConfigurationError("max_retries must not be negative")
    return Settings(api_key=key, base_url=url.rstrip("/"), timeout=timeout, max_retries=max_retries)


def _check_base_url(url: str) -> None:
    """Require https, except to this machine: the API key is sent with every request."""
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ConfigurationError(f"base_url must be an http(s) URL, got {url!r}")
    if parts.query or parts.fragment:
        raise ConfigurationError(f"base_url must not have a query or fragment, got {url!r}")
    if parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise ConfigurationError(
            f"base_url {url!r} is plain http: the API key would be sent unencrypted. Use https."
        )


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
