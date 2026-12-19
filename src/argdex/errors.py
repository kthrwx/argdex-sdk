"""Exceptions raised by the argdex client.

Every exception derives from :class:`ArgdexError`. Errors returned by the API
derive from :class:`APIStatusError` and carry the HTTP status and the
server's stable error ``code``::

    ArgdexError
    ├── ConfigurationError        invalid client settings (no API key, bad URL)
    ├── UnknownDatasetError       a dataset code the server does not serve
    ├── LiveError                 a live stream connection failed for good
    │   └── SubscriptionError         topics the server refused
    ├── APIConnectionError        the request did not get a response
    │   └── APITimeoutError
    └── APIStatusError            the server answered with an error
        ├── BadRequestError           400
        ├── AuthenticationError       401
        ├── PermissionDeniedError     403
        ├── NotFoundError             404
        ├── RateLimitError            429
        ├── QueryTimeoutError         503 query_timeout
        └── ServerError               other 5xx
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "ArgdexError",
    "AuthenticationError",
    "BadRequestError",
    "ConfigurationError",
    "LiveError",
    "NotFoundError",
    "PermissionDeniedError",
    "QueryTimeoutError",
    "RateLimitError",
    "ServerError",
    "SubscriptionError",
    "UnknownDatasetError",
]


class ArgdexError(Exception):
    """Base class of every exception raised by argdex."""


class ConfigurationError(ArgdexError):
    """The client is configured wrongly, for example without an API key."""


class UnknownDatasetError(ArgdexError):
    """The dataset code is not in the server's catalog.

    Attributes:
        code: The code that was asked for.
        suggestions: Codes in the catalog that look like it, best first.
    """

    def __init__(self, code: str, suggestions: Sequence[str] = ()) -> None:
        self.code = code
        self.suggestions = tuple(suggestions)
        message = f"unknown dataset {code!r}"
        if self.suggestions:
            message += "; did you mean " + " or ".join(repr(s) for s in self.suggestions) + "?"
        super().__init__(message)


class LiveError(ArgdexError):
    """A live stream connection ended and cannot resume.

    Raised from iteration when the server closes for a reason reconnecting
    cannot fix, such as a revoked API key.
    """


class SubscriptionError(LiveError):
    """The server refused topics of a subscription; none of them was subscribed.

    Attributes:
        errors: ``(topic, code, message)`` per refused topic. Codes:
            ``forbidden`` (the key lacks the stream's permission),
            ``unknown_topic``, ``bad_request``, ``too_many_topics``.
    """

    def __init__(self, errors: Sequence[tuple[str, str, str]]) -> None:
        self.errors = tuple(errors)
        super().__init__("; ".join(f"{topic}: {code}: {message}" for topic, code, message in self.errors))


class APIConnectionError(ArgdexError):
    """The request failed before a response arrived (DNS, TLS, connection, ...)."""


class APITimeoutError(APIConnectionError):
    """The request timed out."""


class APIStatusError(ArgdexError):
    """The API answered with an error status.

    Attributes:
        status_code: The HTTP status.
        code: The server's machine-readable error code, such as
            ``"invalid_request"``; ``"http_<status>"`` when the response
            was not an API error (for example from a proxy).
        message: The server's human-readable message.
    """

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(f"{status_code} {code}: {message}")


class BadRequestError(APIStatusError):
    """The request was invalid (400): an unknown parameter, a bad date, ..."""


class AuthenticationError(APIStatusError):
    """The API key is missing, invalid, expired or revoked (401)."""


class PermissionDeniedError(APIStatusError):
    """The API key lacks the permission the dataset needs (403)."""


class NotFoundError(APIStatusError):
    """The resource does not exist (404)."""


class RateLimitError(APIStatusError):
    """Too many requests (429).

    Attributes:
        retry_after: Seconds the server asked to wait, if it said.
    """

    def __init__(self, status_code: int, code: str, message: str, retry_after: float | None) -> None:
        super().__init__(status_code, code, message)
        self.retry_after = retry_after


class QueryTimeoutError(APIStatusError):
    """The query took too long on the server (503 ``query_timeout``).

    Narrow the symbols or the date range, or lower ``page_size``. Retrying the
    same query usually fails the same way, so the client does not.
    """


class ServerError(APIStatusError):
    """The server failed (5xx)."""
