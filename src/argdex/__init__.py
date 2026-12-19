"""Python client for the argdex market data API.

Quickstart::

    import argdex

    with argdex.Client() as client:  # API key from ARGDEX_API_KEY
        print(client.whoami())
        for dataset in client.datasets():
            print(dataset.code, dataset.summary)
"""

from ._client import AsyncClient, Client
from ._live import AsyncLive, Live, LiveRow, LiveStatus, rows_to_polars
from ._pandas import to_pandas
from ._version import __version__
from .catalog import Column, ColumnType, Dataset, KeyInfo, Shape
from .errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ArgdexError,
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    LiveError,
    NotFoundError,
    PermissionDeniedError,
    QueryTimeoutError,
    RateLimitError,
    ServerError,
    SubscriptionError,
    UnknownDatasetError,
)

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "ArgdexError",
    "AsyncClient",
    "AsyncLive",
    "AuthenticationError",
    "BadRequestError",
    "Client",
    "Column",
    "ColumnType",
    "ConfigurationError",
    "Dataset",
    "KeyInfo",
    "Live",
    "LiveError",
    "LiveRow",
    "LiveStatus",
    "NotFoundError",
    "PermissionDeniedError",
    "QueryTimeoutError",
    "RateLimitError",
    "ServerError",
    "Shape",
    "SubscriptionError",
    "UnknownDatasetError",
    "__version__",
    "rows_to_polars",
    "to_pandas",
]
