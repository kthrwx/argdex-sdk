"""The dataset catalog: what the server serves and the shape of each dataset.

The catalog comes from the server (``GET /v1/datasets``), so datasets added to
the server are usable without upgrading the client.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from enum import StrEnum

import msgspec
import polars as pl

from .errors import ArgdexError, UnknownDatasetError

__all__ = ["Column", "ColumnType", "Dataset", "KeyInfo", "Shape"]


class Shape(StrEnum):
    """How a dataset is queried."""

    TIMESERIES = "timeseries"
    """One row per key and day, selected by date or date range."""
    ASOF = "asof"
    """Values effective from ``date`` and first known on ``known_date``; see ``known_at``."""
    LIVE = "live"
    """Rows pushed as they happen, through ``Client.live``."""


class ColumnType(StrEnum):
    """The type of a column, as the server declares it."""

    STRING = "string"
    DATE = "date"
    INT64 = "int64"
    FLOAT64 = "float64"
    BOOL = "bool"
    TIMESTAMP_MS = "timestamp_ms"
    """An instant in Unix milliseconds, UTC."""


_DTYPES: Mapping[str, pl.DataType] = {
    ColumnType.STRING: pl.String(),
    ColumnType.DATE: pl.Date(),
    ColumnType.INT64: pl.Int64(),
    ColumnType.FLOAT64: pl.Float64(),
    ColumnType.BOOL: pl.Boolean(),
    ColumnType.TIMESTAMP_MS: pl.Datetime("ms", "UTC"),
}


class Column(msgspec.Struct, frozen=True, kw_only=True):
    """One column of a dataset.

    Attributes:
        name: The column name.
        type: The column type, one of :class:`ColumnType`. A plain string, so
            that a type added to the server later still loads.
        nullable: Whether the column may be null.
        description: What the column holds.
    """

    name: str
    type: str
    nullable: bool
    description: str = ""

    @property
    def dtype(self) -> pl.DataType:
        """The polars type of the column."""
        try:
            return _DTYPES[self.type]
        except KeyError:
            raise ArgdexError(
                f"column {self.name!r} has type {self.type!r}, unknown to this version of argdex; upgrade it"
            ) from None


class Dataset(msgspec.Struct, frozen=True, kw_only=True):
    """A dataset or live stream the server serves.

    Attributes:
        code: The dataset code, ``{market}.{product}.{dataset}``, such as
            ``"kr.stocks.ohlcv_1d"``; live streams start with ``live.``.
        summary: A short title.
        description: Markdown description: coverage, units, caveats.
        path: The REST endpoint, or the WebSocket endpoint of a live stream.
        permission: The permission the API key needs.
        shape: How the dataset is queried, one of :class:`Shape`.
        key: The column identifying a series, such as ``"symbol"``.
        time: The time column: ``"date"``, or ``"ts"`` for live streams.
        known: For as-of datasets, the column of when a value became known.
        all_symbols: For live streams, whether every symbol may be
            subscribed to at once.
        granted: Whether the client's API key may use the dataset.
        columns: The columns of a row, in order.
    """

    code: str
    summary: str
    description: str
    path: str
    permission: str
    shape: str
    key: str
    time: str
    known: str | None = None
    all_symbols: bool = False
    granted: bool
    columns: tuple[Column, ...]

    @property
    def is_live(self) -> bool:
        """Whether this is a live stream rather than a REST dataset."""
        return self.shape == Shape.LIVE

    @property
    def schema(self) -> pl.Schema:
        """The polars schema of the dataset's rows."""
        return pl.Schema([(c.name, c.dtype) for c in self.columns])


class KeyInfo(msgspec.Struct, frozen=True, kw_only=True):
    """The API key in use: its owner and what it may access.

    Attributes:
        user_id: The owner's user id.
        username: The owner's username.
        api_key_id: The key's id.
        permissions: The permissions in effect now: the key's, limited to
            those its owner still holds.
    """

    user_id: int
    username: str
    api_key_id: int
    permissions: tuple[str, ...]


class _DatasetList(msgspec.Struct):
    datasets: tuple[Dataset, ...]


def decode_datasets(body: bytes) -> tuple[Dataset, ...]:
    """Decode a ``GET /v1/datasets`` response."""
    return msgspec.json.decode(body, type=_DatasetList).datasets


def decode_key_info(body: bytes) -> KeyInfo:
    """Decode a ``GET /v1/whoami`` response."""
    return msgspec.json.decode(body, type=KeyInfo)


class Catalog:
    """Datasets by code, with suggestions for unknown codes."""

    def __init__(self, datasets: Iterable[Dataset]) -> None:
        self._by_code = {d.code: d for d in datasets}

    def get(self, code: str) -> Dataset | None:
        """Return the dataset with this code, if any."""
        return self._by_code.get(code)

    def unknown(self, code: str) -> UnknownDatasetError:
        """Return the error for a code not in the catalog."""
        return UnknownDatasetError(code, difflib.get_close_matches(code, self._by_code, n=3, cutoff=0.6))
