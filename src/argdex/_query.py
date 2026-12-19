"""Dataset queries without I/O: arguments, requests, pages and the result.

Checking arguments, building requests, decoding pages and assembling the
result are shared by both clients, which only drive the requests.
"""

from __future__ import annotations

import datetime as dt
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import httpx
import polars as pl

from .catalog import Dataset, Shape
from .errors import ArgdexError

ARROW = "application/vnd.apache.arrow.stream"
NEXT_CURSOR_HEADER = "Argdex-Next-Cursor"

# Server limits (GET /v1/{market}/{product}/{dataset}).
MAX_KEYS = 100
MAX_PAGE_SIZE = 50_000

DateLike = dt.date | str
Sort = Literal["asc", "desc"]

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class Query:
    """A checked dataset query."""

    dataset: Dataset
    keys: tuple[str, ...]
    date: str | None
    start: str | None
    end: str | None
    known_at: str | None
    sort: Sort
    limit: int | None
    page_size: int

    def requests(self) -> list[dict[str, str]]:
        """Query parameters of each request, before paging: one per chunk of keys."""
        # asc is the server's default; an as-of date query refuses sort at all.
        base: dict[str, str] = {"sort": self.sort} if self.sort != "asc" else {}
        for name in ("date", "start", "end", "known_at"):
            if (value := getattr(self, name)) is not None:
                base[{"start": "from", "end": "to"}.get(name, name)] = value
        if not self.keys:
            return [base]
        many = self.dataset.key + "s"
        return [
            base | {many: ",".join(self.keys[i : i + MAX_KEYS])} for i in range(0, len(self.keys), MAX_KEYS)
        ]

    def page_params(self, params: dict[str, str], cursor: str | None, fetched: int) -> dict[str, str]:
        """Parameters of the next page of a request, fetched rows into the query."""
        size = self.page_size if self.limit is None else min(self.page_size, self.limit - fetched)
        page = params | {"limit": str(size)}
        if cursor is not None:
            page["cursor"] = cursor
        return page

    def done(self, fetched: int) -> bool:
        """Whether limit rows have been fetched."""
        return self.limit is not None and fetched >= self.limit

    def order(self) -> tuple[list[str], list[bool]]:
        """The columns a result is sorted by, and which descend."""
        d = self.dataset
        desc = self.sort == "desc"
        if self.dataset.shape == Shape.ASOF and self.date is not None:
            return [d.key], [False]  # one row per key
        if self.keys:
            return [d.key, d.time], [False, desc]
        return [d.time, d.key], [desc, False]


def build(
    dataset: Dataset,
    symbols: str | Iterable[str] | None,
    *,
    date: DateLike | None,
    start: DateLike | None,
    end: DateLike | None,
    known_at: DateLike | None,
    sort: Sort,
    limit: int | None,
    page_size: int,
) -> Query:
    """Check a query's arguments against its dataset."""
    if dataset.is_live:
        raise ValueError(f"{dataset.code} is a live stream; subscribe to it with client.live()")
    keys = _keys(symbols, dataset.key)
    q = Query(
        dataset=dataset,
        keys=keys,
        date=_day(date, "date"),
        start=_day(start, "start"),
        end=_day(end, "end"),
        known_at=_day(known_at, "known_at"),
        sort=sort,
        limit=limit,
        page_size=page_size,
    )
    if q.date is not None and (q.start is not None or q.end is not None):
        raise ValueError("pass either date or start/end, not both")
    if q.start is not None and q.end is not None and q.start > q.end:
        raise ValueError(f"start {q.start} is after end {q.end}")
    if not keys and q.date is None and q.start is None and q.end is None:
        raise ValueError(
            f"pass {dataset.key}s, date, or start/end: a whole dataset is too large to fetch at once"
        )
    if q.known_at is not None and dataset.shape != Shape.ASOF:
        raise ValueError(f"known_at applies to as-of datasets; {dataset.code} is {dataset.shape}")
    if sort not in ("asc", "desc"):
        raise ValueError(f"sort must be 'asc' or 'desc', got {sort!r}")
    if sort == "desc" and dataset.shape == Shape.ASOF and q.date is not None:
        raise ValueError(f"sort applies to start/end; an as-of date query returns one row per {dataset.key}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if limit is not None and len(keys) > MAX_KEYS:
        raise ValueError(
            f"limit cannot be combined with more than {MAX_KEYS} {dataset.key}s, which are fetched in chunks"
        )
    if not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValueError(f"page_size must be between 1 and {MAX_PAGE_SIZE}")
    return q


def _keys(symbols: str | Iterable[str] | None, key: str) -> tuple[str, ...]:
    if symbols is None:
        return ()
    items = [symbols] if isinstance(symbols, str) else list(symbols)
    out: dict[str, None] = {}  # ordered, without duplicates
    for s in items:
        if not isinstance(s, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"{key}s must be strings, got {type(s).__name__}")
        s = s.strip()
        if not s or "," in s:
            raise ValueError(f"invalid {key} {s!r}")
        out[s] = None
    if not out:
        raise ValueError(f"{key}s is empty")
    return tuple(out)


def _day(value: DateLike | None, name: str) -> str | None:
    """A day as YYYY-MM-DD.

    A datetime (pandas.Timestamp included) is taken only at midnight without
    a timezone: otherwise which day it names depends on a timezone.
    """
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None or value.time() != dt.time():
            raise ValueError(
                f"{name}={value!r} is a moment, not a day; pass a datetime.date or 'YYYY-MM-DD' "
                "(dates are trading days in the exchange's local calendar)"
            )
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, str) and _DAY.match(value):  # pyright: ignore[reportUnnecessaryIsInstance]
        try:
            return dt.date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    raise ValueError(f"{name} must be a datetime.date or 'YYYY-MM-DD', got {value!r}")


def decode_page(response: httpx.Response) -> tuple[pl.DataFrame, str | None]:
    """The rows of an Arrow page and the cursor of the next page."""
    content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
    if content_type != ARROW:
        raise ArgdexError(
            f"expected an Arrow response, got {content_type or 'no content type'}; "
            "the server may predate Arrow support"
        )
    frame = pl.read_ipc_stream(io.BytesIO(response.content))
    return frame, response.headers.get(NEXT_CURSOR_HEADER) or None


def assemble(query: Query, pages: list[pl.DataFrame]) -> pl.DataFrame:
    """Join the pages of a query into one frame, in the documented order."""
    frame = pl.concat(pages, how="vertical", rechunk=True) if len(pages) > 1 else pages[0]
    by, descending = query.order()
    # polars' signature mentions numpy types pyright cannot resolve without numpy.
    return frame.sort(by, descending=descending, maintain_order=True)  # pyright: ignore[reportUnknownMemberType]
