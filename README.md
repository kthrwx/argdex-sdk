# argdex

Python client for the argdex market data API: historical datasets over REST
(returned as [polars](https://pola.rs) DataFrames, transferred as Apache Arrow)
and live streams over WebSocket.

> Work in progress: the API may change before 1.0.

## Install

Python 3.13 or later.

```bash
pip install "argdex @ git+https://github.com/kthrwx/argdex-sdk"
# or, with uv: uv add "argdex @ git+https://github.com/kthrwx/argdex-sdk"
```

## Authenticate

Create an API key in the argdex dashboard, then either pass it or set
`ARGDEX_API_KEY`:

```python
import argdex

client = argdex.Client()  # reads ARGDEX_API_KEY
client = argdex.Client(api_key="ahk_...")
```

`ARGDEX_BASE_URL` (or `base_url=`) points the client at another server.

## Catalog

```python
with argdex.Client() as client:
    print(client.whoami())  # the key's owner and permissions
    for d in client.datasets():  # every dataset and live stream
        print(d.code, d.shape, d.granted, d.summary)
    client.dataset("kr.stocks.ohlcv_1d").schema  # polars schema of its rows
```

## Query data

```python
import argdex

with argdex.Client() as client:
    # One symbol over a range: a polars DataFrame, ordered by (symbol, date)
    df = client.get("kr.stocks.ohlcv_1d", "005930", start="2026-01-01")

    # Many symbols (chunked by 100 for you), or one day across all symbols
    df = client.get("us.stocks.ohlcv_1d", ["AAPL", "MSFT"], start="2020-01-01", end="2025-12-31")
    df = client.get("kr.stocks.ohlcv_1d", date="2026-12-11")

    # The latest bars first
    df = client.get("kr.indices.ohlcv_1d", "KOSPI", sort="desc", limit=20)

    # Larger than memory: page by page
    for page in client.iter_pages("us.stocks.ohlcv_1d", start="2015-01-01"):
        ...
```

Results keep their types: dates are `Date`, instants UTC `Datetime`, and
integer columns with nulls stay `Int64`. For pandas, use
`argdex.to_pandas(df)` (needs `argdex[pandas]`): polars' own `to_pandas()`
turns such columns into floats and rounds large values.

### Point-in-time data

As-of datasets (`shape == "asof"`, such as `us.stocks.free_float`) keep every
revision with the day it became known. Pass `known_at` to see only what was
known on that day; without it, later revisions leak into the past:

```python
# Free float in effect on 2026-09-15, as known on 2026-09-15
client.get("us.stocks.free_float", ["AAPL", "MSFT"], date="2026-09-15", known_at="2026-09-15")
```

Check each dataset's `description` for its coverage and caveats, such as
whether prices are adjusted and whether delisted symbols are included.

### Async

`argdex.AsyncClient` has the same methods as coroutines; with more than 100
symbols it fetches the chunks concurrently.

```python
async with argdex.AsyncClient() as client:
    df = await client.get("kr.stocks.ohlcv_1d", symbols, start="2026-01-01")
```

### Retries and timeouts

Rate limits (HTTP 429) and transient gateway or network failures are retried
with backoff (`max_retries=2`). A request may take up to a minute on the
server; the client waits 65 s (`timeout=`). A query the server cuts short
raises `argdex.QueryTimeoutError`: ask for fewer symbols or a shorter range.
Retries are logged as warnings on the `argdex` logger; the API key never
appears in logs or reprs.

## Live streams

Live datasets (`shape == "live"`) stream over one WebSocket. Subscribe, then
iterate rows of every subscription in arrival order:

```python
with argdex.Client() as client, client.live() as live:
    live.subscribe("live.qnt.ohlcv_1m", ["BTCUSDT", "ETHUSDT"])
    for row in live:
        if row["final"]:  # the bar closed
            print(row.symbol, row.time, row["close"])
```

Each `LiveRow` has `stream`, `symbol`, `time` (UTC), `snapshot` and `data`;
`row["close"]` reads a column. Rows with the same symbol and time are
versions of one row: a bar is sent while it forms, and its last version has
`final` set. `argdex.rows_to_polars(rows)` collects rows of one stream into a
typed DataFrame.

On subscribing, each symbol's latest row comes first, marked `snapshot`
(`snapshot=False` skips it). `"*"` subscribes to every symbol of a stream that
allows it, including later ones.

The client reconnects by itself when the server restarts, the network drops,
or the consumer falls behind, and resubscribes. Rows sent while disconnected
are not replayed: the latest row of each symbol arrives as a snapshot, and
rows already delivered are not repeated. Pass `on_status` to know when this
happens:

```python
def on_status(status: argdex.LiveStatus) -> None:
    print(status.kind, status.message)  # connected, disconnected, reconnected, revoked


with client.live(on_status=on_status) as live:
    ...
```

Iteration raises `argdex.LiveError` when the connection cannot resume, such
as for a revoked API key. `subscribe` raises `argdex.SubscriptionError`,
subscribing none of the topics, when the server refuses any of them.
`AsyncClient.live()` is the same with `await live.subscribe(...)` and
`async for row in live`.

## Errors

Every exception derives from `argdex.ArgdexError`; API errors from
`argdex.APIStatusError`, with the HTTP `status_code` and the server's error
`code`. See `argdex.errors` for the full hierarchy.

## Development

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                  # .venv with the dev tools, from uv.lock
uv run pytest
uv run ruff check && uv run ruff format --check
uv run pyright
uv run --isolated --python 3.13 pytest   # another supported Python
```

`tests/integration` runs against a real server and is skipped unless
`ARGDEX_TEST_API_KEY` (and `ARGDEX_TEST_BASE_URL`) is set. It checks
contracts that hold for any data: catalogued types, the same rows however a
query is chunked or paged, and `known_at`. Use a key granted every dataset
you want covered; datasets it lacks are skipped.

## License

Apache License 2.0; see [LICENSE](LICENSE).
