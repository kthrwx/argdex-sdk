"""A fake of the server's live endpoint (GET /v1/live), speaking its protocol.

It follows the server: Bearer auth on the upgrade, a ready
message, subscribe replies (accepted topics, then one error per refused
topic, then snapshots), data messages, unsubscribe, lag, revocation and the
close codes 1001, 1008 and 1013.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from .conftest import API_KEY

SYMBOL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")


class FakeLiveServer:
    def __init__(self) -> None:
        self.streams = {"live.qnt.ohlcv_1m": True, "live.qnt.ohlcv_5m": False}  # code -> all_symbols
        self.forbidden: set[str] = set()
        self.refuse_with: int | None = None  # close code right after the upgrade
        self.latest: dict[str, dict[str, dict[str, Any]]] = {}  # stream -> symbol -> row
        self.connections: dict[ServerConnection, set[str]] = {}
        self.received: list[dict[str, Any]] = []
        self.connects = 0
        self._server: Server | None = None
        self.port = 0

    async def __aenter__(self) -> FakeLiveServer:
        self._server = await serve(self._handle, "127.0.0.1", 0, process_request=self._auth)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _auth(self, connection: ServerConnection, request: Request) -> Response | None:
        if request.headers.get("Authorization") != f"Bearer {API_KEY}":
            body = json.dumps(
                {"error": {"code": "unauthorized", "message": "authentication required"}}
            ).encode()
            return Response(401, "Unauthorized", Headers([("Content-Type", "application/json")]), body)
        return None

    async def _handle(self, ws: ServerConnection) -> None:
        self.connects += 1
        if self.refuse_with is not None:
            await ws.close(self.refuse_with, "refused")
            return
        self.connections[ws] = set()
        try:
            await ws.send(json.dumps({"op": "ready", "permissions": ["live"]}))
            async for raw in ws:
                req = json.loads(raw)
                self.received.append(req)
                if req["op"] == "subscribe":
                    await self._subscribe(ws, req)
                elif req["op"] == "unsubscribe":
                    done = [t for t in req["topics"] if t in self.connections[ws]]
                    self.connections[ws].difference_update(done)
                    await ws.send(json.dumps({"op": "unsubscribed", "id": req["id"], "topics": done}))
        except ConnectionClosed:
            pass
        finally:
            self.connections.pop(ws, None)

    async def _subscribe(self, ws: ServerConnection, req: dict[str, Any]) -> None:
        accepted: list[str] = []
        errors: list[dict[str, Any]] = []
        for topic in req["topics"]:
            stream, _, symbol = topic.partition("@")
            error = None
            if stream not in self.streams:
                error = ("unknown_topic", "no such stream: " + stream)
            elif symbol == "*" and not self.streams[stream]:
                error = ("bad_request", stream + " is subscribed to by symbol only")
            elif symbol != "*" and not SYMBOL.match(symbol):
                error = ("bad_request", "invalid symbol")
            elif stream in self.forbidden:
                error = ("forbidden", "api key lacks permission " + stream)
            if error:
                errors.append(
                    {"op": "error", "id": req["id"], "topic": topic, "code": error[0], "message": error[1]}
                )
            else:
                accepted.append(topic)
        new = [t for t in accepted if t not in self.connections[ws]]
        self.connections[ws].update(accepted)
        await ws.send(json.dumps({"op": "subscribed", "id": req["id"], "topics": accepted}))
        for e in errors:
            await ws.send(json.dumps(e))
        snap: dict[str, list[dict[str, Any]]] = {}
        for topic in new:
            stream, _, symbol = topic.partition("@")
            for sym, row in self.latest.get(stream, {}).items():
                if symbol in ("*", sym):
                    snap.setdefault(stream, []).append(row)
        for stream, rows in snap.items():
            await ws.send(json.dumps({"op": "snapshot", "stream": stream, "rows": rows}))

    async def publish(self, stream: str, row: dict[str, Any]) -> None:
        """Publish a row to every subscriber, as the server does."""
        self.latest.setdefault(stream, {})[row["symbol"]] = row
        for ws, topics in list(self.connections.items()):
            if f"{stream}@{row['symbol']}" in topics or f"{stream}@*" in topics:
                await ws.send(json.dumps({"op": "data", "stream": stream, "seq": 1, "rows": [row]}))

    async def close_all(self, code: int, reason: str = "", *, lag: bool = False) -> None:
        for ws in list(self.connections):
            if lag:
                await ws.send(json.dumps({"op": "lag"}))
            await ws.close(code, reason)

    async def revoke(self, topic: str) -> None:
        for ws, topics in self.connections.items():
            if topic in topics:
                topics.discard(topic)
                await ws.send(
                    json.dumps(
                        {"op": "error", "topic": topic, "code": "revoked", "message": "permission revoked"}
                    )
                )

    async def wait_for(self, predicate: Any, timeout: float = 3.0) -> None:  # noqa: ASYNC109
        async with asyncio.timeout(timeout):
            while not predicate():  # noqa: ASYNC110 - polls state a test arranges
                await asyncio.sleep(0.01)


def bar(symbol: str, minute: int, close: float, *, final: bool = False) -> dict[str, Any]:
    ts = 1_765_843_200_000 + minute * 60_000
    return {
        "symbol": symbol,
        "ts": ts,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": None,
        "final": final,
        "published_at": ts + 1_234,
    }
