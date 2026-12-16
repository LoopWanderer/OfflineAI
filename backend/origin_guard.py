"""origin_guard.py -- the app answers its own pages, not other web pages (KI-004).

The app has no password and listens on this computer only. But any web page open
in the user's browser can send requests to 127.0.0.1 too, so a page on the
internet could have added files to the Knowledge Base or wiped a session. Two
headers that a page cannot change tell them apart:

  Origin  the page a request comes from. Browsers send it with every POST and
          with every request to another site. It must be the address the request
          went to: the app's own page. No Origin means no web page: a script, curl,
          the address bar.
  Host    the address the request went to. It must be this computer's name
          (`localhost`) or a plain IP address. Otherwise a site could point its own
          name at 127.0.0.1 ("DNS rebinding") and its page would count as ours.

An SSH tunnel works on any port: the browser then calls the app `localhost:<port>`
in both headers. To open the app under another name, list that name in
`config.ALLOWED_HOSTS`.
"""

from __future__ import annotations

import ipaddress
import logging
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from backend import config

log = logging.getLogger("offline_ai.origin_guard")

# `testserver` is what FastAPI's TestClient calls the app (the tests and the demo
# scripts). No website can own a name without a dot.
_OWN_NAMES = frozenset({"localhost", "testserver"})

OTHER_PAGE = "This request came from another web page, so OFFLINE AI refused it."


def _name_of(host: str) -> str:
    """The name or address in a Host header, without its port."""
    try:
        return (urlsplit(f"//{host}").hostname or "").rstrip(".")
    except ValueError:
        return ""


def _is_this_app(host: str) -> bool:
    name = _name_of(host)
    if name in _OWN_NAMES or name in config.ALLOWED_HOSTS:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def refusal(headers: Headers) -> str:
    """Why a request with these headers is refused, for the user; "" if it isn't."""
    host = headers.get("host", "")
    if host and not _is_this_app(host):
        return (f"OFFLINE AI answers at localhost or 127.0.0.1, not at '{_name_of(host)[:80]}'. "
                "To use that name, add it to OFFLINE_AI_ALLOWED_HOSTS.")
    origin = headers.get("origin", "")
    if not origin:
        return ""
    if origin == "null":
        # A sandboxed page or a local file. Our own page sends this too when the
        # browser is set to hide where requests come from; then it says so here.
        return "" if headers.get("sec-fetch-site") == "same-origin" else OTHER_PAGE
    return "" if urlsplit(origin).netloc.lower() == host.lower() else OTHER_PAGE


class OriginGuard:
    """ASGI middleware: a refused request gets a 403 and reaches no route."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        why = refusal(headers)
        if not why:
            return await self.app(scope, receive, send)
        log.warning("refused %s %s: origin %r, host %r", scope.get("method", "websocket"),
                    scope["path"], headers.get("origin", "")[:200], headers.get("host", "")[:200])
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        await JSONResponse({"detail": why}, status_code=403)(scope, receive, send)
