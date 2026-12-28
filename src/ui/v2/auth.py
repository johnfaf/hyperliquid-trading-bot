"""Revocable operator sessions for the v2 dashboard."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Optional

from fastapi import Request, Response
from starlette.responses import RedirectResponse

COOKIE_NAME = "dashboard_v2_auth"
DEFAULT_TTL_S = 86400
_LOCK = threading.Lock()
_SESSIONS: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
_LOGIN_ATTEMPTS: deque[tuple[float, str]] = deque()


def _server_token() -> str:
    return os.environ.get("DASHBOARD_AUTH_TOKEN", "").strip()


def token_is_set() -> bool:
    return bool(_server_token())


def _session_ttl_s() -> int:
    try:
        raw = int(os.environ.get("DASHBOARD_SESSION_TTL_S", str(DEFAULT_TTL_S)))
    except (TypeError, ValueError):
        raw = DEFAULT_TTL_S
    return max(300, min(raw, 30 * 86400))


def login_rate_allowed(peer: str) -> bool:
    now = time.monotonic()
    with _LOCK:
        while _LOGIN_ATTEMPTS and _LOGIN_ATTEMPTS[0][0] <= now - 60:
            _LOGIN_ATTEMPTS.popleft()
        if len(_LOGIN_ATTEMPTS) >= 120 or sum(host == peer for _, host in _LOGIN_ATTEMPTS) >= 12:
            return False
        _LOGIN_ATTEMPTS.append((now, peer))
        return True


def origin_allowed(connection: Any) -> bool:
    scheme = {"ws": "http", "wss": "https"}.get(connection.url.scheme, connection.url.scheme)
    override = os.environ.get("DASHBOARD_TRUSTED_ORIGIN", "").strip()
    expected = (override if scheme == "https" and override
                else f"{scheme}://{connection.url.netloc}")
    return connection.headers.get("origin") == expected


def transport_allowed(connection: Any) -> bool:
    if connection.url.scheme in {"https", "wss"}:
        return True
    if not connection.client or connection.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return False
    try:
        peer = ipaddress.ip_address(connection.client.host)
    except ValueError:
        return False
    extra = {value.strip() for value in os.environ.get("DASHBOARD_TUNNEL_TRUSTED_PEERS", "").split(",")}
    return peer.is_loopback or (peer.is_private and str(peer) in extra)


def issue_cookie(response: Response, *, secure: bool = True) -> None:
    token = _server_token()
    if not token:
        return
    ttl = _session_ttl_s()
    cookie_value = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _LOCK:
        for key in [key for key, (expires, _) in _SESSIONS.items() if expires <= now]:
            del _SESSIONS[key]
        if len(_SESSIONS) >= 256:
            _SESSIONS.popitem(last=False)
        _SESSIONS[cookie_value] = (now + ttl, hashlib.sha256(token.encode()).digest())
    response.set_cookie(
        COOKIE_NAME,
        cookie_value,
        max_age=ttl,
        httponly=True,
        secure=secure,
        samesite="lax",
    )


def revoke_session(request: Request) -> None:
    with _LOCK:
        _SESSIONS.pop(request.cookies.get(COOKIE_NAME, ""), None)


def clear_cookie(response: Response, request: Request) -> None:
    revoke_session(request)
    response.delete_cookie(COOKIE_NAME)


def verify_cookie(request: Any) -> bool:
    token = _server_token()
    raw = request.cookies.get(COOKIE_NAME, "")
    if not token or len(raw) != 43 or not transport_allowed(request):
        return False
    with _LOCK:
        session = _SESSIONS.get(raw)
    return bool(session and session[0] > time.monotonic()
                and hmac.compare_digest(session[1], hashlib.sha256(token.encode()).digest()))


def read_access_allowed(request: Any) -> bool:
    return verify_cookie(request)


def login_with_token(submitted_token: str) -> bool:
    """Constant-time compare submitted token against the server token."""
    expected = _server_token()
    return bool(expected and hmac.compare_digest(submitted_token.encode(), expected.encode()))


def require_auth(request: Request) -> Optional[RedirectResponse]:
    """FastAPI dependency: returns a redirect-to-login if not authed.

    Returning a Response from a route is the natural FastAPI way to
    short-circuit. Routes that need authed-only behaviour should call
    this and return its result if non-None.
    """
    if verify_cookie(request):
        return None
    return RedirectResponse(url="/login", status_code=303)
