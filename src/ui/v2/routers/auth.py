"""Signing in and out."""
from __future__ import annotations

from urllib.parse import parse_qs

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from src.ui.v2 import auth as v2_auth

router = APIRouter()


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    from src.ui.v2.app import get_templates
    error = None if v2_auth.token_is_set() else (
        "This dashboard has no access token yet. Set DASHBOARD_AUTH_TOKEN and start the bot again.")
    return get_templates().TemplateResponse(request, "login.html", {"title": "Sign in", "error": error})


@router.post("/api/auth/login")
async def login_submit(request: Request):
    from src.ui.v2.app import get_templates
    if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
        return JSONResponse({"error": "invalid_login_format"}, status_code=415)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            return JSONResponse({"error": "request_body_too_large"}, status_code=413)
        body.extend(chunk)
    try:
        token = parse_qs(body.decode("utf-8"), max_num_fields=4).get("token", [""])[0]
    except (UnicodeError, ValueError):
        return JSONResponse({"error": "invalid_login_format"}, status_code=400)
    if not v2_auth.login_with_token(token.strip()):
        return get_templates().TemplateResponse(
            request,
            "login.html",
            {"title": "Sign in", "error": "Invalid token."},
            status_code=401,
        )
    response = RedirectResponse(url="/", status_code=303)
    v2_auth.revoke_session(request)
    secure = request.url.scheme == "https"
    v2_auth.issue_cookie(response, secure=secure)
    return response


@router.post("/api/auth/logout")
async def logout(request: Request):
    response = RedirectResponse(url="/login", status_code=303)
    v2_auth.clear_cookie(response, request)
    return response
