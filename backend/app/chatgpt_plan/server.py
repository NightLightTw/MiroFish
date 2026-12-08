"""The local OpenAI-compatible shim: Chat Completions in, plan-billed Responses out."""

from __future__ import annotations

from typing import Any, Optional

import httpx
from flask import Flask, jsonify, request

from .auth import AuthError, PlanAuth
from .translate import (
    USAGE_LIMIT_CODE,
    UpstreamError,
    iter_sse_events,
    response_error,
    to_chat_completion,
    to_responses_request,
)

API_BASE = "https://api.openai.com/v1"
DEFAULT_PORT = 8787
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def _http_error(response: httpx.Response) -> UpstreamError:
    """Keep upstream's status and code. Admission failures may carry only {"detail": ...}."""
    response.read()
    code = message = None
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            code, message = error.get("code"), error.get("message")
        else:
            message = body.get("detail") or error
    message = str(message or f"upstream returned HTTP {response.status_code}")
    request_id = response.headers.get("x-request-id")
    if request_id:
        message = f"{message} (request {request_id})"
    return response_error(code, message, response.status_code)


def create_app(auth: PlanAuth, http: Optional[httpx.Client] = None) -> Flask:
    app = Flask(__name__)
    http = http or httpx.Client(timeout=httpx.Timeout(600, connect=15))

    def open_upstream(method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Send with the plan token, refreshing once if upstream answers 401."""
        token = auth.access_token()
        for retried in (False, True):
            upstream = http.send(
                http.build_request(method, f"{API_BASE}{path}", headers={"Authorization": f"Bearer {token}"}, **kwargs),
                stream=True,
            )
            if upstream.status_code != 401 or retried:
                break
            upstream.close()
            token = auth.access_token(stale=token)
        if upstream.status_code >= 400:
            try:
                raise _http_error(upstream)
            finally:
                upstream.close()
        return upstream

    @app.before_request
    def local_only() -> Any:
        # Reject DNS-rebinding pages: only a client that addressed this machine by loopback gets in.
        if request.host.rsplit(":", 1)[0] not in LOCAL_HOSTS:
            return jsonify({"error": {"message": "this shim only serves loopback clients", "code": None}}), 403
        return None

    @app.errorhandler(UpstreamError)
    def upstream_error(error: UpstreamError) -> Any:
        response = jsonify(error.body())
        if error.code == USAGE_LIMIT_CODE:
            # The plan is used up: the OpenAI SDK must fail now instead of retrying into the limit.
            response.headers["x-should-retry"] = "false"
        return response, error.status

    @app.errorhandler(AuthError)
    def auth_error(error: AuthError) -> Any:
        return jsonify({"error": {"message": str(error), "type": "chatgpt_plan_error", "code": "chatgpt_plan_auth"}}), 401

    @app.errorhandler(httpx.HTTPError)
    def network_error(error: httpx.HTTPError) -> Any:
        message = f"could not reach OpenAI: {type(error).__name__}"
        return jsonify({"error": {"message": message, "type": "chatgpt_plan_error", "code": "upstream_unreachable"}}), 502

    @app.post("/v1/chat/completions")
    def chat_completions() -> Any:
        body = request.get_json()
        try:
            payload = to_responses_request(body)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return jsonify({"error": {"message": f"unsupported request: {e}", "type": "invalid_request_error", "code": None}}), 400
        upstream = open_upstream("POST", "/responses", json=payload)
        try:
            return jsonify(to_chat_completion(iter_sse_events(upstream.iter_lines()), body["model"]))
        finally:
            upstream.close()

    @app.get("/v1/models")
    def models() -> Any:
        upstream = open_upstream("GET", "/models")
        try:
            upstream.read()
            listed = [m for m in upstream.json().get("models") or [] if m.get("visibility") == "list"]
        finally:
            upstream.close()
        return jsonify(
            {
                "object": "list",
                "data": [
                    {"id": m["slug"], "object": "model", "owned_by": "openai", "display_name": m.get("display_name")}
                    for m in listed
                ],
            }
        )

    return app
