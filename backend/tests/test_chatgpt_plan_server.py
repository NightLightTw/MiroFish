import json
import time

import httpx
import openai
import pytest

from app.chatgpt_plan.auth import PlanAuth
from app.chatgpt_plan.server import create_app
from app.utils.cost_tracker import CostContext, Phase, read_records
from app.utils.llm_client import LLMClient, LLMResponseError

SCOPE = "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke"
LIMIT = {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit reached"}


def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def text_stream(text="hello", status="completed", **response):
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    final = {
        "id": "resp_1",
        "model": "gpt-plan",
        "status": status,
        "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
        **response,
    }
    return sse({"type": "response.output_item.done", "item": item}, {"type": f"response.{status}", "response": final})


class Upstream:
    """Stands in for auth.openai.com and api.openai.com."""

    def __init__(self, respond):
        self.respond = respond
        self.requests = []
        self.refreshes = 0

    def __call__(self, request):
        if request.url.host == "auth.openai.com":
            self.refreshes += 1
            return httpx.Response(
                200,
                json={
                    "access_token": f"access-{self.refreshes}",
                    "refresh_token": f"refresh-{self.refreshes}",
                    "expires_in": 3600,
                    "scope": SCOPE,
                },
            )
        self.requests.append(request)
        return self.respond(request)


def make(tmp_path, respond, signed_in=True):
    upstream = Upstream(respond)
    http = httpx.Client(transport=httpx.MockTransport(upstream))
    path = tmp_path / "cred.json"
    if signed_in:
        cred = {
            "client_id": "oaiapp_test",
            "access_token": "access-0",
            "refresh_token": "refresh-0",
            "expires_at": time.time() + 3600,
        }
        path.write_text(json.dumps(cred), encoding="utf-8")
    app = create_app(PlanAuth(path, http=http), http=http)
    return app, upstream


def ask(app, **extra):
    body = {"model": "gpt-plan", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], **extra}
    return app.test_client().post("/v1/chat/completions", json=body)


def test_chat_completion_goes_to_the_responses_api_with_the_plan_token(tmp_path):
    app, upstream = make(tmp_path, lambda request: httpx.Response(200, text=text_stream()))

    response = ask(app, temperature=0.7, max_tokens=50)

    assert response.status_code == 200
    assert response.json["choices"][0]["message"]["content"] == "hello"
    assert response.json["usage"]["billing"] == "chatgpt_plan"
    sent = upstream.requests[0]
    assert str(sent.url) == "https://api.openai.com/v1/responses"
    assert sent.headers["authorization"] == "Bearer access-0"
    assert json.loads(sent.content) == {
        "model": "gpt-plan",
        "instructions": "be brief",
        "input": [{"role": "user", "content": "hi"}],
        "store": False,
        "stream": True,
    }


def test_a_401_refreshes_the_token_once_and_retries(tmp_path):
    def respond(request):
        if request.headers["authorization"] == "Bearer access-0":
            return httpx.Response(401, json={"detail": "expired"})
        return httpx.Response(200, text=text_stream())

    app, upstream = make(tmp_path, respond)

    assert ask(app).status_code == 200
    assert [r.headers["authorization"] for r in upstream.requests] == ["Bearer access-0", "Bearer access-1"]
    assert upstream.refreshes == 1


def test_a_second_401_is_returned_not_retried_forever(tmp_path):
    app, upstream = make(tmp_path, lambda request: httpx.Response(401, json={"detail": "no direct permission"}))

    response = ask(app)

    assert response.status_code == 401
    assert "no direct permission" in response.json["error"]["message"]
    assert len(upstream.requests) == 2


@pytest.mark.parametrize(
    "respond",
    [
        lambda request: httpx.Response(429, json={"error": LIMIT}),
        lambda request: httpx.Response(200, text=sse({"type": "response.failed", "response": {"error": LIMIT}})),
    ],
    ids=["before the stream", "mid-stream"],
)
def test_usage_limit_is_a_clear_429_that_clients_must_not_retry(tmp_path, respond):
    app, upstream = make(tmp_path, respond)

    response = ask(app)

    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    assert response.json["error"]["code"] == "subscription_sharing_usage_limit_exceeded"
    assert "chatgpt.com/settings/usage" in response.json["error"]["message"]
    assert len(upstream.requests) == 1


def test_admission_failure_keeps_its_status_and_detail(tmp_path):
    app, _ = make(tmp_path, lambda request: httpx.Response(503, json={"detail": "direct routing unavailable"}))

    response = ask(app)

    assert response.status_code == 503
    assert "direct routing unavailable" in response.json["error"]["message"]


def test_without_sign_in_nothing_is_sent_upstream(tmp_path):
    app, upstream = make(tmp_path, lambda request: httpx.Response(500), signed_in=False)

    response = ask(app)

    assert response.status_code == 401
    assert "app.chatgpt_plan login" in response.json["error"]["message"]
    assert upstream.requests == []


def test_streaming_clients_are_refused(tmp_path):
    app, upstream = make(tmp_path, lambda request: httpx.Response(500))

    assert ask(app, stream=True).status_code == 400
    assert upstream.requests == []


def test_requests_addressed_to_another_host_are_refused(tmp_path):
    app, upstream = make(tmp_path, lambda request: httpx.Response(500))

    response = app.test_client().post("/v1/chat/completions", json={}, headers={"Host": "evil.example"})

    assert response.status_code == 403
    assert upstream.requests == []


def test_models_lists_only_the_plan_models_meant_for_display(tmp_path):
    catalog = {
        "models": [
            {"slug": "gpt-plan", "display_name": "GPT Plan", "visibility": "list"},
            {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
        ]
    }
    app, upstream = make(tmp_path, lambda request: httpx.Response(200, json=catalog))

    response = app.test_client().get("/v1/models")

    assert str(upstream.requests[0].url) == "https://api.openai.com/v1/models"
    assert [m["id"] for m in response.json["data"]] == ["gpt-plan"]


def sdk_client(app):
    return openai.OpenAI(
        api_key="unused",
        base_url="http://127.0.0.1:8787/v1",
        http_client=httpx.Client(transport=httpx.WSGITransport(app=app)),
    )


def llm_client(app):
    client = LLMClient(api_key="unused", base_url="http://127.0.0.1:8787/v1", model="gpt-plan")
    client.client = sdk_client(app)
    return client


def test_llm_client_gets_text_and_the_call_is_logged_as_plan_usage(tmp_path):
    from app.utils import cost_tracker

    app, _ = make(tmp_path, lambda request: httpx.Response(200, text=text_stream('{"ok": true}')))
    log = tmp_path / "cost_log.jsonl"
    token = cost_tracker._current.set(CostContext(Phase.PREPARE, log_path=str(log)))
    try:
        assert llm_client(app).chat_json([{"role": "user", "content": "reply in JSON"}]) == {"ok": True}
    finally:
        cost_tracker._current.reset(token)

    event = read_records(str(log))[0]
    assert (event["prompt_tokens"], event["completion_tokens"]) == (12, 5)
    assert (event["cost_usd"], event["cost_source"]) == (0.0, "chatgpt_plan")


def test_llm_client_sees_a_cut_off_reply_as_length(tmp_path):
    cut = text_stream("partial", status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    app, upstream = make(tmp_path, lambda request: httpx.Response(200, text=cut))

    with pytest.raises(LLMResponseError) as raised:
        llm_client(app).chat([{"role": "user", "content": "hi"}])

    assert raised.value.finish_reason == "length"
    assert len(upstream.requests) == 2  # the one retry without an output cap


def test_openai_sdk_reads_tool_calls_and_fails_fast_on_the_usage_limit(tmp_path):
    call = {"type": "function_call", "call_id": "call_1", "name": "create_post", "arguments": '{"content":"hi"}'}
    stream = sse(
        {"type": "response.output_item.done", "item": call},
        {"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}},
    )
    tool = {"type": "function", "function": {"name": "create_post", "parameters": {"type": "object", "properties": {}}}}
    app, upstream = make(tmp_path, lambda request: httpx.Response(200, text=stream))

    result = sdk_client(app).chat.completions.create(
        model="gpt-plan", messages=[{"role": "user", "content": "post something"}], tools=[tool]
    )

    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].message.tool_calls[0].function.name == "create_post"
    assert json.loads(upstream.requests[0].content)["input"][0]["type"] == "additional_tools"

    app, upstream = make(tmp_path, lambda request: httpx.Response(429, json={"error": LIMIT}))
    with pytest.raises(openai.RateLimitError, match="subscription_sharing_usage_limit_exceeded"):
        sdk_client(app).chat.completions.create(model="gpt-plan", messages=[{"role": "user", "content": "hi"}])
    assert len(upstream.requests) == 1
