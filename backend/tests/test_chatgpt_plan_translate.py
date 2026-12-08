import json

import pytest

from app.chatgpt_plan.translate import (
    UpstreamError,
    iter_sse_events,
    to_chat_completion,
    to_responses_request,
)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def completed(output=None, **extra):
    response = {"id": "resp_1", "model": "gpt-x", "status": "completed", "output": output or [], **extra}
    return {"type": "response.completed", "response": response}


def text_item(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def test_request_sets_required_fields_and_drops_rejected_ones():
    out = to_responses_request(
        {
            "model": "gpt-x",
            "messages": [
                {"role": "system", "content": "You are Ada."},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 100,
            "max_completion_tokens": 100,
            "user": "u1",
            "metadata": {"a": "b"},
            "response_format": {"type": "json_object"},
        }
    )

    assert out == {
        "model": "gpt-x",
        "instructions": "You are Ada.",
        "input": [{"role": "user", "content": "hi"}],
        "store": False,
        "stream": True,
        "text": {"format": {"type": "json_object"}},
    }


def test_request_never_sends_a_system_item():
    out = to_responses_request(
        {
            "model": "gpt-x",
            "messages": [
                {"role": "system", "content": "first"},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "later"},
            ],
        }
    )

    assert out["instructions"] == "first"
    assert [item["role"] for item in out["input"]] == ["user", "developer"]


def test_tool_round_trip_keeps_call_ids():
    out = to_responses_request(
        {
            "model": "gpt-x",
            "tools": [WEATHER_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "messages": [
                {"role": "user", "content": "weather in Taipei?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Taipei"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        }
    )

    assert "tools" not in out
    assert out["tool_choice"] == {"type": "function", "name": "get_weather"}
    assert out["input"] == [
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Look up weather",
                    "parameters": WEATHER_TOOL["function"]["parameters"],
                }
            ],
        },
        {"role": "user", "content": "weather in Taipei?"},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Taipei"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"model": "gpt-x", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        {"model": "gpt-x", "messages": []},
        {"model": "gpt-x", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
    ],
)
def test_request_rejects_what_it_cannot_carry(body):
    with pytest.raises(ValueError):
        to_responses_request(body)


def test_sse_lines_become_events():
    lines = [
        "event: response.output_text.delta",
        'data: {"type":"response.output_text.delta","delta":"he"}',
        "",
        'data: {"type":"response.completed",',
        'data: "response":{}}',
        "",
        "data: [DONE]",
    ]

    assert [e["type"] for e in iter_sse_events(lines)] == ["response.output_text.delta", "response.completed"]


def test_text_response_with_usage():
    events = [
        {"type": "response.output_item.done", "item": text_item("hello")},
        completed(
            usage={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 2},
            }
        ),
    ]

    result = to_chat_completion(events, "gpt-x")

    choice = result["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "hello"}
    assert choice["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] == 12
    assert result["usage"]["completion_tokens"] == 5
    assert result["usage"]["total_tokens"] == 17
    assert result["usage"]["billing"] == "chatgpt_plan"


def test_output_is_read_from_the_final_response_when_no_items_streamed():
    result = to_chat_completion([completed([text_item("from final")])], "gpt-x")

    assert result["choices"][0]["message"]["content"] == "from final"


def test_tool_calls_response():
    call = {"type": "function_call", "call_id": "call_9", "name": "get_weather", "arguments": '{"city":"Taipei"}'}

    result = to_chat_completion([{"type": "response.output_item.done", "item": call}, completed()], "gpt-x")

    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == [
        {"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Taipei"}'}}
    ]


def test_incomplete_response_reports_length():
    events = [
        {"type": "response.output_item.done", "item": text_item("cut of")},
        {
            "type": "response.incomplete",
            "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
        },
    ]

    result = to_chat_completion(events, "gpt-x")

    assert result["choices"][0]["finish_reason"] == "length"
    assert result["choices"][0]["message"]["content"] == "cut of"


def test_usage_limit_failure_is_a_429_that_names_the_cause():
    failed = {
        "type": "response.failed",
        "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}},
    }

    with pytest.raises(UpstreamError) as raised:
        to_chat_completion([failed], "gpt-x")

    assert raised.value.status == 429
    assert raised.value.code == "subscription_sharing_usage_limit_exceeded"
    assert "chatgpt.com/settings/usage" in json.dumps(raised.value.body())


def test_interrupted_stream_is_an_error():
    with pytest.raises(UpstreamError) as raised:
        to_chat_completion([{"type": "response.output_item.done", "item": text_item("partial")}], "gpt-x")

    assert raised.value.status == 502


def test_json_schema_without_strict_is_sent_non_strict():
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "X", "schema": {"type": "object"}}},
    }
    assert to_responses_request(body)["text"]["format"] == {
        "type": "json_schema", "strict": False, "name": "X", "schema": {"type": "object"},
    }


def test_json_schema_keeps_an_explicit_strict():
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "X", "strict": True, "schema": {"type": "object"}}},
    }
    assert to_responses_request(body)["text"]["format"]["strict"] is True
