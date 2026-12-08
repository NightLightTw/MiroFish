"""Chat Completions <-> Responses translation for ChatGPT plan usage. Pure functions.

Request rules come from OpenAI's "Preview limitations" page for plan usage:
``store: false`` and ``stream: true`` are required, sampling and output-cap
fields are rejected, and system text goes in ``instructions``.
"""

from __future__ import annotations

import json
import time
from itertools import chain
from typing import Any, Dict, Iterable, Iterator, List, Optional

from ..utils.cost_tracker import PLAN_BILLING

USAGE_URL = "https://chatgpt.com/settings/usage"
USAGE_LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"

# Upstream error code -> the HTTP status OpenAI documents for it.
_ERROR_STATUS = {
    USAGE_LIMIT_CODE: 429,
    "subscription_sharing_usage_unavailable": 503,
    "subscription_sharing_user_unavailable": 503,
    "subscription_sharing_unsupported_capability": 400,
    "subscription_sharing_user_not_eligible": 403,
    "subscription_sharing_route_not_supported": 403,
    "subscription_sharing_invalid_user": 401,
}


class UpstreamError(Exception):
    """A failure to surface to the client as an OpenAI-style error body."""

    def __init__(self, status: int, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.code = code

    def body(self) -> Dict[str, Any]:
        return {"error": {"message": str(self), "type": "chatgpt_plan_error", "code": self.code}}


def response_error(code: Optional[str], message: Optional[str], status: Optional[int] = None) -> UpstreamError:
    """Build the error for an upstream code, saying where to look when the plan is used up."""
    text = message or code or "upstream request failed"
    if code == USAGE_LIMIT_CODE:
        text = (
            f"ChatGPT plan usage limit reached ({code}). Nothing was billed elsewhere. "
            f"Check the plan and this app's weekly limit at {USAGE_URL}. Upstream said: {text}"
        )
    return UpstreamError(status or _ERROR_STATUS.get(code or "", 502), text, code)


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            raise ValueError("only text message content is supported")
        parts.append(part.get("text") or "")
    return "".join(parts)


def _tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    if tool.get("type") != "function":
        raise ValueError("only function tools are supported")
    fn = tool["function"]
    out = {"type": "function", "name": fn["name"], "parameters": fn.get("parameters") or {"type": "object", "properties": {}}}
    for key in ("description", "strict"):
        if fn.get(key) is not None:
            out[key] = fn[key]
    return out


def _text_format(response_format: Dict[str, Any]) -> Dict[str, Any]:
    if response_format.get("type") == "json_schema":
        # Chat Completions treats a schema without "strict" as non-strict; the plan route defaults to strict.
        return {"type": "json_schema", "strict": False, **response_format["json_schema"]}
    return {"type": response_format.get("type")}


def to_responses_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a Chat Completions request body. Raises ValueError on input it cannot carry."""
    if body.get("stream"):
        raise ValueError("stream=true is not supported by this shim")
    if not body.get("model") or not body.get("messages"):
        raise ValueError("model and messages are required")

    instructions: List[str] = []
    items: List[Dict[str, Any]] = []
    for message in body["messages"]:
        role = message.get("role")
        if role in ("system", "developer"):
            text = _text(message.get("content"))
            if items:  # a system item is rejected upstream; a later one becomes a developer message
                items.append({"role": "developer", "content": text})
            else:
                instructions.append(text)
        elif role == "user":
            items.append({"role": "user", "content": _text(message.get("content"))})
        elif role == "assistant":
            text = _text(message.get("content"))
            if text:
                items.append({"role": "assistant", "content": text})
            for call in message.get("tool_calls") or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"].get("arguments") or "{}",
                    }
                )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": _text(message.get("content")),
                }
            )
        else:
            raise ValueError(f"unsupported message role: {role!r}")

    if body.get("tools"):
        # Plan usage takes function tools in an additional_tools input item, not top-level tools.
        items.insert(0, {"type": "additional_tools", "role": "developer", "tools": [_tool(t) for t in body["tools"]]})

    out: Dict[str, Any] = {"model": body["model"], "input": items, "store": False, "stream": True}
    if instructions:
        out["instructions"] = "\n\n".join(instructions)
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        out["tool_choice"] = {"type": "function", "name": choice["function"]["name"]}
    elif choice is not None:
        out["tool_choice"] = choice
    if body.get("parallel_tool_calls") is not None:
        out["parallel_tool_calls"] = body["parallel_tool_calls"]
    if body.get("response_format"):
        out["text"] = {"format": _text_format(body["response_format"])}
    if body.get("reasoning_effort"):
        out["reasoning"] = {"effort": body["reasoning_effort"]}
    return out


def iter_sse_events(lines: Iterable[str]) -> Iterator[Dict[str, Any]]:
    """Yield the JSON payload of each server-sent event."""
    data: List[str] = []
    for line in chain(lines, [""]):
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line.strip() and data:
            payload, data = "\n".join(data), []
            if payload != "[DONE]":
                yield json.loads(payload)


def _usage(usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not usage:
        return None
    prompt = usage.get("input_tokens") or 0
    completion = usage.get("output_tokens") or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": usage.get("total_tokens") or prompt + completion,
        "prompt_tokens_details": {"cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0},
        "completion_tokens_details": {
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        },
        "billing": PLAN_BILLING,
    }


def to_chat_completion(events: Iterable[Dict[str, Any]], model: str) -> Dict[str, Any]:
    """Fold a Responses event stream into one Chat Completions response.

    Raises UpstreamError unless the stream reaches response.completed or response.incomplete.
    """
    streamed: List[Dict[str, Any]] = []
    final: Optional[Dict[str, Any]] = None
    for event in events:
        kind = event.get("type")
        if kind == "response.output_item.done":
            streamed.append(event.get("item") or {})
        elif kind in ("response.completed", "response.incomplete"):
            final = event.get("response") or {}
        elif kind == "response.failed":
            error = (event.get("response") or {}).get("error") or {}
            raise response_error(error.get("code"), error.get("message"))
        elif kind == "error":
            error = event.get("error") or event
            raise response_error(error.get("code"), error.get("message"))
    if final is None:
        raise UpstreamError(502, "upstream stream ended before the response completed", "stream_interrupted")

    text: List[str] = []
    refusal: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for item in streamed or final.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    text.append(part.get("text") or "")
                elif part.get("type") == "refusal":
                    refusal.append(part.get("refusal") or "")
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id"),
                    "type": "function",
                    "function": {"name": item.get("name"), "arguments": item.get("arguments") or "{}"},
                }
            )

    message: Dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if refusal:
        message["refusal"] = "".join(refusal)
    if tool_calls:
        message["tool_calls"] = tool_calls

    if final.get("status") == "incomplete":
        reason = (final.get("incomplete_details") or {}).get("reason")
        finish = "content_filter" if reason == "content_filter" else "length"
    else:
        finish = "tool_calls" if tool_calls else "stop"

    return {
        "id": f"chatcmpl-{final.get('id') or ''}",
        "object": "chat.completion",
        "created": int(final.get("created_at") or time.time()),
        "model": final.get("model") or model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": _usage(final.get("usage")),
    }
