"""Models the agent can talk to. Any object with a `complete` method works."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Any


@dataclass(frozen=True)
class Reply:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: dict[str, Any]) -> Reply:
        return Reply(data["text"], [ToolCall(**c) for c in data["calls"]], data["tokens"])


class Model(Protocol):
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply: ...


class ScriptedModel:
    """Returns prepared replies in order. For tests and the offline demo."""

    def __init__(self, replies: Iterable[Reply]) -> None:
        self._replies = iter(replies)

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply:
        return next(self._replies)


class OpenAICompatible:
    """Any server that speaks the OpenAI chat completions format, local ones included."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key: str | None = None, timeout: float = 60) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return self.parse(json.load(response))

    @staticmethod
    def parse(data: dict[str, Any]) -> Reply:
        message = data["choices"][0]["message"]
        calls = []
        for call in message.get("tool_calls") or []:
            raw = call["function"]["arguments"]
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                arguments = raw  # Fails validation later, and the model is told why.
            calls.append(ToolCall(call["id"], call["function"]["name"], arguments))
        return Reply(message.get("content") or "", calls,
                     (data.get("usage") or {}).get("total_tokens", 0))
