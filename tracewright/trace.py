"""Record every model reply and tool result, then replay a run without a model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .providers import Message, Reply


class Divergence(Exception):
    """A replayed run asked the model something the recording did not contain."""


def fingerprint(messages: list[Message]) -> str:
    text = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Trace:
    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        self.events = events or []

    def add(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, **data})

    def save(self, path: str | Path) -> None:
        lines = (json.dumps(e, ensure_ascii=False) for e in self.events)
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> Trace:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return Trace([json.loads(line) for line in lines if line])

    def render(self) -> str:
        out = []
        for event in self.events:
            match event["kind"]:
                case "task":
                    out.append(f"task    {event['text']}")
                case "model":
                    reply = event["reply"]
                    for call in reply["calls"]:
                        args = json.dumps(call["arguments"], ensure_ascii=False)
                        out.append(f"model   call {call['name']} {args}")
                    if reply["text"]:
                        out.append(f"model   {reply['text']}")
                case "tool":
                    out.append(f"tool    {'ok' if event['ok'] else 'error'}: {event['output']}")
                case "stop":
                    out.append(f"stop    {event['reason']}")
        return "\n".join(out)


class ReplayModel:
    """Feeds recorded replies back to the agent.

    Tools run for real, so a replay is a regression test for them: if a tool now returns
    something else, the next request no longer matches and the replay stops there.
    """

    def __init__(self, trace: Trace) -> None:
        self._events = [e for e in trace.events if e["kind"] == "model"]
        self._index = 0

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> Reply:
        if self._index >= len(self._events):
            raise Divergence("the run is longer than the recording")
        event = self._events[self._index]
        if event["request"] != fingerprint(messages):
            raise Divergence(f"request {self._index + 1} differs from the recording")
        self._index += 1
        return Reply.from_json(event["reply"])
