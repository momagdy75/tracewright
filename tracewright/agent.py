"""The loop: ask the model, run the tools it asks for, repeat within a budget."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from .providers import Message, Model, ToolCall
from .tools import Tool, ToolError
from .trace import Trace, fingerprint

Approver = Callable[[Tool, dict[str, Any]], bool]
StopReason = Literal["finished", "step_limit", "token_limit", "repeated_call"]


@dataclass(frozen=True)
class Budget:
    steps: int = 12
    tokens: int = 50_000
    output_chars: int = 4_000
    identical_calls: int = 3


@dataclass(frozen=True)
class Result:
    text: str
    reason: StopReason
    steps: int
    tokens: int
    trace: Trace

    @property
    def ok(self) -> bool:
        return self.reason == "finished"


class Agent:
    def __init__(self, model: Model, tools: Iterable[Tool] = (), *, system: str = "",
                 budget: Budget | None = None, approve: Approver | None = None) -> None:
        self.model = model
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.budget = budget or Budget()
        # Safe by default: with no approver, tools that need approval are refused.
        self.approve = approve or (lambda _tool, _arguments: False)

    def run(self, task: str) -> Result:
        trace = Trace()
        trace.add("task", text=task)
        messages: list[Message] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": task})
        specs = [t.spec() for t in self.tools.values()]
        tokens = 0
        seen: dict[str, int] = {}

        def stop(text: str, reason: StopReason, steps: int) -> Result:
            trace.add("stop", reason=reason)
            return Result(text, reason, steps, tokens, trace)

        for step in range(1, self.budget.steps + 1):
            request = fingerprint(messages)
            reply = self.model.complete(messages, specs)
            tokens += reply.tokens
            trace.add("model", request=request, reply=reply.to_json())
            if not reply.calls:
                return stop(reply.text, "finished", step)
            if tokens > self.budget.tokens:
                return stop(reply.text, "token_limit", step)

            messages.append({"role": "assistant", "content": reply.text, "tool_calls": [
                {"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in reply.calls]})
            for call in reply.calls:
                key = json.dumps([call.name, call.arguments], sort_keys=True)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > self.budget.identical_calls:
                    return stop(reply.text, "repeated_call", step)
                ok, output = self._run_tool(call)
                trace.add("tool", id=call.id, name=call.name, ok=ok, output=output)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        return stop("", "step_limit", self.budget.steps)

    def _run_tool(self, call: ToolCall) -> tuple[bool, str]:
        tool = self.tools.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"no tool named {call.name}; available: {', '.join(self.tools)}")
            arguments = tool.validate(call.arguments)
            if tool.needs_approval and not self.approve(tool, arguments):
                raise ToolError("a person declined this action, so do not try it again")
            value = tool.function(**arguments)
        except Exception as error:  # noqa: BLE001 - any tool failure is information for the model
            return False, f"{type(error).__name__}: {error}"
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        limit = self.budget.output_chars
        if len(text) > limit:
            text = f"{text[:limit]}\n[{len(text) - limit} more characters not shown]"
        return True, text
