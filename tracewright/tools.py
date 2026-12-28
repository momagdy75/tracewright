"""Turn typed Python functions into tools a model can call."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array",
              dict: "object"}


class ToolError(Exception):
    """A failure the model should see and can recover from."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]
    needs_approval: bool = False

    def spec(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}

    def validate(self, arguments: Any) -> dict[str, Any]:
        """Models invent and forget arguments, so check them before calling anything."""
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        properties = self.parameters["properties"]
        if unknown := sorted(set(arguments) - set(properties)):
            raise ToolError(f"unknown arguments: {', '.join(unknown)}")
        if missing := [n for n in self.parameters["required"] if n not in arguments]:
            raise ToolError(f"missing arguments: {', '.join(missing)}")
        for name, value in arguments.items():
            expected = properties[name]["type"]
            if not _matches(value, expected):
                raise ToolError(f"{name} must be of type {expected}")
        return arguments

    def __call__(self, arguments: Any) -> Any:
        return self.function(**self.validate(arguments))


def _matches(value: Any, expected: str) -> bool:
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    python_type = next(t for t, name in JSON_TYPES.items() if name == expected)
    return isinstance(value, python_type)


def tool(function: Callable[..., Any] | None = None, *, needs_approval: bool = False) -> Any:
    """Decorator. The name, docstring and type hints become the tool's schema."""

    def build(fn: Callable[..., Any]) -> Tool:
        hints = get_type_hints(fn)
        properties, required = {}, []
        for name, parameter in inspect.signature(fn).parameters.items():
            hint = hints.get(name)
            if hint not in JSON_TYPES:
                raise TypeError(f"{fn.__name__}: {name} needs a type hint from "
                                f"{', '.join(t.__name__ for t in JSON_TYPES)}")
            properties[name] = {"type": JSON_TYPES[hint]}
            if parameter.default is inspect.Parameter.empty:
                required.append(name)
        return Tool(
            name=fn.__name__,
            description=inspect.getdoc(fn) or "",
            parameters={"type": "object", "properties": properties, "required": required},
            function=fn,
            needs_approval=needs_approval,
        )

    return build(function) if function else build
