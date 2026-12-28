"""A stock-keeping example that runs offline with a scripted model."""

from __future__ import annotations

from .providers import Reply, ScriptedModel, ToolCall
from .tools import ToolError, tool

STOCK = {"esp32": 4, "relay": 60, "sensor": 11}


@tool
def check_stock(item: str) -> int:
    """Return how many units of an item are in stock."""
    if item not in STOCK:
        raise ToolError(f"unknown item {item!r}; known items: {', '.join(STOCK)}")
    return STOCK[item]


@tool(needs_approval=True)
def order(item: str, quantity: int) -> str:
    """Order more units of an item. Costs money, so a person must approve it."""
    return f"ordered {quantity} x {item}"


TOOLS = [check_stock, order]
TASK = "Make sure we have at least 20 ESP32 boards."


def scripted_model() -> ScriptedModel:
    return ScriptedModel([
        Reply(calls=[ToolCall("1", "check_stock", {"item": "ESP-32"})], tokens=90),
        Reply(calls=[ToolCall("2", "check_stock", {"item": "esp32"})], tokens=120),
        Reply(calls=[ToolCall("3", "order", {"item": "esp32", "quantity": 16})], tokens=150),
        Reply("There were 4 boards, so I ordered 16 more.", tokens=170),
    ])
