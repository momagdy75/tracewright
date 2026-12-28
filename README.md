# Tracewright

A small runtime for tool-calling AI agents, with the parts that matter once an agent can act: limits, human approval, and a record you can replay.

```console
$ tracewright demo --yes --save run.jsonl
task    Make sure we have at least 20 ESP32 boards.
model   call check_stock {"item": "ESP-32"}
tool    error: ToolError: unknown item 'ESP-32'; known items: esp32, relay, sensor
model   call check_stock {"item": "esp32"}
tool    ok: 4
model   call order {"item": "esp32", "quantity": 16}
tool    ok: ordered 16 x esp32
model   There were 4 boards, so I ordered 16 more.
stop    finished
```

The demo uses a scripted model, so it runs offline with no API key.

## Write an agent

```python
from tracewright import Agent, Budget, OpenAICompatible, tool

@tool
def check_stock(item: str) -> int:
    """Return how many units of an item are in stock."""
    return warehouse.count(item)

@tool(needs_approval=True)
def order(item: str, quantity: int) -> str:
    """Order more units of an item."""
    return warehouse.order(item, quantity)

agent = Agent(
    OpenAICompatible("your-model", base_url="http://localhost:11434/v1"),
    [check_stock, order],
    budget=Budget(steps=8, tokens=20_000),
    approve=lambda tool, arguments: input(f"{tool.name} {arguments}? ") == "y",
)
result = agent.run("Make sure we have at least 20 ESP32 boards.")
```

The tool's schema comes from its name, type hints and docstring.

## What it takes care of

- **Runaway loops.** A run stops at a step limit, a token limit, or when the model repeats the same call.
- **Actions with consequences.** Tools marked `needs_approval` ask first. Without an approver, they are refused.
- **Bad arguments.** They are checked before your function runs, and the model is told what was wrong so it can correct itself.
- **Huge outputs.** Long results are cut, and the model is told how much is missing.

## Replay as a test

`tracewright replay run.jsonl` feeds the recorded model replies back while your tools run for real. If a tool now returns something different, the replay stops at that request. You get a regression test for your tools without paying for a model.

Replaying calls your tools again, so point them at test data.

## Install

```bash
pip install -e ".[dev]"
pytest
```

Python 3.11 or later, with no runtime dependencies.

## Limits

Runs are synchronous and don't stream. The adapter for OpenAI-compatible servers is tested against recorded response formats, not a live service.

MIT licensed.
