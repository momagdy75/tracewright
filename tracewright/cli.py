from __future__ import annotations

import argparse
import json
from typing import Any

from . import demo
from .agent import Agent
from .providers import OpenAICompatible
from .tools import Tool
from .trace import Divergence, ReplayModel, Trace


def ask(tool: Tool, arguments: dict[str, Any]) -> bool:
    shown = json.dumps(arguments, ensure_ascii=False)
    return input(f"Allow {tool.name} {shown}? [y/N] ").strip().lower() == "y"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracewright")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("demo", help="run the stock example")
    run.add_argument("--model", help="use a live model instead of the offline script")
    run.add_argument("--base-url", default="https://api.openai.com/v1")
    run.add_argument("--yes", action="store_true", help="approve every action")
    run.add_argument("--save", metavar="FILE", help="save the trace")
    show = commands.add_parser("show", help="print a saved trace")
    show.add_argument("file")
    replay = commands.add_parser("replay", help="run a saved trace again without a model")
    replay.add_argument("file")
    args = parser.parse_args(argv)

    if args.command == "show":
        print(Trace.load(args.file).render())
        return 0
    if args.command == "replay":
        trace = Trace.load(args.file)
        task = next(e["text"] for e in trace.events if e["kind"] == "task")
        try:
            result = Agent(ReplayModel(trace), demo.TOOLS, approve=lambda *_: True).run(task)
        except Divergence as error:
            print(f"Replay stopped: {error}")
            return 1
        print(result.trace.render())
        return 0

    model = OpenAICompatible(args.model, args.base_url) if args.model else demo.scripted_model()
    approve = (lambda *_: True) if args.yes else ask
    result = Agent(model, demo.TOOLS, approve=approve).run(demo.TASK)
    print(result.trace.render())
    if args.save:
        result.trace.save(args.save)
    return 0 if result.ok else 1
