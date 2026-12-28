import pytest

from tracewright import (
    Agent,
    Budget,
    Divergence,
    OpenAICompatible,
    ReplayModel,
    Reply,
    ScriptedModel,
    ToolCall,
    Trace,
    demo,
    tool,
)
from tracewright.cli import main


def call(name, arguments, id="1"):
    return Reply(calls=[ToolCall(id, name, arguments)], tokens=10)


@tool
def add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    return a + b


def outputs(result):
    return [e["output"] for e in result.trace.events if e["kind"] == "tool"]


def test_schema_comes_from_the_signature():
    assert add.spec()["function"] == {
        "name": "add",
        "description": "Add two numbers.",
        "parameters": {"type": "object", "required": ["a"],
                       "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
    }


def test_untyped_parameters_are_refused_early():
    with pytest.raises(TypeError, match="type hint"):
        tool(lambda x: x)


@pytest.mark.parametrize(("arguments", "message"), [
    ({}, "missing arguments: a"),
    ({"a": "2"}, "a must be of type integer"),
    ({"a": True}, "a must be of type integer"),
    ({"a": 1, "c": 2}, "unknown arguments: c"),
    ("{broken", "must be a JSON object"),
])
def test_bad_arguments_become_feedback_for_the_model(arguments, message):
    result = Agent(ScriptedModel([call("add", arguments), Reply("done")]), [add]).run("x")
    assert result.ok
    assert message in outputs(result)[0]


def test_unknown_tool_lists_the_real_ones():
    result = Agent(ScriptedModel([call("sub", {}), Reply("done")]), [add]).run("x")
    assert "available: add" in outputs(result)[0]


def test_actions_are_refused_without_an_approver():
    result = Agent(demo.scripted_model(), demo.TOOLS).run(demo.TASK)
    assert "declined" in outputs(result)[-1]


def test_approved_action_runs():
    result = Agent(demo.scripted_model(), demo.TOOLS, approve=lambda *_: True).run(demo.TASK)
    assert outputs(result)[-1] == "ordered 16 x esp32"
    assert result.tokens == 530


def test_stops_on_steps_tokens_and_repetition():
    def endless():
        n = 0
        while True:
            n += 1
            yield call("add", {"a": n})

    assert Agent(ScriptedModel(endless()), [add], budget=Budget(steps=4)).run("x").reason \
        == "step_limit"
    assert Agent(ScriptedModel(endless()), [add], budget=Budget(tokens=25)).run("x").reason \
        == "token_limit"
    same = (call("add", {"a": 1}) for _ in range(99))
    assert Agent(ScriptedModel(same), [add]).run("x").reason == "repeated_call"


def test_long_output_is_cut_and_says_so():
    @tool
    def big() -> str:
        """Return a lot of text."""
        return "x" * 50

    agent = Agent(ScriptedModel([call("big", {}), Reply("ok")]), [big],
                  budget=Budget(output_chars=10))
    assert outputs(agent.run("x"))[0].endswith("[40 more characters not shown]")


def test_replay_matches_and_detects_a_changed_tool(tmp_path, monkeypatch):
    path = tmp_path / "run.jsonl"
    first = Agent(demo.scripted_model(), demo.TOOLS, approve=lambda *_: True).run(demo.TASK)
    first.trace.save(path)

    def again():
        return Agent(ReplayModel(Trace.load(path)), demo.TOOLS, approve=lambda *_: True).run(
            demo.TASK)

    assert again().trace.events == first.trace.events
    monkeypatch.setitem(demo.STOCK, "esp32", 5)
    with pytest.raises(Divergence, match="request 3"):
        again()


def test_parses_openai_format():
    reply = OpenAICompatible.parse({
        "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "a", "function": {"name": "add", "arguments": '{"a": 1}'}},
            {"id": "b", "function": {"name": "add", "arguments": "{broken"}}]}}],
        "usage": {"total_tokens": 7}})
    assert [c.arguments for c in reply.calls] == [{"a": 1}, "{broken"]
    assert reply.tokens == 7


def test_cli_demo_show_and_replay(tmp_path, capsys):
    path = str(tmp_path / "run.jsonl")
    assert main(["demo", "--yes", "--save", path]) == 0
    assert main(["show", path]) == 0
    assert main(["replay", path]) == 0
    assert capsys.readouterr().out.count("ordered 16 x esp32") == 3
