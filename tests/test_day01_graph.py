import pytest
from langchain_core.messages import HumanMessage

from examples.run_examples import GOALS
from graph import build_graph
from nodes import message_text, parse_plan_message
from schemas import NextAction, initial_state
from tools import TOOLS


class FakePlanner:
    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema):
        assert schema is NextAction
        return self

    def invoke(self, messages):
        self.calls += 1
        human = next(message for message in reversed(messages) if isinstance(message, HumanMessage))
        goal = human.content
        return NextAction(
            reasoning=f"Шаг для цели: {goal}",
            action=f"Сделать первый шаг: {goal}",
        )


def test_tools_are_not_registered_yet():
    assert TOOLS == []


@pytest.mark.parametrize("goal", GOALS)
def test_graph_proposes_one_next_action(goal: str):
    planner = FakePlanner()
    graph = build_graph(planner)

    node_names = set(graph.get_graph().nodes)
    assert {"intake", "plan_next_action", "__start__", "__end__"} <= node_names

    result = graph.invoke(initial_state(f"  {goal}  ", max_steps=5))

    assert planner.calls == 1
    assert result["goal"] == goal
    assert result["current_step"] == 1
    assert result["max_steps"] == 5
    assert result["final_answer"] is None
    assert result["next_action"] == f"Сделать первый шаг: {goal}"

    assert len(result["messages"]) == 2
    assert message_text(result["messages"][0]) == goal
    reasoning, action = parse_plan_message(message_text(result["messages"][1]))
    assert reasoning == f"Шаг для цели: {goal}"
    assert action == result["next_action"]


@pytest.mark.parametrize("goal", ["", "   "])
def test_empty_goal_is_rejected(goal: str):
    planner = FakePlanner()
    graph = build_graph(planner)

    with pytest.raises(ValueError, match="Цель не может быть пустой"):
        graph.invoke(initial_state(goal))

    assert planner.calls == 0
