import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from graph import build_graph
from nodes import message_text
from schemas import PlannerDecision, initial_state


class FakePlanner:
    def __init__(self, decisions: list[PlannerDecision]) -> None:
        self.decisions = decisions
        self.calls = 0

    def with_structured_output(self, schema):
        assert schema is PlannerDecision
        return self

    def invoke(self, messages):
        self.calls += 1
        assert any(isinstance(message, HumanMessage) for message in messages)
        return self.decisions[self.calls - 1]


def _search_then_read() -> list[PlannerDecision]:
    return [
        PlannerDecision(
            plan=["Найти слово Канберра", "Прочитать найденный файл"],
            tool_name="text_search",
            query="Канберра",
        ),
        PlannerDecision(
            plan=["Прочитать найденный файл"],
            tool_name="read_local_file",
            path="australia.txt",
        ),
        PlannerDecision(plan=["Данных достаточно"], done=True),
    ]


def test_multistep_trace_goes_through_planner_tools_and_updater():
    planner = FakePlanner(_search_then_read())
    graph = build_graph(planner)
    node_names = set(graph.get_graph().nodes)
    assert {"intake", "planner", "tools", "state_updater", "__start__", "__end__"} <= node_names

    result = graph.invoke(initial_state("  Найди Канберру и прочитай файл  ", max_steps=5))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert planner.calls == 3
    assert result["goal"] == "Найди Канберру и прочитай файл"
    assert result["current_step"] == 2
    assert result["done"] is True
    assert result["final_answer"] is None
    assert result["next_action"] == "остановиться"
    assert len(result["messages"]) == 6
    assert len(observations) == 2
    assert [message.name for message in observations] == ["text_search", "read_local_file"]
    assert "Канберра" in message_text(observations[0])
    assert "Канберра" in message_text(observations[1])
    assert result["trace"] == [
        {
            "plan": ["Найти слово Канберра", "Прочитать найденный файл"],
            "action": "text_search",
            "observation": message_text(observations[0]),
            "next_action": "read_local_file",
        },
        {
            "plan": ["Прочитать найденный файл"],
            "action": "read_local_file",
            "observation": message_text(observations[1]),
            "next_action": "остановиться",
        },
    ]


def test_step_limit_blocks_the_second_action():
    planner = FakePlanner(_search_then_read())
    result = build_graph(planner).invoke(initial_state("Найди Канберру и прочитай файл", max_steps=1))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert planner.calls == 2
    assert len(observations) == 1
    assert observations[0].name == "text_search"
    assert result["current_step"] == 1
    assert result["done"] is True
    assert result["trace"][0]["next_action"] == "остановиться"
    assert len(result["messages"]) == 4


@pytest.mark.parametrize("goal", ["", "   "])
def test_empty_goal_is_rejected(goal: str):
    planner = FakePlanner(_search_then_read())

    with pytest.raises(ValueError, match="Цель не может быть пустой"):
        build_graph(planner).invoke(initial_state(goal))

    assert planner.calls == 0


def test_tool_error_is_recorded_in_the_trace():
    planner = FakePlanner(
        [
            PlannerDecision(plan=["Разделить на ноль"], tool_name="calculator", expression="1 / 0"),
            PlannerDecision(plan=["Остановиться после ошибки"], done=True),
        ]
    )
    result = build_graph(planner).invoke(initial_state("Посчитай 1 / 0", max_steps=5))
    observation = next(message for message in result["messages"] if isinstance(message, ToolMessage))

    assert observation.status == "error"
    assert "ZeroDivisionError" in result["trace"][0]["observation"]
    assert result["trace"][0]["next_action"] == "остановиться"
