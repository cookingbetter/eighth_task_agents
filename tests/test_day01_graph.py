import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from graph import build_graph
from nodes import call_signature, message_text, trim_memory
from schemas import PlannerDecision, initial_state


class FakePlanner:
    def __init__(self, decisions: list[PlannerDecision]) -> None:
        self.decisions = decisions
        self.calls = 0
        self.seen: list[list] = []

    def with_structured_output(self, schema):
        assert schema is PlannerDecision
        return self

    def invoke(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        assert any(isinstance(message, HumanMessage) for message in messages)
        return self.decisions[self.calls - 1]


def _memory(result: dict, note_count: int, call_count: int) -> dict:
    return {
        "done_criteria": result["done_criteria"],
        "notes": result["notes"][:note_count],
        "calls": [
            call_signature(item["tool"], item["args"]) for item in result["tool_results"][:call_count]
        ],
    }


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
    assert result["done_criteria"] == "Цель выполнена, когда есть ответ на: Найди Канберру и прочитай файл"
    assert len(result["notes"]) == 2
    assert "Канберра" in result["notes"][0]
    assert "australia.txt" in result["notes"][1]
    assert result["trace"] == [
        {
            "plan": ["Найти слово Канберра", "Прочитать найденный файл"],
            "action": "text_search",
            "observation": message_text(observations[0]),
            "next_action": "read_local_file",
            "memory": _memory(result, note_count=1, call_count=1),
        },
        {
            "plan": ["Прочитать найденный файл"],
            "action": "read_local_file",
            "observation": message_text(observations[1]),
            "next_action": "остановиться",
            "stop_reason": "критерий выполнен",
            "memory": _memory(result, note_count=2, call_count=2),
        },
    ]
    assert len(result["trace"][0]["memory"]["notes"]) < len(result["trace"][1]["memory"]["notes"])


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
    assert result["trace"][0]["stop_reason"] == "лимит шагов"
    assert result["stop_reason"] == "лимит шагов"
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
    assert result["tool_results"][0]["ok"] is False


def test_successful_call_is_not_repeated():
    planner = FakePlanner(
        [
            PlannerDecision(plan=["Найти слово"], tool_name="text_search", query="Канберра"),
            PlannerDecision(plan=["Найти то же слово"], tool_name="text_search", query="Канберра"),
            PlannerDecision(plan=["Этот шаг не должен начаться"], tool_name="read_local_file", path="australia.txt"),
        ]
    )
    result = build_graph(planner).invoke(initial_state("Найди Канберру", max_steps=5))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert planner.calls == 2
    assert len(observations) == 1
    assert result["done"] is True
    assert result["next_action"] == "остановиться"
    assert result["trace"][0]["next_action"] == "остановиться"
    assert result["stop_reason"] == "повтор без прогресса"
    assert result["trace"][0]["stop_reason"] == "повтор без прогресса"
    assert "Канберра" in planner.seen[1][0].content


def test_failed_call_can_be_retried():
    planner = FakePlanner(
        [
            PlannerDecision(plan=["Разделить на ноль"], tool_name="calculator", expression="1 / 0"),
            PlannerDecision(plan=["Повторить деление"], tool_name="calculator", expression="1 / 0"),
            PlannerDecision(plan=["Остановиться"], done=True),
        ]
    )
    result = build_graph(planner).invoke(initial_state("Посчитай 1 / 0", max_steps=5))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert planner.calls == 3
    assert len(observations) == 2
    assert all(message.status == "error" for message in observations)
    assert [item["ok"] for item in result["tool_results"]] == [False, False]


def test_different_search_query_is_a_new_action():
    planner = FakePlanner(
        [
            PlannerDecision(plan=["Найти столицу"], tool_name="text_search", query="Канберра"),
            PlannerDecision(plan=["Найти подготовку"], tool_name="text_search", query="созвон"),
            PlannerDecision(plan=["Данных достаточно"], done=True),
        ]
    )
    result = build_graph(planner).invoke(initial_state("Найди две разные заметки", max_steps=5))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert len(observations) == 2
    assert result["current_step"] == 2


def test_repeated_failure_stops_without_progress():
    failure = PlannerDecision(plan=["Делить на ноль"], tool_name="calculator", expression="1 / 0")
    planner = FakePlanner([failure, failure, failure])
    result = build_graph(planner).invoke(initial_state("Посчитай 1 / 0", max_steps=5))
    observations = [message for message in result["messages"] if isinstance(message, ToolMessage)]

    assert planner.calls == 3
    assert len(observations) == 2
    assert result["stop_reason"] == "повтор без прогресса"
    assert result["trace"][-1]["stop_reason"] == "повтор без прогресса"


def test_bad_argument_stays_inside_the_graph():
    planner = FakePlanner(
        [
            PlannerDecision(plan=["Прочитать файл вне папки"], tool_name="read_local_file", path="../main.py"),
            PlannerDecision(plan=["Остановиться после ошибки"], done=True),
        ]
    )
    result = build_graph(planner).invoke(initial_state("Прочитай ../main.py", max_steps=5))
    observation = next(message for message in result["messages"] if isinstance(message, ToolMessage))

    assert observation.status == "error"
    assert "examples/files" in result["trace"][0]["observation"]
    assert result["tool_results"][0]["ok"] is False
    assert result["stop_reason"] == "критерий выполнен"


def test_trim_memory_keeps_the_last_five_items():
    assert trim_memory(list(range(6)), 5) == [1, 2, 3, 4, 5]
