import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage

from graph import build_graph
from main import render
from schemas import PlannerDecision, initial_state


class ScriptedPlanner:
    def __init__(self, decisions: list[PlannerDecision]) -> None:
        self.decisions = decisions
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        if not any(isinstance(message, HumanMessage) for message in messages):
            raise RuntimeError("В истории нет цели пользователя.")
        return self.decisions[self.calls - 1]


def search_then_read() -> list[PlannerDecision]:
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


def repeated_division() -> list[PlannerDecision]:
    failure = PlannerDecision(plan=["Делить на ноль"], tool_name="calculator", expression="1 / 0")
    return [failure, failure, failure]


def main() -> None:
    runs = [
        ("Найди Канберру и прочитай файл", search_then_read()),
        ("Посчитай 1 / 0", repeated_division()),
    ]
    for index, (goal, decisions) in enumerate(runs, start=1):
        if index > 1:
            print("\n" + "-" * 40)
        result = build_graph(ScriptedPlanner(decisions)).invoke(initial_state(goal))
        text = render(result)
        if "Ответ:" not in text:
            raise RuntimeError("В выводе нет финального ответа.")
        print(text)


if __name__ == "__main__":
    main()
