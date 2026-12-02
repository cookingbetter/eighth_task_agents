import sys

from graph import build_graph
from nodes import message_text, parse_plan_message, read_field
from schemas import initial_state
from settings import get_settings


def run_goal(goal: str):
    settings = get_settings()
    graph = build_graph()
    return graph.invoke(initial_state(goal, settings.max_steps))


def render(result) -> str:
    messages = list(read_field(result, "messages"))
    reasoning, _action = parse_plan_message(message_text(messages[-1]))
    return "\n".join(
        [
            f"Цель: {read_field(result, 'goal')}",
            f"Шаг: {read_field(result, 'current_step')}",
            f"Обоснование: {reasoning}",
            f"Следующее действие: {read_field(result, 'next_action')}",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    goal = " ".join(args).strip()
    if not goal:
        print('Укажите цель: python main.py "цель"', file=sys.stderr)
        raise SystemExit(2)
    print(render(run_goal(goal)))


if __name__ == "__main__":
    main()
