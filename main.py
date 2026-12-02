import sys

from graph import build_graph
from nodes import read_field
from schemas import initial_state
from settings import get_settings


def run_goal(goal: str):
    settings = get_settings()
    graph = build_graph()
    return graph.invoke(initial_state(goal, settings.max_steps))


def render(result) -> str:
    lines = [
        f"Цель: {read_field(result, 'goal')}",
        f"Шаг: {read_field(result, 'current_step')}",
    ]
    for index, item in enumerate(list(read_field(result, "trace") or []), start=1):
        plan = "; ".join(item.get("plan") or [])
        memory = item.get("memory") or {}
        notes = "; ".join(memory.get("notes") or [])
        calls = "; ".join(memory.get("calls") or [])
        lines.extend(
            [
                f"--- {index} ---",
                f"План: {plan}",
                f"Действие: {item.get('action', '')}",
                f"Observation: {item.get('observation', '')}",
                f"Следующее действие: {item.get('next_action', '')}",
                f"Память: {notes}",
                f"Вызовы: {calls}",
            ]
        )
        if item.get("stop_reason"):
            lines.append(f"Причина остановки: {item['stop_reason']}")
    reason = read_field(result, "stop_reason")
    if reason and not any(item.get("stop_reason") for item in list(read_field(result, "trace") or [])):
        lines.append(f"Причина остановки: {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    goal = " ".join(args).strip()
    if not goal:
        print('Укажите цель: python main.py "цель"', file=sys.stderr)
        raise SystemExit(2)
    print(render(run_goal(goal)))


if __name__ == "__main__":
    main()
