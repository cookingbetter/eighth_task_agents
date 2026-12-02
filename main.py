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
    trace = list(read_field(result, "trace") or [])
    for index, item in enumerate(trace, start=1):
        plan = "; ".join(item.get("plan") or [])
        action = item.get("action", "")
        memory = item.get("memory") or {}
        notes = "; ".join(memory.get("notes") or [])
        calls = list(memory.get("calls") or [])
        last_call = calls[-1] if calls else ""
        lines.extend(
            [
                f"--- {index} ---",
                f"Узел planner: {plan}; действие {action}",
                f"Узел tools: {action}; подпись {last_call}",
                f"Observation: {item.get('observation', '')}",
                f"Узел state_updater: {notes}",
                f"Вызовы: {'; '.join(calls)}",
            ]
        )
        if item.get("next_action"):
            lines.append(f"Следующее действие: {item['next_action']}")
        if item.get("stop_reason"):
            lines.append(f"Причина остановки: {item['stop_reason']}")
    reason = read_field(result, "stop_reason")
    if reason and not any(item.get("stop_reason") for item in trace):
        lines.append(f"Причина остановки: {reason}")
    answer = read_field(result, "final_answer")
    if answer:
        lines.append(f"Ответ: {answer}")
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
