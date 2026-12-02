import json
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from prompts import PLANNER_SYSTEM_PROMPT
from schemas import AgentState, PlannerDecision

STOP_ACTION = "остановиться"
REASON_DONE = "критерий выполнен"
REASON_LIMIT = "лимит шагов"
REASON_STALL = "повтор без прогресса"
REASON_NO_ACTION = "нет действия"
MAX_OBSERVATIONS = 5
MAX_TOOL_RESULTS = 5
MAX_NOTES = 8
FACT_CHARS = 180


def read_field(state: AgentState | Mapping[str, Any], name: str) -> Any:
    if isinstance(state, Mapping):
        return state[name]
    return getattr(state, name)


def message_text(message: BaseMessage | Mapping[str, Any]) -> str:
    content = message.content if isinstance(message, BaseMessage) else message["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "".join(parts)
    return str(content)


def trace_items(state: AgentState | Mapping[str, Any]) -> list[dict]:
    return [dict(item) for item in list(read_field(state, "trace") or [])]


def trim_memory(items: list, limit: int) -> list:
    return list(items)[-limit:]


def done_criteria_for(goal: str) -> str:
    return f"Цель выполнена, когда есть ответ на: {goal}"


def clip(text: str, limit: int = FACT_CHARS) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def call_signature(name: str, args: Mapping[str, Any]) -> str:
    normalized = {
        key: str(value).strip()
        for key, value in args.items()
        if value is not None and str(value).strip()
    }
    return json.dumps({"name": name, "args": normalized}, ensure_ascii=False, sort_keys=True)


def tool_arguments(decision: PlannerDecision) -> dict[str, str]:
    if decision.tool_name == "calculator":
        return {"expression": decision.expression or ""}
    if decision.tool_name == "read_local_file":
        return {"path": decision.path or ""}
    if decision.tool_name == "text_search":
        arguments = {"query": decision.query or ""}
        if decision.path:
            arguments["path"] = decision.path
        return arguments
    return {}


def _payload(observation: str) -> dict | None:
    try:
        payload = json.loads(observation)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def fact_from_result(name: str, observation: str, ok: bool) -> str:
    if not ok:
        return clip(f"Ошибка {name}: {observation}")
    payload = _payload(observation)
    if name == "calculator" and payload is not None:
        return clip(f"{payload.get('expression')} = {payload.get('value')}")
    if name == "text_search" and payload is not None:
        paths: list[str] = []
        for match in payload.get("matches") or []:
            path = str(match.get("path") or "")
            if path and path not in paths:
                paths.append(path)
        if paths:
            return clip(f"Поиск {payload.get('query')} найден в файлах: {', '.join(paths)}")
        return clip(f"Поиск {payload.get('query')}: ничего не найдено")
    if name == "read_local_file" and payload is not None:
        content = str(payload.get("content") or "").strip()
        first_line = content.splitlines()[0] if content else ""
        return clip(f"Прочитан {payload.get('path')}: {first_line}")
    return clip(observation)


def memory_snapshot(done_criteria: str, notes: list[str], tool_results: list[dict]) -> dict:
    return {
        "done_criteria": done_criteria,
        "notes": list(notes),
        "calls": [call_signature(item["tool"], item["args"]) for item in tool_results],
    }


def _string_list(state: AgentState | Mapping[str, Any], name: str) -> list[str]:
    return [str(item) for item in list(read_field(state, name) or [])]


def _dict_list(state: AgentState | Mapping[str, Any], name: str) -> list[dict]:
    return [dict(item) for item in list(read_field(state, name) or [])]


def successful_signatures(tool_results: list[dict]) -> set[str]:
    return {call_signature(item["tool"], item["args"]) for item in tool_results if item.get("ok")}


def failure_count(tool_results: list[dict], signature: str) -> int:
    return sum(
        1
        for item in tool_results
        if not item.get("ok") and call_signature(item["tool"], item["args"]) == signature
    )


def stop_reason_for(
    decision: PlannerDecision,
    tool_results: list[dict],
    current_step: int,
    max_steps: int,
) -> str:
    if decision.done:
        return REASON_DONE
    signature = call_signature(decision.tool_name, tool_arguments(decision)) if decision.tool_name else ""
    if signature and (
        signature in successful_signatures(tool_results) or failure_count(tool_results, signature) >= 2
    ):
        return REASON_STALL
    if current_step >= max_steps:
        return REASON_LIMIT
    if not decision.tool_name:
        return REASON_NO_ACTION
    return ""


def memory_for_prompt(state: AgentState | Mapping[str, Any]) -> str:
    notes = _string_list(state, "notes")
    tool_results = _dict_list(state, "tool_results")
    lines = [f"Критерий готовности: {read_field(state, 'done_criteria')}"]
    if notes:
        lines.append("Заметки:\n" + "\n".join(f"- {note}" for note in notes))
    else:
        lines.append("Заметок пока нет.")
    if tool_results:
        calls = "\n".join(
            f"- {item['tool']} {item['args']} ok={item['ok']}: {item['summary']}" for item in tool_results
        )
        lines.append("Уже выполненные вызовы:\n" + calls)
    else:
        lines.append("Инструменты ещё не вызывались.")
    return "\n".join(lines)


def intake(state: AgentState) -> dict:
    goal = str(read_field(state, "goal")).strip()
    if not goal:
        raise ValueError("Цель не может быть пустой.")
    return {
        "goal": goal,
        "messages": [HumanMessage(content=goal)],
        "done_criteria": done_criteria_for(goal),
    }


def make_planner_node(model: Any):
    planner = model.with_structured_output(PlannerDecision)

    def planner_node(state: AgentState) -> dict:
        history = list(read_field(state, "messages"))
        max_steps = int(read_field(state, "max_steps"))
        current_step = int(read_field(state, "current_step"))
        result = planner.invoke(
            [
                SystemMessage(
                    content=PLANNER_SYSTEM_PROMPT.format(
                        max_steps=max_steps,
                        current_step=current_step,
                        memory=memory_for_prompt(state),
                    )
                ),
                *history,
            ]
        )
        decision = result if isinstance(result, PlannerDecision) else PlannerDecision.model_validate(result)
        plan = [step.strip() for step in decision.plan if step.strip()]
        arguments = tool_arguments(decision) if decision.tool_name else {}
        reason = stop_reason_for(decision, _dict_list(state, "tool_results"), current_step, max_steps)
        can_act = reason == ""
        content = "\n".join(f"{index}. {step}" for index, step in enumerate(plan, start=1))
        if can_act:
            message = AIMessage(
                content=content or "Выполняю следующий шаг.",
                tool_calls=[
                    {
                        "name": decision.tool_name,
                        "args": arguments,
                        "id": f"call-{current_step + 1}",
                        "type": "tool_call",
                    }
                ],
            )
            next_action = str(decision.tool_name)
        else:
            message = AIMessage(content=content or STOP_ACTION)
            next_action = STOP_ACTION
        trace = trace_items(state)
        if trace and not trace[-1].get("next_action"):
            trace[-1]["next_action"] = next_action
            if reason:
                trace[-1]["stop_reason"] = reason
        return {
            "messages": [message],
            "plan": plan,
            "done": not can_act,
            "next_action": next_action,
            "trace": trace,
            "stop_reason": reason,
        }

    return planner_node


def state_updater(state: AgentState) -> dict:
    messages = list(read_field(state, "messages"))
    tool_message = next(message for message in reversed(messages) if isinstance(message, ToolMessage))
    action_message = next(
        message for message in reversed(messages) if isinstance(message, AIMessage) and message.tool_calls
    )
    observation = message_text(tool_message)
    action = str(action_message.tool_calls[0]["name"])
    args = dict(action_message.tool_calls[0]["args"])
    ok = getattr(tool_message, "status", None) != "error"
    fact = fact_from_result(action, observation, ok)
    observations = trim_memory([*_string_list(state, "observations"), fact], MAX_OBSERVATIONS)
    tool_results = trim_memory(
        [
            *_dict_list(state, "tool_results"),
            {"tool": action, "args": args, "summary": fact, "ok": ok},
        ],
        MAX_TOOL_RESULTS,
    )
    notes = _string_list(state, "notes")
    if ok and fact not in notes:
        notes.append(fact)
    notes = trim_memory(notes, MAX_NOTES)
    trace = trace_items(state)
    trace.append(
        {
            "plan": list(read_field(state, "plan") or []),
            "action": action,
            "observation": observation,
            "next_action": "",
            "memory": memory_snapshot(str(read_field(state, "done_criteria")), notes, tool_results),
        }
    )
    return {
        "trace": trace,
        "current_step": int(read_field(state, "current_step")) + 1,
        "observations": observations,
        "tool_results": tool_results,
        "notes": notes,
    }


def finalize(state: AgentState) -> dict:
    notes = _string_list(state, "notes")
    facts = " ".join(notes) if notes else "Фактов нет."
    reason = str(read_field(state, "stop_reason") or "") or REASON_NO_ACTION
    return {"final_answer": f"{facts} Причина остановки: {reason}"}
