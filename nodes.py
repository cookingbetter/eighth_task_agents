from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from prompts import PLANNER_SYSTEM_PROMPT
from schemas import AgentState, PlannerDecision

STOP_ACTION = "остановиться"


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


def intake(state: AgentState) -> dict:
    goal = str(read_field(state, "goal")).strip()
    if not goal:
        raise ValueError("Цель не может быть пустой.")
    return {
        "goal": goal,
        "messages": [HumanMessage(content=goal)],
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
                    )
                ),
                *history,
            ]
        )
        decision = result if isinstance(result, PlannerDecision) else PlannerDecision.model_validate(result)
        plan = [step.strip() for step in decision.plan if step.strip()]
        can_act = bool(decision.tool_name) and not decision.done and current_step < max_steps
        content = "\n".join(f"{index}. {step}" for index, step in enumerate(plan, start=1))
        if can_act:
            message = AIMessage(
                content=content or "Выполняю следующий шаг.",
                tool_calls=[
                    {
                        "name": decision.tool_name,
                        "args": tool_arguments(decision),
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
        return {
            "messages": [message],
            "plan": plan,
            "done": not can_act,
            "next_action": next_action,
            "trace": trace,
        }

    return planner_node


def state_updater(state: AgentState) -> dict:
    messages = list(read_field(state, "messages"))
    tool_message = next(message for message in reversed(messages) if isinstance(message, ToolMessage))
    action_message = next(
        message for message in reversed(messages) if isinstance(message, AIMessage) and message.tool_calls
    )
    trace = trace_items(state)
    trace.append(
        {
            "plan": list(read_field(state, "plan") or []),
            "action": str(action_message.tool_calls[0]["name"]),
            "observation": message_text(tool_message),
            "next_action": "",
        }
    )
    return {
        "trace": trace,
        "current_step": int(read_field(state, "current_step")) + 1,
    }
