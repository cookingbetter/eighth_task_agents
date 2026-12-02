from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from prompts import PLANNER_SYSTEM_PROMPT
from schemas import AgentState, NextAction

REASONING_PREFIX = "Обоснование: "
ACTION_PREFIX = "Действие: "


def read_field(state: AgentState | Mapping[str, Any], name: str) -> Any:
    if isinstance(state, Mapping):
        return state[name]
    return getattr(state, name)


def format_plan_message(reasoning: str, action: str) -> str:
    return f"{REASONING_PREFIX}{reasoning}\n{ACTION_PREFIX}{action}"


def parse_plan_message(content: str) -> tuple[str, str]:
    separator = f"\n{ACTION_PREFIX}"
    if not content.startswith(REASONING_PREFIX) or separator not in content:
        raise ValueError("В ответе планировщика нет обоснования и действия.")
    reasoning, action = content.split(separator, 1)
    return reasoning.removeprefix(REASONING_PREFIX).strip(), action.strip()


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


def intake(state: AgentState) -> dict:
    goal = str(read_field(state, "goal")).strip()
    if not goal:
        raise ValueError("Цель не может быть пустой.")
    return {
        "goal": goal,
        "messages": [HumanMessage(content=goal)],
    }


def make_plan_node(model: Any):
    planner = model.with_structured_output(NextAction)

    def plan_next_action(state: AgentState) -> dict:
        history = list(read_field(state, "messages"))
        max_steps = read_field(state, "max_steps")
        current_step = int(read_field(state, "current_step"))
        result = planner.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT.format(max_steps=max_steps)),
                *history,
            ]
        )
        planned = result if isinstance(result, NextAction) else NextAction.model_validate(result)
        reasoning = planned.reasoning.strip()
        action = planned.action.strip()
        if not reasoning or not action:
            raise ValueError("Модель должна вернуть обоснование и одно действие.")
        return {
            "messages": [AIMessage(content=format_plan_message(reasoning, action))],
            "next_action": action,
            "current_step": current_step + 1,
        }

    return plan_next_action
