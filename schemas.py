from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field


class AgentState(BaseModel):
    """Состояние, которое LangGraph передаёт между узлами."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    goal: str
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    current_step: int = 0
    max_steps: int = 5
    final_answer: str | None = None
    next_action: str | None = None


def initial_state(goal: str, max_steps: int = 5) -> dict:
    """Полное начальное состояние.

    LangGraph оставляет в ответе только те поля, которые пришли на вход
    или были записаны узлом. Значение по умолчанию само в ответ не попадает.
    """

    return {
        "goal": goal,
        "messages": [],
        "current_step": 0,
        "max_steps": max_steps,
        "final_answer": None,
        "next_action": None,
    }


class NextAction(BaseModel):
    """Структурированный ответ планировщика, а не поле графа."""

    reasoning: str
    action: str
