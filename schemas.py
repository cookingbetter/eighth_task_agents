from typing import Annotated, Literal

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
    plan: list[str] = Field(default_factory=list)
    done: bool = False
    trace: list[dict] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    tool_results: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    done_criteria: str = ""
    stop_reason: str = ""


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
        "plan": [],
        "done": False,
        "trace": [],
        "observations": [],
        "tool_results": [],
        "notes": [],
        "done_criteria": "",
        "stop_reason": "",
    }


class PlannerDecision(BaseModel):
    """Ответ planning node, а не поле графа."""

    plan: list[str]
    done: bool = False
    tool_name: Literal["calculator", "read_local_file", "text_search"] | None = None
    expression: str | None = None
    path: str | None = None
    query: str | None = None
