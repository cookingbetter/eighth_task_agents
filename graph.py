from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from nodes import finalize, intake, make_planner_node, read_field, state_updater
from schemas import AgentState
from settings import get_settings
from tools import TOOLS


def get_chat_model() -> ChatOpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("Для живого запуска нужен OPENAI_API_KEY в окружении или .env.")
    kwargs = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)


def route_after_plan(state: AgentState) -> str:
    current_step = int(read_field(state, "current_step"))
    max_steps = int(read_field(state, "max_steps"))
    if bool(read_field(state, "done")) or current_step >= max_steps:
        return "finalize"
    if tools_condition(state) == "tools" and current_step < max_steps:
        return "tools"
    return "finalize"


def build_graph(model=None):
    planner_model = get_chat_model() if model is None else model
    builder = StateGraph(AgentState)
    builder.add_node("intake", intake)
    builder.add_node("planner", make_planner_node(planner_model))
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    builder.add_node("state_updater", state_updater)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_plan,
        {"tools": "tools", "finalize": "finalize"},
    )
    builder.add_edge("tools", "state_updater")
    builder.add_edge("state_updater", "planner")
    builder.add_edge("finalize", END)
    return builder.compile()
