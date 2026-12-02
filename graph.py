from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from nodes import intake, make_plan_node
from schemas import AgentState
from settings import get_settings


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


def build_graph(model=None):
    planner_model = get_chat_model() if model is None else model
    builder = StateGraph(AgentState)
    builder.add_node("intake", intake)
    builder.add_node("plan_next_action", make_plan_node(planner_model))
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "plan_next_action")
    builder.add_edge("plan_next_action", END)
    return builder.compile()
