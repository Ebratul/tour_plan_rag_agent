"""LangGraph agent: an LLM node that may call tools, with per-session memory."""
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .llm import get_chat_model
from .log_client import remote_log
from .runtime_config import AIConfig, get_config
from .tools import TOOLS
from .vectorstore import retrieve

checkpointer = InMemorySaver()


def _window(messages: list[BaseMessage], n: int) -> list[BaseMessage]:
    """Last n messages, never starting in the middle of a tool exchange."""
    window = messages[-max(n, 2):]
    while window and not isinstance(window[0], HumanMessage):
        window = window[1:]
    return window or messages[-1:]


def _system(cfg: AIConfig, locale: str, user_name: str | None) -> SystemMessage:
    now = datetime.now(ZoneInfo("Asia/Dhaka")).strftime("%A %d %B %Y, %H:%M")
    lang = "Bangla (বাংলা)" if locale == "bn" else "English"
    who = f"The traveller's name is {user_name}." if user_name else "The traveller is not logged in; they must log in to book."
    return SystemMessage(content=f"{cfg.system_prompt}\n\nNow in Bangladesh: {now}. Reply in {lang}. {who}")


def _agent_node(state: MessagesState, config) -> dict:
    cfg = get_config()
    meta = config["configurable"]
    model = get_chat_model(cfg).bind_tools(TOOLS)
    reply = model.invoke([_system(cfg, meta.get("locale", "en"), meta.get("user_name")), *_window(state["messages"], cfg.history_messages)])
    return {"messages": [reply]}


def _build():
    g = StateGraph(MessagesState)
    g.add_node("agent", _agent_node)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=lambda e: f"Tool error: {e}. Tell the traveller you could not load this data."))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)


graph = _build()


def _plain_rag(message: str, locale: str, user_name: str | None) -> str:
    """Fallback for models without tool calling: answer from retrieved guide content only."""
    cfg = get_config()
    hits = retrieve(cfg, message)
    context = "\n\n".join(f"[{h['type']}] {h['title']}: {h['text']}" for h in hits) or "No guide content."
    reply = get_chat_model(cfg).invoke([_system(cfg, locale, user_name), SystemMessage(content=f"Guide content:\n{context}"), HumanMessage(content=message)])
    return str(reply.content)


def chat(message: str, session_id: str, locale: str, user: dict | None) -> dict:
    cfg = get_config()
    if len(message) > cfg.max_input_chars:
        message = message[: cfg.max_input_chars]
    run_config = {"configurable": {"thread_id": session_id, "locale": locale, "user_name": (user or {}).get("name"), "user_id": (user or {}).get("id")}, "recursion_limit": 16}
    try:
        state = graph.invoke({"messages": [HumanMessage(content=message)]}, run_config)
    except Exception as exc:
        text = str(exc).lower()
        if "tool" in text and ("support" in text or "not available" in text or "404" in text):
            remote_log("WARN", f"model {cfg.chat_model} has no tool calling, using plain RAG", session=session_id)
            return {"reply": _plain_rag(message, locale, (user or {}).get("name")), "cards": [], "sessionId": session_id}
        raise

    messages = state["messages"]
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    cards: list[dict] = []
    for m in messages[last_human:]:
        if isinstance(m, ToolMessage) and isinstance(m.artifact, list):
            cards.extend(m.artifact)
    final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
    reply = str(final.content).strip() if final else ""
    seen, unique = set(), []
    for c in cards:
        if c["id"] not in seen:
            seen.add(c["id"])
            unique.append(c)
    return {"reply": reply or "I could not find an answer. Try asking in a different way.", "cards": unique[:6], "sessionId": session_id}
