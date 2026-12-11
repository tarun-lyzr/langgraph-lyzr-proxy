import sys
import uuid
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from client import llm
from tools import RESEARCH_TOOLS, UTILITY_TOOLS


# ---------- sub-agents: llm_call <-> tool_node ----------
def build_agent(tools, system_prompt):
    tools_by_name = {t.name: t for t in tools}
    model_with_tools = llm.bind_tools(tools)

    def llm_call(state: MessagesState):
        return {"messages": [model_with_tools.invoke([SystemMessage(system_prompt)] + state["messages"])]}

    def tool_node(state: MessagesState):
        results = []
        for call in state["messages"][-1].tool_calls:
            try:
                observation = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                observation = f"Error: {e}"
            results.append(ToolMessage(content=str(observation), tool_call_id=call["id"]))
        return {"messages": results}

    def should_continue(state: MessagesState) -> Literal["tool_node", END]:
        return "tool_node" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("llm_call", llm_call)
    g.add_node("tool_node", tool_node)
    g.add_edge(START, "llm_call")
    g.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    g.add_edge("tool_node", "llm_call")
    return g.compile()


AGENTS = {
    "research_agent": build_agent(RESEARCH_TOOLS, "You are a research agent. Use web_search, wikipedia "
                                  "and fetch_url. Answer concisely and list source URLs."),
    "utility_agent": build_agent(UTILITY_TOOLS, "You are a utility agent. Use weather, convert_currency, "
                                 "calculator (for ANY arithmetic) and current_time. Answer concisely."),
}


# ---------- router graph: classify -> sub-agents -> synthesize ----------
class Task(BaseModel):
    agent: Literal["research_agent", "utility_agent"] = Field(description="Which sub-agent handles this part")
    query: str = Field(description="Self-contained sub-question for that agent")


class Routing(BaseModel):
    """Split the user's latest request into tasks for the sub-agents."""
    tasks: list[Task] = Field(description="One task per part of the request; empty if no tools are needed")


class State(MessagesState):
    tasks: list[dict]
    results: Annotated[list[str], lambda old, new: old + new if new else []]  # [] resets


ROUTER_PROMPT = """Route the user's latest message to sub-agents.
- research_agent: web search, news, facts, Wikipedia, reading a URL
- utility_agent: weather, currency conversion, arithmetic, current date/time"""

router = llm.with_structured_output(Routing, method="function_calling")


def classify(state: State):
    return router.invoke([SystemMessage(ROUTER_PROMPT)] + state["messages"]).model_dump()


def route(state: State):
    return [Send(t["agent"], {"query": t["query"]}) for t in state["tasks"]] or "synthesize"


def agent_node(name):
    def node(task: dict):
        out = AGENTS[name].invoke({"messages": [HumanMessage(task["query"])]})
        return {"results": [f"[{name}] {task['query']}\n{out['messages'][-1].content}"]}
    return node


def synthesize(state: State):
    # Lyzr proxy returns empty text for tool-less calls with a SystemMessage, so prompt via the user turn.
    findings = "\n\n".join(state["results"]) or "(none)"
    prompt = (f"Answer the user's message using these findings. Be concise; keep source URLs at the end.\n\n"
              f"Findings:\n{findings}\n\nUser's message:\n{state['messages'][-1].content}")
    return {"messages": [llm.invoke(state["messages"][:-1] + [HumanMessage(prompt)])], "results": []}


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("research_agent", agent_node("research_agent"))
builder.add_node("utility_agent", agent_node("utility_agent"))
builder.add_node("synthesize", synthesize)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, ["research_agent", "utility_agent", "synthesize"])
builder.add_edge("research_agent", "synthesize")
builder.add_edge("utility_agent", "synthesize")
builder.add_edge("synthesize", END)
graph = builder.compile(checkpointer=InMemorySaver())


def ask(text, thread_id):
    out = graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread_id}})
    return out["messages"][-1].content


if __name__ == "__main__":
    thread = str(uuid.uuid4())
    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:]), thread))
    else:
        while (q := input("\nyou> ").strip()) not in ("exit", "quit"):
            print(ask(q, thread))
