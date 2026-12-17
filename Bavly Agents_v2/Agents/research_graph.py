import asyncio

from langgraph.graph import StateGraph, START, END

from langgraph.prebuilt import ToolNode, tools_condition

from LLM import llm
from Agents.research_state import ResearchAgentState


def build_research_graph(tools):

    model_with_tools = llm.bind_tools(tools)

    tool_node = ToolNode(tools)

    async def call_model(state: ResearchAgentState):

        print("[Researcher] Deciding next action...")

        response = await model_with_tools.ainvoke(
            state["messages"]
        )

        return {
            "messages": [response]
        }


    async def execute_tools(state: ResearchAgentState):

        print("[MCP] Executing requested tools...")

        result = await asyncio.wait_for(tool_node.ainvoke(state), timeout=90)

        return {
            "messages": result["messages"],
            "tool_rounds": state["tool_rounds"] + 1
        }


    def check_budget(state: ResearchAgentState):

        if state["tool_rounds"] >= state["max_tool_rounds"]:

            return END

        return "researcher"


    builder = StateGraph(ResearchAgentState)

    builder.add_node("researcher", call_model)

    builder.add_node("tools", execute_tools)

    builder.add_edge(START, "researcher")

    builder.add_conditional_edges(
        "researcher",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )

    builder.add_conditional_edges(
        "tools",
        check_budget,
        {
            "researcher": "researcher",
            END: END
        }
    )

    return builder.compile()
