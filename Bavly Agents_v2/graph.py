from langgraph.graph import StateGraph, START, END

from state import ResearchState

from Agents.planner import planning_agent

from Agents.researcher import research_agent

from Agents.writer import writer_agent


def should_continue(state: ResearchState):

    if state["findings"].research_complete:

        print("[Graph] Research completed.")

        return "writer"

    if state["research_round"] >= state["max_rounds"]:

        print("[Graph] Maximum research rounds reached.")

        return "writer"

    if not state["queries"]:

        print("[Graph] No follow-up queries.")

        return "writer"

    print("[Graph] Additional research required.")

    return "researcher"


builder = StateGraph(ResearchState)

builder.add_node("planner", planning_agent)

builder.add_node("researcher", research_agent)

builder.add_node("writer", writer_agent)


builder.add_edge(START, "planner")

builder.add_edge("planner", "researcher")


builder.add_conditional_edges(

    "researcher",

    should_continue,

    {
        "researcher": "researcher",
        "writer": "writer"
    }

)


builder.add_edge("writer", END)


graph = builder.compile()
