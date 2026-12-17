from langgraph.graph import MessagesState


class ResearchAgentState(MessagesState):

    tool_rounds: int

    max_tool_rounds: int