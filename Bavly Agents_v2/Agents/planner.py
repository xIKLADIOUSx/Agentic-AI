from langchain_core.prompts import ChatPromptTemplate

from LLM import structured_llm
from schemas import ResearchPlan
from state import ResearchState


planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a professional research planning agent.

        Your responsibilities:
        1. Understand the user's question.
        2. Define the research objective.
        3. Break it into sub-questions.
        4. Generate up to 3 effective search queries.

        Do not answer the research question.
        """
    ),
    (
        "human",
        "{question}"
    )
])


planner_chain = (
    planner_prompt
    | structured_llm(ResearchPlan)
)


async def planning_agent(state: ResearchState):

    if not state.get("question", "").strip():
        raise ValueError("A non-empty research question is required.")
    max_rounds = state.get("max_rounds", 3)
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer.")

    print("[Planner] Creating research plan...")

    plan = await planner_chain.ainvoke({
        "question": state["question"]
    })

    plan.search_queries = list(dict.fromkeys(
        query.strip() for query in plan.search_queries if query.strip()
    ))[:3]

    return {
        "plan": plan,
        "queries": plan.search_queries,
        "sources": [],
        "research_round": 0,
        "max_rounds": max_rounds
    }
