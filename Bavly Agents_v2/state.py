from typing import TypedDict

from schemas import (
    ResearchPlan,
    ResearchFindings,
    FinalReport
)


class ResearchState(TypedDict, total=False):

    question: str

    plan: ResearchPlan

    sources: list[dict]

    findings: ResearchFindings

    queries: list[str]

    research_round: int

    max_rounds: int

    report: FinalReport