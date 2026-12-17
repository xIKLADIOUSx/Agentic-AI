import json
from typing import get_origin

from pydantic import BaseModel, Field, field_validator


class StructuredModel(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def decode_json_lists(cls, value, info):
        # Some OpenAI-compatible providers encode tool argument arrays as JSON strings.
        # Decode only list fields; Pydantic still validates every element afterward.
        if isinstance(value, str) and get_origin(cls.model_fields[info.field_name].annotation) is list:
            return json.loads(value)
        return value


class ResearchPlan(StructuredModel):
    objective: str
    sub_questions: list[str]
    search_queries: list[str]


class Evidence(StructuredModel):
    source_id: int
    finding: str


class ResearchFindings(StructuredModel):
    findings: list[Evidence]
    missing_information: list[str]
    follow_up_queries: list[str]
    research_complete: bool


class FinalReport(StructuredModel):
    title: str
    summary: str
    detailed_answer: str = Field(description="Evidence-based answer with inline [source_id] citations next to factual claims.")
    conclusion: str
    source_ids: list[int]
    limitations: list[str]
