from langchain_openai import ChatOpenAI
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from config import NVIDIA_API_KEY, MODEL, BASE_URL

llm = ChatOpenAI(
    model=MODEL,
    api_key=NVIDIA_API_KEY,
    base_url=BASE_URL,
    temperature=0.2,
    max_tokens=4096,
    timeout=60,
    max_retries=2,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }
)


def structured_llm(schema):

    return llm.with_structured_output(
        schema,
        method="json_schema"
    ).with_retry(
        retry_if_exception_type=(ValidationError, OutputParserException),
        stop_after_attempt=3,
    )
