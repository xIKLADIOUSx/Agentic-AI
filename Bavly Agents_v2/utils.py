import json

from langchain_core.messages import ToolMessage


def get_tool_data(message):

    artifact = getattr(message, "artifact", None)

    if isinstance(artifact, dict):

        data = artifact.get("structured_content")

        if isinstance(data, dict):
            return data

    content = message.content

    if isinstance(content, list):

        content = "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    try:

        return json.loads(content)

    except (ValueError, TypeError):

        return {}


def extract_sources(messages, existing_sources=None):

    sources = [
        dict(source)
        for source in (existing_sources or [])
    ]

    def add_source(url, title, content, content_type):

        if not url or not content:
            return

        for source in sources:

            if source["url"] == url:

                if content_type == "page_content":

                    if source["content_type"] == "search_snippet":
                        source["search_snippet"] = source["content"]

                    source["content"] = content[:6000]

                    source["content_type"] = content_type

                return

        sources.append({

            "id": max((source["id"] for source in sources), default=0) + 1,

            "title": title,

            "url": url,

            "content": content[:6000],

            "content_type": content_type

        })


    for message in messages:

        if not isinstance(message, ToolMessage):
            continue

        if getattr(message, "status", None) == "error":
            continue

        data = get_tool_data(message)

        if not isinstance(data, dict):
            continue

        if "results" in data:

            for result in data["results"]:

                add_source(
                    url=result.get("url"),
                    title=result.get("title", ""),
                    content=result.get("content", ""),
                    content_type="search_snippet"
                )

        elif "url" in data and "text" in data:

            add_source(
                url=data["url"],
                title=data["url"],
                content=data["text"],
                content_type="page_content"
            )

    return sources
