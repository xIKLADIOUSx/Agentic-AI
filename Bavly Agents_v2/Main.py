import asyncio

from graph import graph


async def main():

    question = input(
        "What would you like to research? "
    )

    result = await graph.ainvoke(

        {

            "question": question,

            "max_rounds": 3

        },

        config={

            "recursion_limit": 100

        }

    )

    report = result["report"]

    print("\n" + "=" * 60)

    print(report.title)

    print("=" * 60)

    print("\nSUMMARY")
    print(report.summary)

    print("\nDETAILED ANSWER")
    print(report.detailed_answer)

    print("\nCONCLUSION")
    print(report.conclusion)

    print("\nLIMITATIONS")

    for limitation in report.limitations:

        print("-", limitation)

    print("\nSOURCES")

    for source in result["sources"]:

        if source["id"] in report.source_ids:

            print(
                f'[{source["id"]}] {source["title"]}'
            )

            print(source["url"])


if __name__ == "__main__":

    asyncio.run(main()) 