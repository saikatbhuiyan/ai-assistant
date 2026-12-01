"""
Sequential and parallel workers. The workers only sleep, to stand in for model
calls, so no model is needed.

Workers can run in parallel only if none needs another's output. Research,
coding and review can't, because each one uses the result before it.
"""

import asyncio
import time


async def research_agent():
    print("Research agent started")
    # asyncio.sleep, not time.sleep: it lets the other workers run while this
    # one waits. time.sleep would block them all, even inside gather
    await asyncio.sleep(3)
    print("Research agent finished")
    return "Research result"


async def technology_agent():
    print("Technology agent started")
    await asyncio.sleep(2)
    print("Technology agent finished")
    return "Technology result"


async def market_agent():
    print("Market agent started")
    await asyncio.sleep(4)
    print("Market agent finished")
    return "Market result"


async def run_sequential():
    """Runs one worker at a time, so the total time is the sum of the delays."""

    start = time.perf_counter()

    results = [
        await research_agent(),
        await technology_agent(),
        await market_agent(),
    ]

    return results, time.perf_counter() - start


async def run_parallel():
    """Runs the workers together, so the total time is the longest delay."""

    start = time.perf_counter()

    # Fan-out: start all three. Fan-in: wait for all, then get their results in
    # the order listed here, not the order they finished
    results = await asyncio.gather(
        research_agent(),
        technology_agent(),
        market_agent(),
    )

    return results, time.perf_counter() - start


async def main():

    for title, run in [("Sequential", run_sequential), ("Parallel", run_parallel)]:
        print("=" * 50)
        print(f"{title} execution")
        print("=" * 50)

        results, elapsed = await run()

        print()
        for result in results:
            print(result)

        print(f"\n{title} time: {elapsed:.2f} seconds\n")


if __name__ == "__main__":
    asyncio.run(main())
