import asyncio
import unittest
from unittest import mock

from multi_agent.parallel_demo import run_parallel, run_sequential

RESULTS = ["Research result", "Technology result", "Market result"]

real_sleep = asyncio.sleep


async def short_sleep(seconds):
    """A hundredth of the delay, so the workers keep their relative speeds."""

    await real_sleep(seconds / 100)


@mock.patch("multi_agent.parallel_demo.asyncio.sleep", short_sleep)
class TestParallelDemo(unittest.IsolatedAsyncioTestCase):

    async def events_from(self, run):
        """Runs the workers and returns their results and what they printed."""

        with mock.patch("builtins.print") as fake_print:
            results, _elapsed = await run()

        return list(results), [call.args[0] for call in fake_print.call_args_list]

    async def test_sequential_finishes_each_worker_before_the_next(self):
        results, events = await self.events_from(run_sequential)

        self.assertEqual(results, RESULTS)
        self.assertEqual(
            events,
            [
                f"{name} agent {event}"
                for name in ["Research", "Technology", "Market"]
                for event in ["started", "finished"]
            ],
        )

    async def test_parallel_starts_every_worker_before_any_finishes(self):
        results, events = await self.events_from(run_parallel)

        self.assertEqual(
            events,
            [
                "Research agent started",
                "Technology agent started",
                "Market agent started",
                # Shortest delay first
                "Technology agent finished",
                "Research agent finished",
                "Market agent finished",
            ],
        )
        # Results keep the order the workers were listed, not finishing order
        self.assertEqual(results, RESULTS)


if __name__ == "__main__":
    unittest.main()
