"""
Runs the research agent for one request, and passes on what it's doing.

The agent is normal, blocking code that works for minutes. In the server's own
thread it would hold up every other request, so each run has a thread of its
own, and its events come back through a queue:

    agent's thread                    server's thread
    on_event(event) ──► queue ──────► events() ──► the response

The events are the agent's, listed in research_agent/agent.py, and three more:

    writing                             it's writing the report
    complete     report, answer, notes  the end
    error        message                the end, without a report
"""

import asyncio
import threading
import time
from collections.abc import AsyncIterator

from openai import APIConnectionError, APITimeoutError

from agent_api.config import RESEARCH_TIMEOUT
from multi_agent.logger import logger
from research_agent.agent import research_agent
from research_agent.report import generate_report


class ResearchStopped(Exception):
    """Ends a run in the agent's thread, because nobody waits for it any more."""


class ResearchRun:

    def __init__(self, topic, request_id, slots):
        """
        Starts the research. Call it from the server's thread.

        Args:
            topic (str): What to research.
            request_id (str): For the log lines.
            slots: The semaphore that limits how many run at once. The caller
            has taken one, and it's given back when the agent has really ended,
            which can be a while after stop().
        """
        self.topic = topic
        self.request_id = request_id
        self.slots = slots
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.stopped = threading.Event()

        # daemon: otherwise a run in progress would keep the server from
        # stopping until the model has answered
        threading.Thread(target=self._work, daemon=True).start()

    def stop(self):
        """
        Ends the run at its next event. A thread can't be interrupted, so a
        model call that has started is finished first.
        """
        self.stopped.set()

    async def events(self) -> AsyncIterator[dict]:
        """Each event as it happens, up to complete or error."""

        deadline = self.loop.time() + RESEARCH_TIMEOUT

        while True:
            try:
                async with asyncio.timeout_at(deadline):
                    event = await self.queue.get()
            except TimeoutError:
                self.stop()
                logger.error(f"research_timeout request_id={self.request_id}")
                yield failure("The research took too long.")
                return

            yield event

            if event["type"] in ("complete", "error"):
                return

    def _send(self, event):
        """Called in the agent's thread, for each event."""

        if self.stopped.is_set():
            raise ResearchStopped

        # A queue isn't safe to use from another thread, so the server's loop
        # is asked to add the event
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, event)
        except RuntimeError:
            # The server has stopped, and its loop is closed
            raise ResearchStopped from None

    def _work(self):
        """The whole run, in the agent's thread."""

        start = time.perf_counter()

        try:
            outcome = self._research()
        except ResearchStopped:
            outcome = "stopped"
        finally:
            self.slots.release()

        logger.info(
            f"research_ended request_id={self.request_id} outcome={outcome} "
            f"duration={time.perf_counter() - start:.2f}s"
        )

    def _research(self) -> str:
        """Returns how it ended. The details of a failure go only to the log."""

        try:
            result = research_agent(self.topic, on_event=self._send)
            verified = result.verified_notes

            # Without any, there's nothing to write a report from
            if verified:
                self._send({"type": "writing"})

            report = generate_report(self.topic, verified) if verified else ""
        except ResearchStopped:
            raise
        # APITimeoutError is an APIConnectionError, so it has to come first
        except APITimeoutError:
            logger.error(f"model_timeout request_id={self.request_id}")
            self._send(failure("The model took too long to answer."))
            return "failed"
        except APIConnectionError as error:
            logger.error(f"model_unreachable request_id={self.request_id} error={error}")
            self._send(failure("The model isn't available. Try again later."))
            return "failed"
        except Exception:
            logger.exception(f"research_failed request_id={self.request_id}")
            self._send(failure("Something went wrong on the server. Try again."))
            return "failed"

        self._send(
            {
                "type": "complete",
                "report": report,
                "answer": result.answer,
                "notes": result.notes,
            }
        )

        return f"complete notes={len(result.notes)} verified={len(verified)}"


def failure(message) -> dict:
    return {"type": "error", "message": message}
