"""
Tests for crew_agent/. CrewAI is installed only in .venv-crew, so run them with:

    .venv-crew/bin/python -m unittest tests.test_crew_agent

In the project's .venv, they're skipped. They don't call a model, but some
start the MCP time server, which needs the project's .venv.
"""

import asyncio
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# crew_agent.llm stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

# Creating the crews' memory creates its folder. A temporary one, so the tests
# don't touch the project's .crew-memory
_storage = tempfile.TemporaryDirectory()
os.environ.setdefault("CREWAI_STORAGE_DIR", _storage.name)

try:
    from crewai import Process

    from crew_agent import mcp_adapter
    from crewai.rag.embeddings.factory import build_embedder

    from crew_agent.agents import coder, researcher, reviewer
    from crew_agent.crew import crew, memory, memory_crew
    from crew_agent.embeddings import EMBEDDER, OllamaEmbeddings
    from crew_agent.llm import llm, manager_llm
    from crew_agent.mcp_adapter import MAX_CALLS, call_mcp_tool, mcp_current_time
    from crew_agent.tasks import (
        DEMO_NAME,
        coding_task,
        memory_task,
        research_task,
        review_task,
    )
except ImportError:
    crew = None

needs_crewai = unittest.skipUnless(crew, "CrewAI is installed only in .venv-crew")


@needs_crewai
class TestMcpAdapter(unittest.TestCase):

    def test_it_gets_the_time_from_the_real_server(self):
        result = asyncio.run(call_mcp_tool("get_current_time"))

        self.assertRegex(result, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \S+$")

    def test_a_failing_tool_raises(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown tool"):
            asyncio.run(call_mcp_tool("no_such_tool"))

    def test_a_missing_project_venv_is_explained(self):
        with mock.patch.object(mcp_adapter, "PROJECT_PYTHON", Path("/no/python")):
            with self.assertRaisesRegex(RuntimeError, "README"):
                asyncio.run(call_mcp_tool("get_current_time"))


@needs_crewai
class TestToolLimit(unittest.TestCase):

    def setUp(self):
        mcp_current_time.reset_usage_count()
        self.addCleanup(mcp_current_time.reset_usage_count)

    def test_the_server_is_started_at_most_max_calls_times(self):
        fake = mock.AsyncMock(return_value="2026-12-05 12:00:00")

        with mock.patch.object(mcp_adapter, "call_mcp_tool", fake):
            results = [mcp_current_time.run() for _ in range(MAX_CALLS + 2)]

        self.assertEqual(fake.await_count, MAX_CALLS)
        self.assertEqual(results[:MAX_CALLS], ["2026-12-05 12:00:00"] * MAX_CALLS)
        # Past the limit, the model is told so instead of the server starting
        for result in results[MAX_CALLS:]:
            self.assertIn("usage limit", str(result))


@needs_crewai
class TestCrew(unittest.TestCase):

    def test_only_the_researcher_has_the_tool(self):
        self.assertEqual(researcher.tools, [mcp_current_time])
        self.assertEqual(coder.tools, [])
        self.assertEqual(reviewer.tools, [])

    def test_the_manager_chooses_who_does_each_task(self):
        # A task that names an agent can only be handed to that agent
        for task in crew.tasks:
            with self.subTest(task=task.description[:30]):
                self.assertIsNone(task.agent)

    def test_each_task_gets_the_result_before_it(self):
        # CrewAI leaves an unset context as a sentinel, not None
        self.assertNotIsInstance(research_task.context, list)
        self.assertEqual(coding_task.context, [research_task])
        self.assertEqual(review_task.context, [coding_task])

    def test_the_research_task_asks_for_the_tool_by_name(self):
        self.assertIn(mcp_current_time.name, research_task.description)

    def test_the_crew_has_a_manager(self):
        self.assertEqual(crew.agents, [researcher, coder, reviewer])
        self.assertEqual(crew.tasks, [research_task, coding_task, review_task])
        self.assertEqual(crew.process, Process.hierarchical)
        self.assertIs(crew.manager_llm, manager_llm)

    def test_every_agent_uses_the_model_from_env(self):
        self.assertEqual(llm.model, os.environ["MODEL"])
        for agent in [researcher, coder, reviewer]:
            with self.subTest(agent=agent.role):
                self.assertIs(agent.llm, llm)

    def test_the_manager_uses_the_same_model_unless_told_otherwise(self):
        # MANAGER_MODEL isn't set in the tests
        self.assertEqual(manager_llm.model, os.environ["MODEL"])

    def test_thinking_is_off_for_every_model(self):
        # With it on, qwen3:1.7b often returned empty replies, ending the run
        for model in [llm, manager_llm]:
            with self.subTest(model=model.model):
                self.assertEqual(model.reasoning_effort, "none")


@needs_crewai
class TestMemory(unittest.TestCase):

    def test_both_crews_share_one_memory(self):
        self.assertIs(crew.memory, memory)
        self.assertIs(memory_crew.memory, memory)
        # With a root scope, CrewAI files and searches memories per agent, so
        # the memory crew's researcher couldn't find what the manager saved
        self.assertIsNone(memory.root_scope)

    def test_memory_uses_the_local_model_and_embedder(self):
        # Their defaults are OpenAI's hosted services, which would send what
        # the crew does to OpenAI
        self.assertIs(memory.llm, llm)
        self.assertEqual(memory.embedder, EMBEDDER)

    def test_only_the_first_crew_is_told_the_name(self):
        self.assertIn(DEMO_NAME, research_task.description)
        self.assertNotIn(DEMO_NAME, memory_task.description)
        self.assertEqual(memory_crew.tasks, [memory_task])
        self.assertIs(memory_task.agent, researcher)


@needs_crewai
class TestEmbeddings(unittest.TestCase):

    def test_crewai_builds_it_from_the_crew_setting(self):
        embedder = build_embedder(EMBEDDER)

        self.assertIsInstance(embedder, OllamaEmbeddings)
        self.assertEqual(embedder.model, "nomic-embed-text")

    def test_it_returns_one_vector_per_text(self):
        embedder = OllamaEmbeddings()
        response = mock.Mock()
        response.data = [
            mock.Mock(embedding=[0.1, 0.2]),
            mock.Mock(embedding=[0.3, 0.4]),
        ]

        with mock.patch.object(
            embedder.client.embeddings, "create", return_value=response
        ) as create:
            vectors = embedder(["first", "second"])

        create.assert_called_once_with(
            model="nomic-embed-text", input=["first", "second"]
        )
        self.assertEqual([list(v.round(2)) for v in vectors], [[0.1, 0.2], [0.3, 0.4]])


@needs_crewai
class TestTelemetry(unittest.TestCase):

    def settings_after_import(self, **env):
        """Imports crew_agent in a new process and returns its settings."""

        names = [
            "CREWAI_DISABLE_TELEMETRY",
            "OTEL_SDK_DISABLED",
            "CREWAI_TRACING_ENABLED",
            "CREWAI_DISABLE_VERSION_CHECK",
            "CREWAI_STORAGE_DIR",
        ]
        clean = {k: v for k, v in os.environ.items() if k not in names}
        code = "import os, crew_agent; print([os.environ[n] for n in %r])" % names
        output = subprocess.run(
            [sys.executable, "-c", code],
            env={**clean, **env},
            capture_output=True,
            text=True,
            check=True,
        ).stdout

        return dict(zip(names, re.findall(r"'([^']*)'", output)))

    def test_sending_data_to_crewai_is_off_by_default(self):
        self.assertEqual(
            self.settings_after_import(),
            {
                "CREWAI_DISABLE_TELEMETRY": "true",
                "OTEL_SDK_DISABLED": "true",
                "CREWAI_TRACING_ENABLED": "false",
                "CREWAI_DISABLE_VERSION_CHECK": "true",
                "CREWAI_STORAGE_DIR": str(Path.cwd() / ".crew-memory"),
            },
        )

    def test_a_setting_in_the_environment_is_kept(self):
        settings = self.settings_after_import(CREWAI_DISABLE_TELEMETRY="false")

        self.assertEqual(settings["CREWAI_DISABLE_TELEMETRY"], "false")


if __name__ == "__main__":
    unittest.main()
