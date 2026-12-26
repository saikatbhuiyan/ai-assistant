"""
Tests for agent_api/. Each status code is tested with a stand-in for the agent.
The rest start the real API in its own process, with the real MCP servers and a
fake model server, and send it requests as a client would.
"""

import asyncio
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from unittest import mock

import httpx2
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from openai import APIConnectionError, APITimeoutError

# langchain_agent.model stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

from agent_api.main import app
from agent_api.rate_limit import RateLimiter
from multi_agent.validation import MAX_TASK_LENGTH
from tests.fake_server import FakeServerTest, text_reply, tool_reply

MODEL_REQUEST = httpx2.Request("POST", "http://secret-address:11434/v1")


def run_with(answer, *tool_calls):
    """The messages of a run that calls these tools and gives this answer."""

    calls = [{"name": name, "args": {}, "id": name} for name in tool_calls]

    return [HumanMessage("Q"), AIMessage("", tool_calls=calls), AIMessage(answer)]


class TestChat(unittest.TestCase):

    def start_api(self, ask_agent, limit=100, timeout=30.0):
        """The API in this process, with ask_agent as the agent."""

        @asynccontextmanager
        async def running_agent():
            yield "the agent", []

        for name, value in [
            ("running_agent", running_agent),
            ("ask_agent", ask_agent),
            ("RATE_LIMIT_PER_MINUTE", limit),
            ("CHAT_TIMEOUT", timeout),
            # Otherwise the log lines would appear among the test results
            ("setup_logging", lambda: None),
        ]:
            patch = mock.patch(f"agent_api.main.{name}", value)
            patch.start()
            self.addCleanup(patch.stop)

        # Entering the client runs the lifespan
        return self.enterContext(TestClient(app))

    def test_it_returns_the_agents_last_message(self):
        ask = mock.AsyncMock(return_value=run_with("It's late.", "get_current_time"))
        client = self.start_api(ask)

        response = client.post("/chat", json={"message": "  What time is it?  "})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "It's late."})
        ask.assert_awaited_once_with("the agent", "What time is it?")

    def test_a_request_that_doesnt_fit_never_reaches_the_agent(self):
        ask = mock.AsyncMock()
        client = self.start_api(ask)

        for body in [
            {},
            {"text": "Hi"},
            {"message": 5},
            {"message": ""},
            {"message": "  \n "},
            {"message": "x" * (MAX_TASK_LENGTH + 1)},
        ]:
            with self.subTest(body=str(body)[:30]):
                self.assertEqual(client.post("/chat", json=body).status_code, 422)

        ask.assert_not_called()

    def test_each_failure_has_its_status_and_hides_the_details(self):
        for failure, status in [
            (TimeoutError("secret"), 504),
            (APITimeoutError(MODEL_REQUEST), 504),
            (APIConnectionError(message="secret", request=MODEL_REQUEST), 503),
            (RuntimeError("secret"), 500),
        ]:
            with self.subTest(failure=type(failure).__name__):
                client = self.start_api(mock.AsyncMock(side_effect=failure))

                with self.assertLogs("agent", "ERROR"):
                    response = client.post("/chat", json={"message": "Hi"})

                self.assertEqual(response.status_code, status)
                self.assertNotIn("secret", response.text)

    def test_an_empty_answer_is_an_error_not_a_success(self):
        client = self.start_api(mock.AsyncMock(return_value=run_with(" ")))

        self.assertEqual(client.post("/chat", json={"message": "Hi"}).status_code, 502)

    def test_a_run_over_the_time_limit_is_stopped(self):
        stopped = []

        async def never_answers(agent, message):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                stopped.append(True)
                raise

        client = self.start_api(never_answers, timeout=0.1)

        self.assertEqual(client.post("/chat", json={"message": "Hi"}).status_code, 504)
        # Otherwise the model would keep working on an answer nobody gets
        self.assertEqual(stopped, [True])

    def test_over_the_limit_the_client_is_told_when_to_come_back(self):
        ask = mock.AsyncMock(return_value=run_with("Hi."))
        client = self.start_api(ask, limit=2)

        statuses = [client.post("/chat", json={"message": "Hi"}).status_code for _ in range(2)]
        refused = client.post("/chat", json={"message": "Hi"})

        self.assertEqual(statuses, [200, 200])
        self.assertEqual(refused.status_code, 429)
        self.assertIn(int(refused.headers["Retry-After"]), range(55, 61))
        self.assertEqual(ask.await_count, 2)
        # Only questions are limited
        self.assertEqual(client.get("/health").status_code, 200)

    def test_the_id_in_the_response_is_in_every_log_line_and_the_message_in_none(self):
        client = self.start_api(mock.AsyncMock(return_value=run_with("42.", "roll_dice")))

        with self.assertLogs("agent", "INFO") as logs:
            response = client.post("/chat", json={"message": "my private question"})

        request_id = response.headers["X-Request-ID"]
        self.assertEqual(len(logs.output), 3)
        for line in logs.output:
            self.assertIn(f"request_id={request_id}", line)
            self.assertNotIn("private", line)
        self.assertIn("tools=roll_dice", logs.output[1])
        self.assertRegex(logs.output[2], r"status=200 duration=\d+\.\d\ds")

    def test_a_line_break_in_the_path_cant_add_a_log_line(self):
        client = self.start_api(mock.AsyncMock())

        with self.assertLogs("agent", "INFO") as logs:
            client.get("/x%0Afake%20line")

        self.assertNotIn("\n", logs.output[0])


class TestRateLimiter(unittest.TestCase):

    def setUp(self):
        self.now = 1000
        self.limiter = RateLimiter(limit=2, window=60, clock=lambda: self.now)

    def ask(self, at, client="a"):
        self.now = 1000 + at
        return self.limiter.seconds_to_wait(client)

    def test_the_window_slides(self):
        self.assertEqual(self.ask(at=0), 0)
        self.assertEqual(self.ask(at=40), 0)
        self.assertEqual(self.ask(at=50), 10)
        # The one at 0 no longer counts, the one at 40 does
        self.assertEqual(self.ask(at=60), 0)
        self.assertEqual(self.ask(at=61), 39)

    def test_a_refused_request_isnt_counted(self):
        for at in [0, 0, 10, 20, 30]:
            self.ask(at)

        self.assertEqual(self.ask(at=60), 0)

    def test_each_client_has_its_own_limit(self):
        for at in [0, 0]:
            self.ask(at)

        self.assertGreater(self.ask(at=1), 0)
        self.assertEqual(self.ask(at=1, client="b"), 0)

    def test_clients_that_stopped_asking_are_forgotten(self):
        for number in range(100):
            self.ask(at=0, client=str(number))

        self.ask(at=60, client="new")

        self.assertEqual(list(self.limiter.requests), ["new"])


def free_port() -> int:

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiProcess:
    """python -m agent_api.main, using a fake model server."""

    def __init__(self, base_url, **env):
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.process = subprocess.Popen(
            [sys.executable, "-m", "agent_api.main", "--port", str(port)],
            env={
                **os.environ,
                "MODEL": "test-model",
                "BASE_URL": base_url,
                "API_KEY": "test-key",
                "LLM_MAX_ATTEMPTS": "1",
                "WEATHER_SERVER_URL": "",
                "NO_PROXY": "127.0.0.1",
                **env,
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        for _ in range(300):
            try:
                self.request("/health")
                return
            except OSError:
                time.sleep(0.1)

        self.process.kill()
        raise RuntimeError(f"The API didn't start:\n{self.process.communicate()[0]}")

    def request(self, path, body=None, **headers):
        """Returns (status, JSON reply)."""

        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **headers},
        )
        # No proxy, whatever the environment says
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        try:
            with opener.open(request, timeout=30) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def mcp_servers(self) -> list[int]:
        """The process IDs of the MCP servers the API started."""

        result = subprocess.run(
            ["pgrep", "-P", str(self.process.pid)], capture_output=True, text=True
        )
        return [int(pid) for pid in result.stdout.split()]

    def stop(self) -> str:
        """Stops the API as Docker does, and returns what it printed."""

        self.process.send_signal(signal.SIGTERM)
        return self.process.communicate(timeout=30)[0]


class TestRunningApi(FakeServerTest):

    def start_api(self, server, **env):
        api = ApiProcess(server.url, **env)
        self.addCleanup(lambda: api.process.poll() is None and api.stop())
        return api

    def test_a_question_goes_through_the_model_and_an_mcp_tool(self):
        server = self.start_server(tool_reply("get_weather", {"city": "Paris"}), text_reply("Cloudy."))
        api = self.start_api(server)

        self.assertEqual(api.request("/chat", {"message": "Weather?"}), (200, {"answer": "Cloudy."}))

        last_request = server.chat_requests()[-1]
        self.assertEqual(last_request["messages"][-1]["content"], "Cloudy, 9°C")
        self.assertEqual(
            {tool["function"]["name"] for tool in last_request["tools"]},
            {
                "get_current_time",
                "roll_dice",
                "generate_password",
                "get_weather",
                "search_knowledge",
            },
        )

        servers = api.mcp_servers()
        self.assertEqual(len(servers), 2)

        output = api.stop()

        self.assertIn("api_stopped", output)
        self.assertNotIn("Traceback", output)
        for pid in servers:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_ready_says_what_is_missing_while_health_stays_ok(self):
        server = self.start_server(text_reply("Hi."))
        api = self.start_api(server)

        def problems():
            self.assertEqual(api.request("/health"), (200, {"status": "ok"}))
            status, reply = api.request("/ready")
            self.assertEqual(status, 200 if reply["status"] == "ready" else 503)
            return " ".join(reply.get("problems", []))

        self.assertEqual(problems(), "")

        # As Ollama lists a model pulled without a tag
        server.models = ["test-model:latest"]
        self.assertEqual(problems(), "")

        server.models = ["another-model"]
        self.assertEqual(problems(), "The model test-model isn't installed.")

        server.models = ["test-model"]
        os.kill(api.mcp_servers()[0], signal.SIGKILL)
        self.assertRegex(problems(), "^An MCP server doesn't answer")

    def test_it_starts_and_answers_503_without_a_model_server(self):
        server = self.start_server(text_reply("Hi."))
        server.close()
        api = self.start_api(server)

        self.assertEqual(api.request("/health")[0], 200)
        self.assertEqual(
            api.request("/ready"),
            (503, {"status": "not_ready", "problems": ["The model server can't be reached."]}),
        )
        self.assertEqual(api.request("/chat", {"message": "Hi"})[0], 503)

    def test_a_client_cant_avoid_the_limit_by_claiming_another_address(self):
        api = self.start_api(self.start_server(text_reply("Hi.")), RATE_LIMIT_PER_MINUTE="1")

        statuses = [
            api.request("/chat", {"message": "Hi"}, **{"X-Forwarded-For": address})[0]
            for address in ["10.0.0.1", "10.0.0.2"]
        ]

        self.assertEqual(statuses, [200, 429])

    def test_a_setting_that_isnt_a_number_stops_the_start(self):
        result = subprocess.run(
            [sys.executable, "-c", "import agent_api.config"],
            env={**os.environ, "CHAT_TIMEOUT": "soon"},
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 1)
        self.assertTrue(re.search("CHAT_TIMEOUT must be a number", result.stderr))


if __name__ == "__main__":
    unittest.main()
