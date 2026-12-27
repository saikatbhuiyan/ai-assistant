"""
Tests for agent_api/. Each status code is tested with a stand-in for the agent.
The rest start the real API in its own process, with the real MCP servers and a
fake model server, and send it requests as a client would.
"""

import asyncio
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

import httpx2
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from openai import APIConnectionError, APITimeoutError

# langchain_agent.model stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

from agent_api.main import FRONTEND, app
from agent_api.rate_limit import RateLimiter
from multi_agent.validation import MAX_TASK_LENGTH
from research_agent.agent import ResearchResult
from tests.fake_server import FakeServerTest, text_reply, tool_reply

MODEL_REQUEST = httpx2.Request("POST", "http://secret-address:11434/v1")


def run_with(answer, *tool_calls):
    """The messages of a run that calls these tools and gives this answer."""

    calls = [{"name": name, "args": {}, "id": name} for name in tool_calls]

    return [HumanMessage("Q"), AIMessage("", tool_calls=calls), AIMessage(answer)]


class ApiTest(unittest.TestCase):

    def start_with(self, **replacements):
        """The API in this process, with these names in agent_api replaced."""

        @asynccontextmanager
        async def running_agent():
            yield "the agent", []

        for name, value in {
            "main.running_agent": running_agent,
            # Otherwise log lines would appear among the test results: with a
            # folder that exists, it doesn't say that the page isn't built
            "main.setup_logging": lambda: None,
            "main.FRONTEND": Path(__file__).parent,
            **replacements,
        }.items():
            self.enterContext(mock.patch(f"agent_api.{name}", value))

        # Entering the client runs the lifespan
        return self.enterContext(TestClient(app))


class TestChat(ApiTest):

    def start_api(self, ask_agent, limit=100, timeout=30.0):
        """The API in this process, with ask_agent as the agent."""

        return self.start_with(
            **{
                "main.ask_agent": ask_agent,
                "main.RATE_LIMIT_PER_MINUTE": limit,
                "main.CHAT_TIMEOUT": timeout,
            }
        )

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


def note(finding, verified=True):
    return {
        "source": "https://a.example/",
        "finding": finding,
        "evidence": "E",
        "verified": verified,
        "explanation": "Because.",
    }


def stream_events(response) -> list[dict]:
    """The events in a stream that has ended."""

    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


class TestResearch(ApiTest):

    def start_api(self, research_agent, limit=100, runs=2, timeout=30.0):
        """The API in this process, with research_agent as the agent."""

        self.report = mock.Mock(return_value="## Report")

        return self.start_with(
            **{
                "research.research_agent": research_agent,
                "research.generate_report": self.report,
                "research.RESEARCH_TIMEOUT": timeout,
                "main.RATE_LIMIT_PER_MINUTE": limit,
                "main.MAX_RESEARCH_RUNS": runs,
            }
        )

    def research(self, client, topic="Agents"):
        return client.post("/research", json={"topic": topic})

    def test_it_streams_the_agents_events_then_the_report(self):
        notes = [note("F1"), note("F2", verified=False)]

        def agent(topic, on_event):
            on_event({"type": "plan", "plan": f"About {topic}"})
            return ResearchResult("", "Done.", notes)

        client = self.start_api(agent)

        with self.assertLogs("agent", "INFO") as logs:
            response = self.research(client, "  Agents ")
            events = stream_events(response)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"].split(";")[0], "text/event-stream")
        self.assertEqual(
            events,
            [
                {"type": "plan", "plan": "About Agents"},
                {"type": "writing"},
                {"type": "complete", "report": "## Report", "answer": "Done.", "notes": notes},
            ],
        )
        # Only from what was verified
        self.report.assert_called_once_with("Agents", [notes[0]])

        lines = "\n".join(logs.output)
        self.assertRegex(lines, "research_ended request_id=.* outcome=complete notes=2 verified=1")
        self.assertNotIn("Agents", lines)

    def test_without_verified_findings_there_is_no_report(self):
        result = ResearchResult("", "Maybe.", [note("F", verified=False)])
        client = self.start_api(mock.Mock(return_value=result))

        events = stream_events(self.research(client))

        self.assertEqual([event["type"] for event in events], ["complete"])
        self.assertEqual((events[0]["report"], events[0]["answer"]), ("", "Maybe."))
        self.report.assert_not_called()

    def test_a_failure_is_an_event_that_hides_the_details(self):
        for error, message in [
            (APITimeoutError(MODEL_REQUEST), "too long"),
            (APIConnectionError(message="secret", request=MODEL_REQUEST), "isn't available"),
            (RuntimeError("secret"), "went wrong"),
        ]:
            with self.subTest(failure=type(error).__name__):
                client = self.start_api(mock.Mock(side_effect=error))

                with self.assertLogs("agent", "ERROR"):
                    response = self.research(client)

                (event,) = stream_events(response)
                self.assertEqual(event["type"], "error")
                self.assertIn(message, event["message"])
                self.assertNotIn("secret", response.text)

    def test_a_topic_that_doesnt_fit_never_reaches_the_agent(self):
        agent = mock.Mock()
        client = self.start_api(agent)

        for topic in ["", "  \n ", "x" * (MAX_TASK_LENGTH + 1), None]:
            with self.subTest(topic=str(topic)[:5]):
                self.assertEqual(self.research(client, topic).status_code, 422)

        # As a form on another website would send it. Only JSON is accepted, and
        # a browser asks the API before it sends JSON to another site
        form = client.post(
            "/research", content='{"topic": "x"}', headers={"Content-Type": "text/plain"}
        )
        self.assertEqual(form.status_code, 422)
        agent.assert_not_called()

    def test_researches_count_for_the_rate_limit(self):
        client = self.start_api(
            mock.Mock(return_value=ResearchResult("", "Done.", [])), limit=1
        )

        self.assertEqual(self.research(client).status_code, 200)
        self.assertEqual(self.research(client).status_code, 429)

    def test_the_time_limit_ends_the_stream_and_the_run_frees_its_place_later(self):
        go_on, ended = threading.Event(), threading.Event()

        def agent(topic, on_event):
            # As in a model call: it can't be interrupted
            go_on.wait(10)
            try:
                on_event({"type": "step"})
            finally:
                ended.set()

        client = self.start_api(agent, runs=1, timeout=0.1)

        with self.assertLogs("agent", "INFO") as logs:
            (event,) = stream_events(self.research(client))
            self.assertIn("took too long", event["message"])

            # The first one is still working, so there's no place for another
            self.assertEqual(self.research(client).status_code, 503)

            go_on.set()
            ended.wait(10)
            for _ in range(100):
                if self.research(client).status_code == 200:
                    break
                time.sleep(0.01)
            else:
                self.fail("Its place was never freed")

        self.assertIn("outcome=stopped", "\n".join(logs.output))


@unittest.skipUnless(FRONTEND.is_dir(), "The web page isn't built")
class TestPage(ApiTest):

    def test_the_page_and_the_api_are_at_the_same_address(self):
        client = self.start_with()

        page = client.get("/")
        self.assertIn('<div id="root">', page.text)
        self.assertEqual(page.headers["cache-control"], "no-cache")

        script = re.search(r'src="(/assets/[^"]+\.js)"', page.text)
        assert script
        self.assertIn("javascript", client.get(script[1]).headers["content-type"])

        self.assertEqual(client.get("/health").json(), {"status": "ok"})
        self.assertEqual(client.get("/missing").status_code, 404)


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

    def open_research(self, api):
        """Starts a research. Returns (connection, response) after its first event."""

        connection = http.client.HTTPConnection(api.url.removeprefix("http://"), timeout=30)
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/research",
            json.dumps({"topic": "Agents"}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()

        if response.status == 200:
            self.assertEqual(response.readline(), b'data: {"type":"planning"}\n')

        return connection, response

    def test_a_research_goes_through_the_model(self):
        server = self.start_server(text_reply("1. Look"), text_reply("Nothing found."))
        api = self.start_api(server)

        _, response = self.open_research(api)
        stream = response.read().decode()

        events = [json.loads(line[6:]) for line in stream.splitlines() if line]
        self.assertEqual(
            events,
            [
                {"type": "plan", "plan": "1. Look"},
                {"type": "step", "step": 1, "max_steps": 12},
                {"type": "complete", "report": "", "answer": "Nothing found.", "notes": []},
            ],
        )

    def test_closing_the_page_ends_the_research(self):
        api = self.start_api(
            self.start_server("hang"),
            RESEARCH_LLM_TIMEOUT="1",
            MAX_RESEARCH_RUNS="1",
            RATE_LIMIT_PER_MINUTE="1000",
        )

        connection, response = self.open_research(api)
        response.close()
        connection.close()

        # Its place is free once the model call it was in has ended
        for _ in range(100):
            _, response = self.open_research(api)
            if response.status == 200:
                break
            self.assertEqual(response.status, 503)
            time.sleep(0.05)
        else:
            self.fail("Its place was never freed")

        output = api.stop()

        self.assertRegex(output, "research_ended .* outcome=stopped")
        self.assertNotIn("Traceback", output)

    def test_a_research_in_progress_doesnt_keep_the_server_from_stopping(self):
        api = self.start_api(self.start_server("hang"), RESEARCH_LLM_TIMEOUT="60")
        self.open_research(api)

        start = time.monotonic()
        api.stop()

        # Docker kills a container after 10 seconds
        self.assertLess(time.monotonic() - start, 9)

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
