"""
Tests for langchain_agent/. The prompt, tools, and chunking are tested directly.
The programs are run as they would be, in their own process, against a fake
OpenAI-compatible server on this machine, so what LangChain really sends, and
how often, can be checked without a model. Some tests start the MCP servers.
"""

import asyncio
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from pydantic import ValidationError

# langchain_agent.model stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

from langchain_agent.agent import MAX_MODEL_CALLS
from langchain_agent.chain import chain
from langchain_agent.mcp_adapter import to_langchain_tools
from langchain_agent.model import model
from langchain_agent.prompt import prompt
from langchain_agent.memory_demo import INTRODUCTION, QUESTION
from langchain_agent.rag import NOT_FOUND, create_search_knowledge, join_chunks
from langchain_agent.retriever import (
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    KNOWLEDGE_FOLDER,
    RETRIEVED_CHUNKS,
    load_chunks,
)
from langchain_agent.tools import (
    LOCAL_TOOLS,
    current_time,
    generate_password,
    roll_dice,
)
from mcp_tools import TIME_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry

REPLY = "An agent is a model that uses tools in a loop."

# The fake embeddings: one number per word, so texts that share these words
# are close together
KEYWORDS = ["mysql", "python", "weather", "machine"]


def text_reply(content):
    return {"role": "assistant", "content": content}


def tool_reply(name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def chat_completion(message):
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
            }
        ],
    }


def fake_embedding(text):
    vector = [text.lower().count(word) for word in KEYWORDS] + [0.01]
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector]


class FakeServer:
    """
    Answers like an OpenAI-compatible server and records each request's path
    and body.

    replies are the chat replies, in order, the last one repeated. Each is a
    message, "fail" for an error 500, or "hang" to never answer. Embeddings
    are made from KEYWORDS.
    """

    def __init__(self, *replies):
        self.requests = []
        self.stop = threading.Event()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append((self.path, body))

                if self.path.endswith("/embeddings"):
                    status, reply = 200, {
                        "object": "list",
                        "model": body["model"],
                        "data": [
                            {"object": "embedding", "index": i, "embedding": fake_embedding(text)}
                            for i, text in enumerate(body["input"])
                        ],
                    }
                else:
                    chat = [r for r in server.requests if r[0].endswith("/chat/completions")]
                    message = replies[min(len(chat), len(replies)) - 1]

                    if message == "hang":
                        server.stop.wait(30)
                        return

                    if message == "fail":
                        status, reply = 500, {"error": {"message": "server error"}}
                    else:
                        status, reply = 200, chat_completion(message)

                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def chat_requests(self):
        return [body for path, body in self.requests if path.endswith("/chat/completions")]

    def embedding_requests(self):
        return [body for path, body in self.requests if path.endswith("/embeddings")]

    def close(self):
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


def run_program(module, question, base_url, *args, **env):
    """Runs python -m module with that question typed in."""

    settings = {
        **os.environ,
        "MODEL": "test-model",
        "BASE_URL": base_url,
        "API_KEY": "test-key",
        "LLM_TIMEOUT": "30",
        "LLM_MAX_ATTEMPTS": "1",
        # The weather server is started locally, as by default
        "WEATHER_SERVER_URL": "",
        # Straight to the fake server, even if a proxy is set
        "NO_PROXY": "127.0.0.1",
        **env,
    }

    return subprocess.run(
        [sys.executable, "-m", module, *args],
        input=question + "\n",
        env=settings,
        capture_output=True,
        text=True,
        timeout=120,
    )


class FakeServerTest(unittest.TestCase):

    def start_server(self, *replies):
        server = FakeServer(*replies)
        self.addCleanup(server.close)
        return server


class TestPrompt(unittest.TestCase):

    def test_the_question_is_the_only_input(self):
        self.assertEqual(prompt.input_variables, ["question"])

    def test_it_makes_a_system_and_a_human_message(self):
        messages = prompt.format_messages(question="What is MCP?")

        self.assertEqual(
            messages,
            [
                SystemMessage("You are an AI agent engineering teacher."),
                HumanMessage("What is MCP?"),
            ],
        )

    def test_braces_in_the_question_are_kept_as_typed(self):
        # The question is a value put into the template, not part of it, so
        # {name} isn't treated as another placeholder
        question = "What does {name} do in an f-string?"

        messages = prompt.format_messages(question=question)

        self.assertEqual(messages[1].content, question)


class TestChain(unittest.TestCase):

    def test_it_goes_prompt_then_model_then_parser(self):
        self.assertEqual(len(chain.steps), 3)
        self.assertIs(chain.steps[0], prompt)
        self.assertIs(chain.steps[1], model)
        self.assertIsInstance(chain.steps[2], StrOutputParser)


class TestModel(unittest.TestCase):

    def test_it_uses_the_model_from_env(self):
        self.assertEqual(model.model_name, os.environ["MODEL"])

    def test_without_a_model_it_stops_with_a_message(self):
        result = subprocess.run(
            [sys.executable, "-c", "import langchain_agent.model"],
            env={**os.environ, "MODEL": ""},
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("Set MODEL", result.stderr)


class TestAsk(FakeServerTest):

    def test_it_sends_the_prompt_to_base_url_and_prints_the_text(self):
        server = self.start_server(text_reply(REPLY))

        result = run_program("langchain_agent.ask", "  What is an AI agent?  ", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(server.requests), 1)
        path, body = server.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(
            body["messages"],
            [
                {
                    "role": "system",
                    "content": "You are an AI agent engineering teacher.",
                },
                {"role": "user", "content": "What is an AI agent?"},
            ],
        )
        # The parser's text, not the AIMessage it came in
        self.assertEqual(result.stdout, f"Question: {REPLY}\n")

    def test_a_blank_question_sends_nothing(self):
        server = self.start_server(text_reply(REPLY))

        result = run_program("langchain_agent.ask", "   ", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(server.requests, [])

    def test_a_failing_server_is_tried_llm_max_attempts_times(self):
        server = self.start_server("fail")

        # Not 3, which is also what the client does without max_retries
        result = run_program("langchain_agent.ask", "Hi", server.url, LLM_MAX_ATTEMPTS="2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("InternalServerError", result.stderr)
        self.assertEqual(len(server.requests), 2)

    def test_a_server_that_stops_answering_times_out(self):
        # LangChain's default is no timeout, which would wait forever here
        server = self.start_server("hang")

        start = time.monotonic()
        result = run_program("langchain_agent.ask", "Hi", server.url, LLM_TIMEOUT="1")

        self.assertLess(time.monotonic() - start, 20)
        self.assertIn("APITimeoutError", result.stderr)
        self.assertEqual(len(server.requests), 1)


class TestLocalTools(unittest.TestCase):

    def test_each_tool_has_its_function_name_and_docstring(self):
        self.assertEqual(
            [tool.name for tool in LOCAL_TOOLS],
            ["current_time", "roll_dice", "generate_password"],
        )
        for tool in LOCAL_TOOLS:
            with self.subTest(tool=tool.name):
                self.assertTrue(tool.description)

    def test_the_password_length_is_in_the_schema(self):
        length = generate_password.tool_call_schema.model_json_schema()["properties"]["length"]

        self.assertEqual((length["minimum"], length["maximum"]), (8, 128))
        self.assertEqual(length["default"], 12)

    def test_they_run_when_invoked(self):
        self.assertRegex(current_time.invoke({}), r"^\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2} [AP]M$")
        self.assertIn(roll_dice.invoke({}), range(1, 7))
        self.assertEqual(len(generate_password.invoke({"length": 20})), 20)

    def test_a_length_outside_the_limits_is_refused_before_it_runs(self):
        # Just outside them. Without the limit, a huge length would make this
        # test itself run for minutes
        for length in [7, 129]:
            with self.subTest(length=length):
                with self.assertRaises(ValidationError):
                    generate_password.invoke({"length": length})


class TestMcpAdapter(unittest.TestCase):

    async def with_time_server(self, check):
        clients, tool_registry = await create_tool_registry([TIME_SERVER])
        try:
            return await check(tool_registry, to_langchain_tools(tool_registry))
        finally:
            await close_servers(clients)

    def test_each_server_tool_keeps_its_name_description_and_schema(self):
        async def check(tool_registry, tools):
            self.assertEqual([t.name for t in tools], list(tool_registry))
            for tool in tools:
                server_tool = tool_registry[tool.name]["tool"]
                self.assertEqual(tool.description, server_tool.description)
                self.assertEqual(tool.args, server_tool.input_schema["properties"])

        asyncio.run(self.with_time_server(check))

    def test_a_tool_runs_on_the_server(self):
        async def check(tool_registry, tools):
            password = next(t for t in tools if t.name == "generate_password")
            return await password.ainvoke({"length": 20})

        self.assertEqual(len(asyncio.run(self.with_time_server(check))), 20)

    def test_a_failing_tool_returns_the_error_instead_of_raising(self):
        async def check(tool_registry, tools):
            dice = next(t for t in tools if t.name == "roll_dice")
            # random.randint(1, 0) fails on the server
            return await dice.ainvoke({"sides": 0})

        self.assertIn("ToolError", asyncio.run(self.with_time_server(check)))


class TestAgent(FakeServerTest):

    def tool_results(self, server):
        """The tool results sent back to the model, in order."""

        return [
            message["content"]
            for message in server.chat_requests()[-1]["messages"]
            if message["role"] == "tool"
        ]

    def test_it_runs_the_local_tool_the_model_asks_for_and_sends_back_the_result(self):
        server = self.start_server(tool_reply("current_time", {}), text_reply("It's late."))

        result = run_program("langchain_agent.main", "What time is it?", server.url, "--local")

        self.assertEqual(result.returncode, 0, result.stderr)
        requests = server.chat_requests()
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            [tool["function"]["name"] for tool in requests[0]["tools"]],
            ["current_time", "roll_dice", "generate_password", "search_knowledge"],
        )
        # The notes weren't needed, so nothing was embedded
        self.assertEqual(server.embedding_requests(), [])
        [time_now] = self.tool_results(server)
        self.assertRegex(time_now, r"^\d{2}-\d{2}-\d{4} ")
        self.assertIn("Tool call: current_time({})", result.stdout)
        self.assertIn(f"Tool result: {time_now}", result.stdout)
        self.assertTrue(result.stdout.endswith("Agent: It's late.\n"))

    def test_it_uses_the_mcp_servers_tools_by_default(self):
        server = self.start_server(
            tool_reply("generate_password", {"length": 20}), text_reply("Done.")
        )

        result = run_program("langchain_agent.main", "A password, please", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        names = [tool["function"]["name"] for tool in server.chat_requests()[0]["tools"]]
        self.assertEqual(
            names,
            [
                "get_current_time",
                "roll_dice",
                "generate_password",
                "get_weather",
                "search_knowledge",
            ],
        )
        [password] = self.tool_results(server)
        self.assertEqual(len(password), 20)

    def test_it_searches_the_notes_when_the_model_asks(self):
        server = self.start_server(
            tool_reply("search_knowledge", {"question": "What is MySQL?"}),
            text_reply("A database."),
        )

        result = run_program("langchain_agent.main", "From my notes: MySQL?", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        [passages] = self.tool_results(server)
        mysql = (KNOWLEDGE_FOLDER / "mysql.txt").read_text(encoding="utf-8").strip()
        self.assertIn(mysql, passages)
        self.assertIn("Agent: A database.", result.stdout)

    def test_a_tool_error_goes_back_to_the_model(self):
        server = self.start_server(tool_reply("roll_dice", {"sides": 0}), text_reply("Sorry."))

        result = run_program("langchain_agent.main", "Roll", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        [error] = self.tool_results(server)
        self.assertIn("ToolError", error)
        self.assertIn("Agent: Sorry.", result.stdout)

    def test_bad_arguments_go_back_to_the_model(self):
        server = self.start_server(
            tool_reply("generate_password", {"length": 1000}), text_reply("Sorry.")
        )

        result = run_program("langchain_agent.main", "Password", server.url, "--local")

        self.assertEqual(result.returncode, 0, result.stderr)
        [error] = self.tool_results(server)
        self.assertIn("less than or equal to 128", error)

    def test_a_model_that_never_stops_asking_for_tools_is_stopped(self):
        server = self.start_server(tool_reply("current_time", {}))

        result = run_program("langchain_agent.main", "Loop", server.url, "--local")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(server.chat_requests()), MAX_MODEL_CALLS)

    def test_a_blank_question_starts_nothing(self):
        server = self.start_server(text_reply("Hi"))

        result = run_program("langchain_agent.main", " ", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(server.requests, [])
        self.assertNotIn("Tools:", result.stdout)


class TestRetriever(unittest.TestCase):

    def test_long_documents_are_split_into_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            sentence = "Agents call tools and read the results. "
            Path(folder, "long.txt").write_text(sentence * 30, encoding="utf-8")
            Path(folder, "ignored.md").write_text("Not a .txt file", encoding="utf-8")

            chunks = load_chunks(folder)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), CHUNK_SIZE)
            self.assertTrue(chunk.metadata["source"].endswith("long.txt"))

    def test_a_folder_without_text_files_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_chunks(folder)

    def test_it_prints_the_chunks_it_finds_not_an_answer(self):
        server = FakeServer()
        self.addCleanup(server.close)

        result = run_program("langchain_agent.retriever", "What is MySQL?", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("\n["), RETRIEVED_CHUNKS)
        self.assertIn("[mysql.txt]\nMySQL is a relational database", result.stdout)
        self.assertEqual(server.chat_requests(), [])

    def test_the_chunks_are_joined_with_blank_lines(self):
        documents = [Document("First."), Document("Second.")]

        self.assertEqual(join_chunks(documents), "First.\n\nSecond.")


class TestSearchKnowledge(unittest.TestCase):

    def test_the_retriever_is_built_once_on_first_use(self):
        retriever = mock.Mock()
        retriever.invoke.return_value = [Document("First."), Document("Second.")]
        build = mock.Mock(return_value=retriever)
        search = create_search_knowledge(build)

        build.assert_not_called()
        self.assertEqual(search.invoke({"question": "Q"}), "First.\n\nSecond.")
        search.invoke({"question": "Q"})
        build.assert_called_once_with()

    def test_an_error_is_returned_instead_of_raised(self):
        build = mock.Mock(side_effect=RuntimeError("model 'nomic-embed-text' not found"))

        result = create_search_knowledge(build).invoke({"question": "Q"})

        self.assertEqual(result, "RuntimeError: model 'nomic-embed-text' not found")


class TestMemoryDemo(FakeServerTest):

    def test_only_the_second_try_sends_the_conversation(self):
        server = self.start_server(text_reply("Hello, Nadia."))

        result = run_program("langchain_agent.memory_demo", "", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        sent = [request["messages"] for request in server.chat_requests()]
        introduction = {"role": "user", "content": INTRODUCTION}
        question = {"role": "user", "content": QUESTION}
        self.assertEqual(
            sent,
            [
                # Without history: each on its own
                [introduction],
                [question],
                # With history: the question comes after the conversation
                [introduction],
                [introduction, {"role": "assistant", "content": "Hello, Nadia."}, question],
            ],
        )


class TestRag(FakeServerTest):

    def test_it_answers_from_the_closest_chunks(self):
        server = self.start_server(text_reply("A database."))

        result = run_program("langchain_agent.rag", "What is MySQL?", server.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "Question: A database.\n")

        embeddings = [body for path, body in server.requests if path.endswith("/embeddings")]
        for body in embeddings:
            self.assertEqual(body["model"], EMBEDDING_MODEL)
            # Text, not OpenAI token numbers, which Ollama doesn't accept
            for text in body["input"]:
                self.assertIsInstance(text, str)

        [chat] = server.chat_requests()
        [message] = chat["messages"]
        sent = [
            chunk.metadata["source"]
            for chunk in load_chunks()
            if chunk.page_content in message["content"]
        ]
        self.assertEqual(len(sent), RETRIEVED_CHUNKS)
        self.assertIn(str(KNOWLEDGE_FOLDER / "mysql.txt"), sent)
        self.assertTrue(message["content"].endswith("Question:\nWhat is MySQL?"))
        self.assertIn(NOT_FOUND, message["content"])


if __name__ == "__main__":
    unittest.main()
