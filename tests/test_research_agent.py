"""Tests for research_agent/. No network or model: HTTP and the model are faked."""

import contextlib
import io
import json
import socket
import threading
import unittest
from datetime import date
from unittest import mock

import requests
from openai.types.chat import ChatCompletionMessage

from research_agent import agent, llm, main, tools
from research_agent.agent import MAX_STEPS, Research, research_agent, run_tool
from research_agent.notes import (
    MIN_EVIDENCE_CHARACTERS,
    add_research_note,
    get_research_notes,
    normalize,
)
from research_agent.planner import create_research_plan
from research_agent.report import SECTIONS, generate_report
from research_agent.tools import (
    MAX_PAGE_CHARACTERS,
    check_public,
    read_web_page,
    real_url,
    search_web,
)

PUBLIC_IP = "93.184.215.14"


def result_block(title, url, snippet, ad=False):
    """One search result as DuckDuckGo's HTML page has it."""

    href = "//duckduckgo.com/l/?uddg=" + requests.utils.quote(url, safe="") + "&rut=x"
    classes = "result results_links web-result" + (" result--ad" if ad else "")
    return (
        f'<div class="{classes}"><h2><a class="result__a" href="{href}">{title}</a>'
        f'</h2><a class="result__snippet">{snippet}</a></div>'
    )


SEARCH_PAGE = "<html><body>" + "".join(
    [
        result_block("Sponsored", "https://ads.example/buy", "Buy now", ad=True),
        result_block("First", "https://one.example/a?x=1&y=2", "About <b>agents</b>"),
        result_block("Second", "https://two.example/b", "More"),
        result_block("Third", "https://three.example/c", "Even more"),
    ]
) + "</body></html>"


def fake_response(text="", status=200, content_type="text/html", location=None):
    response = mock.Mock()
    response.text = text
    response.status_code = status
    response.headers = {"Content-Type": content_type}
    if location:
        response.headers["Location"] = location
    response.is_redirect = location is not None
    response.encoding = "utf-8"
    response.iter_content.return_value = [text.encode()]
    response.raise_for_status.side_effect = (
        requests.HTTPError(str(status)) if status >= 400 else None
    )
    return response


def resolving_to(*ips):
    """A fake socket.getaddrinfo that gives every host these addresses."""

    def getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    return mock.patch("research_agent.tools.socket.getaddrinfo", getaddrinfo)


class TestSearchWeb(unittest.TestCase):

    def search(self, page=SEARCH_PAGE, status=200, **kwargs):
        with mock.patch(
            "research_agent.tools.requests.get",
            return_value=fake_response(page, status),
        ) as get:
            return search_web("AI agents", **kwargs), get

    def test_returns_real_urls_without_ads(self):
        results, get = self.search()

        self.assertEqual(
            results,
            [
                {"title": "First", "url": "https://one.example/a?x=1&y=2",
                 "snippet": "About agents"},
                {"title": "Second", "url": "https://two.example/b", "snippet": "More"},
                {"title": "Third", "url": "https://three.example/c",
                 "snippet": "Even more"},
            ],
        )
        self.assertEqual(get.call_args.kwargs["params"], {"q": "AI agents"})

    def test_the_number_of_results_is_kept_between_1_and_10(self):
        for asked, expected in [(2, 2), ("2", 2), (0, 1), (-5, 1), (50, 3)]:
            with self.subTest(asked=asked):
                results, _ = self.search(max_results=asked)
                self.assertEqual(len(results), expected)

    def test_a_challenge_page_is_an_error_not_no_results(self):
        page = "<p>Unfortunately, bots use DuckDuckGo too.</p>"

        for status in [200, 202]:
            with self.subTest(status=status):
                with self.assertRaisesRegex(RuntimeError, "confirm a person"):
                    self.search(page, status)

    def test_a_failed_search_raises(self):
        with self.assertRaises(requests.HTTPError):
            self.search("", 500)


class TestRealUrl(unittest.TestCase):

    def test_decodes_duckduckgos_redirect(self):
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fp%3Fq%3D1&rut=9"
        self.assertEqual(real_url(href), "https://a.example/p?q=1")

    def test_adds_https_to_a_link_without_a_scheme(self):
        self.assertEqual(real_url("//b.example/page"), "https://b.example/page")


class TestCheckPublic(unittest.TestCase):

    def test_public_addresses_are_allowed(self):
        with resolving_to(PUBLIC_IP):
            check_public("https://example.com/page")

    def test_private_addresses_are_refused(self):
        for ip in [
            "127.0.0.1",  # this computer
            "10.0.0.5",
            "192.168.1.1",  # the home or office network
            "169.254.169.254",  # a cloud server's settings
            "100.64.0.1",  # Tailscale, some internet providers: not private either
            "0.0.0.0",
            "::1",
            "::ffff:127.0.0.1",  # 127.0.0.1 written as IPv6
        ]:
            with self.subTest(ip=ip):
                with resolving_to(ip):
                    with self.assertRaises(PermissionError):
                        check_public("http://some.host/")

    def test_one_private_address_among_public_ones_is_refused(self):
        with resolving_to(PUBLIC_IP, "127.0.0.1"):
            with self.assertRaises(PermissionError):
                check_public("http://some.host/")

    def test_only_http_and_https_are_allowed(self):
        for url in [
            "file:///etc/passwd",
            "ftp://example.com/",
            "example.com",
            "http://",
        ]:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    check_public(url)


class TestReadWebPage(unittest.TestCase):

    def read(self, *responses, ips=(PUBLIC_IP,)):
        with (
            resolving_to(*ips),
            mock.patch(
                "research_agent.tools.requests.get", side_effect=list(responses)
            ) as get,
        ):
            return read_web_page("https://example.com/page"), get

    def test_returns_the_text_without_code_or_styling(self):
        page = (
            "<html><head><style>p {color: red}</style><script>alert(1)</script>"
            "</head><body><h1>Agents</h1><p>They use tools.</p>"
            "<noscript>Enable JavaScript</noscript></body></html>"
        )

        text, _ = self.read(fake_response(page))

        self.assertEqual(text, "Agents\nThey use tools.")

    def test_a_long_page_is_cut_to_the_limit(self):
        text, _ = self.read(fake_response("<p>" + "x" * 50_000 + "</p>"))

        self.assertEqual(len(text), MAX_PAGE_CHARACTERS)

    def test_a_file_that_isnt_a_web_page_is_refused(self):
        with self.assertRaisesRegex(ValueError, "application/pdf"):
            self.read(fake_response("%PDF", content_type="application/pdf"))

    def test_redirects_are_followed_to_public_pages(self):
        text, get = self.read(
            fake_response(status=301, location="/moved"),
            fake_response("<p>Here</p>"),
        )

        self.assertEqual(text, "Here")
        self.assertEqual(get.call_args.args[0], "https://example.com/moved")
        # requests mustn't follow them itself, unchecked
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_a_redirect_to_a_private_address_is_refused(self):
        def getaddrinfo(host, port, *args, **kwargs):
            ip = "127.0.0.1" if host == "localhost" else PUBLIC_IP
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

        with (
            mock.patch("research_agent.tools.socket.getaddrinfo", getaddrinfo),
            mock.patch(
                "research_agent.tools.requests.get",
                return_value=fake_response(
                    status=302, location="http://localhost:11434/api/tags"
                ),
            ) as get,
        ):
            with self.assertRaises(PermissionError):
                read_web_page("https://example.com/page")

        get.assert_called_once()

    def test_endless_redirects_stop(self):
        with self.assertRaises(requests.TooManyRedirects):
            self.read(*[fake_response(status=302, location="/again")] * 10)

    def test_the_download_stops_at_the_byte_limit(self):
        response = fake_response()
        response.iter_content.return_value = iter([b"<p>" + b"a" * 65_536] * 1000)

        with mock.patch.object(tools, "MAX_DOWNLOAD_BYTES", 200_000):
            text, _ = self.read(response)

        # 4 chunks of 65,539 bytes reach 200,000, so the rest isn't read
        self.assertEqual(len(list(response.iter_content.return_value)), 996)
        self.assertEqual(len(text), MAX_PAGE_CHARACTERS)


def reply(content=None, calls=()):
    """A model reply, with tool calls given as (id, name, arguments)."""

    return ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
                for call_id, name, arguments in calls
            ]
            or None,
        }
    )


def judge(supported, explanation="Because."):
    """The verifier model's reply."""

    return reply(json.dumps({"supported": supported, "explanation": explanation}))


SEARCH_RESULTS = [{"title": "T", "url": "https://found.example/p", "snippet": "S"}]
FOUND_URL = '{"url": "https://found.example/p"}'
GIVEN_URL = '{"url": "https://given.example/x"}'
PAGE = (
    "Agents help teams. In a 2026 survey, 70% of developers said agents saved "
    "them time on routine tasks.\nOther text."
)
EVIDENCE = "70% of developers said agents saved them time on routine tasks"


class FakeTools(unittest.TestCase):
    """Replaces the web tools with fakes that check their arguments."""

    def setUp(self):
        self.search = self.enterContext(
            mock.patch.object(
                tools, "search_web", autospec=True, return_value=SEARCH_RESULTS
            )
        )
        self.read = self.enterContext(
            mock.patch.object(tools, "read_web_page", autospec=True, return_value=PAGE)
        )


class TestRunTool(FakeTools):

    def test_a_search_returns_json_and_records_its_urls(self):
        research = Research()

        result, error = run_tool("search_web", '{"query": "agents"}', research)

        self.assertEqual(json.loads(result), SEARCH_RESULTS)
        self.assertIsNone(error)
        self.search.assert_called_once_with("agents", 5)
        self.assertEqual(research.sources, {"https://found.example/p"})

    def test_only_pages_from_search_results_are_read(self):
        research = Research(sources={"https://found.example/p"})

        made_up = '{"url": "https://made-up.example/"}'
        result, error = run_tool("read_web_page", made_up, research)

        self.read.assert_not_called()
        self.assertTrue(result.startswith("Error: "))
        self.assertIn("wasn't in any search result", error or "")
        self.assertIn("https://found.example/p", result)

        self.assertEqual(run_tool("read_web_page", FOUND_URL, research), (PAGE, None))
        # Kept, to check evidence against
        self.assertEqual(research.pages, {"https://found.example/p": PAGE})

    def test_reading_before_any_search_says_to_search(self):
        result, _ = run_tool("read_web_page", '{"url": "https://x.example/"}', Research())

        self.assertIn("Use search_web first", result)

    def test_failures_are_returned_to_the_model(self):
        self.search.side_effect = [requests.ConnectionError("offline"), KeyError()]

        # The order matters: only the last two calls reach the fake search
        for name, arguments, expected in [
            ("send_email", "{}", "unknown tool 'send_email'"),
            ("search_web", "not json", "Error: JSONDecodeError"),
            ("search_web", '["agents"]', "must be a JSON object"),
            ("search_web", '{"q": "agents"}', "Error: TypeError"),
            ("search_web", '{"query": "agents"}', "ConnectionError: offline"),
            ("search_web", '{"query": "agents"}', "Error: KeyError"),
        ]:
            with self.subTest(name=name, arguments=arguments):
                result, error = run_tool(name, arguments, Research())
                self.assertIn(expected, result)
                self.assertTrue(error)


class TestResearchNotes(unittest.TestCase):

    def setUp(self):
        self.research = Research(pages={"https://found.example/p": PAGE})

    def add(self, evidence=EVIDENCE, source="https://found.example/p", verdict=True):
        with mock.patch("research_agent.notes.ask", return_value=judge(verdict)) as ask:
            result = add_research_note(
                self.research, source, "Agents save developers time", evidence
            )
        return result, ask

    def test_a_supported_quote_from_a_read_page_is_verified(self):
        result, ask = self.add()

        self.assertEqual(
            result, {"status": "stored", "verified": True, "explanation": "Because."}
        )
        self.assertTrue(self.research.notes[0]["verified"])
        # The verifier sees the note and must reply in JSON
        prompt = ask.call_args.args[0][1]["content"]
        self.assertIn(EVIDENCE, prompt)
        self.assertIn("Agents save developers time", prompt)
        self.assertEqual(
            ask.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    def test_the_model_can_reject_a_finding_its_evidence_doesnt_support(self):
        result, _ = self.add(verdict=False)

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "stored")

    def test_evidence_that_isnt_in_the_page_isnt_verified_or_judged(self):
        # The explanation tells the model what to do differently
        for name, evidence, source, why in [
            ("made up", "90% of developers said agents replaced them", None,
             "isn't in the page"),
            ("too short", "70% of developers", None, "too short"),
            ("page not read", EVIDENCE, "https://never-read.example/", "wasn't read"),
        ]:
            with self.subTest(case=name):
                result, ask = self.add(
                    evidence, source or "https://found.example/p", verdict=True
                )

                self.assertFalse(result["verified"])
                self.assertIn(why, result["explanation"])
                ask.assert_not_called()

    def test_small_copying_differences_still_match(self):
        copied = (
            "70% of developers  said agents\nsaved them time on "
            "Routine tasks."
        )

        result, _ = self.add(copied)

        self.assertTrue(result["verified"])

    def test_an_unusable_verifier_reply_verifies_nothing(self):
        for content in ["", "yes", '{"supported": "true"}', '{"explanation": "x"}']:
            with self.subTest(content=content):
                with mock.patch(
                    "research_agent.notes.ask", return_value=reply(content)
                ):
                    result = add_research_note(
                        self.research, "https://found.example/p", "F", EVIDENCE
                    )

                self.assertFalse(result["verified"])

    def test_the_notes_returned_are_copies(self):
        self.add()

        get_research_notes(self.research)[0]["verified"] = False

        self.assertTrue(self.research.notes[0]["verified"])

    def test_normalize(self):
        self.assertEqual(normalize("  “Hello”\n  World…  "), "hello\" world")
        self.assertGreater(MIN_EVIDENCE_CHARACTERS, len("70% of developers"))


class TestPlannerAndReport(unittest.TestCase):

    def test_the_plan_is_the_models_steps(self):
        with mock.patch(
            "research_agent.planner.ask", return_value=reply("1. Search\n2. Read\n")
        ) as ask:
            plan = create_research_plan("Research agents")

        self.assertEqual(plan, "1. Search\n2. Read")
        self.assertEqual(ask.call_args.args[0][1]["content"], "Research agents")

    def test_the_report_uses_the_verified_findings_and_asks_for_each_section(self):
        note = {"source": "https://a.example", "finding": "F1", "evidence": "E1"}

        with mock.patch(
            "research_agent.report.ask", return_value=reply("REPORT")
        ) as ask:
            report = generate_report("Research agents", [note])

        self.assertEqual(report, "REPORT")
        prompt = ask.call_args.args[0][1]["content"]
        for text in ["Research agents", "https://a.example", "F1", "E1", *SECTIONS]:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

    def test_without_verified_findings_no_report_is_written(self):
        with mock.patch("research_agent.report.ask") as ask:
            report = generate_report("Research agents", [])

        ask.assert_not_called()
        self.assertIn("No findings could be verified", report)


class TestResearchAgent(FakeTools):

    def setUp(self):
        super().setUp()
        self.enterContext(
            mock.patch.object(agent, "create_research_plan", return_value="1. Look")
        )
        self.enterContext(
            mock.patch("research_agent.notes.ask", return_value=judge(True))
        )

    def run_with(self, *replies, request="Research agents", **options):
        with mock.patch.object(agent, "ask", side_effect=list(replies)) as ask:
            return research_agent(request, **options), ask

    def test_answers_without_tools_when_none_are_called(self):
        result, ask = self.run_with(reply("Done."))

        self.assertEqual(
            (result.plan, result.answer, result.notes), ("1. Look", "Done.", [])
        )
        self.assertEqual(ask.call_args.kwargs["tools"], agent.TOOLS)
        self.search.assert_not_called()

    def test_the_model_gets_the_plan_and_todays_date(self):
        _, ask = self.run_with(reply("Done."))

        system, user = ask.call_args.args[0][:2]
        self.assertIn(f"Today is {date.today()}.", system["content"])
        self.assertIn("Research request:\nResearch agents", user["content"])
        self.assertIn("Research plan:\n1. Look", user["content"])

    def test_searches_reads_notes_then_answers(self):
        note = json.dumps(
            {"source": "https://found.example/p", "finding": "F", "evidence": EVIDENCE}
        )

        result, ask = self.run_with(
            reply(calls=[("c1", "search_web", '{"query": "agents"}')]),
            reply(calls=[("c2", "read_web_page", FOUND_URL)]),
            reply(calls=[("c3", "add_research_note", note)]),
            reply("Agents save time. https://found.example/p"),
        )

        self.assertEqual(result.answer, "Agents save time. https://found.example/p")
        self.assertEqual(len(result.verified_notes), 1)

        messages = ask.call_args.args[0]
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user"] + ["assistant", "tool"] * 3 + ["assistant"],
        )
        self.assertEqual(messages[3]["tool_call_id"], "c1")
        self.assertEqual(messages[5]["content"], PAGE)
        self.assertTrue(json.loads(messages[7]["content"])["verified"])
        # The model's tool calls are sent back with its reply
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "c1")

    def test_every_tool_call_in_one_reply_runs(self):
        _, ask = self.run_with(
            reply(calls=[("c1", "search_web", '{"query": "a"}'),
                         ("c2", "search_web", '{"query": "b"}')]),
            reply("Done."),
        )

        self.assertEqual(self.search.call_count, 2)
        messages = ask.call_args.args[0]
        tool_ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        self.assertEqual(tool_ids, ["c1", "c2"])

    def test_a_url_in_the_request_can_be_read_without_searching(self):
        # The comma after it isn't part of the URL
        self.run_with(
            reply(calls=[("c1", "read_web_page", GIVEN_URL)]),
            reply("Done."),
            request="Summarize https://given.example/x, please.",
        )

        self.read.assert_called_once_with("https://given.example/x")

    def test_each_run_starts_with_no_notes_or_pages(self):
        note = json.dumps(
            {"source": "https://found.example/p", "finding": "F", "evidence": EVIDENCE}
        )
        first, _ = self.run_with(
            reply(calls=[("c1", "search_web", '{"query": "a"}')]),
            reply(calls=[("c2", "read_web_page", FOUND_URL)]),
            reply(calls=[("c3", "add_research_note", note)]),
            reply("Done."),
        )

        # The same note in a new run: its page hasn't been read in this one
        second, _ = self.run_with(
            reply(calls=[("c1", "add_research_note", note)]), reply("Done.")
        )

        self.assertEqual(len(first.verified_notes), 1)
        self.assertEqual(len(second.notes), 1)
        self.assertEqual(second.verified_notes, [])

    def test_each_thing_it_does_is_reported_when_it_happens(self):
        self.read.side_effect = [requests.ConnectionError("offline"), PAGE]
        note = json.dumps(
            {"source": "https://found.example/p", "finding": "F", "evidence": EVIDENCE}
        )
        events = []

        self.run_with(
            reply(calls=[("c1", "search_web", '{"query": "agents"}')]),
            reply(calls=[("c2", "read_web_page", FOUND_URL)]),
            reply(calls=[("c3", "read_web_page", FOUND_URL),
                         ("c4", "add_research_note", note)]),
            reply("Done."),
            on_event=events.append,
        )

        def step(number):
            return {"type": "step", "step": number, "max_steps": MAX_STEPS}

        def tool(name, arguments, error=None):
            return [
                {"type": "tool", "name": name, "arguments": arguments},
                {"type": "tool_done", "name": name, "error": error},
            ]

        self.assertEqual(
            events,
            [
                {"type": "planning"},
                {"type": "plan", "plan": "1. Look"},
                step(1),
                *tool("search_web", '{"query": "agents"}'),
                step(2),
                *tool("read_web_page", FOUND_URL, "offline"),
                step(3),
                *tool("read_web_page", FOUND_URL),
                *tool("add_research_note", note),
                {
                    "type": "note",
                    "note": {
                        "source": "https://found.example/p",
                        "finding": "F",
                        "evidence": EVIDENCE,
                        "verified": True,
                        "explanation": "Because.",
                    },
                },
                step(4),
            ],
        )

    def test_an_error_from_the_listener_ends_the_research(self):
        def stop_at_the_first_tool(event):
            if event["type"] == "tool":
                raise KeyError("stop")

        with self.assertRaises(KeyError):
            self.run_with(
                reply(calls=[("c1", "search_web", '{"query": "agents"}')]),
                on_event=stop_at_the_first_tool,
            )

        self.search.assert_not_called()

    def test_the_step_limit_ends_with_an_answer_from_what_it_found(self):
        search_again = reply(calls=[("c", "search_web", '{"query": "more"}')])

        events = []

        result, ask = self.run_with(
            *[search_again] * MAX_STEPS, reply("Partial."), on_event=events.append
        )
        self.assertEqual(events[-1], {"type": "step_limit", "max_steps": MAX_STEPS})

        self.assertEqual(ask.call_count, MAX_STEPS + 1)
        self.assertEqual(self.search.call_count, MAX_STEPS)
        # The last request offers no tools, so the model has to answer
        self.assertNotIn("tools", ask.call_args.kwargs)
        self.assertTrue(
            result.answer.startswith(f"I stopped searching after {MAX_STEPS} steps")
        )
        self.assertTrue(result.answer.endswith("Partial."))


class TestUsage(unittest.TestCase):

    def ask(self, prompt_tokens=None, completion_tokens=None):
        """One ask(), with a reply that reports these tokens, or none."""

        usage = prompt_tokens and mock.Mock(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        response = mock.MagicMock(usage=usage)

        with mock.patch.object(
            llm.client.chat.completions, "create", return_value=response
        ):
            llm.ask([])

    def test_calls_and_tokens_are_added_up(self):
        with llm.measure_usage() as usage:
            self.ask(100, 10)
            self.ask(300, 20)
            self.ask(200, 5)

        self.assertEqual(usage, llm.Usage(3, 600, 35, largest_prompt=300))

    def test_a_server_that_doesnt_report_tokens_still_counts_calls(self):
        with llm.measure_usage() as usage:
            self.ask()

        self.assertEqual(usage, llm.Usage(calls=1))

    def test_only_calls_inside_the_block_count(self):
        self.ask(100, 10)
        with llm.measure_usage() as usage:
            pass
        self.ask(100, 10)

        self.assertEqual(usage, llm.Usage())

    def test_another_threads_calls_dont_count(self):
        with llm.measure_usage() as usage:
            thread = threading.Thread(target=self.ask, args=(100, 10))
            thread.start()
            thread.join()

        self.assertEqual(usage, llm.Usage())


class TestMain(unittest.TestCase):

    def test_the_terminal_shows_the_plan_each_step_and_each_tool(self):
        def research(request, on_event):
            for event in [
                {"type": "planning"},
                {"type": "plan", "plan": "1. Look"},
                {"type": "step", "step": 1, "max_steps": 12},
                {"type": "tool", "name": "search_web", "arguments": '{"query": "a"}'},
                {"type": "tool_done", "name": "search_web", "error": None},
            ]:
                on_event(event)
            return agent.ResearchResult("1. Look", "Done.", [])

        with (
            mock.patch.dict("os.environ", MODEL="test-model"),
            mock.patch("builtins.input", return_value="Research agents"),
            mock.patch.object(main, "research_agent", research),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main.main()

        self.assertTrue(
            output.getvalue().startswith(
                "Research plan:\n1. Look\n\nAgent step 1\n"
                'Calling tool: search_web {"query": "a"}\n\n====='
            ),
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
