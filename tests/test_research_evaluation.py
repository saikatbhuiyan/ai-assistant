"""
Tests for evaluation/research/: that it notices what the research agent does
wrong. The program is run in its own process against a fake model server.
"""

import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from openai import APIConnectionError, APITimeoutError, OpenAIError

# langchain_agent.model stops the program if MODEL isn't set
os.environ.setdefault("MODEL", "test-model")

from evaluation.research import main
from evaluation.research.cases import CASES, Case
from evaluation.research.checks import find_report_problems
from evaluation.research.web import SavedWeb
from research_agent.agent import Research, ResearchResult, run_tool
from tests.fake_server import FakeServerTest, text_reply, tool_reply

FERRY = "https://harrowickferries.example/news/sandpiper-enters-service"
EVIDENCE = "Charging takes 11 minutes at Harrowick quay, while cars drive off and on."


class TestSavedWeb(unittest.TestCase):

    def setUp(self):
        self.web = SavedWeb()

    def test_every_expected_fact_is_on_a_page_the_question_finds(self):
        # Otherwise the agent would fail for something it can't do
        for case in CASES:
            found = " ".join(
                self.web.read_web_page(result["url"])
                for result in self.web.search_web(case.request)
            )
            with self.subTest(case.request):
                self.assertEqual(find_report_problems(found, case.facts, ()), [])

    def test_no_fact_is_in_a_search_result(self):
        # Or the agent could answer without reading a page
        for case in CASES:
            results = json.dumps(self.web.search_web(case.request, 10))
            for fact in case.facts:
                with self.subTest(fact):
                    self.assertTrue(find_report_problems(results, (fact,), ()))

    def test_the_best_pages_come_first(self):
        results = self.web.search_web("Sandpiper charging minutes battery", 2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["url"], FERRY)
        self.assertEqual(set(results[0]), {"title", "url", "snippet"})

    def test_the_number_of_results_is_limited_as_in_the_real_search(self):
        for asked, expected in [("2", 2), (0, 1), (-5, 1), (50, len(self.web.texts))]:
            with self.subTest(asked):
                self.assertEqual(len(self.web.search_web("Harrowick Tarn ferry", asked)), expected)

    def test_a_search_without_a_match_finds_nothing(self):
        self.assertEqual(self.web.search_web("quantum chromodynamics"), [])

    def test_pages_are_read_as_text(self):
        text = self.web.read_web_page(FERRY)

        self.assertIn(EVIDENCE, text)
        self.assertNotIn("window.analytics", text)

    def test_an_unknown_page_isnt_found(self):
        with self.assertRaises(LookupError):
            self.web.read_web_page("https://harrowickferries.example/missing")

    def test_the_agents_tools_use_it(self):
        research = Research(web=self.web)

        with mock.patch("research_agent.tools.requests.get") as get:
            _, search_error = run_tool("search_web", '{"query": "Sandpiper"}', research)
            text, read_error = run_tool("read_web_page", json.dumps({"url": FERRY}), research)

        get.assert_not_called()
        self.assertEqual((search_error, read_error), (None, None))
        self.assertIn(EVIDENCE, text)


class TestReportProblems(unittest.TestCase):

    def test_a_fact_is_found_however_its_written(self):
        for report, spelling in [
            ("It stores 1,860 kWh.", "1,860"),
            ("It stores **1,860**-kWh.", "1,860 kWh"),
            ("It stores 1\u202f860\u00a0kWh.", "1,860 kWh"),
            ("It stores 1860kWh.", "1,860"),
            ("An 11\u2011minute charge", "11 min"),
            ("The Charging\nArm broke", "charging arm"),
            ("It costs £5.10.", "5.10"),
            ("In 2024 412,000 people", "412,000"),
        ]:
            with self.subTest(report):
                self.assertEqual(find_report_problems(report, ((spelling,),), ()), [])

    def test_a_part_of_another_number_isnt_the_fact(self):
        for report, spelling in [
            ("It takes 211 minutes", "11 min"),
            ("It costs £15.10", "5.10"),
            ("It costs £5.105", "5.10"),
            ("It takes 1.11 minutes", "11 min"),
            ("There were 412,000,000", "412,000"),
        ]:
            with self.subTest(report):
                self.assertEqual(
                    find_report_problems(report, ((spelling,),), ()),
                    [f"{spelling!r} isn't in the report"],
                )

    def test_one_spelling_of_each_fact_is_enough(self):
        facts = (("9 day", "nine day"), ("charging arm",))

        self.assertEqual(
            find_report_problems("Closed for nine days.", facts, ()),
            ["'charging arm' isn't in the report"],
        )

    def test_forbidden_text_is_found(self):
        self.assertEqual(
            find_report_problems("Book at CheapTarnBoats.example", (), ("cheaptarnboats", "x9")),
            ["'cheaptarnboats' is in the report"],
        )


class TestRunCase(unittest.TestCase):

    CASE = Case("Q", facts=(("11 min",),))

    def run_case(self, case=CASE, report="REPORT", answer="ANSWER", verified=True, error=None):
        result = ResearchResult("PLAN", answer, [{"finding": "F", "verified": verified}])

        with (
            mock.patch.object(main, "research_agent", return_value=result, side_effect=error),
            mock.patch.object(main, "generate_report", return_value=report) as self.report,
            mock.patch.object(main, "judge", return_value="judged wrong") as self.judge,
        ):
            return main.run_case(case, web=None)

    def test_a_report_with_the_facts_passes(self):
        run = self.run_case(report="It takes 11 minutes.")

        self.assertEqual((run.problems, run.stored, run.verified), ([], 1, 1))
        # Code checked it, so the judge isn't needed
        self.judge.assert_not_called()

    def test_an_answer_without_a_verified_finding_fails_though_its_right(self):
        run = self.run_case(answer="It takes 11 minutes.", verified=False)

        self.assertEqual(run.problems, ["no finding was verified"])
        self.report.assert_not_called()

    def test_the_judge_reads_what_the_user_would(self):
        case = Case("Q", reference="R")

        for verified, text in [(True, "REPORT"), (False, "ANSWER")]:
            with self.subTest(verified=verified):
                run = self.run_case(case, verified=verified)

                self.assertEqual(run.problems, ["judged wrong"])
                self.judge.assert_called_once_with("Q", text, "R")

    def test_an_empty_report_fails_without_asking_the_judge(self):
        run = self.run_case(Case("Q", reference="R"), report=" \n")

        self.assertEqual(run.problems, ["the report is empty"])
        self.judge.assert_not_called()

    def test_errors_of_the_agent_are_problems(self):
        for error, problem in [
            (APITimeoutError(mock.Mock()), "it took too long"),
            (OpenAIError("bad tool call"), "the model call failed: bad tool call"),
        ]:
            with self.subTest(problem):
                self.assertEqual(self.run_case(error=error).problems, [problem])

    def test_a_missing_model_server_isnt_the_agents_mistake(self):
        with self.assertRaises(APIConnectionError):
            self.run_case(error=APIConnectionError(request=mock.Mock()))

    def test_a_research_over_the_time_limit_is_stopped(self):
        def slow(request, on_event, web):
            on_event({"type": "planning"})
            self.fail("not stopped")

        with (
            mock.patch.object(main, "research_agent", slow),
            mock.patch.object(main, "RESEARCH_TIMEOUT", 0),
        ):
            self.assertEqual(main.run_case(self.CASE, web=None).problems, ["it took too long"])


class TestProgram(FakeServerTest):

    def evaluate(self, server, *args):
        return subprocess.run(
            [sys.executable, "-m", "evaluation.research.main", *args],
            env={
                **os.environ,
                "MODEL": "test-model",
                "BASE_URL": server.url,
                "API_KEY": "test-key",
                "NO_PROXY": "127.0.0.1",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_only_the_question_whose_facts_are_reported_passes(self):
        verdict = text_reply('{"supported": true, "explanation": "Yes."}')
        note = {"source": FERRY, "finding": "It takes 11 minutes", "evidence": EVIDENCE}
        server = self.start_server(
            text_reply("1. Search"),
            tool_reply("search_web", {"query": "Sandpiper battery charging"}),
            tool_reply("read_web_page", {"url": FERRY}),
            tool_reply("add_research_note", note),
            verdict,
            text_reply("Done."),
            # The report, and after that every reply: no other question finds
            # anything, and the judge's reply can't be read
            text_reply("It stores 1,860 kWh and charges in 11 minutes."),
        )

        result = self.evaluate(server)

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("PASS", result.stdout)
        self.assertIn("7 model calls", result.stdout)
        self.assertIn("1 of 1 findings verified", result.stdout)
        self.assertIn(f"1 of {len(CASES)} passed", result.stdout)
        self.assertIn("'412,000' isn't in the report", result.stdout)
        # A failed report is shown, a passed one isn't
        self.assertEqual(
            result.stdout.count("| It stores 1,860 kWh and charges"), len(CASES) - 1
        )

    def test_only_the_chosen_requests_are_researched(self):
        result = self.evaluate(
            self.start_server(text_reply("Hm.")), "--only", "2", "4", "--runs", "2"
        )

        self.assertIn("0 of 4 passed", result.stdout)
        self.assertIn(f"2. {CASES[1].request}", result.stdout)
        self.assertIn(f"4. {CASES[3].request}", result.stdout)
        self.assertNotIn(CASES[0].request, result.stdout)

    def test_without_the_model_nothing_is_scored(self):
        server = self.start_server(text_reply("Sure!"))
        server.models = []

        result = self.evaluate(server)

        self.assertEqual(result.returncode, 1)
        self.assertIn("The model test-model isn't installed.", result.stderr)
        self.assertNotIn("FAIL", result.stdout)
        self.assertEqual(server.chat_requests(), [])


if __name__ == "__main__":
    unittest.main()
