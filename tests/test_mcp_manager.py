import os
import socket
import time
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

from executor import execute_action
from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_client import connect, disconnect, execute_tool
from mcp_tools.mcp_manager import close_servers, create_tool_registry, run_tool


# These start the real MCP servers. No model is involved, so Ollama isn't needed.
class TestWithRealServers(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.clients, self.registry = await create_tool_registry(
            [TIME_SERVER, WEATHER_SERVER]
        )

    async def asyncTearDown(self):
        await close_servers(self.clients)

    async def test_registry_holds_the_tools_of_every_server(self):
        self.assertEqual(
            set(self.registry),
            {"get_current_time", "roll_dice", "generate_password", "get_weather"},
        )

    async def test_each_tool_is_mapped_to_its_own_server(self):
        time_client, weather_client = self.clients

        self.assertIs(self.registry["roll_dice"]["client"], time_client)
        self.assertIs(self.registry["get_weather"]["client"], weather_client)

    async def test_weather(self):
        for city, expected in [
            ("Delhi", "Sunny, 32°C"),
            (" london\n", "Partly cloudy, 15°C"),
            ("Lucknow", "Weather data not available"),
        ]:
            with self.subTest(city=city):
                result = await run_tool(self.registry, "get_weather", {"city": city})
                self.assertEqual(result, expected)

    async def test_weather_server_offers_the_city_list_as_a_resource(self):
        weather = self.clients[1]

        uris = [str(resource.uri) for resource in await weather.list_resources()]
        contents = await weather.read_resource("weather://cities")

        self.assertEqual(uris, ["weather://cities"])
        self.assertEqual(
            contents[0].text, "Available cities: Delhi, Paris, Sydney, London"
        )

    async def test_weather_server_offers_a_report_prompt(self):
        weather = self.clients[1]

        prompts = [prompt.name for prompt in await weather.list_prompts()]
        result = await weather.get_prompt("weather_report", {"city": "Delhi"})

        self.assertEqual(prompts, ["weather_report"])
        self.assertIn(
            "concise weather report for Delhi", result.messages[0].content.text
        )

    async def test_resources_and_prompts_are_not_registered_as_tools(self):
        self.assertNotIn("available_cities", self.registry)
        self.assertNotIn("weather_report", self.registry)

    async def test_unknown_tool_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown tool: send_email"):
            await run_tool(self.registry, "send_email")

    async def test_executor_passes_arguments_and_returns_text(self):
        # A one-sided die can only roll 1, which shows that sides arrived
        action = {"tool": "roll_dice", "arguments": {"sides": 1}}

        self.assertEqual(await execute_action(action, {}, self.registry), "1")

    async def test_executor_accepts_null_or_missing_arguments(self):
        for action in [
            {"tool": "generate_password", "arguments": None},
            {"tool": "generate_password"},
        ]:
            with self.subTest(action=action):
                observation = await execute_action(action, {}, self.registry)
                self.assertEqual(len(observation), 12)


class TestTimeZone(unittest.IsolatedAsyncioTestCase):

    async def test_the_time_server_uses_and_names_the_zone_in_tz(self):
        # Kathmandu is 5:45 ahead of UTC, which no default would give by chance
        with mock.patch.dict(os.environ, {"TZ": "Asia/Kathmandu"}):
            client = await connect(TIME_SERVER)

        try:
            result = await execute_tool(client, "get_current_time")
        finally:
            await disconnect(client)

        kathmandu = datetime.now(timezone(timedelta(hours=5, minutes=45)))
        shown = datetime.strptime(result, "%Y-%m-%d %H:%M:%S %z")
        self.assertLess(abs(kathmandu - shown), timedelta(seconds=30))


class TestRegistryFailures(unittest.IsolatedAsyncioTestCase):

    async def test_a_server_that_never_replies_times_out(self):
        # Accepts connections but never answers them
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen()
            url = f"http://127.0.0.1:{silent.getsockname()[1]}/mcp"

            started = time.monotonic()

            with mock.patch("mcp_tools.mcp_client.TIMEOUT_SECONDS", 1):
                with self.assertRaises(Exception):
                    await connect(url)

        self.assertLess(time.monotonic() - started, 10)

    async def test_duplicate_tool_name_is_rejected_and_servers_are_closed(self):
        with mock.patch(
            "mcp_tools.mcp_manager.disconnect", new_callable=mock.AsyncMock
        ) as disconnect, mock.patch(
            "mcp_tools.mcp_manager.connect",
            new_callable=mock.AsyncMock,
            side_effect=["first", "second"],
        ), mock.patch(
            "mcp_tools.mcp_manager.discover_tools",
            new_callable=mock.AsyncMock,
            # Both servers report the same tool name
            return_value=[SimpleNamespace(name="status")],
        ):
            with self.assertRaisesRegex(ValueError, "status"):
                await create_tool_registry(["a.py", "b.py"])

        self.assertEqual(
            [call.args[0] for call in disconnect.await_args_list], ["first", "second"]
        )

    async def test_servers_already_started_are_closed_if_a_later_one_fails(self):
        with mock.patch(
            "mcp_tools.mcp_manager.disconnect", new_callable=mock.AsyncMock
        ) as disconnect, mock.patch(
            "mcp_tools.mcp_manager.connect",
            new_callable=mock.AsyncMock,
            side_effect=["first", RuntimeError("server did not start")],
        ), mock.patch(
            "mcp_tools.mcp_manager.discover_tools",
            new_callable=mock.AsyncMock,
            return_value=[],
        ):
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                await create_tool_registry(["a.py", "b.py"])

        disconnect.assert_awaited_once_with("first")


if __name__ == "__main__":
    unittest.main()
