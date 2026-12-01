import argparse

from fastmcp import FastMCP

# Only reachable from this computer. There's no authentication or HTTPS yet,
# so don't change this to an address other computers can reach
HTTP_HOST = "127.0.0.1"
HTTP_PORT = 8000

mcp = FastMCP("Weather MCP Server")

# Made-up sample data: this step is about MCP with several servers,
# not about building a weather API
WEATHER_DATA = {
    "Delhi": "Sunny, 32°C",
    "Paris": "Cloudy, 9°C",
    "Sydney": "Rainy, 18°C",
    "London": "Partly cloudy, 15°C",
}


@mcp.resource("weather://cities")
def available_cities() -> str:
    """
    The cities there is weather data for.
    """
    # Built from the data, so the list can't disagree with get_weather
    return "Available cities: " + ", ".join(WEATHER_DATA)


@mcp.prompt()
def weather_report(city: str) -> str:
    """
    Instructions for writing a short weather report.
    """
    # Only the instruction: it doesn't look up any weather
    return (
        f"Create a concise weather report for {city}. "
        "Include the current weather, the temperature, and a short recommendation."
    )


@mcp.tool("get_weather")
def get_weather(city: str) -> str:
    """
    Returns weather information for a city.
    """
    # The planner is an LLM, so it may send "delhi" or " Delhi "
    return WEATHER_DATA.get(city.strip().title(), "Weather data not available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--http", action="store_true", help="serve over HTTP instead of stdio"
    )

    if parser.parse_args().http:
        mcp.run(transport="http", host=HTTP_HOST, port=HTTP_PORT)
    else:
        # Never print() here: stdout carries the MCP messages
        mcp.run(show_banner=False, log_level="WARNING")
