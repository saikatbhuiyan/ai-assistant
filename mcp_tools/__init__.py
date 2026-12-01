from pathlib import Path

# Server paths are found next to this file, so they work from any folder
TIME_SERVER = Path(__file__).parent / "time_server" / "server.py"
WEATHER_SERVER = Path(__file__).parent / "weather_server" / "server.py"
