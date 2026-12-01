import asyncio

from mcp_tools import WEATHER_SERVER
from mcp_tools.mcp_client import connect, disconnect


async def main():

    client = await connect(WEATHER_SERVER)

    try:
        print("Available resources:")

        for resource in await client.list_resources():
            print(resource.uri)

        # Reading data, not performing a weather lookup
        contents = await client.read_resource("weather://cities")

        print()
        print(contents[0].text)

    finally:
        await disconnect(client)


if __name__ == "__main__":
    asyncio.run(main())
