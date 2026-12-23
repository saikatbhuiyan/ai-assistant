import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Create AI client
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def build_tool_descriptions(tools) -> str:
    """
    Turn the tools reported by an MCP server into text the planner can read.

    Args:
        tools (list): Tools from discover_tools(), each with a name, a description
            and an input schema.

    Returns:
        str: One "Tool: ... / Description: ... / Arguments: ..." block per tool.
    """
    descriptions = ""

    for tool in tools:
        descriptions += f"""
Tool: {tool.name}
Description: {tool.description or "No description."}
Arguments: {json.dumps(tool.input_schema)}
"""

    return descriptions


def choose_tool(user_request: str, tools) -> str:
    """
    Choose the appropriate tool based on the user's request.

    Args:
        user_request (str): The user's request.
        tools (list): The tools the MCP server offers, from discover_tools().

    Returns:
        str: The name of the chosen tool, or "none" if no tool is appropriate.
    """
    prompt = f"""
You are an AI planner. Based on the user's request, select the most
appropriate tool from the available tools.

Available tools:
{build_tool_descriptions(tools)}

Instructions:
If no tool is appropriate, reply with: none
Otherwise, reply only with the name of the tool that best fits the request.
Do not explain.

User request:
{user_request}
"""
    response = client.chat.completions.create(

        model=os.getenv("MODEL") or "",

        messages=[
            {
                "role":"system",
                "content":"You are an AI planner."
            },
            {
                "role":"user",
                "content": prompt
            }
        ]
    )

    content = response.choices[0].message.content

    # The model may answer "None" or add spaces and newlines around the name
    return content.strip().lower() if content else "none"


def planner(state, tools) -> dict:
    """
    Choose only the next action for the agent.

    Args:
        state (dict): Needs "user_request", "actions" and "observations".
        tools (list): The tools every server offers, with their input schemas.

    Returns:
        dict: {"tool": name, "arguments": {...}}. The tool is "finish" once
        the request is complete.

    Raises:
        ValueError: If the reply isn't JSON that names a tool.
    """
    # {{ and }} are literal braces in an f-string
    prompt = f"""
You are an AI planner.

Your job is to decide ONLY the next action.

User Request:
{state["user_request"]}

Completed Actions:
{state["actions"]}

Previous Observations:
{state["observations"]}

Available Tools:
{build_tool_descriptions(tools)}

Rules:
- Choose only one next action.
- Never repeat an action that has already been completed.
- Use the observations to decide what is still required.
- If the user's request has been completely satisfied, return finish.
- Return only valid JSON.
- Do not explain your answer.

Use exactly this format:
{{"tool": "tool_name", "arguments": {{"argument_name": "value"}}}}

If the request is complete, return:
{{"tool": "finish", "arguments": {{}}}}
"""
    response = client.chat.completions.create(
        model=os.getenv("MODEL") or "",
        messages=[
            {"role": "system", "content": "You are an AI planner."},
            {"role": "user", "content": prompt},
        ],
        # Stops the model wrapping the JSON in a code block or adding a sentence
        response_format={"type": "json_object"},
    )

    action = json.loads(response.choices[0].message.content or "")

    # Valid JSON can still be the wrong shape, such as a list or {"name": ...}
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        raise ValueError(f"The reply doesn't name a tool: {action}")

    return action
