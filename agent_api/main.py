"""
The agents as an HTTP service, and the web page that uses it.

    GET  /          the page: enter a topic, watch the research, read the report
    POST /research  researches a topic, and streams what the agent is doing
    POST /chat      asks the LangChain agent a question
    GET  /health    is the API running?
    GET  /ready     could the agents answer now?
    GET  /docs      a page to try them from, made by FastAPI
"""

import argparse
import asyncio
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse
from openai import APIConnectionError, APITimeoutError

from agent_api.agent import running_agent
from agent_api.config import CHAT_TIMEOUT, MAX_RESEARCH_RUNS, RATE_LIMIT_PER_MINUTE
from agent_api.rate_limit import RateLimiter
from agent_api.readiness import find_problems
from agent_api.research import ResearchRun
from agent_api.schemas import ChatRequest, ChatResponse, ResearchRequest
from langchain_agent.agent import ask_agent
from multi_agent.logger import logger, setup_logging

# Seconds that running requests get to finish when the server stops. Docker
# kills a container 10 seconds after asking it to stop
SHUTDOWN_TIMEOUT = 5

# Asked every few seconds by monitoring, so they'd bury the other log lines
HEALTH_CHECKS = {"/health", "/ready"}

# The page, as "npm run build" in frontend/ writes it
FRONTEND = Path(__file__).parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once: up to yield when the API starts, the rest when it stops."""

    setup_logging()
    logger.info("api_starting")

    # A model server that isn't running doesn't stop the start: it may come
    # later, and /ready reports it. An MCP server that can't start does
    async with running_agent() as (agent, clients):
        app.state.agent = agent
        app.state.mcp_clients = clients
        app.state.rate_limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)
        app.state.research_slots = threading.BoundedSemaphore(MAX_RESEARCH_RUNS)
        logger.info("api_started")

        if not FRONTEND.is_dir():
            logger.warning(
                "The web page isn't built, so only the API is served. Run "
                '"npm install" and "npm run build" in frontend/, then restart'
            )

        yield

    logger.info("api_stopped")


app = FastAPI(title="AI Agent API", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def identify_request(request: Request, call_next):
    """
    Gives every request an ID that's in all its log lines and in the response,
    so a user can quote it, and logs how each request ended.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id

    path = request.url.path

    # Its scripts get new names with every build. A browser that kept the page
    # would ask for the old ones, and show nothing. no-cache means "ask first"
    if path == "/":
        response.headers["Cache-Control"] = "no-cache"

    if path not in HEALTH_CHECKS or response.status_code != 200:
        # !r, because a path can contain a line break, which would let a
        # client write log lines of its own
        logger.info(
            f"request_completed request_id={request_id} method={request.method} "
            f"path={path!r} status={response.status_code} "
            f"duration={time.perf_counter() - start:.2f}s"
        )

    return response


@app.get("/health")
async def health():
    """
    Is the API running? Checks nothing else on purpose: a platform restarts a
    service that fails this, and that wouldn't bring back a stopped Ollama.
    """
    return {"status": "ok"}


@app.get("/ready")
async def ready(request: Request):
    """Could the agent answer now? 503 if not, since monitoring reads only the status."""

    problems = await find_problems(request.app.state.mcp_clients)

    if problems:
        return JSONResponse({"status": "not_ready", "problems": problems}, 503)

    return {"status": "ready"}


def check_rate_limit(request: Request):
    """Refuses with 429 if this client has asked too often."""

    client = request.client.host if request.client else "unknown"
    wait = request.app.state.rate_limiter.seconds_to_wait(client)

    if wait:
        logger.warning(
            f"rate_limit_exceeded request_id={request.state.request_id} client={client}"
        )
        raise HTTPException(
            429,
            "Too many requests. Try again later.",
            headers={"Retry-After": str(math.ceil(wait))},
        )


@app.post("/chat")
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """
    Asks the agent one question. It doesn't remember earlier ones.

    The client is told only what kind of failure it was. The details, which can
    include addresses and paths, go to the log.
    """
    request_id = request.state.request_id
    check_rate_limit(request)

    # The length, not the message: logs are kept, and read by others
    logger.info(f"chat_started request_id={request_id} message_chars={len(body.message)}")

    # No retry of the whole run here. The model client already retries each
    # model call, so the two would multiply, and tools would run a second time
    try:
        async with asyncio.timeout(CHAT_TIMEOUT):
            messages = await ask_agent(request.app.state.agent, body.message)
    # APITimeoutError is an APIConnectionError, so it has to come first
    except (TimeoutError, APITimeoutError):
        logger.error(f"chat_timeout request_id={request_id}")
        raise HTTPException(504, "The agent took too long to answer.") from None
    except APIConnectionError as error:
        logger.error(f"model_unreachable request_id={request_id} error={error}")
        raise HTTPException(503, "The model isn't available. Try again later.") from None
    except Exception:
        logger.exception(f"chat_failed request_id={request_id}")
        raise HTTPException(500, "The agent failed.") from None

    tools = [call["name"] for m in messages for call in getattr(m, "tool_calls", [])]
    logger.info(f"chat_answered request_id={request_id} tools={','.join(tools) or 'none'}")

    answer = messages[-1].text

    if not answer.strip():
        logger.error(f"empty_answer request_id={request_id}")
        raise HTTPException(502, "The model returned an empty answer.")

    return ChatResponse(answer=answer)


async def research_run(
    request: Request, body: ResearchRequest
) -> AsyncIterator[ResearchRun]:
    """
    Starts a research, and stops it when the response has ended. Closing the
    page ends it too, so the model doesn't keep working when nobody is waiting.

    It's a dependency, because it runs before the response begins. Once /research
    has sent its first event, a status such as 429 couldn't be sent any more.
    """
    request_id = request.state.request_id
    check_rate_limit(request)

    slots = request.app.state.research_slots

    if not slots.acquire(blocking=False):
        logger.warning(f"research_refused request_id={request_id}")
        raise HTTPException(
            503, "Other research is running. Try again when it's finished."
        )

    logger.info(f"research_started request_id={request_id} topic_chars={len(body.topic)}")
    run = ResearchRun(body.topic, request_id, slots)

    try:
        yield run
    finally:
        run.stop()


# POST, although it changes nothing. A GET could be sent by any website the user
# visits, for example as the address of an image, and start a research each time
@app.post("/research", response_class=EventSourceResponse)
async def research(
    run: Annotated[ResearchRun, Depends(research_run)],
) -> AsyncIterator[dict]:
    """
    Researches a topic, which takes minutes. The response is a stream of events,
    each a JSON object with a type. The last one is complete, with the report,
    or error, since the status, 200, was sent long before.
    """
    async for event in run.events():
        yield event


# Checked only after the paths above. Skipped if it isn't built, because every
# other path would then answer 500 instead of 404
if FRONTEND.is_dir():
    app.frontend("/", directory=FRONTEND, fallback=None)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Only this computer by default: the API has no login
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    args = parser.parse_args()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        # identify_request() logs each request, with its ID
        access_log=False,
        # On by default, it believes an X-Forwarded-For header sent from this
        # computer, so a client could change its address and avoid the limit
        proxy_headers=False,
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT,
    )


if __name__ == "__main__":
    main()
