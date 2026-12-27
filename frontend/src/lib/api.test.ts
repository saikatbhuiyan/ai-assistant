import { afterEach, describe, expect, it, vi } from "vitest"

import {
  fetchProblems,
  readEvents,
  streamResearch,
  type ResearchEvent,
} from "@/lib/api"

const EVENTS: ResearchEvent[] = [
  { type: "planning" },
  { type: "plan", plan: "1. Café ☕\n\ndata: 2. Read" },
  { type: "complete", report: "## R", answer: "A", notes: [] },
]

/** As the API sends them, with a comment that keeps the connection open. */
const BYTES = new TextEncoder().encode(
  EVENTS.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(": ping\n\n")
)

function streamOf(...pieces: Uint8Array[]) {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      pieces.forEach((piece) => controller.enqueue(piece))
      controller.close()
    },
  })
}

function answerWith(response: Response | Error) {
  const fetch = vi.fn(async () => {
    if (response instanceof Error) throw response
    return response
  })
  vi.stubGlobal("fetch", fetch)
  return fetch
}

afterEach(() => vi.unstubAllGlobals())

describe("readEvents", () => {
  it("gives the same events wherever the network cuts the stream", async () => {
    for (let cut = 0; cut <= BYTES.length; cut++) {
      const stream = streamOf(BYTES.slice(0, cut), BYTES.slice(cut))
      const events: ResearchEvent[] = []

      for await (const event of readEvents(stream)) events.push(event)

      expect(events, `cut at ${cut}`).toEqual(EVENTS)
    }
  })
})

describe("streamResearch", () => {
  const research = (onEvent = vi.fn()) =>
    streamResearch("Agents", new AbortController().signal, onEvent)

  it("sends the topic and passes on each event", async () => {
    const fetch = answerWith(new Response(streamOf(BYTES)))
    const onEvent = vi.fn()

    await research(onEvent)

    expect(onEvent.mock.calls.map(([event]) => event)).toEqual(EVENTS)
    expect(fetch).toHaveBeenCalledWith(
      "/research",
      expect.objectContaining({ method: "POST", body: '{"topic":"Agents"}' })
    )
  })

  it("fails if the stream ends before the research does", async () => {
    answerWith(new Response(streamOf(BYTES.slice(0, 30))))

    await expect(research()).rejects.toThrow(
      "connection to the server was lost"
    )
  })

  it.each([
    [429, { detail: "Too many requests." }, "Too many requests."],
    [422, { detail: [{ msg: "too long" }] }, "didn't accept this topic"],
    [500, "not JSON", "an error (500)"],
    [502, "", "can't be reached"],
  ])("says why it was refused with %i", async (status, body, message) => {
    const text = typeof body === "string" ? body : JSON.stringify(body)
    answerWith(new Response(text, { status }))

    await expect(research()).rejects.toThrow(message)
  })

  it("says so when the server can't be reached", async () => {
    answerWith(new TypeError("Failed to fetch"))

    await expect(research()).rejects.toThrow("The server can't be reached")
  })
})

describe("fetchProblems", () => {
  it.each([
    [new Response('{"status":"ready"}'), []],
    [
      new Response('{"problems":["No model."]}', { status: 503 }),
      ["No model."],
    ],
    [new Response("", { status: 502 }), [expect.stringContaining("reached")]],
    [new TypeError("offline"), [expect.stringContaining("reached")]],
  ])("case %#", async (response, problems) => {
    answerWith(response)

    expect(await fetchProblems()).toEqual(problems)
  })
})
