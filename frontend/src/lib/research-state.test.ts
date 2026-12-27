import { describe, expect, it } from "vitest"

import type { Note, ResearchEvent } from "@/lib/api"
import {
  describeTool,
  formatDuration,
  initialState,
  reduce,
} from "@/lib/research-state"

const note = (finding: string, verified: boolean): Note => ({
  source: "https://a.example/",
  finding,
  evidence: "E",
  verified,
  explanation: "Because.",
})

/** The state after these events, one second apart. */
function after(...events: ResearchEvent[]) {
  const started = reduce(initialState, { type: "start", topic: "T", at: 1000 })

  return events.reduce(
    (state, event, index) =>
      reduce(state, { type: "event", event, at: 2000 + index * 1000 }),
    started
  )
}

const step = (number: number): ResearchEvent => ({
  type: "step",
  step: number,
  max_steps: 12,
})

describe("reduce", () => {
  it("shows what the agent is doing, and keeps what it has done", () => {
    const state = after(
      { type: "planning" },
      { type: "plan", plan: "1. Look" },
      step(1),
      { type: "tool", name: "search_web", arguments: '{"query":"agents"}' }
    )

    expect(state).toMatchObject({
      status: "working",
      phase: "research",
      step: 1,
      maxSteps: 12,
      plan: "1. Look",
      current: "Search the web for “agents”",
      // The search isn't here yet: it hasn't finished
      activities: [{ at: 2000, text: "Planned the research", ok: true }],
    })
  })

  it("shows a tool that failed as failed, with only the first line why", () => {
    const { activities } = after(
      {
        type: "tool",
        name: "read_web_page",
        arguments: '{"url":"https://a/"}',
      },
      { type: "tool_done", name: "read_web_page", error: "Refused\nhttps://b/" }
    )

    expect(activities).toEqual([
      { at: 2000, text: "Read https://a/", ok: false, detail: "Refused" },
    ])
  })

  it("adds one line for a finding, which says whether it was verified", () => {
    const tool = { name: "add_research_note", arguments: "{}" }
    const state = after(
      { type: "tool", ...tool },
      { type: "tool_done", name: tool.name, error: null },
      { type: "note", note: note("F1", true) },
      { type: "tool", ...tool },
      { type: "tool_done", name: tool.name, error: null },
      { type: "note", note: note("F2", false) }
    )

    expect(state.notes).toHaveLength(2)
    expect(state.activities).toMatchObject([
      { text: "Verified a finding", detail: "F1", ok: true },
      { text: "Couldn't verify a finding", detail: "F2", ok: false },
    ])
  })

  it("ends with the report, or with the error", () => {
    const notes = [note("F1", true)]

    expect(
      after(
        { type: "writing" },
        { type: "complete", report: "## R", answer: "A", notes }
      )
    ).toMatchObject({
      status: "finished",
      phase: "report",
      report: "## R",
      notes,
      endedAt: 3000,
    })
    expect(after({ type: "error", message: "No model." })).toMatchObject({
      status: "failed",
      error: "No model.",
    })
  })

  it("ignores events after Stop, and unknown ones", () => {
    const stopped = reduce(after(step(1)), { type: "stop", at: 5000 })

    expect(reduce(stopped, { type: "event", event: step(2), at: 6000 })).toBe(
      stopped
    )

    const working = after(step(1))
    const unknown = { type: "from the future" } as unknown as ResearchEvent
    expect(reduce(working, { type: "event", event: unknown, at: 1 })).toBe(
      working
    )
  })

  it("starts again with nothing left of the last research", () => {
    const old = after({
      type: "complete",
      report: "## Old",
      answer: "",
      notes: [note("F", true)],
    })

    expect(reduce(old, { type: "start", topic: "New", at: 9000 })).toEqual({
      ...initialState,
      status: "working",
      topic: "New",
      startedAt: 9000,
      current: "Starting",
    })
  })
})

describe("describeTool", () => {
  it.each([
    ["search_web", "not JSON", "Search the web for “?”"],
    ["search_web", '{"query":{"a":1}}', "Search the web for “?”"],
    ["read_web_page", "null", "Read a page"],
    ["send_email", "{}", "Use the tool send_email"],
  ])("copes with %s %s", (name, json, text) => {
    expect(describeTool(name, json)).toBe(text)
  })
})

it("formatDuration", () => {
  expect([0, 59_999, 65_000, 3_600_000, -5].map(formatDuration)).toEqual([
    "0:00",
    "0:59",
    "1:05",
    "60:00",
    "0:00",
  ])
})
