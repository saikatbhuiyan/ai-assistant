/**
 * What the page shows, worked out from the agent's events. Only events change
 * it, never a timer, so the page can't show progress that isn't happening.
 */

import type { Note, ResearchEvent } from "@/lib/api"

export type Status = "ready" | "working" | "finished" | "failed" | "stopped"

export type Phase = "plan" | "research" | "report"

/** One thing the agent has done. */
export type Activity = {
  /** Milliseconds after the start. */
  at: number
  text: string
  detail?: string
  ok: boolean
}

export type ResearchState = {
  status: Status
  topic: string
  startedAt: number
  endedAt: number
  phase: Phase
  /** What the agent is doing now. */
  current: string
  step: number
  maxSteps: number
  plan: string
  activities: Activity[]
  notes: Note[]
  report: string
  answer: string
  error: string
}

export type Action = { at: number } & (
  | { type: "start"; topic: string }
  | { type: "event"; event: ResearchEvent }
  | { type: "stop" }
  | { type: "fail"; message: string }
)

export const initialState: ResearchState = {
  status: "ready",
  topic: "",
  startedAt: 0,
  endedAt: 0,
  phase: "plan",
  current: "",
  step: 0,
  maxSteps: 0,
  plan: "",
  activities: [],
  notes: [],
  report: "",
  answer: "",
  error: "",
}

export function reduce(state: ResearchState, action: Action): ResearchState {
  if (action.type === "start") {
    return {
      ...initialState,
      status: "working",
      topic: action.topic,
      startedAt: action.at,
      current: "Starting",
    }
  }

  // An event that was on its way when the user pressed Stop
  if (state.status !== "working") return state

  switch (action.type) {
    case "stop":
      return { ...state, status: "stopped", endedAt: action.at }
    case "fail":
      return {
        ...state,
        status: "failed",
        endedAt: action.at,
        error: action.message,
      }
    case "event":
      return applyEvent(state, action.event, action.at)
  }
}

function applyEvent(
  state: ResearchState,
  event: ResearchEvent,
  at: number
): ResearchState {
  const withActivity = (text: string, ok = true, detail?: string) => [
    ...state.activities,
    { at: at - state.startedAt, text, ok, detail },
  ]

  switch (event.type) {
    case "planning":
      return { ...state, current: "Planning the research" }

    case "plan":
      return {
        ...state,
        plan: event.plan,
        activities: withActivity("Planned the research"),
      }

    case "step":
      return {
        ...state,
        phase: "research",
        step: event.step,
        maxSteps: event.max_steps,
        current: "Deciding what to do next",
      }

    case "tool":
      return { ...state, current: describeTool(event.name, event.arguments) }

    case "tool_done":
      // A stored finding has an event of its own, which says whether it was
      // verified
      if (event.name === "add_research_note" && !event.error) return state

      return {
        ...state,
        activities: withActivity(
          state.current,
          !event.error,
          // The rest is a list of addresses for the model
          event.error?.split("\n")[0]
        ),
      }

    case "note":
      return {
        ...state,
        notes: [...state.notes, event.note],
        activities: withActivity(
          event.note.verified
            ? "Verified a finding"
            : "Couldn't verify a finding",
          event.note.verified,
          event.note.finding
        ),
      }

    case "step_limit":
      return {
        ...state,
        current: "Answering from what it found",
        activities: withActivity(`Used all ${event.max_steps} steps`),
      }

    case "writing":
      return {
        ...state,
        phase: "report",
        current: "Writing the report from the verified findings",
      }

    case "complete":
      return {
        ...state,
        status: "finished",
        endedAt: at,
        report: event.report,
        answer: event.answer,
        notes: event.notes,
      }

    case "error":
      return {
        ...state,
        status: "failed",
        endedAt: at,
        error: event.message,
      }

    // An event from a newer server. Ignoring it is better than a broken page
    default:
      return state
  }
}

/** A tool call in words. The model wrote the arguments, so they can be anything. */
export function describeTool(name: string, json: string): string {
  const value = (key: string) => {
    try {
      const found = JSON.parse(json)?.[key]
      return typeof found === "string" && found ? found : null
    } catch {
      return null
    }
  }

  switch (name) {
    case "search_web":
      return `Search the web for “${value("query") ?? "?"}”`
    case "read_web_page":
      return `Read ${value("url") ?? "a page"}`
    case "add_research_note":
      return "Check a finding against its page"
    case "get_research_notes":
      return "Look through its findings"
    default:
      return `Use the tool ${name}`
  }
}

/** 65000 → "1:05" */
export function formatDuration(milliseconds: number): string {
  const seconds = Math.max(0, Math.floor(milliseconds / 1000))
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`
}
