/** Everything the page asks the server. */

export type Note = {
  source: string
  finding: string
  evidence: string
  verified: boolean
  explanation: string
}

/**
 * What the agent is doing. research_agent/agent.py and agent_api/research.py
 * send these, and list what each one means.
 */
export type ResearchEvent =
  | { type: "planning" }
  | { type: "plan"; plan: string }
  | { type: "step"; step: number; max_steps: number }
  | { type: "tool"; name: string; arguments: string }
  | { type: "tool_done"; name: string; error: string | null }
  | { type: "note"; note: Note }
  | { type: "step_limit"; max_steps: number }
  | { type: "writing" }
  | { type: "complete"; report: string; answer: string; notes: Note[] }
  | { type: "error"; message: string }

/** An error whose message is meant for the user. */
export class ResearchError extends Error {}

const UNREACHABLE = "The server can't be reached. Is it running?"

/**
 * Starts a research and calls onEvent for each event, until the last one.
 * Aborting the signal closes the connection, which stops the agent too.
 */
export async function streamResearch(
  topic: string,
  signal: AbortSignal,
  onEvent: (event: ResearchEvent) => void
) {
  // Not EventSource, the browser's own way to read events: it can only send a
  // GET, and it connects again by itself, which would start a second research
  const response = await fetch("/research", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic }),
    signal,
  }).catch((error) => {
    throw signal.aborted ? error : new ResearchError(UNREACHABLE)
  })

  if (!response.ok || !response.body) {
    throw new ResearchError(await refusal(response))
  }

  let last: ResearchEvent | undefined

  try {
    for await (const event of readEvents(response.body)) {
      last = event
      onEvent(event)
    }
  } catch (error) {
    if (signal.aborted) throw error
  }

  // Without this, a server that stops in the middle would leave the page
  // waiting forever
  if (last?.type !== "complete" && last?.type !== "error") {
    throw new ResearchError(
      "The connection to the server was lost, and the research with it."
    )
  }
}

/** Why the server didn't start the research. */
async function refusal(response: Response): Promise<string> {
  const body = await response.json().catch(() => null)

  // A string from the API itself. FastAPI's own 422 has a list instead
  if (typeof body?.detail === "string") return body.detail
  if (response.status === 422) return "The server didn't accept this topic."

  // The development server's answer when the API isn't running
  if (response.status === 502) return UNREACHABLE

  return `The server answered with an error (${response.status}).`
}

/**
 * The events in a text/event-stream. Each ends with an empty line, but a piece
 * from the network can end anywhere, even within a letter such as é. So text is
 * kept until the empty line has arrived.
 */
export async function* readEvents(
  body: ReadableStream<Uint8Array>
): AsyncGenerator<ResearchEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) return

      buffer += decoder.decode(value, { stream: true })

      const parts = buffer.split("\n\n")
      buffer = parts.pop() ?? ""

      for (const part of parts) {
        // Others are ": ping" comments, which keep the connection open
        if (part.startsWith("data: ")) yield JSON.parse(part.slice(6))
      }
    }
  } finally {
    reader.releaseLock()
  }
}

/** What keeps the agent from working. Empty if it's ready. */
export async function fetchProblems(): Promise<string[]> {
  try {
    const response = await fetch("/ready")
    if (response.ok) return []

    const body = await response.json()
    return Array.isArray(body.problems) ? body.problems : [UNREACHABLE]
  } catch {
    return [UNREACHABLE]
  }
}
