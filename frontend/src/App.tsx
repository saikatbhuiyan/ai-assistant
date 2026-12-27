import { CircleAlertIcon, TelescopeIcon } from "lucide-react"
import { useEffect, useState } from "react"

import { ActivityList } from "@/components/activity-list"
import { FindingsList } from "@/components/findings-list"
import { ProgressCard } from "@/components/progress-card"
import { ResultCard } from "@/components/result-card"
import { ServerStatus } from "@/components/server-status"
import { TopicForm } from "@/components/topic-form"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { useResearch } from "@/hooks/use-research"
import { fetchProblems } from "@/lib/api"
import type { ResearchState, Status } from "@/lib/research-state"

const TITLE = "Research agent"

/** In the browser's tab, for someone who does something else in the meantime. */
const TAB_TITLES: Record<Status, string> = {
  ready: TITLE,
  working: `Researching… · ${TITLE}`,
  finished: `Finished · ${TITLE}`,
  failed: `Failed · ${TITLE}`,
  stopped: TITLE,
}

export default function App() {
  const { state, start, stop } = useResearch()
  const problems = useServerProblems(state.status)

  useEffect(() => {
    document.title = TAB_TITLES[state.status]
  }, [state.status])

  return (
    <div className="mx-auto grid min-h-svh max-w-3xl content-start gap-6 px-4 py-8 sm:py-12">
      <header className="flex items-start justify-between gap-4">
        <div className="grid gap-1">
          <h1 className="flex items-center gap-2 text-xl font-semibold">
            <TelescopeIcon className="size-5" aria-hidden />
            {TITLE}
          </h1>
          <p className="text-sm text-muted-foreground">
            Searches the web, checks each finding against the page it came from,
            and writes a report from the verified ones.
          </p>
        </div>
        <ServerStatus problems={problems} />
      </header>

      <main className="grid min-w-0 gap-6">
        {problems && problems.length > 0 && state.status !== "working" && (
          <Alert>
            <CircleAlertIcon />
            <AlertTitle>The agent isn&apos;t ready</AlertTitle>
            <AlertDescription>{problems.join(" ")}</AlertDescription>
          </Alert>
        )}

        <TopicForm
          working={state.status === "working"}
          onStart={start}
          onStop={stop}
        />

        {state.status === "working" && <ProgressCard state={state} />}
        {state.status === "finished" && <ResultCard state={state} />}
        {state.status === "failed" && (
          <Alert variant="destructive">
            <CircleAlertIcon />
            <AlertTitle>The research didn&apos;t finish</AlertTitle>
            <AlertDescription>{state.error}</AlertDescription>
          </Alert>
        )}
        {(state.status === "failed" || state.status === "stopped") &&
          state.activities.length > 0 && <Unfinished state={state} />}
      </main>
    </div>
  )
}

/** After Stop or a failure, what the agent had found isn't thrown away. */
function Unfinished({ state }: { state: ResearchState }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          {state.status === "stopped" ? "Stopped" : "Before it failed"}
        </CardTitle>
      </CardHeader>
      <CardContent className="grid gap-6">
        <ActivityList activities={state.activities} />
        {state.notes.length > 0 && (
          <section className="grid gap-2">
            <h2 className="font-medium">Findings so far</h2>
            <FindingsList notes={state.notes} />
          </section>
        )}
      </CardContent>
    </Card>
  )
}

/** Asked when the page opens and again whenever a research starts or ends. */
function useServerProblems(status: Status) {
  const [problems, setProblems] = useState<string[] | null>(null)

  useEffect(() => {
    let current = true

    fetchProblems().then((found) => {
      if (current) setProblems(found)
    })

    return () => {
      current = false
    }
  }, [status])

  return problems
}
