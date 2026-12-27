import { CheckIcon } from "lucide-react"
import { useEffect, useState } from "react"

import { ActivityList } from "@/components/activity-list"
import {
  Card,
  CardAction,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Spinner } from "@/components/ui/spinner"
import {
  formatDuration,
  type Phase,
  type ResearchState,
} from "@/lib/research-state"
import { cn } from "@/lib/utils"

const PHASES: { id: Phase; label: string }[] = [
  { id: "plan", label: "Plan" },
  { id: "research", label: "Research" },
  { id: "report", label: "Report" },
]

/** What the agent is doing now, and what it has done. */
export function ProgressCard({ state }: { state: ResearchState }) {
  return (
    <Card>
      <CardHeader className="border-b">
        <CardTitle className="flex items-start gap-2">
          <Spinner className="mt-1 shrink-0" aria-hidden role={undefined} />
          {/* Read out when it changes, by a screen reader */}
          <span role="status" className="min-w-0 wrap-anywhere">
            {state.current}
          </span>
        </CardTitle>
        <CardAction>
          <Elapsed since={state.startedAt} />
        </CardAction>
        <Phases state={state} />
      </CardHeader>
      <CardContent>
        {state.activities.length > 0 ? (
          <ActivityList activities={state.activities} />
        ) : (
          <p className="text-muted-foreground">
            Research takes several minutes, because the model has to think
            before every step. Keep this page open.
          </p>
        )}
      </CardContent>
    </Card>
  )
}

function Phases({ state }: { state: ResearchState }) {
  const now = PHASES.findIndex((phase) => phase.id === state.phase)

  return (
    <ol className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
      {PHASES.map((phase, index) => (
        <li
          key={phase.id}
          aria-current={index === now ? "step" : undefined}
          className={cn(
            "flex items-center gap-1.5",
            index === now && "font-medium text-foreground"
          )}
        >
          {index < now ? (
            <CheckIcon aria-label="Done:" className="size-3.5" />
          ) : (
            <span className="text-xs tabular-nums">{index + 1}</span>
          )}
          {phase.label}
          {phase.id === "research" && index === now && (
            <span className="font-normal text-muted-foreground">
              step {state.step} of at most {state.maxSteps}
            </span>
          )}
        </li>
      ))}
    </ol>
  )
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(since)

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])

  return (
    <span className="text-muted-foreground tabular-nums">
      {formatDuration(now - since)}
    </span>
  )
}
