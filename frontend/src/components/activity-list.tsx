import { CheckIcon, XIcon } from "lucide-react"

import { formatDuration, type Activity } from "@/lib/research-state"

/** What the agent has done, with the time since the start. */
export function ActivityList({ activities }: { activities: Activity[] }) {
  return (
    <ol className="grid gap-2" aria-label="What the agent has done">
      {activities.map((activity, index) => (
        <li key={index} className="flex gap-2.5">
          {activity.ok ? (
            <CheckIcon
              aria-label="Done"
              className="mt-0.5 size-4 shrink-0 text-emerald-600 dark:text-emerald-400"
            />
          ) : (
            <XIcon
              aria-label="Didn't work"
              className="mt-0.5 size-4 shrink-0 text-amber-600 dark:text-amber-400"
            />
          )}
          <div className="min-w-0 flex-1 wrap-anywhere">
            {activity.text}
            {activity.detail && (
              <p className="line-clamp-2 text-muted-foreground">
                {activity.detail}
              </p>
            )}
          </div>
          <span className="shrink-0 text-xs leading-5 text-muted-foreground tabular-nums">
            {formatDuration(activity.at)}
          </span>
        </li>
      ))}
    </ol>
  )
}
