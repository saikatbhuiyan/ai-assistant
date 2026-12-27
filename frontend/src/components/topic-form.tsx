import { SearchIcon, SquareIcon } from "lucide-react"
import { useState, type FormEvent, type KeyboardEvent } from "react"

import { Button } from "@/components/ui/button"
import { Card, CardContent, CardFooter } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"

/** The server's limit, MAX_TASK_LENGTH, which it checks again. */
const MAX_LENGTH = 5000

const EXAMPLES = [
  "The role of AI agents in software development: major use cases, benefits and limitations",
  "How solid-state batteries differ from lithium-ion ones, and what still holds them back",
  "What the Model Context Protocol is, and who supports it",
]

type Props = {
  working: boolean
  onStart: (topic: string) => void
  onStop: () => void
}

export function TopicForm({ working, onStart, onStop }: Props) {
  const [topic, setTopic] = useState("")

  const length = topic.trim().length
  const tooLong = length > MAX_LENGTH
  const canStart = !working && length > 0 && !tooLong

  function submit(event?: FormEvent) {
    event?.preventDefault()
    if (canStart) onStart(topic.trim())
  }

  function onKeyDown(event: KeyboardEvent) {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) submit()
  }

  return (
    <Card className="pb-0">
      <form onSubmit={submit} className="contents">
        <CardContent className="grid gap-3">
          <Label htmlFor="topic">What should be researched?</Label>
          <Textarea
            id="topic"
            value={topic}
            onChange={(event) => setTopic(event.target.value)}
            onKeyDown={onKeyDown}
            disabled={working}
            aria-invalid={tooLong}
            aria-describedby="topic-length"
            placeholder="A topic or a question. You can include links to pages it should read."
            className="min-h-24"
          />
          {!working && length === 0 && (
            <ul className="grid gap-1" aria-label="Examples">
              <li className="text-xs text-muted-foreground">For example:</li>
              {EXAMPLES.map((example) => (
                <li key={example}>
                  <button
                    type="button"
                    onClick={() => setTopic(example)}
                    className="rounded-sm text-left text-muted-foreground underline-offset-4 hover:text-foreground hover:underline focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none"
                  >
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
        <CardFooter className="justify-between gap-4">
          <span
            id="topic-length"
            className={cn(
              "text-xs text-muted-foreground tabular-nums",
              tooLong && "text-destructive"
            )}
          >
            {length.toLocaleString("en")} / {MAX_LENGTH.toLocaleString("en")}{" "}
            characters
          </span>
          {/* Different keys, or a second click on Start would land on Stop */}
          {working ? (
            <Button key="stop" type="button" variant="outline" onClick={onStop}>
              <SquareIcon data-icon="inline-start" />
              Stop
            </Button>
          ) : (
            <Button key="start" type="submit" disabled={!canStart}>
              <SearchIcon data-icon="inline-start" />
              Start research
            </Button>
          )}
        </CardFooter>
      </form>
    </Card>
  )
}
