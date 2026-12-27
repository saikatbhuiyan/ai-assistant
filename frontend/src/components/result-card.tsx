import {
  CheckIcon,
  CopyIcon,
  DownloadIcon,
  TriangleAlertIcon,
} from "lucide-react"
import { useState } from "react"

import { ActivityList } from "@/components/activity-list"
import { FindingsList } from "@/components/findings-list"
import { Markdown } from "@/components/markdown"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { formatDuration, type ResearchState } from "@/lib/research-state"

/** The report, and what's behind it. */
export function ResultCard({ state }: { state: ResearchState }) {
  const verified = state.notes.filter((note) => note.verified).length

  return (
    <Card>
      <CardHeader>
        <CardTitle className="wrap-anywhere">{state.topic}</CardTitle>
        <CardDescription>
          Finished in {formatDuration(state.endedAt - state.startedAt)} minutes
        </CardDescription>
        {state.report && (
          <CardAction className="flex gap-1">
            <CopyButton text={state.report} />
            <DownloadButton text={state.report} />
          </CardAction>
        )}
      </CardHeader>
      <CardContent>
        <Tabs defaultValue="report" className="gap-4">
          <TabsList>
            <TabsTrigger value="report">Report</TabsTrigger>
            <TabsTrigger value="findings">
              Findings ({verified} of {state.notes.length} verified)
            </TabsTrigger>
            <TabsTrigger value="activity">Activity</TabsTrigger>
          </TabsList>
          <TabsContent value="report">
            {state.report ? (
              <Markdown>{state.report}</Markdown>
            ) : (
              <UncheckedAnswer answer={state.answer} />
            )}
          </TabsContent>
          <TabsContent value="findings">
            <FindingsList notes={state.notes} />
          </TabsContent>
          <TabsContent value="activity" className="grid gap-6">
            <ActivityList activities={state.activities} />
            <section className="grid gap-2">
              <h3 className="font-medium">Its plan</h3>
              <Markdown>{state.plan}</Markdown>
            </section>
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  )
}

/** Instead of a report. It must not look like one, because nothing backs it. */
function UncheckedAnswer({ answer }: { answer: string }) {
  return (
    <div className="grid gap-4">
      <Alert>
        <TriangleAlertIcon />
        <AlertTitle>There&apos;s no report</AlertTitle>
        <AlertDescription>
          No finding could be checked against a page. Below is the agent&apos;s
          own answer, which can be wrong or made up.
        </AlertDescription>
      </Alert>
      <Markdown>{answer || "The agent gave no answer."}</Markdown>
    </div>
  )
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)

  async function copy() {
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <Button variant="ghost" size="sm" onClick={copy}>
      {copied ? (
        <CheckIcon data-icon="inline-start" />
      ) : (
        <CopyIcon data-icon="inline-start" />
      )}
      <span className="max-sm:sr-only">{copied ? "Copied" : "Copy"}</span>
    </Button>
  )
}

function DownloadButton({ text }: { text: string }) {
  function download() {
    const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }))
    const link = document.createElement("a")
    link.href = url
    link.download = "research-report.md"
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <Button variant="ghost" size="sm" onClick={download}>
      <DownloadIcon data-icon="inline-start" />
      <span className="max-sm:sr-only">Download</span>
    </Button>
  )
}
