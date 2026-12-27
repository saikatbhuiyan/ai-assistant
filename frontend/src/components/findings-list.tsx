import { Badge } from "@/components/ui/badge"
import type { Note } from "@/lib/api"

/** Each finding with the sentence and the page it comes from, to check it. */
export function FindingsList({ notes }: { notes: Note[] }) {
  if (notes.length === 0) {
    return (
      <p className="text-muted-foreground">
        The agent didn&apos;t store any findings.
      </p>
    )
  }

  return (
    <ul className="grid gap-4">
      {notes.map((note, index) => (
        <li key={index} className="grid gap-1.5 wrap-anywhere">
          <div className="flex items-start justify-between gap-3">
            <p className="font-medium">{note.finding}</p>
            <Badge variant={note.verified ? "secondary" : "outline"}>
              {note.verified ? "Verified" : "Not verified"}
            </Badge>
          </div>
          <blockquote className="border-l-2 pl-3 text-muted-foreground">
            {note.evidence}
          </blockquote>
          {!note.verified && <p>{note.explanation}</p>}
          <Source url={note.source} />
        </li>
      ))}
    </ul>
  )
}

/** The model wrote the address, so it's a link only if it's a web address. */
function Source({ url }: { url: string }) {
  if (!/^https?:\/\//i.test(url)) {
    return <span className="text-xs text-muted-foreground">{url}</span>
  }

  return (
    <a
      href={url}
      target="_blank"
      rel="noopener noreferrer"
      className="text-xs text-muted-foreground underline underline-offset-4 hover:text-foreground"
    >
      {url}
    </a>
  )
}
