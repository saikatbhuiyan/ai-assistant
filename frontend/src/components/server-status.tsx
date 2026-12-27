import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"

/** problems is null while the server is being asked. */
export function ServerStatus({ problems }: { problems: string[] | null }) {
  const ready = problems?.length === 0

  return (
    <Badge variant="outline">
      <span
        aria-hidden
        className={cn(
          "size-1.5 rounded-full",
          problems === null && "bg-muted-foreground",
          ready && "bg-emerald-500",
          problems?.length && "bg-amber-500"
        )}
      />
      {problems === null ? "Checking" : ready ? "Ready" : "Not ready"}
    </Badge>
  )
}
