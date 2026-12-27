import { useCallback, useEffect, useReducer, useRef } from "react"

import { ResearchError, streamResearch } from "@/lib/api"
import { initialState, reduce } from "@/lib/research-state"

/** One research at a time: its state, and start() and stop(). */
export function useResearch() {
  const [state, dispatch] = useReducer(reduce, initialState)
  const controller = useRef<AbortController>(null)

  const stop = useCallback(() => {
    controller.current?.abort()
    dispatch({ type: "stop", at: Date.now() })
  }, [])

  const start = useCallback(async (topic: string) => {
    controller.current?.abort()
    const { signal } = (controller.current = new AbortController())

    dispatch({ type: "start", topic, at: Date.now() })

    try {
      await streamResearch(topic, signal, (event) => {
        // After Stop and a new start, a late event would end up in the new one
        if (!signal.aborted) dispatch({ type: "event", event, at: Date.now() })
      })
    } catch (error) {
      if (signal.aborted) return

      const message =
        error instanceof ResearchError ? error.message : "Something went wrong."
      dispatch({ type: "fail", message, at: Date.now() })

      if (!(error instanceof ResearchError)) console.error(error)
    }
  }, [])

  useEffect(() => () => controller.current?.abort(), [])

  return { state, start, stop }
}
