import { resolve } from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vitest/config"

// Where "python -m agent_api.main" listens
const API = "http://127.0.0.1:8000"

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": resolve(import.meta.dirname, "./src"),
    },
  },
  server: {
    // "npm run dev" has its own address. It passes these on, so the page asks
    // the address it came from, as it does when the API serves it
    proxy: { "/research": API, "/ready": API },
  },
  test: {
    environment: "jsdom",
  },
})
