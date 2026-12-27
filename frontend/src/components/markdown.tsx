import ReactMarkdown, { type Components } from "react-markdown"
import remarkGfm from "remark-gfm"

const components: Components = {
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
  // Not loaded: a web page could get the model to add an image whose address
  // sends what it found to someone else, without a click
  img: ({ alt }) => <>{alt}</>,
}

/**
 * Text from the model, formatted. react-markdown never inserts it as HTML, so
 * code in it is shown and not run, and it removes javascript: links.
 */
export function Markdown({ children }: { children: string }) {
  return (
    <div className="report">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {children}
      </ReactMarkdown>
    </div>
  )
}
