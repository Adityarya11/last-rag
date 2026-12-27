import { useEffect, useRef, useState } from 'react'
import type { Source, Verdict } from '../api'

const PREVIEW_CHARS = 260

type Props = {
  sources: Source[]
  cited: Set<string> | null // null until there is an answer to cite anything
  focused: { source: string; verdict: Verdict | null } | null
}

export function SourcesPanel({ sources, cited, focused }: Props) {
  return (
    <div className="flex flex-col gap-3">
      {sources.map((source) => (
        <SourceCard
          key={source.id}
          source={source}
          cited={cited?.has(source.id) ?? true}
          focused={focused?.source === source.id}
          span={focused?.verdict?.source === source.id ? focused.verdict.span : null}
        />
      ))}
    </div>
  )
}

type CardProps = {
  source: Source
  cited: boolean
  focused: boolean
  span: [number, number] | null
}

function SourceCard({ source, cited, focused, span }: CardProps) {
  const [open, setOpen] = useState(false)
  const card = useRef<HTMLElement>(null)
  const mark = useRef<HTMLElement>(null)
  const expanded = open || focused

  useEffect(() => {
    if (!focused) return
    const target = mark.current ?? card.current
    target?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [focused, span])

  // Python counts characters, JavaScript counts UTF-16 units: an emoji before the
  // span would shift it, so the text is cut by character here
  const letters = Array.from(source.text)
  const [start, end] = span ?? [0, 0]
  return (
    <article
      ref={card}
      className={`rounded-lg border bg-panel p-3.5 transition-colors ${
        focused ? 'border-local' : 'border-line'
      } ${cited ? '' : 'opacity-70'}`}
    >
      <header className="flex items-start gap-2.5">
        <span className="mt-0.5 rounded bg-local/15 px-1.5 py-0.5 font-mono text-[11px] text-[#8fc1f7]">
          {source.id}
        </span>
        <a
          href={source.url}
          target="_blank"
          rel="noreferrer"
          className="min-w-0 flex-1 text-sm leading-snug font-semibold hover:underline"
        >
          {source.title}
        </a>
        <span
          className="font-mono text-xs text-faint tabular-nums"
          title="Cosine similarity between the question and this passage"
        >
          {source.score.toFixed(3)}
        </span>
      </header>
      <p className="mt-2.5 text-[13px] leading-relaxed break-words whitespace-pre-wrap text-soft">
        {expanded ? (
          <>
            {letters.slice(0, start).join('')}
            {span && (
              <mark ref={mark} className="rounded-sm bg-local/30 px-0.5 text-ink">
                {letters.slice(start, end).join('')}
              </mark>
            )}
            {letters.slice(end).join('')}
          </>
        ) : (
          `${letters.slice(0, PREVIEW_CHARS).join('')}${letters.length > PREVIEW_CHARS ? '…' : ''}`
        )}
      </p>
      <footer className="mt-2 flex items-center justify-between text-xs text-faint">
        <button type="button" onClick={() => setOpen(!open)} className="hover:text-ink">
          {expanded ? (focused ? 'Showing the full passage' : 'Show less') : 'Show the full passage'}
        </button>
        {!cited && <span>not cited</span>}
      </footer>
    </article>
  )
}
