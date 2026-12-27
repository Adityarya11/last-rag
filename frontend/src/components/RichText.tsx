import type { ReactNode } from 'react'

const LIST_MARKER = /^(\s*)([-*+]|\d+[.)])\s+/
const INLINE = /(\*\*[^*]+\*\*|`[^`]+`|\[S\d+(?:\s*,\s*S\d+)*\])/g

export type LineParts = { indent: number; marker: string | null; body: string }

export function splitLine(line: string): LineParts {
  const match = LIST_MARKER.exec(line)
  if (!match) return { indent: 0, marker: null, body: line.replace(/^#+\s+/, '') }
  const marker = /\d/.test(match[2]) ? match[2] : '•'
  return { indent: match[1].length, marker, body: line.slice(match[0].length) }
}

export function Chip({ id, onClick }: { id: string; onClick?: () => void }) {
  return (
    <button
      type="button"
      onClick={(event) => {
        event.stopPropagation()
        onClick?.()
      }}
      aria-label={`Show source ${id}`}
      className="mx-0.5 inline-flex h-[18px] items-center rounded bg-local/15 px-1.5 align-[1px] font-mono text-[11px] leading-none text-[#8fc1f7] transition-colors hover:bg-local/35"
    >
      {id}
    </button>
  )
}

// Bold, code and [S#] markers; everything else stays plain text.
export function Inline({ text, onCite }: { text: string; onCite?: (id: string) => void }) {
  const nodes: ReactNode[] = []
  text.split(INLINE).forEach((part, index) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      nodes.push(<strong key={index}>{part.slice(2, -2)}</strong>)
    } else if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      nodes.push(
        <code key={index} className="rounded bg-raised px-1 font-mono text-[0.9em]">
          {part.slice(1, -1)}
        </code>,
      )
    } else if (/^\[S\d/.test(part)) {
      for (const id of part.match(/S\d+/g) ?? []) {
        nodes.push(<Chip key={`${index}-${id}`} id={id} onClick={() => onCite?.(id)} />)
      }
    } else {
      nodes.push(part)
    }
  })
  return <>{nodes}</>
}

export function Line({ parts, children }: { parts: LineParts; children: ReactNode }) {
  if (!parts.marker) return <p className="my-2">{children}</p>
  return (
    <div className="my-1.5 flex gap-2.5" style={{ paddingLeft: parts.indent * 6 }}>
      <span className="min-w-5 shrink-0 text-right text-faint tabular-nums">{parts.marker}</span>
      <div className="min-w-0">{children}</div>
    </div>
  )
}
