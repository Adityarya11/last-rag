import type { Done, Stage } from '../api'
import { ms, usd } from '../format'

const LABELS: Record<string, string> = {
  rewrite: 'Rewrite question',
  embed: 'Embed question',
  retrieve: 'Search articles',
  gate: 'Relevance gate',
  generate: 'Write answer',
  parse: 'Read citations',
  verify: 'Check claims',
  highlight: 'Find passages',
}
const MIN_BAR_PERCENT = 0.6 // a 1 ms stage must still be visible beside a 5 s one

export function Trace({ done }: { done: Done }) {
  const { trace, totals, gate } = done
  const total = Math.max(totals.ms, 0.001)
  let elapsed = 0
  const rows = trace.map((stage) => {
    const start = elapsed
    elapsed += stage.ms
    return { stage, start }
  })
  const allCached = trace.every((stage) => stage.cache_hit)
  const tokens = totals.input_tokens + totals.output_tokens

  return (
    <details className="group mt-4 rounded-lg border border-line bg-panel/60" open>
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-4 gap-y-1 px-3.5 py-2.5 text-xs text-soft">
        <span className="text-faint transition-transform group-open:rotate-90">▸</span>
        <span className="font-mono text-sm text-ink tabular-nums">{ms(totals.ms)}</span>
        {allCached && <span className="text-ink">⚡ all from cache</span>}
        <span>
          {totals.llm_calls} model {totals.llm_calls === 1 ? 'call' : 'calls'}
        </span>
        <span className="tabular-nums">{tokens.toLocaleString()} tokens</span>
        <span className="tabular-nums">
          $0 <span className="text-faint">(≈{usd(totals.paid_equiv_usd)} paid)</span>
        </span>
      </summary>
      <div className="border-t border-line px-3.5 pt-3 pb-3.5">
        <div className="mb-2.5 flex gap-4 text-[11px] text-faint">
          <Legend color="bg-local" label="this laptop" />
          <Legend color="bg-remote" label="Gemini API" />
          <span>⚡ served from cache</span>
        </div>
        <ul className="flex flex-col gap-1.5">
          {rows.map(({ stage, start }, index) => (
            <Row key={index} stage={stage} left={(start / total) * 100} total={total} />
          ))}
        </ul>
        <p className="mt-3 text-[11px] text-faint">
          Closest passage {gate.best.toFixed(3)}; the gate refuses below {gate.threshold.toFixed(3)}.
        </p>
      </div>
    </details>
  )
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={`h-2 w-2 rounded-sm ${color}`} />
      {label}
    </span>
  )
}

function Row({ stage, left, total }: { stage: Stage; left: number; total: number }) {
  const width = Math.max((stage.ms / total) * 100, MIN_BAR_PERCENT)
  const details = [`${LABELS[stage.stage] ?? stage.stage}: ${ms(stage.ms)}`]
  if (stage.model) details.push(stage.model)
  if (stage.input_tokens) {
    details.push(`${stage.input_tokens} tokens in, ${stage.output_tokens} out`)
    details.push(`≈${usd(stage.paid_equiv_usd)} on the paid tier`)
  }
  if (stage.cached_tokens) details.push(`${stage.cached_tokens} prompt tokens cached by Gemini`)
  if (stage.cache_hit) details.push('served from the local cache')
  return (
    <li
      title={details.join('\n')}
      className="grid grid-cols-[8.5rem_1fr_4.5rem] items-center gap-3 rounded text-xs hover:bg-raised"
    >
      <span className="truncate text-soft">
        {LABELS[stage.stage] ?? stage.stage} {stage.cache_hit && <span aria-label="cache hit">⚡</span>}
      </span>
      <span className="relative h-2.5">
        <span
          className={`absolute inset-y-0 rounded-r ${stage.model && !stage.cache_hit ? 'bg-remote' : 'bg-local'}`}
          style={{ left: `${Math.min(left, 100 - width)}%`, width: `${width}%` }}
        />
      </span>
      <span className="text-right font-mono text-ink tabular-nums">{ms(stage.ms)}</span>
    </li>
  )
}
