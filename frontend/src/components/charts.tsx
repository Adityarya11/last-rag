import type { Interval, Percentiles } from '../api'
import { ms } from '../format'

type IntervalRow = { label: string; value: Interval; note?: string }

// A dot for the mean and a bar for the 95% interval, on a 0 to 1 scale.
export function IntervalChart({ rows, from = 0 }: { rows: IntervalRow[]; from?: number }) {
  const x = (value: number) => ((value - from) / (1 - from)) * 100
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((part) => from + part * (1 - from))
  return (
    <div className="text-sm">
      <ul className="flex flex-col">
        {rows.map((row) => (
          <li
            key={row.label}
            title={`${row.label}: ${row.value.mean.toFixed(3)}, 95% interval ${row.value.lo.toFixed(3)} to ${row.value.hi.toFixed(3)}`}
            className="grid grid-cols-[9rem_1fr_9.5rem] items-center gap-4 rounded py-1.5 hover:bg-raised"
          >
            <span className="text-soft">{row.label}</span>
            <span className="relative h-4 border-x border-line">
              <span
                className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded bg-local/60"
                style={{ left: `${x(row.value.lo)}%`, width: `${x(row.value.hi) - x(row.value.lo)}%` }}
              />
              <span
                className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-local ring-2 ring-page"
                style={{ left: `${x(row.value.mean)}%` }}
              />
            </span>
            <span className="font-mono text-xs tabular-nums">
              {row.value.mean.toFixed(3)}{' '}
              <span className="text-faint">
                [{row.value.lo.toFixed(2)}, {row.value.hi.toFixed(2)}]
              </span>
            </span>
          </li>
        ))}
      </ul>
      <div className="mt-1 grid grid-cols-[9rem_1fr_9.5rem] gap-4">
        <span />
        <Axis labels={ticks.map((tick) => tick.toFixed(2))} />
      </div>
    </div>
  )
}

// Evenly spaced labels, each centred on its own position.
function Axis({ labels }: { labels: string[] }) {
  return (
    <span className="relative h-4 font-mono text-[11px] text-faint">
      {labels.map((label, index) => (
        <span
          key={label}
          className="absolute -translate-x-1/2 whitespace-nowrap"
          style={{ left: `${(index / (labels.length - 1)) * 100}%` }}
        >
          {label}
        </span>
      ))}
    </span>
  )
}

const LOG_FLOOR_MS = 0.1
const LOG_CEILING_MS = 1_000_000
const LOG_LABELS = ['0.1 ms', '1 ms', '10 ms', '100 ms', '1 s', '10 s', '100 s', '1000 s']

function logPosition(value: number): number {
  const clamped = Math.min(Math.max(value, LOG_FLOOR_MS), LOG_CEILING_MS)
  const decades = Math.log10(LOG_CEILING_MS / LOG_FLOOR_MS)
  return (Math.log10(clamped / LOG_FLOOR_MS) / decades) * 100
}

type ColdWarmRow = { label: string; cold: Percentiles; warm: Percentiles }

// Cold and warm medians joined by a line. The scale is logarithmic because they
// are often a thousand times apart.
export function ColdWarmChart({ rows }: { rows: ColdWarmRow[] }) {
  return (
    <div className="text-sm">
      <div className="mb-2 flex gap-5 text-xs text-soft">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-remote" /> cold
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-local" /> warm (from cache)
        </span>
      </div>
      <ul>
        {rows.map(({ label, cold, warm }) => {
          const left = logPosition(warm.p50)
          const right = logPosition(cold.p50)
          return (
            <li
              key={label}
              title={`${label}\ncold p50 ${ms(cold.p50)}, p95 ${ms(cold.p95)}\nwarm p50 ${ms(warm.p50)}, p95 ${ms(warm.p95)}`}
              className="grid grid-cols-[9rem_1fr_9.5rem] items-center gap-4 rounded py-1.5 hover:bg-raised"
            >
              <span className="text-soft">{label}</span>
              <span className="relative h-4 border-x border-line">
                <span
                  className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-line"
                  style={{ left: `${left}%`, width: `${right - left}%` }}
                />
                {[
                  { at: right, color: 'bg-remote' },
                  { at: left, color: 'bg-local' },
                ].map((dot) => (
                  <span
                    key={dot.color}
                    className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-page ${dot.color}`}
                    style={{ left: `${dot.at}%` }}
                  />
                ))}
              </span>
              <span className="font-mono text-xs tabular-nums">
                {ms(cold.p50)} → {ms(warm.p50)}
              </span>
            </li>
          )
        })}
      </ul>
      <div className="mt-1 grid grid-cols-[9rem_1fr_9.5rem] gap-4">
        <span />
        <Axis labels={LOG_LABELS} />
      </div>
    </div>
  )
}
