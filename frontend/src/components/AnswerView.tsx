import type { Answer, Unit, Verdict } from '../api'
import { Inline, Line, splitLine } from './RichText'

const BADGES = {
  supported: { icon: '✓', label: 'Supported by its source', color: 'text-good' },
  unsupported: { icon: '⚠', label: 'Not supported by its source', color: 'text-warn' },
  unverified: { icon: '?', label: 'Could not be checked', color: 'text-faint' },
}

type Focus = (sourceId: string, unit: number | null) => void

export function StreamingAnswer({ text }: { text: string }) {
  const lines = text.split('\n').filter((line) => line.trim())
  return (
    <div className="leading-relaxed">
      {lines.map((line, index) => {
        const parts = splitLine(line)
        return (
          <Line key={index} parts={parts}>
            <span className={index === lines.length - 1 ? 'caret' : ''}>
              <Inline text={parts.body} />
            </span>
          </Line>
        )
      })}
    </div>
  )
}

type Props = {
  answer: Answer
  verdicts: Verdict[] | null
  focusedUnit: number | null
  onFocus: Focus
}

export function CheckedAnswer({ answer, verdicts, focusedUnit, onFocus }: Props) {
  // units that came from one answer line are laid out together again
  const lines = new Map<number, { unit: Unit; index: number }[]>()
  answer.units.forEach((unit, index) => {
    lines.set(unit.line, [...(lines.get(unit.line) ?? []), { unit, index }])
  })
  const verdictOf = new Map(verdicts?.map((verdict) => [verdict.i, verdict]))

  return (
    <div className="leading-relaxed">
      {[...lines.entries()].map(([line, items]) => {
        const first = splitLine(items[0].unit.text)
        return (
          <Line key={line} parts={first}>
            {items.map(({ unit, index }, position) => (
              <UnitView
                key={index}
                unit={unit}
                body={position === 0 ? first.body : unit.text}
                verdict={verdictOf.get(index)}
                focused={focusedUnit === index}
                onFocus={(sourceId) => onFocus(sourceId, index)}
              />
            ))}
          </Line>
        )
      })}
    </div>
  )
}

type UnitProps = {
  unit: Unit
  body: string
  verdict: Verdict | undefined
  focused: boolean
  onFocus: (sourceId: string) => void
}

function UnitView({ unit, body, verdict, focused, onFocus }: UnitProps) {
  const badge = verdict && BADGES[verdict.status]
  const cited = unit.cites.length > 0
  let style = 'rounded px-0.5 transition-colors'
  if (cited) style += ' cursor-pointer hover:bg-raised'
  if (focused) style += ' bg-local/15'
  if (unit.uncited) style += ' text-faint'
  return (
    <span
      className={style}
      title={unit.uncited ? 'No source was cited for this sentence' : undefined}
      onClick={cited ? () => onFocus(verdict?.source ?? unit.cites[0]) : undefined}
    >
      <Inline text={body} onCite={onFocus} />
      {badge && (
        <span
          role="img"
          aria-label={badge.label}
          title={badge.label}
          className={`ml-0.5 text-xs font-semibold ${badge.color}`}
        >
          {badge.icon}
        </span>
      )}{' '}
    </span>
  )
}
