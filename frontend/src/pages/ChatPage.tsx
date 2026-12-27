import { useEffect, useRef, useState } from 'react'
import { getExamples } from '../api'
import { CheckedAnswer, StreamingAnswer } from '../components/AnswerView'
import { SourcesPanel } from '../components/SourcesPanel'
import { Trace } from '../components/Trace'
import type { Turn } from '../useChat'

const WAITING: Record<string, string> = {
  rewrite: 'Searching the help center…',
  embed: 'Searching the help center…',
  retrieve: 'Checking the closest article…',
  gate: 'Reading the sources…',
}

type Focus = { turn: number; source: string; unit: number | null }

type Props = {
  turns: Turn[]
  busy: boolean
  online: boolean
  onAsk: (question: string) => void
}

export function ChatPage({ turns, busy, online, onAsk }: Props) {
  const [focus, setFocus] = useState<Focus | null>(null)
  const bottom = useRef<HTMLDivElement>(null)
  const last = turns.length - 1
  const lastTurn = turns[last]

  useEffect(() => {
    setFocus(null)
  }, [turns.length])

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' })
  }, [turns.length, lastTurn?.streamed, lastTurn?.answer, lastTurn?.done, lastTurn?.error])

  // the panel follows the answer being looked at, or the newest one
  const shown = turns[focus?.turn ?? last]
  const cited = shown?.answer ? new Set(shown.answer.units.flatMap((unit) => unit.cites)) : null
  const verdict = shown?.verdicts?.find((item) => item.i === focus?.unit) ?? null

  return (
    <div className="mx-auto flex h-full max-w-[1400px]">
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto px-6">
          <div className="mx-auto max-w-[720px] py-8">
            {turns.length === 0 && <Welcome online={online} onAsk={onAsk} />}
            {turns.map((turn, index) => (
              <TurnView
                key={index}
                turn={turn}
                focusedUnit={focus?.turn === index ? focus.unit : null}
                onFocus={(source, unit) => setFocus({ turn: index, source, unit })}
              />
            ))}
            <div ref={bottom} />
          </div>
        </div>
        <Composer busy={busy} online={online} followUp={turns.length > 0} onAsk={onAsk} />
      </section>

      {shown && shown.sources.length > 0 && (
        <aside className="hidden w-[400px] shrink-0 overflow-y-auto border-l border-line px-5 py-6 lg:block">
          <h2 className="mb-3 text-sm font-semibold">
            Sources
            <span className="ml-2 font-normal text-faint">best passage of each article</span>
          </h2>
          <SourcesPanel
            sources={shown.sources}
            cited={cited}
            focused={focus && { source: focus.source, verdict }}
          />
        </aside>
      )}
    </div>
  )
}

function Welcome({ online, onAsk }: { online: boolean; onAsk: (question: string) => void }) {
  const [examples, setExamples] = useState<string[]>([])
  useEffect(() => {
    if (online) getExamples().then(setExamples, () => setExamples([]))
  }, [online])

  return (
    <div className="pt-[12vh]">
      <h1 className="text-3xl font-semibold tracking-tight text-balance">
        Ask the Wix help center
      </h1>
      <p className="mt-3 max-w-[56ch] text-soft">
        Answers come only from 6,221 help articles indexed on this laptop. Every sentence links to
        its source, and every step shows what it cost.
      </p>
      <div className="mt-8 grid gap-2 sm:grid-cols-2">
        {examples.map((question) => (
          <button
            key={question}
            type="button"
            onClick={() => onAsk(question)}
            className="rounded-lg border border-line bg-panel px-4 py-3 text-left text-sm text-soft transition-colors hover:border-faint hover:text-ink"
          >
            {question}
          </button>
        ))}
      </div>
    </div>
  )
}

type TurnProps = {
  turn: Turn
  focusedUnit: number | null
  onFocus: (source: string, unit: number | null) => void
}

function TurnView({ turn, focusedUnit, onFocus }: TurnProps) {
  const { answer, streamed, error, done } = turn
  const waiting = !answer && !streamed && !error
  return (
    <article className="mb-10">
      <h2 className="text-lg font-semibold break-words">{turn.question}</h2>
      {turn.rewritten && (
        <p className="mt-1 text-sm text-faint">
          Searched as: <span className="text-soft">{turn.rewritten}</span>
        </p>
      )}
      <div className="mt-3" aria-live="polite">
        {waiting && (
          <p className="animate-pulse text-sm text-faint">
            {WAITING[turn.stage ?? ''] ?? 'Working…'}
          </p>
        )}
        {!answer && streamed && <StreamingAnswer text={streamed} />}
        {answer?.abstained && <Abstained reason={answer.reason} text={answer.text} />}
        {answer && !answer.abstained && (
          <CheckedAnswer
            answer={answer}
            verdicts={turn.verdicts}
            focusedUnit={focusedUnit}
            onFocus={onFocus}
          />
        )}
      </div>
      {error && (
        <p role="alert" className="mt-3 rounded-lg border border-bad/40 bg-bad/10 px-3.5 py-2.5 text-sm">
          The answer stopped here. {error}
        </p>
      )}
      {done && <Trace done={done} />}
    </article>
  )
}

function Abstained({ reason, text }: { reason: string | null; text: string }) {
  const why =
    reason === 'gate'
      ? 'No article was close enough to the question, so no answer was attempted.'
      : 'The model read the five closest articles and none of them had the answer.'
  return (
    <div className="rounded-lg border border-line bg-panel px-4 py-3">
      <p>{text}</p>
      <p className="mt-1 text-sm text-faint">{why}</p>
    </div>
  )
}

type ComposerProps = {
  busy: boolean
  online: boolean
  followUp: boolean
  onAsk: (question: string) => void
}

function Composer({ busy, online, followUp, onAsk }: ComposerProps) {
  const [text, setText] = useState('')
  const ready = online && !busy && text.trim() !== ''

  const submit = () => {
    if (!ready) return
    onAsk(text.trim())
    setText('')
  }

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault()
        submit()
      }}
      className="px-6 pb-6"
    >
      <div className="mx-auto flex max-w-[720px] items-end gap-2 rounded-xl border border-line bg-panel p-2 focus-within:border-faint">
        <textarea
          value={text}
          rows={1}
          autoFocus
          aria-label="Your question"
          placeholder={followUp ? 'Ask a follow-up' : 'Ask a question about Wix'}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              submit()
            }
          }}
          className="field-sizing-content max-h-40 min-h-9 flex-1 resize-none bg-transparent px-2.5 py-1.5 outline-none placeholder:text-faint"
        />
        <button
          type="submit"
          disabled={!ready}
          className="h-9 rounded-lg bg-ink px-4 text-sm font-semibold text-page transition-opacity disabled:opacity-30"
        >
          {busy ? 'Answering' : 'Ask'}
        </button>
      </div>
    </form>
  )
}
