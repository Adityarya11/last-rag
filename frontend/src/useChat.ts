import { useCallback, useRef, useState } from 'react'
import { chat, type Answer, type Config, type Done, type Message, type Source, type Verdict } from './api'

const HISTORY_TURNS = 3

export type Turn = {
  question: string
  rewritten: string | null
  stage: string | null // the last finished stage, while the answer is on its way
  sources: Source[]
  streamed: string
  answer: Answer | null
  verdicts: Verdict[] | null
  done: Done | null
  error: string | null
}

const newTurn = (question: string): Turn => ({
  question,
  rewritten: null,
  stage: null,
  sources: [],
  streamed: '',
  answer: null,
  verdicts: null,
  done: null,
  error: null,
})

function toHistory(turns: Turn[], question: string): Message[] {
  const messages: Message[] = []
  // asking a failed question again is a retry, not a follow-up to it
  const earlier = turns.filter((turn) => turn.answer || turn.question !== question)
  for (const turn of earlier.slice(-HISTORY_TURNS)) {
    // the rewritten question says what "it" meant, which helps the next follow-up
    messages.push({ role: 'user', text: turn.rewritten ?? turn.question })
    if (turn.answer) {
      messages.push({ role: 'assistant', text: turn.answer.text })
    }
  }
  return messages
}

export function useChat(config: Config | null) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const request = useRef<AbortController | null>(null)

  const ask = useCallback(
    async (question: string) => {
      if (!config || busy) return
      const controller = new AbortController()
      request.current = controller
      setBusy(true)
      setTurns([...turns, newTurn(question)])

      const update = (change: (turn: Turn) => Partial<Turn>) => {
        if (controller.signal.aborted) return
        setTurns((all) => {
          const last = all[all.length - 1]
          return [...all.slice(0, -1), { ...last, ...change(last) }]
        })
      }

      try {
        for await (const event of chat(question, toHistory(turns, question), config, controller.signal)) {
          switch (event.name) {
            case 'rewrite':
              update(() => ({ rewritten: event.data.query }))
              break
            case 'stage':
              update(() => ({ stage: event.data.stage }))
              break
            case 'sources':
              update(() => ({ sources: event.data.sources }))
              break
            case 'token':
              update((turn) => ({ streamed: turn.streamed + event.data.text }))
              break
            case 'answer':
              update(() => ({ answer: event.data }))
              break
            case 'verify':
              update(() => ({ verdicts: event.data.verdicts }))
              break
            case 'done':
              update(() => ({ done: event.data }))
              break
            case 'error':
              update(() => ({ error: event.data.message }))
          }
        }
        // a stream that just stops means the server went away
        update((turn) => (turn.done || turn.error ? {} : { error: 'The connection was lost.' }))
      } catch (error) {
        update(() => ({ error: error instanceof Error ? error.message : String(error) }))
      } finally {
        if (request.current === controller) setBusy(false)
      }
    },
    [config, busy, turns],
  )

  const reset = useCallback(() => {
    request.current?.abort()
    request.current = null
    setTurns([])
    setBusy(false)
  }, [])

  return { turns, busy, ask, reset }
}
