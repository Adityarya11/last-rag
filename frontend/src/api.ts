// Typed calls to the FastAPI backend, one function per route.

export type Stage = {
  stage: string
  ms: number
  cache_hit: boolean
  model: string | null
  input_tokens: number
  output_tokens: number
  cached_tokens: number
  cost_usd: number
  paid_equiv_usd: number
}

export type Source = {
  id: string
  chunk_id: string
  article_id: string
  title: string
  url: string
  text: string
  score: number
}

export type Unit = {
  text: string
  cites: string[]
  invalid: string[]
  connective: boolean
  uncited: boolean
  line: number
}

export type Answer = {
  units: Unit[]
  abstained: boolean
  reason: 'gate' | 'model' | null
  text: string
}

export type Verdict = {
  i: number
  status: 'supported' | 'unsupported' | 'unverified'
  span: [number, number] | null
  source: string | null
}

export type Totals = {
  ms: number
  llm_calls: number
  input_tokens: number
  output_tokens: number
  cost_usd: number
  paid_equiv_usd: number
}

export type Done = {
  trace: Stage[]
  totals: Totals
  gate: { best: number; threshold: number }
}

export type ChatEvent =
  | { name: 'rewrite'; data: { query: string } }
  | { name: 'stage'; data: Stage }
  | { name: 'sources'; data: { sources: Source[] } }
  | { name: 'token'; data: { text: string } }
  | { name: 'answer'; data: Answer }
  | { name: 'verify'; data: { verdicts: Verdict[] } }
  | { name: 'done'; data: Done }
  | { name: 'error'; data: { stage: string; message: string } }

export type Message = { role: 'user' | 'assistant'; text: string }

export type Config = {
  method: string
  reranker: string
  answer_model: string
  use_cache: boolean
}

export type Interval = { mean: number; lo: number; hi: number; n?: number }

export type Percentiles = { p50: number; p95: number; n?: number }

export type RetrievalRun = {
  'recall_any@5': Interval
  'ndcg@10': Interval
  mrr: Interval
  latency_ms: Percentiles
  git: string
  created: string
}

export type RetrieverOption = {
  name: string
  method: string
  reranker: string
  measured: Record<string, RetrievalRun | null>
}

export type Options = {
  retrievers: RetrieverOption[]
  models: string[]
  defaults: Config
}

export type AnswerRun = {
  model: string
  n_planned: number
  n_in_set: number
  git: string
  updated: string
  summary: {
    n: number
    n_answered: number
    n_unverified_units: number
    metrics: Record<string, Interval | null>
    latency_ms: Record<string, Percentiles>
    paid_equiv_usd_per_query: number | null
  }
}

export type GateRun = {
  threshold: number
  percentiles: Record<string, Record<string, number>>
  n: number
  false_refusals?: Record<
    string,
    { n: number; refused: number; held_out: boolean; refused_at_synthetic_threshold: number }
  >
  offtopic?: {
    n: number
    caught: number
    questions: { question: string; kind: string; best: number; caught: boolean }[]
  }
}

export type ColdWarm = { cold: Percentiles; warm: Percentiles }

export type CacheRun = {
  retrieval: { n: number; stages: Record<string, ColdWarm> }
  end_to_end: ({ n: number } & ColdWarm) | null
  created: string
}

export type Results = {
  retrieval: (RetrievalRun & { name: string; qa_set: string })[]
  answers: Record<string, AnswerRun>
  gate: GateRun | null
  cache: CacheRun | null
}

export type CacheStats = Record<string, { rows: number; hits: number; misses: number }>

export type Health = { ready: boolean; key_present: boolean }

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    throw new Error(`${path} answered ${response.status}`)
  }
  return response.json()
}

function postJson(body: unknown, signal?: AbortSignal): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  }
}

export const getHealth = () => getJson<Health>('/api/health')
export const getOptions = () => getJson<Options>('/api/options')
export const getExamples = () => getJson<string[]>('/api/examples')
export const getResults = () => getJson<Results>('/api/results')
export const getCacheStats = () => getJson<CacheStats>('/api/cache/stats')
export const clearCache = (namespace: string) =>
  getJson<CacheStats>('/api/cache/clear', postJson({ namespace }))

// EventSource cannot send a POST, so the event stream is read by hand.
export async function* chat(
  message: string,
  history: Message[],
  config: Config,
  signal: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const response = await fetch('/api/chat', postJson({ message, history, config }, signal))
  if (!response.ok || !response.body) {
    throw new Error(`The server answered ${response.status}`)
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) return
    buffer += value
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() ?? '' // the last block may still be arriving
    for (const block of blocks) {
      const [nameLine, dataLine] = block.split('\n')
      yield {
        name: nameLine.slice('event: '.length),
        data: JSON.parse(dataLine.slice('data: '.length)),
      } as ChatEvent
    }
  }
}
