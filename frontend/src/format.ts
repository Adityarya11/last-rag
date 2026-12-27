// Numbers and names as they appear on screen.

export function ms(value: number): string {
  if (value >= 1000) return `${(value / 1000).toFixed(1)} s`
  if (value >= 10) return `${Math.round(value)} ms`
  if (value >= 0.1) return `${value.toFixed(1)} ms`
  return '<0.1 ms'
}

export function usd(value: number): string {
  if (value === 0) return '$0'
  return value < 0.01 ? `$${value.toFixed(5)}` : `$${value.toFixed(2)}`
}

export const SET_NAMES: Record<string, string> = {
  expertwritten: 'ExpertWritten',
  simulated: 'Simulated',
}

const RETRIEVER_NAMES: Record<string, string> = {
  'dense|section|html': 'Dense',
  'bm25|section|html': 'BM25',
  'rrf|section|html': 'Hybrid (RRF)',
  'dense|section|html+minilm': 'Dense + MiniLM',
  'dense|section|html+bge': 'Dense + BGE',
}

export const retrieverName = (name: string) => RETRIEVER_NAMES[name] ?? name
