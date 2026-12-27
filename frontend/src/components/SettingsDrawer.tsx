import { useEffect, useState } from 'react'
import { clearCache, getCacheStats, type CacheStats, type Config, type Options } from '../api'
import { ms, retrieverName, SET_NAMES } from '../format'

const NAMESPACE_LABELS: Record<string, string> = {
  query_embedding: 'Question vectors',
  retrieval: 'Search results',
  llm: 'Gemini responses',
  answer: 'Finished answers',
  highlight: 'Highlighted passages',
}

type Props = {
  options: Options
  config: Config
  onChange: (config: Config) => void
  onClose: () => void
}

export function SettingsDrawer({ options, config, onChange, onClose }: Props) {
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-20 flex justify-end bg-black/50" onClick={onClose}>
      <section
        role="dialog"
        aria-label="Settings"
        onClick={(event) => event.stopPropagation()}
        className="flex h-full w-full max-w-md flex-col gap-8 overflow-y-auto border-l border-line bg-page p-6"
      >
        <header className="flex items-center justify-between">
          <h2 className="text-lg font-semibold">Settings</h2>
          <button
            type="button"
            autoFocus
            onClick={onClose}
            aria-label="Close settings"
            className="rounded px-2 py-1 text-soft hover:bg-raised hover:text-ink"
          >
            ✕
          </button>
        </header>

        <fieldset>
          <legend className="text-sm font-semibold">How articles are found</legend>
          <p className="mt-1 mb-3 text-xs text-faint">
            Recall@5: how often a correct article is among the five sources, on 200 questions per
            set.
          </p>
          <div className="flex flex-col gap-2">
            {options.retrievers.map((option) => {
              const selected =
                option.method === config.method && option.reranker === config.reranker
              return (
                <label
                  key={option.name}
                  className={`cursor-pointer rounded-lg border p-3 transition-colors ${
                    selected ? 'border-local bg-local/10' : 'border-line hover:bg-raised'
                  }`}
                >
                  <span className="flex items-center gap-2 text-sm">
                    <input
                      type="radio"
                      name="retriever"
                      checked={selected}
                      onChange={() =>
                        onChange({ ...config, method: option.method, reranker: option.reranker })
                      }
                      className="accent-local"
                    />
                    {retrieverName(option.name)}
                  </span>
                  <span className="mt-1.5 flex flex-wrap gap-x-4 pl-6 font-mono text-[11px] text-soft tabular-nums">
                    {Object.entries(option.measured).map(
                      ([set, run]) =>
                        run && (
                          <span key={set}>
                            {SET_NAMES[set]} {run['recall_any@5'].mean.toFixed(3)}
                          </span>
                        ),
                    )}
                    {option.measured.expertwritten && (
                      <span>p50 {ms(option.measured.expertwritten.latency_ms.p50)}</span>
                    )}
                  </span>
                </label>
              )
            })}
          </div>
        </fieldset>

        <CacheSection />
      </section>
    </div>
  )
}

function CacheSection() {
  const [stats, setStats] = useState<CacheStats | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    getCacheStats().then(setStats, () => setFailed(true))
  }, [])

  const clear = (namespace: string) => {
    clearCache(namespace).then(setStats, () => setFailed(true))
  }

  return (
    <section>
      <h3 className="text-sm font-semibold">Caches</h3>
      <p className="mt-1 mb-3 text-xs text-faint">
        Kept in one SQLite file, so they survive a restart. Hits count since the server started.
      </p>
      {failed && <p className="text-sm text-bad">The cache could not be reached.</p>}
      {stats && (
        <>
          <table className="w-full text-xs tabular-nums">
            <thead className="text-left text-faint">
              <tr>
                <th className="pb-1.5 font-normal">Cache</th>
                <th className="pb-1.5 text-right font-normal">Rows</th>
                <th className="pb-1.5 text-right font-normal">Hits</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {Object.entries(stats).map(([namespace, row]) => (
                <tr key={namespace} className="border-t border-line">
                  <td className="py-2 text-soft">{NAMESPACE_LABELS[namespace] ?? namespace}</td>
                  <td className="text-right font-mono">{row.rows}</td>
                  <td className="text-right font-mono">{row.hits}</td>
                  <td className="text-right">
                    <button
                      type="button"
                      disabled={row.rows === 0}
                      onClick={() => clear(namespace)}
                      className="rounded px-1.5 py-0.5 text-faint hover:text-ink disabled:opacity-40"
                    >
                      Clear
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <button
            type="button"
            onClick={() => clear('all')}
            className="mt-4 w-full rounded-lg border border-line py-2 text-sm hover:bg-raised"
          >
            Clear caches
          </button>
        </>
      )}
    </section>
  )
}
