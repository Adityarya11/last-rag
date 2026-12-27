import { useEffect, useState, type ReactNode } from 'react'
import { getHealth, getOptions, type Config, type Health, type Options } from './api'
import { SettingsDrawer } from './components/SettingsDrawer'
import { retrieverName } from './format'
import { ChatPage } from './pages/ChatPage'
import { HowItWorksPage } from './pages/HowItWorksPage'
import { ResultsPage } from './pages/ResultsPage'
import { useChat } from './useChat'

const HEALTH_CHECK_MS = 5000
const TABS = { chat: 'Chat', results: 'Results', how: 'How it works' }
type Tab = keyof typeof TABS

function tabFromHash(): Tab {
  const name = window.location.hash.slice(1)
  return name in TABS ? (name as Tab) : 'chat'
}

export function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash)
  const [health, setHealth] = useState<Health | null>(null)
  const [checked, setChecked] = useState(false)
  const [options, setOptions] = useState<Options | null>(null)
  const [config, setConfig] = useState<Config | null>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const { turns, busy, ask, reset } = useChat(config)
  const online = health?.ready ?? false

  useEffect(() => {
    const onHashChange = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    const check = () =>
      getHealth()
        .then(setHealth, () => setHealth(null))
        .finally(() => setChecked(true))
    check()
    const timer = setInterval(check, HEALTH_CHECK_MS)
    return () => clearInterval(timer)
  }, [])

  useEffect(() => {
    if (!online || options) return
    getOptions().then(
      (loaded) => {
        setOptions(loaded)
        setConfig(loaded.defaults)
      },
      () => setOptions(null),
    )
  }, [online, options])

  const retriever = options?.retrievers.find(
    (option) => option.method === config?.method && option.reranker === config?.reranker,
  )

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-6 border-b border-line px-6 py-3">
        <a href="#chat" className="font-mono text-sm font-semibold">
          last-rag
        </a>
        <nav className="flex gap-1 text-sm">
          {Object.entries(TABS).map(([name, label]) => (
            <a
              key={name}
              href={`#${name}`}
              aria-current={tab === name ? 'page' : undefined}
              className={`rounded-md px-3 py-1.5 whitespace-nowrap transition-colors ${
                tab === name ? 'bg-raised text-ink' : 'text-soft hover:text-ink'
              }`}
            >
              {label}
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2 text-sm">
          {tab === 'chat' && turns.length > 0 && (
            <button
              type="button"
              onClick={reset}
              className="rounded-md px-3 py-1.5 whitespace-nowrap text-soft hover:bg-raised hover:text-ink"
            >
              New chat
            </button>
          )}
          <button
            type="button"
            disabled={!options}
            onClick={() => setSettingsOpen(true)}
            className="rounded-md border border-line px-3 py-1.5 whitespace-nowrap text-soft hover:bg-raised hover:text-ink disabled:opacity-40"
          >
            {retriever ? `Search: ${retrieverName(retriever.name)}` : 'Settings'}
          </button>
        </div>
      </header>

      {checked && !health && (
        <Notice>
          The backend is offline. Start it with{' '}
          <code className="font-mono">uv run --no-sync python -m lastrag.server</code>; this page
          reconnects by itself.
        </Notice>
      )}
      {health && !health.key_present && (
        <Notice>
          There is no GEMINI_API_KEY in .env, so only answers already in the cache will work.
        </Notice>
      )}

      <main className="min-h-0 flex-1">
        {tab === 'chat' && <ChatPage turns={turns} busy={busy} online={online} onAsk={ask} />}
        {tab === 'results' && <ResultsPage online={online} />}
        {tab === 'how' && <HowItWorksPage />}
      </main>

      {settingsOpen && options && config && (
        <SettingsDrawer
          options={options}
          config={config}
          onChange={setConfig}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </div>
  )
}

function Notice({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="border-b border-warn/30 bg-warn/10 px-6 py-2.5 text-sm">
      {children}
    </p>
  )
}
