import { useEffect, useState, type ReactNode } from 'react'
import { getResults, type AnswerRun, type GateRun, type Results } from '../api'
import { ColdWarmChart, IntervalChart } from '../components/charts'
import { ms, retrieverName, SET_NAMES, usd } from '../format'

const STAGE_NAMES: Record<string, string> = {
  embed: 'Embed question',
  retrieve: 'Search articles',
}

const ANSWER_METRICS: Record<string, { label: string; meaning: string }> = {
  cited_gold_rate: {
    label: 'Cites a correct article',
    meaning: 'answered questions citing at least one article the expert used',
  },
  supported_unit_rate: {
    label: 'Claims supported',
    meaning: 'cited sentences the verifier found in their source',
  },
  uncited_unit_rate: {
    label: 'Sentences without a source',
    meaning: 'lower is better; lead-ins are not counted',
  },
  invalid_citation_rate: {
    label: 'Broken citations',
    meaning: 'markers naming a source that was never given; lower is better',
  },
  not_covered_rate: {
    label: 'Model declined',
    meaning: 'questions past the gate where the model found no answer in the sources',
  },
  token_f1: {
    label: 'Word overlap (F1)',
    meaning: "shared words with the expert's answer",
  },
}

export function ResultsPage({ online }: { online: boolean }) {
  const [results, setResults] = useState<Results | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!online) return
    setFailed(false)
    getResults().then(setResults, () => setFailed(true))
  }, [online])

  if (!results) {
    return (
      <p className="p-10 text-center text-soft">
        {failed ? 'The results could not be loaded.' : 'Loading results…'}
      </p>
    )
  }

  const sets = [...new Set(results.retrieval.map((run) => run.qa_set))]
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-[900px] px-6 py-10">
        <h1 className="text-2xl font-semibold tracking-tight">What was measured</h1>
        <p className="mt-2 max-w-[65ch] text-soft">
          Every number here is read from a saved run in <code className="font-mono">runs/</code>.
          Brackets are 95% bootstrap intervals: with 200 questions per set, small differences are
          often luck.
        </p>

        <Section title="Finding the right article">
          <p className="mb-6 max-w-[65ch] text-sm text-soft">
            Recall@5: the share of questions with a correct article in the top five. Plain dense
            search is the default. Adding keyword search or a reranker gave no gain that holds up,
            and the larger reranker is several times slower.
          </p>
          <div className="flex flex-col gap-8">
            {sets.map((set) => (
              <div key={set}>
                <h3 className="mb-2 text-sm font-semibold">{SET_NAMES[set]}</h3>
                <IntervalChart
                  rows={results.retrieval
                    .filter((run) => run.qa_set === set)
                    .map((run) => ({
                      label: retrieverName(run.name),
                      value: run['recall_any@5'],
                    }))}
                />
              </div>
            ))}
          </div>
          <RetrievalTable results={results} />
        </Section>

        <Section title="Answer quality">
          {Object.keys(results.answers).length === 0 && <NotRun />}
          {Object.entries(results.answers).map(([set, run]) => (
            <AnswerSection key={set} set={set} run={run} />
          ))}
        </Section>

        <Section title="Knowing when not to answer">
          {results.gate ? <GateSection gate={results.gate} /> : <NotRun />}
        </Section>

        <Section title="What caching saves">
          {results.cache ? (
            <>
              <p className="mb-4 max-w-[65ch] text-sm text-soft">
                Median time per question on this laptop, first ask against repeat. Cold model time
                is network time from the day of the answer run.
              </p>
              <ColdWarmChart
                rows={[
                  ...Object.entries(results.cache.retrieval.stages).map(([stage, times]) => ({
                    label: STAGE_NAMES[stage] ?? stage,
                    ...times,
                  })),
                  ...(results.cache.end_to_end
                    ? [
                        {
                          ...results.cache.end_to_end,
                          label: `Whole answer (${results.cache.end_to_end.n} questions)`,
                        },
                      ]
                    : []),
                ]}
              />
            </>
          ) : (
            <NotRun />
          )}
        </Section>
      </div>
    </div>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-12 border-t border-line pt-8">
      <h2 className="mb-3 text-lg font-semibold">{title}</h2>
      {children}
    </section>
  )
}

const NotRun = () => <p className="text-sm text-faint">Not measured yet: there is no saved run.</p>

function RetrievalTable({ results }: { results: Results }) {
  return (
    <details className="mt-6 text-sm">
      <summary className="cursor-pointer text-soft hover:text-ink">All retrieval numbers</summary>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-xs tabular-nums">
          <thead className="text-faint">
            <tr>
              {['Set', 'Search', 'Recall@5', 'nDCG@10', 'MRR', 'p50', 'p95', 'Commit'].map(
                (heading) => (
                  <th key={heading} className="py-2 pr-4 font-normal">
                    {heading}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody className="font-mono">
            {results.retrieval.map((run) => (
              <tr key={`${run.qa_set}-${run.name}`} className="border-t border-line">
                <td className="py-2 pr-4 font-sans">{SET_NAMES[run.qa_set]}</td>
                <td className="pr-4 font-sans">{retrieverName(run.name)}</td>
                <td className="pr-4">{run['recall_any@5'].mean.toFixed(3)}</td>
                <td className="pr-4">{run['ndcg@10'].mean.toFixed(3)}</td>
                <td className="pr-4">{run.mrr.mean.toFixed(3)}</td>
                <td className="pr-4">{ms(run.latency_ms.p50)}</td>
                <td className="pr-4">{ms(run.latency_ms.p95)}</td>
                <td className="text-faint">{run.git}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

function AnswerSection({ set, run }: { set: string; run: AnswerRun }) {
  const { summary } = run
  const rows = Object.entries(ANSWER_METRICS).flatMap(([key, { label }]) => {
    const value = summary.metrics[key]
    return value ? [{ label, value }] : []
  })
  return (
    <div className="mb-10">
      <h3 className="text-sm font-semibold">{SET_NAMES[set]}</h3>
      <p className="mt-1 mb-4 max-w-[65ch] text-sm text-soft">
        {summary.n_answered} of {summary.n} questions answered by{' '}
        <span className="font-mono text-[13px]">{run.model}</span>. The verifier is itself a model
        and was not checked against people.
      </p>
      <p className="mb-4 max-w-[65ch] text-sm text-soft">
        This run is capped at {run.n_planned} of the set's {run.n_in_set} questions, because the free
        tier allows only 20 answers a day.
      </p>
      {summary.n < run.n_planned && (
        <p className="mb-4 max-w-[65ch] text-sm font-semibold">
          Not finished: {summary.n} of {run.n_planned} so far. Too early to draw conclusions.
        </p>
      )}
      <dl className="mb-6 flex flex-wrap gap-x-10 gap-y-4">
        {summary.latency_ms.total && (
          <>
            <Figure label="Median time to a checked answer" value={ms(summary.latency_ms.total.p50)} />
            <Figure label="95th percentile" value={ms(summary.latency_ms.total.p95)} />
          </>
        )}
        {summary.paid_equiv_usd_per_query !== null && (
          <Figure
            label="Per question at paid prices"
            value={usd(summary.paid_equiv_usd_per_query)}
          />
        )}
      </dl>
      <IntervalChart rows={rows} />
      <ul className="mt-4 text-xs text-faint">
        {Object.values(ANSWER_METRICS).map(({ label, meaning }) => (
          <li key={label}>
            <span className="text-soft">{label}:</span> {meaning}
          </li>
        ))}
      </ul>
    </div>
  )
}

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs text-faint">{label}</dt>
      <dd className="mt-0.5 text-2xl font-semibold tabular-nums">{value}</dd>
    </div>
  )
}

function GateSection({ gate }: { gate: GateRun }) {
  const { offtopic } = gate
  const heldOut = Object.entries(gate.false_refusals ?? {}).find(([, row]) => row.held_out)
  return (
    <>
      <p className="max-w-[65ch] text-sm text-soft">
        If no passage reaches a similarity of {gate.threshold.toFixed(3)}, the app refuses without
        calling a model. The cut-off is the 2nd percentile of {gate.n} questions taken from real
        support chats.
      </p>
      <dl className="mt-5 flex flex-wrap gap-x-10 gap-y-4">
        {offtopic && (
          <Figure label="Off-topic questions refused" value={`${offtopic.caught} of ${offtopic.n}`} />
        )}
        {heldOut && (
          <Figure
            label={`Real questions refused by mistake (${SET_NAMES[heldOut[0]]}, held out)`}
            value={`${heldOut[1].refused} of ${heldOut[1].n}`}
          />
        )}
      </dl>
      {heldOut && (
        <p className="mt-5 max-w-[65ch] text-sm text-soft">
          The first attempt used questions a model had written from the articles. They sit so close
          to the articles that the same rule gave a cut-off refusing{' '}
          {heldOut[1].refused_at_synthetic_threshold} of {heldOut[1].n} real questions.
        </p>
      )}
      {offtopic && (
        <details className="mt-5 text-sm">
          <summary className="cursor-pointer text-soft hover:text-ink">
            The {offtopic.n} off-topic questions
          </summary>
          <ul className="mt-3 text-xs">
            {[...offtopic.questions]
              .sort((a, b) => b.best - a.best)
              .map((item) => (
                <li key={item.question} className="flex gap-4 border-t border-line py-1.5">
                  <span className="font-mono tabular-nums">{item.best.toFixed(3)}</span>
                  <span className="flex-1 text-soft">{item.question}</span>
                  <span className={item.caught ? 'text-faint' : 'text-warn'}>
                    {item.caught ? 'refused' : '⚠ let through'}
                  </span>
                </li>
              ))}
          </ul>
        </details>
      )}
    </>
  )
}
