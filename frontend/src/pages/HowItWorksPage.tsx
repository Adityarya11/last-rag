type Step = {
  name: string
  where: 'laptop' | 'Gemini' | 'code'
  text: string
  cache?: string
}

const STEPS: Step[] = [
  {
    name: 'Rewrite the question',
    where: 'Gemini',
    text: 'Only for follow-ups. “How do I undo that?” becomes a question that makes sense alone. If it fails, the previous question is put in front instead.',
    cache: 'Gemini responses',
  },
  {
    name: 'Embed the question',
    where: 'laptop',
    text: 'embeddinggemma-2 turns the question into 768 numbers on the GPU.',
    cache: 'question vectors',
  },
  {
    name: 'Search the articles',
    where: 'laptop',
    text: 'LanceDB compares it with every article section. The best section of each of the top five articles, with the section before and after it, becomes S1 to S5.',
    cache: 'search results',
  },
  {
    name: 'Relevance gate',
    where: 'code',
    text: 'If even the closest passage is too far from the question, the app refuses here. No model is called.',
  },
  {
    name: 'Write the answer',
    where: 'Gemini',
    text: 'The model sees only the five passages and must end every sentence with its source. It may also say the sources do not cover the question.',
    cache: 'finished answers',
  },
  {
    name: 'Read the citations',
    where: 'code',
    text: 'The answer is split into sentences and steps. Citations to sources that do not exist are removed and counted.',
  },
  {
    name: 'Check the claims',
    where: 'Gemini',
    text: 'A second, cheaper model reads each cited sentence next to its source and says whether the source supports it.',
    cache: 'Gemini responses',
  },
  {
    name: 'Find the passage',
    where: 'laptop',
    text: 'The embedding model picks the sentence in the source closest to each claim. That is what lights up when you click a sentence.',
    cache: 'highlighted passages',
  },
]

const WHERE = {
  laptop: { label: 'this laptop', dot: 'bg-local' },
  Gemini: { label: 'Gemini API', dot: 'bg-remote' },
  code: { label: 'plain code', dot: 'bg-faint' },
}

export function HowItWorksPage() {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-[760px] px-6 py-10">
        <h1 className="text-2xl font-semibold tracking-tight">From question to checked answer</h1>
        <p className="mt-2 max-w-[62ch] text-soft">
          Eight plain functions, called in order. No orchestration framework. Each one is timed, and
          the trace under every answer shows those timings.
        </p>
        <ol className="mt-10">
          {STEPS.map((step, index) => (
            <li key={step.name} className="relative flex gap-5 pb-8 last:pb-0">
              {index < STEPS.length - 1 && (
                <span className="absolute top-8 bottom-0 left-4 w-px bg-line" aria-hidden />
              )}
              <span className="z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line bg-panel font-mono text-sm">
                {index + 1}
              </span>
              <div className="pt-1">
                <h2 className="flex flex-wrap items-center gap-x-3 font-semibold">
                  {step.name}
                  <span className="flex items-center gap-1.5 text-xs font-normal text-faint">
                    <span className={`h-2 w-2 rounded-sm ${WHERE[step.where].dot}`} />
                    {WHERE[step.where].label}
                  </span>
                </h2>
                <p className="mt-1 max-w-[62ch] text-sm leading-relaxed text-soft">{step.text}</p>
                {step.cache && (
                  <p className="mt-1.5 text-xs text-faint">⚡ remembered in: {step.cache}</p>
                )}
              </div>
            </li>
          ))}
        </ol>
        <p className="mt-10 border-t border-line pt-6 text-sm leading-relaxed text-soft">
          The help articles are the public WixQA dataset (Wix.com AI Research, MIT license). They
          are clean and well structured, so results here may not carry over to messier documents.
        </p>
      </div>
    </div>
  )
}
