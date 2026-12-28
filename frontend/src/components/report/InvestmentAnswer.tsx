import { useEffect, useId, useState, type ReactNode } from 'react'
import { api } from '../../services/api'
import { AnswerChart, resolveSeries } from './AnswerChart'
import type { InvestmentAssessment, Report } from '../../types'
import './investment-answer.css'

type Cite = (references: string[]) => ReactNode
type Props = {
  answer: InvestmentAssessment
  cite: Cite
  print?: boolean
  report?: Report
  saved?: Report
  preview?: boolean
  onPreview?: (value?: InvestmentAssessment) => void
}

const labels = {
  amount: 'Amount',
  horizon: 'Holding period',
  position: 'Position',
  goal: 'Goal',
  risk: 'Risk tolerance',
}

const basis = {
  comparison: 'Period comparison',
  observation: 'Recorded figure',
  interpretation: 'Analyst interpretation',
  calculation: 'Calculated from financial statements',
  calculated_change: 'Calculated change from financial statements',
  model: 'Model scenario',
}

function text(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0 && value.length <= 1200
}

export function checkedAssessment(report: Report): InvestmentAssessment | null {
  const a = report.investment_assessment
  if (!a || ![1,2,3].includes(a.version) || !text(a.direct_answer) || !text(a.conclusion)) return null
  const context = a.plan?.context
  if (!context?.profile || !text(context.question) || typeof context.investment !== 'boolean') return null
  if (!Object.values(context.profile).every(value => value == null || text(value))) return null
  if (!Array.isArray(a.uncertainties) || !a.uncertainties.every(text)) return null
  const known = new Set([
    ...report.metrics.map(row => row.metric_id),
    ...report.claims.map(row => row.claim_id),
  ])
  const valid = (refs: string[]) => Array.isArray(refs) && refs.every(ref => known.has(ref))
  if (a.version >= 2) {
    const metrics = new Map(report.metrics.map(row => [row.metric_id, row]))
    if (!valid(a.direct_references ?? []) || (a.lead && !a.direct_references?.length)
      || !Array.isArray(a.sections) || a.sections.length > (a.version === 3 ? 18 : 12)) return null
    if (a.version === 3) {
      const groups = a.opening_sources ?? []
      if (!Array.isArray(groups) || groups.length > 3 ||
        (groups.length > 0 && groups.length !== a.direct_answer.split('\n\n').length) ||
        groups.some(g => !g || !text(g.title) || !valid(g.references) || !g.references.length ||
          g.references.some(ref => !a.direct_references?.includes(ref)))) return null
    }
    for (const section of a.sections) {
      if (!section || !text(section.title) || typeof section.text !== 'string' || !section.text.trim()
        || section.text.length > 1400 || !valid(section.references) || !section.references.length
        || !Array.isArray(section.series) || section.series.length > 6) return null
      for (const series of section.series) {
        if (!resolveSeries(series,metrics) || !series.references.every(ref => section.references.includes(ref))) return null
      }
    }
  }
  if (!Array.isArray(a.fit) || !a.fit.every(item =>
    item && text(item.dimension) && text(item.detail) && valid(item.references))) return null
  const groups = [a.supporting, a.counterpoints, a.context, a.monitoring, a.lead ? [a.lead] : []]
  for (const group of groups) {
    if (!Array.isArray(group)) return null
    for (const signal of group) {
      if (!signal || !text(signal.key) || !text(signal.label) || !text(signal.meaning)
        || !text(signal.fact) || !text(signal.watch) || !Object.hasOwn(basis, signal.basis)
        || !valid(signal.references) || !signal.references.length
        || (signal.period != null && !text(signal.period))) return null
    }
  }
  return a
}

function Profile({ answer }: Pick<Props, 'answer'>) {
  const { profile } = answer.plan.context
  const keys = (Object.keys(labels) as (keyof typeof labels)[]).filter(key => profile[key])
  if (!keys.length) return null
  return <dl className="answer-profile">
    {keys.map(key => <div key={key}><dt>{labels[key]}</dt><dd>{profile[key]}</dd></div>)}
  </dl>
}

function Preview({saved, preview, onPreview, report}: Props) {
  const [pending, setPending] = useState<AbortController>()
  const [failed, setFailed] = useState(false)
  useEffect(() => () => pending?.abort(),[pending])
  if (!saved || !report || !onPreview || saved.investment_assessment?.version !== 1) return null
  async function refresh() {
    if (preview) return onPreview?.()
    if (!saved || !report || pending) return
    const controller = new AbortController()
    setPending(controller)
    setFailed(false)
    try {
      const updated = await api.reviewAnswer(saved,controller.signal)
      if (controller.signal.aborted) return
      if (updated?.version !== 2 ||
        updated.plan.context.question !== saved.investment_assessment?.plan.context.question ||
        !checkedAssessment({...report,investment_assessment:updated})) {
        setFailed(true)
        return
      }
      onPreview?.(updated)
    } catch {
      if (!controller.signal.aborted) setFailed(true)
    } finally {
      if (!controller.signal.aborted) setPending(undefined)
    }
  }
  return <div className="ans-preview">
    <button type="button" disabled={!!pending} onClick={refresh}>
      {pending ? 'Checking saved evidence…' : preview ? 'Show original answer' : 'Rebuild answer from saved evidence'}
    </button>
    {failed && <span role="status">The preview could not load. Your original answer is still here.</span>}
  </div>
}

function EvidenceTrail({ answer, cite, print }: Props) {
  const [expanded, setExpanded] = useState(false)
  const id = useId()
  const rows = [...new Map([
    ...(answer.lead ? [answer.lead] : []),
    ...answer.supporting,
    ...answer.counterpoints,
    ...answer.context,
    ...answer.monitoring,
  ].map(row => [row.key, row])).values()]
  const sections = answer.version >= 2 ? [...(answer.opening_sources ?? []), ...(answer.sections ?? [])] : []
  const count = sections.length || rows.length
  if (!count || print) return null
  return <div className="answer-trail">
    <button type="button" aria-expanded={expanded} aria-controls={id}
      onClick={() => setExpanded(value => !value)}>
      {expanded ? 'Hide' : 'Inspect'} answer evidence ({count})
      <span aria-hidden="true">{expanded ? '−' : '+'}</span>
    </button>
    <div hidden={!expanded} id={id}>
      <p>These findings reflect the saved research cutoff. Changing the valuation slider explores a separate scenario.</p>
      <ul>{sections.length ? sections.map((row,i) => <li key={i}>
        <strong>{row.title}</strong>{cite(row.references)}
      </li>) : rows.map(row => <li key={row.key}>
        <strong>{row.label}</strong>
        <span>{row.period ?? basis[row.basis]}</span>
        {cite(row.references)}
      </li>)}</ul>
    </div>
  </div>
}

function Opening({answer,cite}: Pick<Props,'answer' | 'cite'>) {
  const sources = answer.version === 3 ? answer.opening_sources : undefined
  const direct = answer.direct_references?.length ? answer.direct_references : answer.lead?.references
  if (!sources?.length) {
    return <p className="answer-direct">{answer.direct_answer} {direct?.length ? cite(direct) : null}</p>
  }
  const [lead,...insights] = answer.direct_answer.split('\n\n')
  return <>
    <p className="answer-direct">{lead} {cite(sources[0].references)}</p>
    {!!insights.length && <div className="ans-findings">
      {insights.map((fact,i) => {
        const source = sources[i+1]
        const period = /^(Quarter ended [^:]+|Year ended [^:]+): (.+)$/.exec(fact)
        const detail = period?.[2] ?? fact
        return <div key={source.title}>
          <h3>{source.title}</h3>
          {period && <small>{period[1]}</small>}
          <p>{detail.slice(0,1).toUpperCase() + detail.slice(1)} {cite(source.references)}</p>
        </div>
      })}
    </div>}
  </>
}

export function InvestmentAnswer(props: Props) {
  const {answer, cite, print, report} = props
  const { investment, question } = answer.plan.context
  const sections = answer.sections ?? []
  const metrics = new Map(report?.metrics.map(p => [p.metric_id,p]))
  const charts = sections.filter(section => section.series.length)
  const insights = sections.filter(section => !section.series.length)
  const outlook = insights.filter(item => /^What (could change|to watch)/.test(item.title))
  const legacy = answer.version === 1
  const interpretation = insights.filter(item => ['Why it matters','What this means for you'].includes(item.title))
  const argumentsFor = insights.filter(item => ['The investment case','What supports the outlook'].includes(item.title))
  const risks = insights.filter(item => item.title === 'Risks and counterarguments')
  const featured = new Set([...outlook,...interpretation,...argumentsFor,...risks])
  const details = legacy
    ? [...(investment && answer.lead ? [answer.lead] : []), ...answer.supporting,
      ...answer.counterpoints, ...answer.context].map(row => ({
        title: row.label, text: row.fact + ' ' + row.meaning,
        references:row.references, period:row.period,
      }))
    : insights.filter(item => !featured.has(item)).map(row => ({...row,period:null}))
  const title = investment ? 'Your investment assessment' : 'Answer to your question'
  const fit = answer.fit.filter(item => legacy || item.dimension !== 'Valuation' ||
    !insights.some(note => note.title === 'What the price assumes'))
  const paragraphs = (rows: typeof insights) => rows.map((row,i) =>
    <p key={i}>{row.text} {cite(row.references)}</p>)
  return <section id="assessment" data-edition={answer.version} className="dossier-section answer-sheet" aria-labelledby="answer-title">
    <header className="answer-heading">
      <h2 id="answer-title">{title}</h2>
      {!print && <Preview {...props}/>}
    </header>
    <div className="answer-thesis">
      <Opening answer={answer} cite={cite}/>
      {!!interpretation.length && <div className="answer-interpretation">
        <h3>{interpretation[0].title}</h3>
        {paragraphs(interpretation)}
      </div>}
      {investment && <Profile answer={answer}/>}
      {print ? <p className="ans-request">{question}</p> :
        <details className="ans-request"><summary>Original question</summary><p>{question}</p></details>}
    </div>
    {(argumentsFor.length > 0 || risks.length > 0) && <div className="ans-arguments">
      {[argumentsFor, risks].map(rows => rows.length > 0 && <div key={rows[0].title}
        className={rows === risks ? 'ans-counter' : undefined}>
        <h3>{rows[0].title}</h3>
        {paragraphs(rows)}
      </div>)}
    </div>}
    {charts.length > 0 && <>
      <div className="ans-caption">
        <h3>Performance over time</h3>
        <span>{!print && 'Select a measure to change the chart. '}
          {charts.some(block => block.series.some(row => row.change.endsWith(' pp'))) && 'pp = percentage points'}
        </span>
      </div>
      <div className="ans-charts">
        {charts.map(section => <AnswerChart key={section.title} section={section}
          metrics={metrics} cite={cite} print={print}/>)}
      </div>
    </>}
    {details.length > 0 && <div className="ans-notes">
      {details.map((row,i) => <div key={i}>
        <h3>{row.title}</h3>
        {row.period && <small>{row.period}</small>}
        <p>{row.text} {cite(row.references)}</p>
      </div>)}
    </div>}
    {fit.length > 0 && <div className="answer-fit">
      <h3>How this fits your priorities</h3>
      <dl>{fit.map(item => <div key={item.dimension}>
        <dt>{item.dimension}</dt>
        <dd>{item.detail} {item.references.length > 0 && cite(item.references)}</dd>
      </div>)}</dl>
    </div>}
    {outlook.length ? <div className="ans-outlook">
      <h3>{outlook[0].title}</h3>{paragraphs(outlook)}
    </div> : answer.monitoring.length > 0 && <div className="ans-outlook">
      <h3>What could change the answer</h3>
      <ul>{answer.monitoring.map(item => <li key={item.key}>{item.watch} {cite(item.references)}</li>)}</ul>
    </div>}
    {answer.uncertainties.length > 0 && <aside className="ans-limits">
      {answer.uncertainties.map(note => <p key={note}>{note}</p>)}
    </aside>}
    <EvidenceTrail answer={answer} cite={cite} print={print}/>
  </section>
}
