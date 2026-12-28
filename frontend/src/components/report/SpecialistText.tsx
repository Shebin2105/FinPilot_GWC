import { useContext, useId, useState, type ReactNode } from 'react'
import type { Claim, Metric, Report } from '../../types'
import { date, title } from '../../utils/display'
import { financial } from '../../utils/financial'
import { EditorialNews, withoutReportedHeadlines } from './EditorialNews'
import { StatementFrequency, statementFrequencies, tabulatedChanges } from './FinancialPerformance'
import './specialists.css'

interface SpecialistProps {
  report: Report
  role: string
  cite: (references: string[]) => ReactNode
  paper?: boolean
}

const topics: Record<string, string> = {
  fundamental: 'Business performance',
  technical: 'Price and trading',
  news: 'Recent developments',
  valuation: 'Valuation',
  risk: 'Main risks',
}

const categories: Record<string, [string, RegExp][]> = {
  fundamental: [
    ['Cash flow', /cash flow|cash generation|capital expenditure/i],
    ['Profitability', /margin|profitability|return on/i],
    ['Financial position', /leverage|debt|assets|liquid|liabilit/i],
    ['Revenue and earnings', /revenue|income|sales|earnings|eps/i],
    ['What remains uncertain', /cannot|unclear|unavailable|do not show|too limited/i],
  ],
  technical: [
    ['Historical price performance', /closing price|latest close|price trend cannot|unadjusted/i],
    ['Trading participation', /volume|participation/i],
    ['Volatility', /volatility|price swings/i],
    ['Drawdown', /drawdown|peak.to.trough/i],
    ['Trend and momentum', /RSI|MACD|momentum|moving average|SMA|EMA|trend/i],
    ['Technical limitations', /future|limit|unavailable|quote|reconcil|past trading|discrepancy|stale/i],
  ],
  risk: [
    ['Coverage limits', /not assessed|lack of evidence|does not mean|too limited/i],
    ['Regulatory exposure', /regulat/i],
    ['Operations', /operational|supply chain/i],
    ['Business exposure', /business|compet/i],
    ['Market exposure', /drawdown|volatility|price swings|market risk/i],
    ['Financial exposure', /current ratio|liquid|debt|leverage|liabilit/i],
  ],
}

const riskGroups: Record<string, string> = {
  regulatory: 'Regulatory exposure',
  operational: 'Operations',
  business: 'Business exposure',
  market: 'Market exposure',
  financial: 'Financial exposure',
}

const definitions: Record<string, string> = {
  RSI: 'Relative strength index. This reading weighs gains against losses over 14 sessions.',
  MACD: 'Moving average convergence divergence compares faster and slower price averages.',
  SMA: 'Simple moving average. Each close has equal weight over the selected window.',
  EMA: 'Exponential moving average. Recent closes carry more weight.',
}

function Indicator({ name }: { name: string }) {
  const id = useId()
  const [offset, setOffset] = useState<number>()
  function reveal(node: HTMLElement) {
    const width = Math.min(240, window.innerWidth - 32)
    const left = node.getBoundingClientRect().left
    setOffset(Math.min(0, window.innerWidth - 16 - width - left))
  }
  return <span className="indicator-term" onMouseEnter={e => reveal(e.currentTarget)} onMouseLeave={() => setOffset(undefined)}>
    <button type="button" aria-describedby={id} onFocus={e => reveal(e.currentTarget)}
      onClick={e => reveal(e.currentTarget)} onBlur={() => setOffset(undefined)}
      onKeyDown={event => { if (event.key === 'Escape') setOffset(undefined) }}>
      {name}
    </button>
    <span role="tooltip" id={id} hidden={offset == null} style={{ left: offset }}>{definitions[name]}</span>
  </span>
}

function explain(text: string, role: string, paper?: boolean) {
  if (role !== 'technical' || paper) return text
  return text.split(/\b(RSI|MACD|SMA|EMA)\b/).map((part, i) =>
    Object.hasOwn(definitions, part) ? <Indicator name={part} key={i}/> : part)
}

function groupName(role: string, text: string) {
  return categories[role]?.find(([, pattern]) => pattern.test(text))?.[0] ?? 'Research context'
}

function splitSummary(text: string) {
  return text.trim().split(/(?<=[.!?])\s+(?=[A-Z])/).reduce<string[]>((list, part) => {
    if (list.length && /(?:\bInc|\bCorp|\bLtd|\bU\.S|\bCo|\bMr|\bDr)\.$/.test(list.at(-1)!)) {
      list[list.length - 1] += ' ' + part
    } else if (part) list.push(part)
    return list
  }, [])
}

function inTable(text: string, refs: string[], changes: ReturnType<typeof tabulatedChanges>) {
  return changes.some(({ current, prior }) => {
    if (!refs.includes(current.metric_id) || !refs.includes(prior.metric_id)) return false
    const suffix = '(' + current.period!.label + ' periods ending ' + prior.period!.end + ' and ' + current.period!.end + ').'
    return text.endsWith(suffix) && text.startsWith(current.metric + ' ') &&
      /^(rose|fell|widened|narrowed|was unchanged) from [\d.,%A-Z/ ×-]+ to [\d.,%A-Z/ ×-]+(, a (change|gain|drop) of [\d.,%A-Z/ ×-]+(percentage points)?)? $/
        .test(text.slice(current.metric.length + 1, -suffix.length))
  })
}

// The report summary cites all metrics for a topic as a bundle. Scope the
// deterministic sentences to their own measures, keeping unknown prose intact.
const measureNames: [RegExp, string[]][] = [
  [/^(The closing price moved|A price trend cannot|Prices are unadjusted)/, ['Unadjusted closing price']],
  [/^RSI was /, ['14-session RSI']],
  [/^MACD was /, ['MACD histogram']],
  [/^Average volume over the latest /, ['Recent versus prior 20-session average volume']],
  [/^Short-window signals describe /, ['14-session RSI', 'MACD histogram', 'Recent versus prior 20-session average volume']],
  [/^Current ratio was /, ['Current ratio']],
  [/^Total debt (was|rose|fell) /, ['Total debt']],
  [/^Maximum drawdown, /, ['Maximum drawdown']],
  [/^Annualized volatility, /, ['Annualized volatility']],
]

function relatedReferences(sentence: string, ids: string[], report: Report) {
  const names = measureNames.find(([pattern]) => pattern.test(sentence))?.[1]
  if (!names) return ids
  const matches = report.metrics.filter(item => ids.includes(item.metric_id) && names.includes(item.metric))
  return matches.length ? matches.map(point => point.metric_id) : ids
}

function summaryCopy(text: string, role: string, claims: Claim[], notes: Report['analysis']) {
  // Some snapshots append a verbatim copy of structured analysis to the summary.
  for (const note of notes) {
    const sentences = [note.interpretation, note.uncertainty].filter(Boolean).map(item => item.replace(/\.+$/, '') + '.')
    text = text.replace('Analyst interpretation: ' + sentences.join(' '), '').trim()
  }
  if (role === 'news') {
    const caution = 'A headline alone does not establish any effect on revenue, earnings or the share price.'
    const repeated = notes.some(note => note.uncertainty ===
      'A published headline alone cannot establish a realized effect on revenue, earnings or the share price')
    const copy = withoutReportedHeadlines(repeated ? text.replace(caution, '') : text, claims)
    const normalized = (value: string) => value.trim().replace(/[.]+$/, '')
    const timeline = notes.flatMap(note => [note.interpretation, note.uncertainty]).filter(Boolean).map(normalized)
    return splitSummary(copy).filter(sentence => !timeline.includes(normalized(sentence))).join(' ')
  }
  if (role !== 'technical') return text
  return text.replace('Short-window signals, separate from the price comparison: ', '')
    .replace('RSI, which weighs recent gains against losses over 14 sessions,', 'RSI')
    .replace('MACD, which compares faster and slower price averages,', 'MACD')
    .replace('They describe past trading and are weak guides to future prices.',
      'Short-window signals describe past trading and are weak guides to future prices.')
}

function range(point: Metric) {
  const start = point.period?.start
  const end = point.period?.end ?? point.as_of
  return start && start !== end ? date(start) + ' – ' + date(end) : date(end)
}

function marketMeasures(report: Report, refs: string[]) {
  const points = report.metrics.filter(point => refs.includes(point.metric_id) &&
    point.kind !== 'scenario' && point.value != null && String(point.value).trim() && Number.isFinite(Number(point.value)))
  return ['Annualized volatility', 'Maximum drawdown'].flatMap(name => {
    const series = points.filter(point => point.metric === name && point.period?.end)
    const latest = series.map(point => point.period!.end).sort().at(-1)
    const candidates = series.filter(point => point.period?.end === latest)
    return candidates.length === 1 ? candidates : []
  })
}

function SourceObservation({ claim, cite, paper }: Pick<SpecialistProps, 'cite' | 'paper'> & { claim: Claim }) {
  const [name, values] = claim.statement.split(/: (.+)/)
  return <div className="source-measures">
    <strong>{name}</strong> {cite([claim.claim_id])}
    <ul>{values.split('; ').map((item, i) => <li key={i}>{explain(item, 'technical', paper)}</li>)}</ul>
  </div>
}

export function SpecialistText({ report, role, cite, paper }: SpecialistProps) {
  const selected = useContext(StatementFrequency)
  const frequency = role === 'fundamental' && paper ? statementFrequencies(report)[0] : selected
  const changes = frequency ? tabulatedChanges(report, frequency) : []
  const section = report.sections.find(item => item.specialist === role)
  const claims = report.claims.filter(claim => section?.references.includes(claim.claim_id))
  const notes = report.analysis.filter(item => item.scope === role)
  const rows = new Map<string, ReactNode[]>()
  const summaries = new Map<string, { sentences: Set<string>; references: Set<string> }>()
  const observations: Claim[] = []
  function append(group: string, node: ReactNode) {
    rows.set(group, [...(rows.get(group) ?? []), node])
  }

  for (const entry of report.executive_summary.filter(item => item.topic === topics[role])) {
    const text = summaryCopy(entry.text, role, claims, notes)
    if (role === 'news' && !claims.length && !notes.length &&
      text === 'The available evidence is too limited to draw a conclusion.') continue
    let previous = ''
    for (const sentence of splitSummary(text)) {
      if (inTable(sentence, entry.references, changes)) continue
      if (!paper && role === 'valuation') {
        const shown = report.metrics.filter(point => section?.references.includes(point.metric_id) &&
          entry.references.includes(point.metric_id) && point.value != null)
        if (/^Market capitalization, the market price of all the equity, was [\d.,]+[TBMK]? [A-Z]{3} as of \d{4}-\d{2}-\d{2}\.$/.test(sentence)
          && shown.some(point => point.metric === 'Market capitalization' && sentence.endsWith(point.period?.end + '.'))) continue
        if (sentence === 'The available evidence leaves fair value undetermined.' &&
          !report.metrics.some(point => section?.references.includes(point.metric_id) && point.kind === 'scenario')) continue
      }
      const group = /^(They|This|It|Its) /.test(sentence) && previous ? previous : groupName(role, sentence)
      const row = summaries.get(group) ?? { sentences: new Set<string>(), references: new Set<string>() }
      row.sentences.add(sentence)
      relatedReferences(sentence, entry.references, report).forEach(id => row.references.add(id))
      summaries.set(group, row)
      previous = group
    }
  }
  for (const [group, { sentences, references }] of summaries) {
    append(group, <p>{explain([...sentences].join(' '), role, paper)} {cite([...references])}</p>)
  }
  if (role === 'technical') {
    for (const point of marketMeasures(report, section?.references ?? [])) {
      const group = groupName(role, point.metric)
      if (!summaries.has(group)) append(group, <p>
        {point.metric} <strong>{financial(point.value, point.unit)}</strong> · {range(point)} {cite([point.metric_id])}
      </p>)
    }
  }

  // News analysis is attached to its cited story or presented once as timeline context.
  if (role !== 'news') {
    for (const note of notes) {
      append(groupName(role, note.interpretation), <div className="specialist-note">
        <strong>Analyst interpretation</strong>
        <p>{explain(note.interpretation, role, paper)} {cite(note.references)}</p>
        {note.uncertainty && <p className="specialist-limit"><b>Uncertainty</b> {note.uncertainty}</p>}
      </div>)
    }
    for (const claim of claims) {
      if (claim.kind === 'source_observation' && !claim.implication && !claim.uncertainty &&
        !claim.severity && !claim.assumptions?.length &&
        /^((Annual|Quarterly) statement for the period ended|Technical indicators through) \d{4}-\d{2}-\d{2}: .+/.test(claim.statement)) {
        observations.push(claim)
        continue
      }
      const group = claim.risk_category ? riskGroups[claim.risk_category] ?? title(claim.risk_category) :
        groupName(role, claim.statement)
      append(group, <div className="specialist-note">
        <strong>{title(claim.kind || 'Finding')}{claim.severity ? ' · ' + title(claim.severity) + ' severity' : ''}</strong>
        <p>{explain(claim.statement, role, paper)} {cite([claim.claim_id])}</p>
        {role === 'risk' && claim.kind === 'interpretation' ? <>
          <p><b>Likelihood</b> {claim.likelihood || 'Unknown'} · <b>Potential impact</b> {claim.implication || 'Not established'}</p>
          <p><b>Mitigation</b> {claim.mitigation || 'No mitigating factor verified'}</p>
          <p><b>Monitor</b> {claim.monitoring_indicator || 'No monitoring indicator supplied'}</p>
          {!claim.uncertainty && <p className="specialist-limit">Uncertainty was not assessed.</p>}
        </> : claim.implication && <p><b>Potential significance</b> {claim.implication}</p>}
        {claim.uncertainty && <p className="specialist-limit"><b>Uncertainty</b> {claim.uncertainty}</p>}
        {claim.assumptions?.map((item, i) => <p key={i}><b>Assumption</b> {item}</p>)}
      </div>)
    }
  }

  const order = role === 'technical' ? ['Historical price performance', 'Trend and momentum', 'Trading participation',
    'Volatility', 'Drawdown', 'Research context', 'Technical limitations'] : []
  const headings = [...rows.keys()].sort((a, b) => order.indexOf(a) - order.indexOf(b))
  return <>
    {!!rows.size && <div className="specialist-copy">
      {headings.map(name => <div className="specialist-row" key={name}>
        <h3>{name}</h3>
        <div>{rows.get(name)!.map((node, i) => <div key={i}>{node}</div>)}</div>
      </div>)}
    </div>}
    {!!observations.length && <details className="specialist-records" open={paper}>
      <summary>Source observations ({observations.length})</summary>
      {observations.map(claim => <SourceObservation key={claim.claim_id} claim={claim} cite={cite} paper={paper}/>)}
    </details>}
    {paper && role === 'news' && <EditorialNews report={report} cite={cite}/>}
  </>
}
