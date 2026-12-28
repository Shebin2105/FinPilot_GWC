import type { ReactNode } from 'react'
import type { Metric, Report } from '../../types'
import { date } from '../../utils/display'
import { financial, frequencyData, signed, yearlyChange } from '../../utils/financial'
import './briefing.css'

type BriefingProps = {
  report: Report
  cite: (references: string[]) => ReactNode
  paper?: boolean
  open?: (point: Metric) => void
}

const measures = ['Revenue', 'Net income', 'Net margin', 'Operating cash flow', 'Free cash flow']

// Each column represents a single period. Never fill a missing row with an older observation.
function financialRows(report: Report) {
  const statements = report.metrics.filter(point =>
    point.kind !== 'scenario' && point.period?.end && Number.isFinite(Date.parse(point.period.end))
  )
  for (const frequency of ['annual', 'quarterly']) {
    const points = frequencyData(statements, measures, frequency)
    const current = points.at(-1)?.period?.end
    if (!current) continue
    const rows = measures.flatMap(name => {
      const point = points.find(item => item.metric === name && item.period?.end === current)
      if (!point) return []
      const change = yearlyChange(report, point)
      const comparable = change && Number.isFinite(change.amount) && points.includes(change.prior)
      return [{ point, change: comparable ? change : undefined }]
    })
    const priorDates = new Set(rows.flatMap(row => row.change ? [row.change.prior.period!.end] : []))
    return { rows, frequency, current, prior: priorDates.size === 1 ? [...priorDates][0] : undefined }
  }
}

function Figures({ report, cite, open, paper }: BriefingProps) {
  const snapshot = financialRows(report)
  if (!snapshot) return null
  const { rows, frequency, current, prior } = snapshot
  const compared = rows.some(row => row.change)
  const percentagePoints = rows.some(row => row.change?.unit === 'pp')
  const latest = date(current)
  const baseline = prior ? date(prior) : 'Prior year'
  function figure(point: Metric) {
    const amount = financial(point.value, point.unit)
    if (paper || !open) return <>{amount} {cite([point.metric_id])}</>
    return <button type="button" className="brief-figure" aria-haspopup="dialog"
      aria-label={'Inspect ' + point.metric + ', ' + date(point.period?.end) + ', ' + amount}
      onClick={() => open(point)}>{amount}</button>
  }
  return <div className="brief-financials">
    <table>
      <caption>Business performance <span>{frequency === 'annual' ? 'Fiscal years' : 'Quarters'} ending</span></caption>
      <thead><tr>
        <th scope="col">Measure</th>
        {compared && <th scope="col">{baseline}</th>}
        <th scope="col">{latest}</th>
        {compared && <th scope="col">Year over year</th>}
      </tr></thead>
      <tbody>
        {rows.map(({ point, change }) =>
          <tr key={point.metric_id}>
            <th scope="row">{point.metric}</th>
            {compared && <td data-period={baseline}>
              {change ? <>{!prior && <small>{date(change.prior.period?.end)}</small>}{figure(change.prior)}</> : '—'}
            </td>}
            <td className="brief-latest" data-period={latest}>{figure(point)}</td>
            {compared && <td data-period="Year over year">
              {change ? <strong className={change.amount < 0 ? 'brief-fall' : change.amount > 0 ? 'brief-rise' : ''}>
                {signed(change.amount, change.unit)}
              </strong> : '—'}
            </td>}
          </tr>
        )}
      </tbody>
    </table>
    <div className="brief-key">
      {!paper && open && <span>Select a figure to inspect its source.</span>}
      {percentagePoints && <span>pp = percentage points.</span>}
      {rows.some(row => !row.change) && <span>{compared ? '— No comparable change.' : 'No year-over-year comparison available.'}</span>}
    </div>
  </div>
}

function sentences(text = '') {
  return text.trim().split(/(?<!\bInc\.|\bLtd\.|\bCorp\.|\bCo\.|\bU\.S\.)(?<=[.!?])\s+(?=[A-Z])/)
    .filter(sentence => sentence && !/^The research is incomplete in:/i.test(sentence))
}

function Observations({ report, cite }: BriefingProps) {
  const topics = [
    { role: 'valuation', topic: 'Valuation', label: 'Valuation', priority: /fair value|share.price comparison|intrinsic value/i },
    { role: 'risk', topic: 'Main risks', label: 'Material risks', priority: /drawdown|refinanc|funding|exposure|constrain/i },
  ]
  return <dl className="brief-observations">
    {topics.map(({ role, topic, label, priority }) => {
      const item = report.executive_summary.find(entry => entry.topic === topic)
      const section = report.sections.find(entry => entry.specialist === role)
      const note = report.analysis?.find(entry => entry.scope === role)
      if (!section && !item && !note) return null
      const parts = sentences(item?.text)
      const selected = parts.find(part => priority.test(part)) ?? parts[0]
      const finding = selected || note?.interpretation
      const refs = selected ? item?.references : note?.references
      return <div key={role}>
        <dt>{section ? <a href={'#' + role}>{label}</a> : label}</dt>
        <dd>{finding || 'No conclusion was recorded.'} {refs && cite(refs)}</dd>
        {!selected && note?.uncertainty && <dd>{note.uncertainty}</dd>}
      </div>
    })}
  </dl>
}

export function Briefing(props: BriefingProps) {
  const { report, cite } = props
  const lead = report.executive_summary.find(item => /^Overall (takeaway|assessment)$/i.test(item.topic))
  const interpretation = report.analysis?.find(item => item.scope === 'synthesis')
  const business = report.executive_summary.find(item => item.topic === 'Business performance')
  const fallback = /^Research on .* requested areas\./.test(report.summary) ? '' : report.summary
  const text = lead?.text || interpretation?.interpretation || business?.text || fallback
  const references = lead?.references ?? interpretation?.references ?? business?.references ?? []
  const [headline, ...remaining] = sentences(text)
  return <div className="executive-brief">
    <h2>Executive overview</h2>
    {headline && <p className="brief-lead">{headline} {cite(references)}</p>}
    {!lead && interpretation?.uncertainty && <p>{interpretation.uncertainty}</p>}
    {!!remaining.length && (lead || interpretation || !business) && <details className="brief-more" open={props.paper}>
      <summary>Further context</summary>
      {remaining.map((sentence, index) => <p key={index}>{sentence}</p>)}
      {cite(references)}
    </details>}
    <Figures {...props}/>
    <Observations {...props}/>

  </div>
}
