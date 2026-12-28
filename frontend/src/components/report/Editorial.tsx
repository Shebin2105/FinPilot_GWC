import { disputes, monitoringList } from './reader'
import type { ReactNode } from 'react'
import type { DerivedInsight, Metric, Report } from '../../types'
import { date, formatted, metricName, prose, valuationMeaning } from '../../utils/reportFormat'
import { referenceIndex, signed, yearlyChange } from '../../utils/financial'

type Context = {
  cellCite?: (ids:string[]) => ReactNode
  report: Report
  cite: (ids:string[]) => ReactNode
  open?: (metric:Metric) => void
}
const anchors: Record<string,string> = {
  fundamental: 'Financial performance', news: 'Recent developments',
  valuation: 'Valuation', technical: 'Trading', risk: 'Risk', synthesis: 'Synthesis',
}

function indicators(report: Report) {
  // Use the latest single, uncontested observation only. Keep its actual period.
  const names = [
    'Revenue', 'Net income', 'Free cash flow', 'Operating margin',
    'Diluted EPS', 'Total debt', 'Trailing P/E', 'Quote price',
    'Maximum drawdown', 'Annualized volatility',
  ]
  const { resolve } = referenceIndex(report)
  return names.flatMap(name => {
    const options = report.metrics.filter(m => m.metric === name &&
      m.kind !== 'scenario' && m.period?.end && (!report.brief.as_of || m.period.end <= report.brief.as_of) &&
      m.value != null && String(m.value).trim() && Number.isFinite(Number(m.value)) &&
      resolve([m.metric_id]).length)
    const annual = options.filter(m => m.period?.label === 'annual')
    const rows = (annual.length ? annual : options).sort((a,b) => b.period!.end.localeCompare(a.period!.end))
    const latest = rows[0]
    if (!latest) return []
    const sameDate = rows.filter(m => m.period?.end === latest.period?.end)
    if (sameDate.some(m => m.unit !== latest.unit || Number(m.value) !== Number(latest.value))) return []
    return [latest]
  }).slice(0, 4)
}

function Numbers({ report, cite, open }: Context) {
  const points = indicators(report)
  if (!points.length) return null
  return <table className="note-kpis">
    <caption>Key figures</caption>
    <thead><tr>
      <th scope="col">Measure</th>
      <th scope="col">Period ending</th>
      <th scope="col">Value</th>
      <th scope="col">Year on year</th>
    </tr></thead>
    <tbody>{points.map(point => {
      const change = yearlyChange(report, point)
      const period = point.period!
      const label = period.label === 'quarterly' ? 'Quarter' : period.label === 'annual' ? 'FY' : ''
      const direction = change && (change.amount > 0 ? 'Up' : change.amount < 0 ? 'Down' : 'Flat')
      return <tr key={point.metric_id}>
        <th scope="row">{metricName(point.metric)}</th>
        <td>{label} {date(period.end)}</td>
        <td>{open ? <button type="button" className="datum" onClick={() => open(point)}
          aria-haspopup="dialog" aria-label={'Inspect ' + point.metric + ' ' + formatted(point)}>
          {formatted(point)}
        </button> : <>{formatted(point)} {cite([point.metric_id])}</>}</td>
        <td>{change && Number.isFinite(change.amount)
          ? <>{direction} {signed(change.amount,change.unit)} {cite([change.prior.metric_id])}</>
          : '—'}</td>
      </tr>
    })}</tbody>
  </table>
}

function sentences(values:string[]) {
  return [...new Set(values.map(prose).filter(Boolean))]
}

function Findings({ items, cite, report, heading }: Context & { items:DerivedInsight[]; heading?:string }) {
  const sources = referenceIndex(report)
  const rows = items.filter(item => item.references.length &&
    item.references.every(ref => sources.resolve([ref]).length > 0) && prose(item.text))
  if (!rows.length) return null
  return <div className="note-findings">
    {heading && <h3>{heading}</h3>}
    {rows.map(item => {
      const id = item.topic === 'synthesis' ? 'findings' : item.topic
      const target = anchors[item.topic]
      return <div key={item.id} className="note-line">
        <p>
          {!heading && <strong>{prose(item.title)} · </strong>}
          {prose(item.text)} {cite(item.references)}
          {heading && target && <a className="note-jump" href={'#'+id}>{target}</a>}
        </p>
        {sentences(item.caveats ?? []).map(note => <small key={note}>{note}</small>)}
      </div>
    })}
  </div>
}

export function ExecutiveNote(props:Context) {
  const publication = props.report.publication
  if (!publication) return null
  const conditions = sentences(publication.conditions)
  return <div className="note-brief">
    <h2>Investment overview</h2>
    {publication.thesis && <p className="note-thesis">{prose(publication.thesis)} {props.cite(publication.thesisReferences ?? [])}</p>}
    <Numbers {...props} cite={props.cellCite ?? props.cite}/>
    <div className="note-columns">
      <Findings {...props} items={publication.findings} heading="Key findings"/>
      <Findings {...props} items={publication.risks} heading="Main risks"/>
    </div>
    {!!conditions.length && <div className="note-conditions">
      <h3>What would change the view</h3>
      <ul>{conditions.map(note => <li key={note}>{note}</li>)}</ul>
    </div>}
    {(publication.limitations.length > 0 || publication.assumptions.length > 0) &&
      <a className="note-caveat" href="#limits">Review assumptions and sensitivities</a>}
  </div>
}

export function AreaNarrative({ area, ...props }: Context & { area:string }) {
  const {publication} = props.report
  const items = publication?.sections.filter(item => item.topic === area) ?? []
  if (!publication || !anchors[area]) return null
  if (items.length) return <Findings {...props} items={items}/>
  const summaries = [...publication.findings, ...publication.risks].filter(row => row.topic === area)
  if (summaries.length) return <p className="note-revisit">
    <a href="#overview">See the overview</a> · {summaries.map(item=>prose(item.title)).filter(Boolean).join(' · ')}
  </p>
  return null
}

export function RelativeMeasures({ report, cite, open }:Context) {
  const points = report.metrics.filter(point => point.unit === 'x' && valuationMeaning(point.metric) &&
    point.value != null && Number.isFinite(Number(point.value)))
  if (!points.length) return null
  return <div className="note-table-wrap">
    <table className="note-multiples" aria-describedby="multiple-basis">
      <caption id="multiple-basis">Valuation multiples · each ratio uses the period shown</caption>
      <thead><tr>
        <th scope="col">Pricing measure</th>
        <th scope="col">Multiple</th>
        <th scope="col">As of</th>
        <th scope="col">Basis</th>
      </tr></thead>
      <tbody>{points.map(point => <tr key={point.metric_id}>
        <th scope="row">{metricName(point.metric)}</th>
        <td>{open ? <button type="button" className="datum" onClick={()=>open(point)}>
          {formatted(point)}
        </button> : <>{formatted(point)} {cite([point.metric_id])}</>}</td>
        <td>{date(point.period?.end || point.as_of)}</td>
        <td>{valuationMeaning(point.metric)}</td>
      </tr>)}</tbody>
    </table>
  </div>
}

function DisputedFigures({report, cite, open}: Context) {
  const rows = disputes(report)
  if (!rows.length) return null
  return <section className="reader-disputes">
    <h3>Where the sources differ</h3>
    <p>Compare definitions and reporting periods before combining these figures.</p>
    {rows.map(row => <div className="reader-dispute" key={JSON.stringify([row.description, row.references])}>
      <strong>{row.heading}</strong>
      <p>{row.description} {cite(row.references)}</p>
      {row.comparisons.map(group => <div key={group.label}>
        <h4>{group.label}</h4>
        <ul>
          {group.points.map(point => {
            const source = report.evidence.find(e => e.evidence_id === point.evidence_id)
            return <li key={point.metric_id}>
              <span>{source?.source.name} {cite([point.metric_id])}</span>
              {open ? <button type="button" className="datum" onClick={() => open(point)}>
                {formatted(point)}
              </button> : <strong>{formatted(point)}</strong>}
            </li>
          })}
        </ul>
      </div>)}
    </div>)}
  </section>
}

function WatchList({report, open, cite}: Context) {
  const items = monitoringList(report)
  if (!items.length) return null
  return <section className="reader-watch">
    <h3>What to monitor</h3>
    <ol>
      {items.map(({label, instruction, point}) => <li key={instruction}>
        <div>
          <strong>{label}</strong>
          <p>{prose(instruction)}</p>
        </div>
        {point && <div className="reader-anchor">
          <small>{metricName(point.metric)} · {date(point.period?.end)}</small>
          {open ? <button type="button" className="datum" onClick={() => open(point)}>
            {formatted(point)}
          </button> : <span>{formatted(point)} {cite([point.metric_id])}</span>}
        </div>}
      </li>)}
    </ol>
  </section>
}

function AnalystView({report, cite, scope}: Context & {scope:'synthesis'|'outlook'}) {
  const index = referenceIndex(report)
  const notes = report.analysis.filter(note =>
    note.scope === scope && note.references.length &&
    note.references.every(ref => index.resolve([ref]).length) &&
    prose(note.interpretation) && prose(note.uncertainty)
  )
  const published = [
    report.publication?.thesis,
    ...report.publication?.sections.map(row => row.text) ?? [],
    ...report.publication?.findings.map(row => row.text) ?? [],
  ].join(' ').toLowerCase()
  const seen = new Set<string>()
  return <>{notes.map(note => {
    const key = note.interpretation.trim().toLowerCase()
    if (seen.has(key) || published.includes(key)) return null
    seen.add(key)
    return <div className="reader-reading" key={key}>
      <p>{prose(note.interpretation)} {cite(note.references)}</p>
      <small>{prose(note.uncertainty)}</small>
    </div>
  })}</>
}

export function ClosingNote(props:Context) {
  const {report} = props
  const publication = report.publication
  if (!publication) return null
  const horizon = report.brief.investment_horizon
  const ends = report.metrics.flatMap(point => {
    const period = point.period
    if (!period?.end || !['annual','quarterly'].includes(period.label ?? '')) return []
    if (report.brief.as_of && period.end > report.brief.as_of) return []
    return [period.end]
  })
  const latest = ends.sort().at(-1)
  const context = [
    horizon && 'Research horizon · ' + horizon,
    latest && 'Financial periods through ' + date(latest),
  ].filter(Boolean)
  const conditions = sentences(publication.conditions)
  return <div className="note-closing">
    {!!context.length && <p className="reader-context">{context.join(' · ')}</p>}
    <AreaNarrative {...props} area="synthesis"/>
    <AnalystView {...props} scope="synthesis"/>
    <AnalystView {...props} scope="outlook"/>
    {!report.analysis.some(row => row.scope === 'outlook') && conditions.length > 0 &&
      <p className="reader-horizon">For the {horizon ? horizon + ' horizon' : 'next reporting period'}, reassess the
        <a href="#overview"> conditions in the overview</a> as new results arrive.</p>}
    <WatchList {...props}/>
    <DisputedFigures {...props}/>
  </div>
}

export function EvidenceLimits({ report }:Pick<Context,'report'>) {
  const publication = report.publication
  if (!publication) return null
  const groups = [
    {name: 'What could affect the assessment', rows: sentences(publication.limitations)},
    {name: 'Assumptions', rows: sentences(publication.assumptions)},
  ].filter(group => group.rows.length)
  if (!groups.length) return null
  return <aside id="limits" className="reader-limits">
    {groups.map(({name, rows}) => <section key={name}>
      <h3>{name}</h3>
      <ul>{rows.map(row => <li key={row}>{row}</li>)}</ul>
    </section>)}
  </aside>
}
