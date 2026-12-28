import { AreaNarrative, ClosingNote, EvidenceLimits, ExecutiveNote, RelativeMeasures } from './Editorial'
import { EditorialNews } from './EditorialNews'
import { date, metricName, financial, valuationNotes, prose, tableScale, sourceLabel, valuationMeaning, formatted, roleLabels, statementPeriod, publicationMethods } from '../../utils/reportFormat'
import type { ReactNode } from 'react'
import { Printer } from 'lucide-react'
import type { Metric, Report } from '../../types'
import { sourceURL, title } from '../../utils/display'
import { frequencyData, referenceIndex, signed, yearlyChange } from '../../utils/financial'
import { assumptionMap, calculationInputs } from './EvidenceInspector'
import { ComparisonChart } from '../charts/ComparisonChart'
import { Briefing, historyLabel, request, SpecialistText, Synthesis } from './Publication'
import { InvestmentAnswer, checkedAssessment } from './InvestmentAnswer'
import { PriceWorkspace } from './ValuationWorkspace'
import './publication-print.css'

type Paper = { report: Report; cite: (ids: string[]) => ReactNode }
type PublicationProps = { report: Report; question?: string }

const chapters: Record<string, string> = {
  fundamental: 'Financial performance',
  technical: 'Price and trading activity',
  news: 'Recent developments',
  valuation: 'Valuation',
  risk: 'Risk assessment',
}

const statementGroups = [
  ['Income statement', ['Revenue', 'Gross profit', 'Operating income', 'Net income', 'Diluted EPS', 'EBITDA']],
  ['Profitability', ['Gross margin', 'Operating margin', 'Net margin', 'ROA', 'ROE']],
  ['Cash flow', ['Operating cash flow', 'Capital expenditure', 'Free cash flow']],
  ['Balance sheet', ['Total assets', 'Total liabilities', 'Stockholders equity', 'Total debt', 'Cash and equivalents', 'Net debt']],
  ['Liquidity and leverage', ['Current ratio', 'Debt-to-equity', 'Net debt / EBITDA']],
] as const

import { readerReport } from './reader'

function citationIndex(report: Report, maximum = 3) {
  const { numbers, resolve } = referenceIndex(report)
  return (ids: string[]) => {
    const direct = ids.map(id => report.metrics.find(row => row.metric_id === id)?.evidence_id ?? id)
    const sources = [...new Set([...resolve(direct), ...resolve(ids)])].slice(0, maximum)
    if (!sources.length) return null
    return <sup className="paper-citations">{sources.map(id => {
      const number = numbers.get(id)
      return <a key={id} href={'#paper-source-' + number} aria-label={'Source ' + number}>[{number}]</a>
    })}</sup>
  }
}

function timestamp(value?: string) {
  if (!value || !Number.isFinite(Date.parse(value))) return '—'
  if (!/T.*(Z|[+-]\d\d:\d\d)$/i.test(value)) return date(value)
  return date(value) + ' · ' + new Date(value).toISOString().slice(11, 16) + ' UTC'
}

function Masthead({ report, question }: PublicationProps) {
  const { brief } = report
  const scope = request(report, question)
  const focus = roleLabels(report)
  const listing = [brief.ticker, brief.exchange, brief.currency].filter(Boolean).join(' · ')
  return <header className="paper-masthead">
    <div className="paper-brand">
      <strong>FinPilot</strong>
      <span>Equity research</span>
      {report.generated_at && <span>{date(report.generated_at)}</span>}
    </div>
    <h1>{brief.company || brief.ticker}</h1>
    <p className="paper-listing">{listing}</p>
    {scope.question && <p className="paper-question">{scope.question}</p>}
    {!focus.length && !scope.question && scope.objectives &&
      <p><strong>Research objectives</strong> · {scope.objectives}</p>}
    {(focus.length || scope.labels.length) ? <p className="paper-focus">
      {(scope.labels.length ? scope.labels : focus).join(' · ')}
    </p> : null}
    <dl>
      <div><dt>Research cutoff</dt><dd>{date(brief.as_of)}</dd></div>
      {scope.horizon && <div><dt>Requested horizon</dt><dd>{scope.horizon}</dd></div>}
      {(report.price_history?.points.length || report.sections.some(s => s.specialist === 'technical')) ?
        <div><dt>Price evidence</dt><dd>{historyLabel(report)}</dd></div> : null}
    </dl>
  </header>
}

function statementSeries(report: Report) {
  const dated = report.metrics.filter(p => p.kind !== 'scenario' && p.period?.end && Number.isFinite(Date.parse(p.period.end)))
  return ['annual', 'quarterly'].flatMap(frequency => statementGroups.flatMap(([name, labels]) => {
    const points = frequencyData(dated, labels, frequency)
    return points.length ? [{ name, frequency, labels, points }] : []
  }))
}

type Series = {name:string; frequency:string; labels:readonly string[]; points:Metric[]}

function Statement({ report, series }: Paper & { series: Series }) {
  const { name, frequency, labels, points } = series
  const cite = citationIndex(report, 1)
  const days = [...new Set(points.map(p => p.period!.end))].sort()
  const tables = []
  const cash = points.filter(p => /^[A-Z]{3}$/.test(p.unit) && !/EPS|per share/i.test(p.metric))
  const scale = tableScale(cash)
  const compact = (point:Metric) => cash.includes(point) ? scale.cell(point) : formatted(point)
  // Keep five consecutive quarters together for the most recent year-on-year comparison.
  const width = days.length === 6 ? 6 : 5
  for (let end = days.length; end > 0; end -= width) {
    const dates = days.slice(Math.max(0, end - width), end)
    const rows = labels.flatMap(label => {
      const values = dates.map(day => points.find(p => p.metric === label && p.period?.end === day))
      if (!values.some(Boolean)) return []
      const latest = values.at(-1)
      const delta = latest && yearlyChange(report, latest)
      const change = delta && Number.isFinite(delta.amount) && values.includes(delta.prior) &&
        delta.prior.price_basis === latest?.price_basis ? delta : undefined
      return [{ label, values, change }]
    })
    const compare = rows.some(row => row.change) && dates.length <= 4
    tables.unshift(<div key={dates[0]} className="note-table-wrap">
      <table className="paper-statement">
        <caption>{name} · {frequency === 'annual' ? 'Fiscal years' : 'Quarters'} ending
          {scale.label && ' · ' + scale.label}
          {labels.some(label => /EPS/.test(label)) && points.some(point => /EPS/.test(point.metric)) && ' except EPS'}
        </caption>
        <thead><tr>
          <th scope="col">Measure</th>
          {dates.map(day => <th key={day} scope="col">{statementPeriod(day,frequency)}</th>)}
          {compare && <th scope="col">YoY</th>}
        </tr></thead>
        <tbody>{rows.map(({ label, values, change }) => <tr key={label}>
          <th scope="row">{metricName(label)}</th>
          {values.map((point, index) => <td key={dates[index]}>
            {point ? <>{compact(point)}{cite([point.metric_id])}</> : '—'}
          </td>)}
          {compare && <td>{change ? <strong>{signed(change.amount, change.unit)}</strong> : '—'}</td>}
        </tr>)}</tbody>
      </table>
    </div>)
  }
  return tables
}

function PerformanceChart({ series }: Paper & { series: Series[] }) {
  if (!series.length) return null
  const income = series.find(group => group.name === 'Income statement')
  const names = ['Revenue', 'Net income']
  const earnings = income?.points.filter(p => names.includes(p.metric)) ?? []
  return <>
    {income && [...new Set(earnings.map(p => p.unit))].map(unit =>
      <ComparisonChart key={unit} title="Revenue and net income" points={earnings}
        names={names} unit={unit} frequency={income.frequency} bars/>)}
  </>
}

function MarketHistory({ report, cite }: Paper) {
  const history = report.price_history
  if (!history || history.points.length < 2) {
    const endpoints = report.metrics.filter(p => p.metric === 'Unadjusted closing price')
    return endpoints.length ? <p>Closing prices refer to individual dates and do not establish a continuous trend. {cite(endpoints.map(p => p.metric_id))}</p> : null
  }
  const prices = history.points.map(p => ({
    metric_id: p.day, evidence_id: history.evidence_id ?? '', metric: 'Session close',
    value: String(p.close), unit: history.currency, kind: 'observed', period: { end: p.day, label: 'daily' },
    assumptions: [], input_evidence_ids: [],
  }))
  return <div className="paper-history">
    <ComparisonChart title="Daily session closes" points={prices} names={['Session close']} unit={history.currency} frequency="daily"/>
    <p>{history.source.name} · Retrieved {timestamp(history.source.retrieved_at)} {history.evidence_id && cite([history.evidence_id])}</p>
  </div>
}

function observationPeriod(report: Report, point: Metric) {
  if (point.metric === 'pe' || point.metric === 'ev_multiple') {
    const [price, denominator] = calculationInputs(report, point)
    const pricingDate = price?.period ?? (point.period?.label === 'quote date' ? point.period.end : undefined)
    return <>
      <div>Financial period ending {date(denominator?.period)}</div>
      <div>Pricing date {date(pricingDate)}</div>
    </>
  }
  const start = point.period?.start
  const end = point.period?.end
  if (start && start !== end) return date(start) + ' – ' + date(end)
  return timestamp(point.as_of || end)
}

function Observations({ report, points, cite }: Paper & { points: Metric[] }) {
  if (!points.length) return null
  return <table className="paper-observations">
    <caption>Supporting measures</caption>
    <thead><tr>
      <th scope="col">Measure</th>
      <th scope="col">Value</th>
      <th scope="col">Observation period</th>
      <th scope="col">Basis</th>
    </tr></thead>
    <tbody>{points.map(point => <tr key={point.metric_id}>
      <th scope="row">{metricName(point.metric)}</th>
      <td>{formatted(point)} {cite([point.metric_id])}</td>
      <td>{observationPeriod(report, point)}</td>
      <td>{[point.kind === 'derived' ? 'Calculated' : '', point.price_basis || point.period?.label]
        .filter(Boolean).map(term => title(term!)).join(' · ') || 'Unspecified'}</td>
    </tr>)}</tbody>
  </table>
}

function Scenario({ report, cite, point }: Paper & { point: Metric }) {
  const basis = assumptionMap(point).cash_flow_basis
  const subject = basis === 'fcff' ? 'enterprise value' : basis === 'fcfe' ? 'total equity value' : 'basis unspecified'
  const range = report.scenario_sensitivity?.find(s => s.metric_id === point.metric_id && s.unit === point.unit)
  const inputs = calculationInputs(report, point)
  const assumptions = point.assumptions.filter(item =>
    !(basis && ['fcff', 'fcfe'].includes(basis) && item.startsWith('cash_flow_basis=')) &&
    !(inputs[0]?.value && item.startsWith('discount_rate=')) &&
    !(inputs[1]?.value && item.startsWith('terminal_growth=')) &&
    !(inputs.length > 2 && inputs.slice(2).every(input => input.value) && item.startsWith('cash_flows=')))
  return <div className="paper-scenario">
    <h3>{metricName(point.metric)} · {subject}</h3>
    <p>Hypothetical estimate · <strong>{financial(point.value, point.unit)}</strong> {cite([point.metric_id])}</p>
    {basis === 'fcff' && <p>This estimate covers the whole business. A per-share comparison requires adjustments for debt, cash, other claims and share count.</p>}
    {basis === 'fcfe' && <p>This estimate covers all equity holders. A per-share comparison requires a consistent share count.</p>}
    {range && <p>A ±{range.rate_shift_percentage_points} percentage-point discount-rate shift gives a modeled range of {financial(range.low, range.unit)} to {financial(range.high, range.unit)}.</p>}
    {point.method && <p>{point.method}</p>}
    <dl>{inputs.map(input => <div key={input.label}>
      <dt>{input.label}</dt><dd>{financial(input.value, input.unit, false)}</dd>
    </div>)}</dl>
    {assumptions.map(prose).filter(Boolean).map((value, i) => <p key={i}>{value}</p>)}
  </div>
}

function Sources({ report }: Pick<Paper, 'report'>) {
  if (!report.evidence.length) return null
  const groups = new Map<string,number[]>()
  let undated = false
  report.evidence.forEach(({source,period,event},i) => {
    const statement = ['annual','quarterly'].includes(period?.label ?? '')
    const key = source.name.includes('calculator') ? 'Calculations' : event ? 'Developments' :
      source.form ? 'Filings' : statement ? 'Financial statements' : 'Market and company data'
    groups.set(key,[...(groups.get(key) ?? []), i])
    if (statement && !source.published_at && !source.published_on) undated = true
  })
  return <>
    {undated && <p>Some statements have a period end but no publication date.</p>}
    {Array.from(groups, ([label, indices]) => <div key={label}>
    <h3>{label}</h3>
    <ol className="paper-sources">{indices.map(i => {
    const record = report.evidence[i]
    const source = record.source
    const url = sourceURL(source.url)
    const related = Object.entries(source.related_urls ?? {})
    const filing = [source.listing, source.form, source.reporting_basis, source.fiscal_year, source.fiscal_quarter]
      .filter(Boolean).join(' · ')
    return <li key={record.evidence_id} value={i+1} id={'paper-source-' + (i + 1)}>
      <strong>{sourceLabel(record.observation,source.name).replace(/[\p{Emoji_Presentation}\uFE0F\u200D]/gu, '').trim()}</strong>
      {record.period?.end && <> · Period ending {date(record.period.end)}</>}
      <div>
        {url ? <a href={url}>{source.name}</a> : source.name}
        {related.map(([label, raw]) => {
          const link = sourceURL(raw)
          return link && link !== url ? <span key={label}> · <a href={link}>{label}</a></span> : null
        })}
        {filing && <> · {filing}</>}
        {source.published_at ? <> · Published {date(source.published_at)}</>
          : source.published_on ? <> · Published {date(source.published_on)} (time unknown)</>
          : null}
        {' · Retrieved '}{timestamp(source.retrieved_at)}
      </div>
    </li>
  })}</ol></div>)}
  </>
}

function Methods({ report, cite }: Paper) {
  const derived = publicationMethods(report)
  const methods = new Map<string, Metric[]>()
  for (const point of report.metrics) {
    if (!point.method || point.kind === 'scenario') continue
    methods.set(point.method, [...(methods.get(point.method) ?? []), point])
  }
  const assumptions = report.publication ? [] : [...new Set((report.assumptions ?? []).map(prose).filter(Boolean))]
  return <>
    <p>Figures retain the source currency and fiscal period. A dash marks a gap in the comparable series. Bracketed numbers refer to the evidence register.</p>
    <p>Year-over-year changes compare like periods one year apart. Percentage changes use a positive prior value. Differences between rates are in percentage points (pp).</p>
    <p>Times in the register use UTC. The same instant can fall on another calendar date at the exchange. Market times use IST in India and ET in the US.</p>
    <p>Indian totals use crore or lakh crore. US totals use thousands (K), millions (M), billions (B) or trillions (T). Per-share values use currency units.</p>
    {report.publication && <p>Interest coverage divides annual earnings before interest and tax by interest expense. Below 1× signals high servicing pressure. From 1× to below 2× signals moderate pressure. Other readings carry no severity label.</p>}
    {(!!methods.size || !!derived.length) && <table className="paper-methods">
      <caption>Calculation methods</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">Method</th></tr></thead><tbody>
      {derived.map(row=><tr key={row.label}>
        <th scope="row">{row.label}</th><td>{row.formula} {cite(row.refs)}</td>
      </tr>)}
      {Array.from(methods, ([method, points]) => {
        const labels = [...new Set(points.map(p => metricName(p.metric)))]
        const full = labels.length === 1 && method.startsWith(labels[0] + ' ')
        const text = prose(full ? method.slice(labels[0].length + 1) : method)
        return text ? <tr key={method}>
          <th scope="row">{labels.join(' · ')}</th>
          <td>{text} {cite(points.map(p => p.metric_id))}</td>
        </tr> : null
      })}
    </tbody></table>}
    {report.metrics.some(p => p.kind === 'scenario' && p.metric === 'DCF') &&
      <p>Discounted cash flow combines the present value of annual cash flows with the discounted terminal value. Terminal value equals the final cash flow × (1 + growth rate) ÷ (discount rate − growth rate).</p>}
    {!!assumptions.length && <div>
      <h3>Research assumptions</h3>
      <ul>{assumptions.map(value => <li key={value}>{value}</li>)}</ul>
    </div>}
  </>
}

export function PrintReport({ report: raw, question }: PublicationProps) {
  const report = readerReport(raw)
  const cite = citationIndex(report)
  const assessment = checkedAssessment(report)
  const paper = { report, cite, paper: true }
  const series = statementSeries(report)
  const roles = new Set(report.sections.map(s => s.specialist))
  const publication = report.publication
  if (publication) {
    for (const row of [...publication.findings, ...publication.risks, ...publication.sections]) {
      if (Object.hasOwn(chapters, row.topic)) roles.add(row.topic)
    }
  }
  if (series.length) roles.add('fundamental')
  if (report.price_history?.points.length) roles.add('technical')
  const scenarios = report.metrics.filter(point => point.kind === 'scenario')
  if (scenarios.length) roles.add('valuation')
  if (report.earnings_variation) roles.add('risk')
  if (report.valuation_v2) roles.add('valuation')

  // Assign shared figures to one chapter. Pricing inputs belong with the valuation.
  const tabulated = new Set(series.flatMap(s => s.points.map(p => p.metric_id)))
  const observations = new Map<string, Metric[]>()
  const otherSeries: Series[] = []
  for (const frequency of ['annual','quarterly']) {
    const pool = report.metrics.filter(p => p.kind !== 'scenario' && p.period?.end && !tabulated.has(p.metric_id))
    const labels = [...new Set(pool.filter(p => p.period?.label === frequency).map(p => p.metric))]
    const points = frequencyData(pool,labels,frequency)
    if (points.length) {
      otherSeries.push({name: 'Other financial measures', frequency, labels, points})
      for (const point of points) tabulated.add(point.metric_id)
    }
  }
  const cellCite = citationIndex(report, 1)
  for (const point of report.metrics) {
    if (point.kind === 'scenario' || tabulated.has(point.metric_id)) continue
    const owners = report.sections.filter(section => section.references.includes(point.metric_id))
    const owner = owners.find(section => section.specialist === 'valuation') ?? owners[0]
    const key = owner?.specialist ?? 'findings'
    observations.set(key, [...(observations.get(key) ?? []), point])
  }
  const remaining = report.claims.filter(c => !report.sections.some(s => s.references.includes(c.claim_id)))
  const uncovered = report.analysis.filter(note => !roles.has(note.scope) && !['synthesis', 'outlook'].includes(note.scope))
  return <>
    <div className="paper-controls">
      <button className="button primary" onClick={() => window.print()}><Printer size={16}/> Print or save PDF</button>
    </div>
    <article className="paper-report" data-reading="light">
      <Masthead report={report} question={question}/>
      <section id="overview">{publication ? <ExecutiveNote report={report} cite={cite} cellCite={cellCite}/> : <Briefing {...paper}/>}</section>
      {assessment && <InvestmentAnswer answer={assessment} report={report} cite={cite} print />}
      {[...new Set(["fundamental","news","valuation","technical","risk",...roles])].filter(role=>roles.has(role)).map(role => {
        const section = report.sections.find(s => s.specialist === role)
        const points = observations.get(role) ?? []
        return <section key={role} id={role}>
          <h2>{role==='technical'&&!section?'Price history':chapters[role] ?? title(role)}</h2>
          {publication ? <AreaNarrative {...paper} area={role}/> : <SpecialistText {...paper} role={role}/>}
          {publication && role === 'news' && <EditorialNews report={report} cite={cite}/>}
          {role === 'fundamental' && <PerformanceChart {...paper} series={series}/>}
          {role === 'technical' && <MarketHistory {...paper}/>}
          {role === 'risk' && report.earnings_variation && <p>Annual net income variability · three-year sample standard deviation {financial(report.earnings_variation.standard_deviation, report.earnings_variation.currency)} {cite(report.earnings_variation.references)}</p>}
          {role === 'valuation' && report.valuation_v2 && <>
            <PriceWorkspace report={report} value={report.valuation_v2} print/>
            {cite(report.valuation_v2.references)}
          </>}
          {role === 'valuation' && <RelativeMeasures report={report} cite={cellCite}/>}
          <Observations report={report} cite={cellCite} points={points.filter(p => role !== 'valuation' || !valuationMeaning(p.metric) || p.unit !== 'x')}/>
          {role === 'valuation' && <>
            {report.valuation_assessment && !(report.valuation_v2?.version === 4 && report.valuation_v2.disagreement) && <div>
              <h3>{report.valuation_assessment.verdict} {cite(report.valuation_assessment.references)}</h3>
              <p>{report.valuation_assessment.explanation}</p>
              {report.valuation_assessment.comparisons.map(row => {
                const benchmark = report.metrics.find(p => p.metric_id === row.benchmark)
                return benchmark && <p key={row.benchmark}>{benchmark.metric} · {financial(benchmark.value,'x')} ·
                  {' '}Company vs median {financial(row.premium,'fraction')}
                  {row.implied_price != null && <> · Implied price {financial(row.implied_price,report.brief.currency,false)}</>}
                  {' '}{cite([row.current,row.benchmark])}</p>
              })}
              {report.valuation_assessment.lynch_price != null && <p>Lynch growth check · {financial(report.valuation_assessment.lynch_price,report.brief.currency,false)}</p>}
              {valuationNotes(report).map((note,i)=><p key={i}>{note}</p>)}
            </div>}
            {report.equity_ranges?.map(b => <div key={b.method}>
              <h3>{b.method} · Illustrative per-share sensitivity {cite(b.references)}</h3>
              <p>Lower estimate {financial(b.low,b.currency,false)} · Base estimate <strong>{financial(b.fair,b.currency,false)}</strong> · Upper estimate {financial(b.high,b.currency,false)}</p>
              <p>Required returns · {b.rates.map(rate => financial(rate,'fraction')).join(' / ')}</p>
              <p>Starting amount {financial(b.starting_cash_per_share,b.currency,false)} · Annual growth {financial(b.growth,'fraction')} · Perpetual growth {financial(b.terminal_growth,'fraction')}</p>
              {b.assumptions.map(note=><p key={note}>{note}</p>)}
            </div>)}
            {!report.valuation_v2 && !report.equity_ranges?.length && !scenarios.length && !publication?.limitations.some(note=>/cash.flow model|DCF|scenario/i.test(note)) &&
              <p>A per-share scenario requires comparable equity cash flows or covered dividends and share counts.</p>}
            {scenarios.map(point => <Scenario {...paper} key={point.metric_id} point={point}/>)}
          </>}
        </section>
      })}
      <section id="findings">
        <h2>Research synthesis</h2>
        {publication ? <ClosingNote {...paper}/> : <>
        <Synthesis {...paper}/>
        {remaining.map(claim => <p key={claim.claim_id}>{claim.statement} {claim.implication} {claim.uncertainty} {cite(claim.evidence_ids)}</p>)}
        {uncovered.map((note, i) => <p key={i}>{note.interpretation} {note.uncertainty} {cite(note.references)}</p>)}
        </>}
      </section>
      <section id="appendix">
        <h2>Financial appendix</h2>
        <p>A dash marks a gap in the series. YoY compares the same period a year earlier.</p>
        {[...series, ...otherSeries].map(group => <Statement key={group.name + group.frequency} series={group} {...paper}/>)}
        <Observations report={report} cite={cellCite} points={observations.get('findings') ?? []}/>
        <EvidenceLimits report={report}/>
      </section>
      <section id="methods"><h2>Methodology</h2><Methods report={report} cite={cite}/></section>
      <section id="sources"><h2>Evidence register</h2><Sources report={report}/></section>
      <footer>FinPilot supports research and education. It does not provide investment advice.</footer>
    </article>
  </>
}
