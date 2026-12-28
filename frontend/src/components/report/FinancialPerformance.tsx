import { validAmount } from './reader'
import { date, metricName, financial, formatted, tableScale } from '../../utils/reportFormat'
import { createContext, useState, type ReactNode } from 'react'
import { ArrowDownRight, ArrowUpRight, ChevronRight } from 'lucide-react'
import type { Metric, Report } from '../../types'
import { frequencyData, signed, yearlyChange } from '../../utils/financial'
import { ComparisonChart } from '../charts/ComparisonChart'
import './specialists.css'

const statements = [
  { title:'Income statement', names:['Revenue','Gross profit','Operating income','Net income','Diluted EPS','EBITDA'] },
  { title:'Cash flow statement', names:['Operating cash flow','Free cash flow','Capital expenditure'] },
  { title:'Balance sheet', names:['Cash and equivalents','Total debt','Net debt','Stockholders equity','Total assets','Total liabilities'] },
  { title:'Profitability and liquidity', names:['Gross margin','Operating margin','Net margin','ROE','ROA','Current ratio','Debt-to-equity','Net debt / EBITDA'] },
]

const charts = [
  { title:'Revenue & earnings', names:['Revenue','Net income'], bars:true },
  { title:'Margin evolution', names:['Gross margin','Operating margin','Net margin'], bars:false },
  { title:'Operating & free cash flow', names:['Operating cash flow','Free cash flow'], bars:true },
  { title:'Debt & cash', names:['Total debt','Cash and equivalents'], bars:true },
  { title:'Assets, liabilities & equity', names:['Total assets','Total liabilities','Stockholders equity'], bars:true },
  { title:'Return on equity & assets', names:['ROE','ROA'], bars:false },
]

const statementNames = statements.flatMap(group => group.names)
export const StatementFrequency = createContext<string | undefined>(undefined)
const highlights = [
  ['Earnings', 'Revenue', 'Net income'],
  ['Profitability', 'Operating margin', 'Net margin'],
  ['Cash flow', 'Operating cash flow', 'Free cash flow'],
  ['Financial position', 'Cash and equivalents', 'Total debt', 'Current ratio'],
]

interface EvidenceProps {
  report: Report
  open: (point: Metric) => void
}

interface StatementProps extends EvidenceProps {
  points: Metric[]
  frequency: string
}

function statementData(report: Report, frequency: string) {
  const historical = report.metrics.filter(p => p.kind !== 'scenario' &&
    p.period?.end && Number.isFinite(Date.parse(p.period.end)))
  return frequencyData(historical, statementNames, frequency)
}

export function statementFrequencies(report: Report) {
  return ['annual', 'quarterly'].filter(label => statementData(report, label).length > 0)
}

function newestPeriod(report: Report, frequency: string) {
  return statementData(report, frequency).reduce((latest, point) => {
    const end = point.period?.end
    return end && end > latest && validAmount(point) ? end : latest
  }, '')
}

function OlderMeasures({ report, frequency, open }: EvidenceProps & { frequency: string }) {
  const latest = newestPeriod(report, frequency)
  if (!latest) return null
  const names = new Set(highlights.flatMap(([, ...metrics]) => metrics))
  const last = new Map<string, Metric>()
  for (const point of statementData(report, frequency)) {
    if (!names.has(point.metric) || !point.period || !validAmount(point)) continue
    const previous = last.get(point.metric)
    if (!previous?.period || previous.period.end < point.period.end) {
      last.set(point.metric, point)
    }
  }
  const historical = [...last.values()]
    .filter(point => point.period!.end < latest)
    .sort((a, b) => b.period!.end.localeCompare(a.period!.end))
  if (!historical.length) return null
  return <details className="reader-history">
    <summary>Earlier figures · {historical.length}</summary>
    <p>These figures predate {date(latest)}. Each value applies only to the period shown.</p>
    <dl>{historical.map(point =>
      <div key={point.metric_id}>
        <dt>{metricName(point.metric)}</dt>
        <dd>
          <time dateTime={point.period!.end}>{date(point.period!.end)}</time>
          <button className="datum" type="button" aria-haspopup="dialog" onClick={() => open(point)}>
            {financial(point.value, point.unit)}
          </button>
        </dd>
      </div>
    )}</dl>
  </details>
}

function comparisonRows(report: Report, frequency: string) {
  const points = statementData(report, frequency)
  const latest = newestPeriod(report, frequency)
  const available = new Set(points.map(p => p.metric_id))
  return highlights.flatMap(([group, ...names]) => {
    const rows = names.flatMap(name => {
      const current = points.find(point => point.metric === name && point.period?.end === latest && validAmount(point))
      if (!current) return []
      const delta = yearlyChange(report, current)
      const change = delta && available.has(delta.prior.metric_id) && Number.isFinite(delta.amount)
        ? delta : undefined
      return [{ current, change }]
    })
    return rows.length ? [{ group, rows }] : []
  })
}

// Only substitute a table row for a generated sentence if the same two dated
// observations are actually shown. A sequential quarter is not a YoY comparison.
export function tabulatedChanges(report: Report, frequency: string) {
  return comparisonRows(report, frequency).flatMap(({ rows }) =>
    rows.flatMap(({ current, change }) => change ? [{ current, prior: change.prior }] : []))
}

function FinancialComparison({ report, frequency, open }: EvidenceProps & { frequency: string }) {
  const groups = comparisonRows(report, frequency)
  if (!groups.length) return null
  const kind = frequency === 'annual' ? 'Annual' : 'Quarterly'
  const rows = groups.flatMap(group => group.rows)
  const latest = new Set(rows.map(row => row.current.period!.end))
  const earlier = new Set(rows.flatMap(row => row.change ? [row.change.prior.period!.end] : []))
  const commonDates = latest.size === 1 && earlier.size <= 1
  const cell = (point: Metric) => {
    const row = rows.find(item => item.current === point || item.change?.prior === point)
    const values = row?.change ? [row.current, row.change.prior] : [point]
    const value = tableScale(values).withSymbol(point)
    const day = point.period!.end
    return <td>
      <button type="button" className="datum" onClick={() => open(point)} aria-haspopup="dialog"
        aria-label={[metricName(point.metric), date(day), financial(point.value, point.unit, false), 'inspect evidence'].join(', ')}>
        {value}
      </button>
      {!commonDates && <time dateTime={day}>{date(day)}</time>}
    </td>
  }
  return <div className="performance-summary">
    <div className="performance-scroll" role="region" tabIndex={0}
      aria-label={kind + ' financial highlights'}>
      <table>
        <caption>{kind} performance · year over year</caption>
        <thead><tr>
          <th scope="col">Measure</th>
          <th scope="col">{commonDates ? date([...latest][0]) : 'Latest'}</th>
          <th scope="col">{commonDates && earlier.size ? date([...earlier][0]) : 'Year earlier'}</th>
          <th scope="col">Change</th>
          <th scope="col">Trend</th>
        </tr></thead>
        {groups.map(({ group, rows }) => <tbody key={group}>
          {rows.map(({ current, change }, i) => <tr key={current.metric_id}>
            <th scope="row">
              {i === 0 && <small>{group}</small>}
              {metricName(current.metric)}
            </th>
            {cell(current)}
            {change ? cell(change.prior) : <td>—</td>}
            <td>{change ? signed(change.amount, change.unit) : '—'}</td>
            <td><Sparkline report={report} point={current}/></td>
          </tr>)}
        </tbody>)}
      </table>
    </div>
    <p>Changes show direction only. Margins use percentage points (pp). A dash means no comparable change is available.</p>
  </div>
}

function Sparkline({ point, report }: { point: Metric; report: Report }) {
  const period = point.period
  if (!period?.label || !['annual','quarterly'].includes(period.label)) return null
  const history = frequencyData(report.metrics, [point.metric], period.label)
    .filter(p => p.period!.end <= period.end)
    .slice(-6)
  if (history.length < 2 || history.at(-1)?.metric_id !== point.metric_id) return null
  const values = history.map(item => Number(item.value))
  const [minimumGap, maximumGap] = period.label === 'annual' ? [350, 380] : [75, 105]
  const inconsistent = history.some((item, i) => {
    if (item.kind !== point.kind || item.method !== point.method || item.unit !== point.unit) return true
    if (Boolean(item.period?.start) !== Boolean(period.start)) return true
    if (item.period?.start && period.start) {
      const span = Date.parse(item.period.end) - Date.parse(item.period.start)
      const duration = Date.parse(period.end) - Date.parse(period.start)
      if (!Number.isFinite(span - duration) || Math.abs(span - duration) > 8 * 86400000) return true
    }
    if (!i) return false
    const distance = Date.parse(item.period!.end) - Date.parse(history[i-1].period!.end)
    return !Number.isFinite(distance) || distance < minimumGap * 86400000 || distance > maximumGap * 86400000
  })
  if (inconsistent) return null
  const min = Math.min(...values)
  const max = Math.max(...values)
  const line = values.map((value, i) => {
    const x = i * 42 / (values.length - 1)
    const y = max === min ? 9 : 16 - (value - min) / (max - min) * 14
    return x + ',' + y
  })
  return <svg className="kpi-spark" viewBox="0 0 42 18" aria-hidden="true">
    <polyline points={line.join(' ')} fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round"/>
  </svg>
}

export function Kpi({ point, report, open }: EvidenceProps & { point: Metric }) {
  const movement = yearlyChange(report, point)
  return <button type="button" className="fin-kpi" onClick={() => open(point)}>
    <span>{metricName(point.metric)}<ChevronRight aria-hidden="true" size={14}/></span>
    <strong>{formatted(point)}</strong>
    <small>{date(point.period?.end ?? point.as_of)}</small>
    <span className="kpi-change">
      {movement && Number.isFinite(movement.amount) && <small>
        {movement.amount > 0 && <ArrowUpRight aria-hidden="true" size={14}/>}
        {movement.amount < 0 && <ArrowDownRight aria-hidden="true" size={14}/>}
        {signed(movement.amount, movement.unit)} <abbr title="Year over year">YoY</abbr>
      </small>}
      <Sparkline report={report} point={point}/>
    </span>
  </button>
}

function TrendCharts({ points, frequency }: Pick<StatementProps, 'points' | 'frequency'>) {
  return <div className="dossier-chart-grid">
    {charts.flatMap(({title, names, bars}) => {
      const relevant = points.filter(point => names.includes(point.metric))
      const units = new Set(relevant.map(p => p.unit).filter(unit => bars
        ? /^[A-Z]{3}$/.test(unit)
        : unit === 'fraction' || unit === '%'))
      return [...units].map(unit => <ComparisonChart key={title + unit} title={title}
        names={names} frequency={frequency} unit={unit} points={relevant} bars={bars}/>)
    })}
  </div>
}

export function FinancialPerformance({ report, open, chartsVisible, takeaway }:
  EvidenceProps & { chartsVisible: boolean; takeaway: ReactNode }) {
  const frequencies = statementFrequencies(report)
  const [selected, setSelected] = useState('annual')
  const frequency = frequencies.includes(selected) ? selected : frequencies[0]
  const points = frequency ? statementData(report, frequency) : []
  return <>
    <section id="fundamental" className="dossier-section">
      <div className="dossier-heading">
        <div>
          <h2>Financial performance</h2>
          <p>{frequency ? 'Select a figure to inspect its source and calculation.'
            : 'Earnings, cash generation and financial position.'}</p>
        </div>
        {frequencies.length > 1 && <div className="segmented" role="group" aria-label="Financial statement frequency">
          {frequencies.map(f => <button key={f} type="button" aria-pressed={frequency === f} onClick={() => setSelected(f)}>
            {f === 'annual' ? 'Annual' : 'Quarterly'}
          </button>)}
        </div>}
      </div>
      {frequency && <FinancialComparison report={report} frequency={frequency} open={open}/>}
      {frequency && <OlderMeasures report={report} frequency={frequency} open={open}/>}
      <StatementFrequency.Provider value={frequency}>{takeaway}</StatementFrequency.Provider>
      {chartsVisible && frequency && <TrendCharts points={points} frequency={frequency}/>}
    </section>
    {frequency && <StatementBrowser key={frequency} report={report} open={open} points={points} frequency={frequency}/>}
  </>
}

function StatementBrowser({ report, points, frequency, open }: StatementProps) {
  const [compact, setCompact] = useState(true)
  const [allDates, setAllDates] = useState(false)
  const sections = statements.flatMap(({ title, names }) => {
    const rows = names.filter(name => points.some(p => p.metric === name))
    if (!rows.length) return []
    const relevant = points.filter(p => rows.includes(p.metric))
    const dates = [...new Set(relevant.map(p => p.period!.end))].reverse()
    return [{ title, rows, dates }]
  })
  const canExpand = sections.some(section => section.dates.length > 4)
  return <section id="statements" className="dossier-section">
    <div className="dossier-heading">
      <div>
        <h2>Financial statements</h2>
        <p>{frequency === 'annual' ? 'Fiscal years' : 'Fiscal quarters'} · Newest period first. Select a value for evidence.</p>
      </div>
      <div className="statement-controls">
        <label><input type="checkbox" checked={!compact} onChange={e => setCompact(!e.target.checked)}/>Full amounts</label>
        {canExpand && <label><input type="checkbox" checked={allDates} onChange={e => setAllDates(e.target.checked)}/>All periods</label>}
      </div>
    </div>
    <details className="statement-method">
      <summary>How to read the comparisons</summary>
      <p>Year-over-year changes compare the newest column with a matching period one year earlier.
        The earlier period can fall outside the four most recent dates.</p>
      <p>Amount changes use the original unit. Growth divides the change by a positive prior value.
        For margins and returns, the difference between two rates is in percentage points (pp).</p>
      <p>A dash marks a gap in the comparable series. Signs show direction alone.</p>
    </details>
    {sections.map(({ title, rows, dates }, i) => {
      const shown = allDates ? dates : dates.slice(0, 4)
      const visible = rows.filter(name => points.some(point =>
        point.metric === name && point.period?.end && shown.includes(point.period.end) && validAmount(point)
      ))
      if (!visible.length) return null
      return <details key={title} className="dossier-panel statement" open={i === 0}>
        <summary>{title}<span>{visible.length} {visible.length === 1 ? 'metric' : 'metrics'}</span></summary>
        <div className="table-wrap" role="region" aria-label={title + ' values'} tabIndex={0}>
          <table aria-label={title}>
            <thead>
              <tr>
                <th scope="col">Metric</th>
                {shown.map(day => <th scope="col" key={day}><time dateTime={day}>{date(day)}</time></th>)}
                <th scope="col">YoY change</th>
                <th scope="col">YoY growth</th>
              </tr>
            </thead>
            <tbody>
              {visible.map(name => {
                const series = points.filter(point => point.metric === name)
                const scale = tableScale(series)
                const byDay = new Map(series.map(p => [p.period!.end, p]))
                const current = byDay.get(shown[0])
                return <tr key={name}>
                  <th scope="row">{metricName(name)}</th>
                  {shown.map(day => {
                    const point = byDay.get(day)
                    return <td key={day}>{point
                      ? <button className="datum" type="button" title={point.value + ' ' + point.unit}
                          aria-label={metricName(name) + ', ' + date(day) + ', ' + financial(point.value, point.unit, false) + ', inspect evidence'}
                          onClick={() => open(point)}>{scale.withSymbol(point, compact)}</button>
                      : '—'}</td>
                  })}
                  <ChangeCells report={report} current={current} series={series} compact={compact}/>
                </tr>
              })}
            </tbody>
          </table>
        </div>
      </details>
    })}
  </section>
}

function ChangeCells({ report, current, series, compact }: {
  report: Report
  current?: Metric
  series: Metric[]
  compact: boolean
}) {
  const change = current && yearlyChange(report, current)
  if (!current || !change || !series.some(p => p.metric_id === change.prior.metric_id)) {
    return <><td>—</td><td>—</td></>
  }
  const basis = 'Compared with ' + date(change.prior.period?.end)
  const rates = change.unit === 'pp'
  const difference = Number(current.value) - Number(change.prior.value)
  const amount = (difference > 0 ? '+' : '') + financial(difference, current.unit, compact)
  return <>
    <td title={basis}>{rates ? signed(change.amount, 'pp') : amount}</td>
    <td title={basis}>{rates ? '—' : signed(change.amount)}</td>
  </>
}
