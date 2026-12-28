import { pricingBoundary } from './reader'
import { financial, date, valuationNotes, marketTimestamp } from '../../utils/reportFormat'
import { useState, type FormEvent } from 'react'
import { ArrowUpRight, RotateCcw } from 'lucide-react'
import type { PriceEstimate, EquityValuation, Metric, Report, ValuationGrid, ValuationInputs } from '../../types'
import { api } from '../../services/api'
import { frequencyData, signed, yearlyChange } from '../../utils/financial'
import { sourceURL, title } from '../../utils/display'
import { assumptionMap, calculationInputs } from './EvidenceInspector'
import { SensitivityTable } from '../charts/SensitivityTable'
import { ComparisonChart } from '../charts/ComparisonChart'
import './valuation.css'

type Props = {report: Report; points: Metric[]; open: (point: Metric) => void; chartsVisible?: boolean; onMargin?:(value:number)=>void}
const names: Record<string, string> = {
  pe: 'Fiscal-year P/E', ps: 'Price / sales', pb: 'Price / book',
  ev_ebit: 'Enterprise value / EBIT', ev_multiple: 'Enterprise-value multiple'
}
const explanations: Record<string, string> = {
  'Quote price': 'Market price per share',
  'Market capitalization': 'Market value of equity',
  'Enterprise value': 'Business value adjusted for debt and cash',
  'Diluted EPS': 'Earnings per share after dilution',
  'Free cash flow': 'Cash remaining after capital spending',
  'Fiscal-year P/E': 'Diluted earnings for the last fiscal year',
  'Trailing P/E': 'Earnings over the past 12 months',
  'Forward P/E': 'Forecast earnings per share',
  'P/E': 'Earnings window is unspecified',
  'Trailing P/S': 'Revenue over the past 12 months',
  'Price / sales': 'Revenue',
  'Price / book': 'Book value of equity',
  'PEG': 'Provider growth-adjusted P/E · forecast window unspecified',
  'Enterprise-value multiple': 'Operating measure in the calculation',
  'Enterprise value / EBIT': 'Earnings before interest and taxes',
  'EV/EBITDA': 'Earnings before interest, tax, depreciation and amortization'
}
const aliases: Record<string, string> = {'P/S':'Price / sales', 'P/B':'Price / book', 'EV/EBIT':'Enterprise value / EBIT'}
const label = (metric: string) => names[metric] ?? aliases[metric] ?? metric
const market = new Set(['Quote price', 'Market capitalization', 'Enterprise value'])
const business = new Set(['Diluted EPS', 'Free cash flow'])
const hasValue = (p: Metric) => p.value != null && String(p.value).trim() && Number.isFinite(Number(p.value))

function valuationRows(points: Metric[]) {
  const groups = new Map<string, Metric[]>()
  for (const point of points) {
    if (point.kind === 'scenario' || !Object.hasOwn(explanations, label(point.metric))) continue
    const key = JSON.stringify([point.metric, point.kind, point.method, point.price_basis, point.unit, point.period?.label])
    const series = groups.get(key) ?? []
    series.push(point)
    groups.set(key, series)
  }
  return [...groups.values()].flatMap(series => {
    const frequency = series[0].period?.label
    const metric = series[0].metric
    const history = frequency && series[0].unit === 'x'
      ? frequencyData(series.filter(p => p.period?.end), [metric], frequency, 'x') : []
    const end = series.map(p => p.period?.end ?? '').sort().at(-1)
    const latest = series.filter(p => (p.period?.end ?? '') === end)
    const conflict = new Set(latest.map(p => hasValue(p) ? Number(p.value) : null)).size > 1
    return latest.map((point, i) => ({
      point, conflict, frequency, history: i === 0 && !conflict ? history : []
    }))
  })
}

function basisNote(point: Metric, report: Report) {
  if (point.metric === 'pe' || point.metric === 'ev_multiple') {
    const [price, denominator] = calculationInputs(report, point)
    const end = denominator?.period
    const period = end ? 'Period ended ' + date(end) : 'Financial period unavailable'
    const priced = price?.period ?? (point.period?.label === 'quote date' ? point.period.end : undefined)
    return [period, priced ? 'Price on ' + date(priced) : 'Pricing date unavailable'].join(' · ')
  }
  if (!point.period?.end && !point.as_of) return 'Date unavailable'
  const basis = point.price_basis || (point.period?.label === 'quote date' ? undefined : point.period?.label)
  return [basis && title(basis), date(point.period?.end ?? point.as_of)].filter(Boolean).join(' · ')
}

type Row = ReturnType<typeof valuationRows>[number]
type RowProps = Pick<Props, 'report' | 'open'> & {rows: Row[]}

function sourceName(report: Report, point: Metric) {
  const id = report.evidence_aliases?.[point.evidence_id] ?? point.evidence_id
  return report.evidence.find(item => item.evidence_id === id)?.source?.name || 'Source unavailable'
}

function PricingSection({rows, report, open, snapshot = false}: RowProps & {snapshot?: boolean}) {
  if (!rows.length) return null
  return <section className="valuation-strip">
    <header>
      <h3>{snapshot ? 'Market pricing' : 'Earnings and cash flow'}</h3>
      {snapshot && <small>Saved snapshot · Research cutoff {date(report.brief.as_of)}</small>}
    </header>
    <div className="valuation-strip-body">
      {rows.map(({point, conflict}) => {
        const name = label(point.metric)
        const quote = point.metric === 'Quote price'
        const period = quote ? marketTimestamp(point, report) : basisNote(point, report)
        const change = !snapshot && !conflict && report.metrics && yearlyChange(report, point)
        const action = point.kind === 'observed' ? 'View evidence' : 'View calculation'
        return <button type="button" key={point.metric_id} onClick={() => open(point)}
          data-quote={quote} aria-haspopup="dialog" title={action}>
          <strong>{name}<ArrowUpRight size={16} aria-hidden/></strong>
          <b>{hasValue(point) ? financial(point.value, point.unit, !quote) : 'Unavailable'}</b>
          <span>{explanations[name]}</span>
          {change && <span>{signed(change.amount, change.unit)} year over year</span>}
          <small>{period}</small>
          <small>{sourceName(report, point)}{quote && point.price_basis && ' · ' + title(point.price_basis)}</small>
          {conflict && <em>Sources differ for this period. Check both records.</em>}
        </button>
      })}
    </div>
  </section>
}

const earningsOrder = ['Trailing P/E', 'Fiscal-year P/E', 'Forward P/E', 'P/E']
function rank(point: Metric) {
  const index = earningsOrder.indexOf(label(point.metric))
  return index < 0 ? earningsOrder.length : index
}

function Multiples({rows, report, open}: RowProps) {
  const earnings = rows.filter(({point}) => earningsOrder.includes(label(point.metric)))
  return <section className="valuation-ratios">
    <header>
      <h3>Valuation multiples</h3>
      <small>Select a row to inspect its source or calculation</small>
    </header>
    <table aria-label="Valuation multiples">
      <thead><tr>
        <th scope="col">Multiple</th>
        <th scope="col">Value</th>
        <th scope="col">Basis</th>
        <th scope="col">Source</th>
      </tr></thead>
      <tbody>{rows.map(({point, conflict}) => {
        const name = label(point.metric)
        const observed = point.kind === 'observed'
        const value = hasValue(point) ? financial(point.value, point.unit) : 'Unavailable'
        const period = basisNote(point, report)
        return <tr key={point.metric_id}>
          <th scope="row">
            <button type="button" aria-haspopup="dialog" onClick={() => open(point)}
              aria-label={name + ', ' + value + ', ' + period + (observed ? ', view evidence' : ', view calculation')}>
              {name} <ArrowUpRight size={15} aria-hidden/>
            </button>
          </th>
          <td>{value}</td>
          <td>{explanations[name]}<small>{period}</small>
            {conflict && <em>Conflicting observations for this period</em>}
          </td>
          <td>{['Forward P/E', 'PEG'].includes(point.metric) ? 'Forecast-based' : observed ? 'Market data' : 'Calculation'}<small>{sourceName(report, point)}</small></td>
        </tr>
      })}</tbody>
    </table>
    {earnings.length > 0 && <details className="earnings-guide">
      <summary>How to compare earnings multiples</summary>
      <p>A fiscal-year P/E uses a completed accounting year. Trailing earnings roll forward each quarter. Forecast revisions can change a forward P/E even when the share price holds steady.</p>
      <p>Match the earnings window, dilution basis and price date before comparing multiples. A lower P/E alone cannot establish undervaluation.</p>
    </details>}
  </section>
}

function RelativeValue({report, open}: Pick<Props, 'report' | 'open'>) {
  const assessment = report.valuation_assessment
  if (!assessment) return null
  const byId = new Map(report.metrics.map(p => [p.metric_id, p]))
  const inputs = assessment.references.flatMap(ref => {
    const item = byId.get(ref)
    return item ? [item] : []
  })
  if (inputs.length !== assessment.references.length) {
    return <p className="valuation-limit">Comparison inputs are missing from this snapshot.</p>
  }
  const quote = inputs.find(p => p.metric === 'Quote price')
  if (!quote) return null
  const {currency} = report.brief
  const indicators = inputs.filter(p => ['Trailing P/E', 'Forward P/E', 'Price / book', 'PEG',
    'Estimated EPS growth (5y)'].includes(p.metric))
  return <section className="relative-value">
    <header>
      <div><small>Valuation assessment · {date(quote.period?.end)}</small><h3>{assessment.verdict}</h3></div>
      <button className="equity-price" onClick={() => open(quote)}>Share price {financial(quote.value, quote.unit, false)} ↗</button>
    </header>
    <p>{assessment.explanation}</p>
    <div className="relative-signals">
      {indicators.map(p => <button key={p.metric_id} onClick={() => open(p)}>
        <small>{p.metric === 'PEG' ? 'Provider PEG' : p.metric}</small>
        <strong>{financial(p.value,p.unit)} ↗</strong>
      </button>)}
      {assessment.historical_growth != null && <div><small>Historical EPS CAGR</small>
        <strong>{financial(assessment.historical_growth,'fraction')}</strong></div>}
    </div>
    {assessment.comparisons.length > 0 && <>
      <div className="relative-grid">
        {assessment.comparisons.map(row => {
          const actual = byId.get(row.current)
          const benchmark = byId.get(row.benchmark)
          if (!actual || !benchmark) return null
          const gap = Number(row.premium)
          return <div key={row.benchmark}>
            <button onClick={() => open(benchmark)}>{benchmark.metric} ↗
              <small>{Object.keys(benchmark.operands ?? {}).length} observations · {date(benchmark.period?.end)}</small>
            </button>
            <div><small>Company / median</small>{financial(actual.value,'x')} / {financial(benchmark.value,'x')}</div>
            <div><small>{gap < 0 ? 'Discount' : gap > 0 ? 'Premium' : 'At median'}</small>
              <strong>{financial(Math.abs(gap),'fraction')}</strong></div>
            <div><small>Implied price</small>{row.implied_price == null ? '—' : financial(row.implied_price,currency,false)}</div>
          </div>
        })}
      </div>
      <small>Gaps of at least 10% count toward the relative screen. Implied prices use matching per-share figures multiplied by the median. They are separate from intrinsic value.</small>
    </>}
    <details>
      <summary>Growth, earnings quality and limitations</summary>
      {assessment.lynch_price != null && <p><b>Peter Lynch growth check · {financial(assessment.lynch_price,currency,false)}</b></p>}
      <ul>{valuationNotes(report).map((note,i) => <li key={i}>{note}</li>)}</ul>
      <small>Inspect the source figures</small>
      <div className="relative-signals">
        {inputs.filter(p => !indicators.includes(p) && p !== quote && !p.metric.includes('median ·')).map(p =>
          <button key={p.metric_id} onClick={() => open(p)}>
            <small>{p.metric} · {date(p.period?.end)}</small>{financial(p.value,p.unit)} ↗
          </button>)}
      </div>
    </details>
  </section>
}

function EquitySensitivity({report, points, open}: Props) {
  const models = report.equity_ranges ?? []
  const [selected, choose] = useState(0)
  const model = models[selected] ?? models[0]
  if (!model) return null
  const [low, fair, high] = [model.low, model.fair, model.high].map(Number)
  const inputs = model.references.flatMap(id => report.metrics.filter(p => p.metric_id === id))
  const valid = [low,fair,high].every(Number.isFinite) && low > 0 && low < fair && fair < high &&
    inputs.length === model.references.length && inputs.length > 0
  if (!valid) return <p className="valuation-limit">The saved equity scenario has incomplete inputs.</p>
  const money = (value: number) => financial(value, model.currency, false)
  const quotes = points.filter(p => p.metric === 'Quote price' && p.kind === 'observed' &&
    p.unit === model.currency && hasValue(p) && Number(p.value) > 0 && p.period?.end)
  const quote = quotes.sort((a,b) => b.period!.end.localeCompare(a.period!.end))[0]
  const age = quote ? Date.parse(report.brief.as_of) - Date.parse(quote.period!.end) : NaN
  const comparable = quote && age >= 0 && age <= 7 * 86400000 &&
    !quotes.some(p => p.period?.end === quote.period?.end && Number(p.value) !== Number(quote.value)) &&
    !report.conflicts.some(c => c.evidence_ids.includes(quote.evidence_id)) &&
    !report.limitations.some(l => /price discrepancy|stale quote|currency[ _]mismatch/i.test(l.item))
  const price = comparable ? Number(quote.value) : undefined
  const ceiling = Math.max(high, price ?? 0) * 1.14
  const floor = Math.min(low, price ?? low) * .82
  const pos = (value:number) => 100 * (value - floor) / (ceiling - floor) + '%'
  const dcf = model.method === 'DCF'
  return <section className="equity-model">
    <header>
      <div><small>Illustrative equity value · {model.currency} per share</small>
        <h3>{dcf ? 'Discounted cash flow' : 'Dividend discount model'}</h3></div>
      {models.length > 1 && <div className="equity-picker" role="group" aria-label="Valuation method">
        {models.map((item, i) => <button key={item.method} aria-pressed={item.method === model.method}
          onClick={() => choose(i)}>{item.method}</button>)}
      </div>}
    </header>
    <div className="equity-levels">
      {[low, fair, high].map((amount, i) => <div key={i}>
        <span>{['Higher discount rate', 'Base discount rate', 'Lower discount rate'][i]}</span>
        <strong>{money(amount)}</strong>
        <small>{financial(model.rates[i], 'fraction')} required return</small>
      </div>)}
    </div>
    <div className="equity-scale" aria-hidden="true">
      <div style={{width: pos(low)}}/><div style={{left: pos(high)}}/>
      <i style={{left: pos(fair)}}/>{price !== undefined && <b style={{left: pos(price)}}/>}
    </div>
    <p aria-live="polite">{price === undefined ? 'No comparable, recent saved quote for this range.' :
      <><button className="equity-price" onClick={() => open(quote)}>Quote {money(price)} ↗</button>
        {' on '}{date(quote.period?.end)} · {price < low ? 'Below' : price > high ? 'Above' : 'Within'} the modeled range.
        {' '}{signed((price / fair - 1) * 100)} versus the base estimate.</>}</p>
    <p>{dcf ? 'This model values cash available to shareholders after investment and net borrowing.' :
      'This model values distributions to shareholders. It excludes the value of earnings the company retains.'}
      {' '}The thresholds show sensitivity to required returns. They are not trading signals.</p>
    <details>
      <summary>How these prices were calculated · {inputs.length} inputs</summary>
      <p>{dcf ? 'Present value of five annual equity cash flows plus a discounted terminal perpetuity.' :
        'Next annual dividend per share divided by required return minus perpetual growth.'}</p>
      <dl className="valuation-assumptions">
        <div><dt>Starting amount per share</dt><dd>{money(Number(model.starting_cash_per_share))}</dd></div>
        {dcf && <div><dt>Annual growth · {model.years} years</dt><dd>{financial(model.growth,'fraction')}</dd></div>}
        <div><dt>Perpetual growth</dt><dd>{financial(model.terminal_growth,'fraction')}</dd></div>
      </dl>
      {model.assumptions.map(note => <p key={note}>{note}</p>)}
      <div className="equity-inputs">{inputs.map(p => <button key={p.metric_id} onClick={() => open(p)}>
        <small>{date(p.period?.end)} · {sourceName(report,p)}</small>
        {p.metric}<strong>{financial(p.value,p.unit)} ↗</strong>
      </button>)}</div>
    </details>
  </section>
}

export function ValuationWorkspace({report, points, open, chartsVisible = true, onMargin}: Props) {
  const rows = valuationRows(points)
  const observations = rows.filter(({point}) => market.has(point.metric))
    .sort((a,b)=>Number(b.point.metric==='Quote price')-Number(a.point.metric==='Quote price'))
  const financials = rows.filter(({point}) => business.has(point.metric))
  const multiples = rows.filter(({point}) => !market.has(point.metric) && !business.has(point.metric))
    .sort((a,b) => rank(a.point) - rank(b.point))
  const histories = multiples.filter(row => row.history.length > 1)
  const scenarios = points.filter(p => p.kind === 'scenario')
  return <div className="valuation-workspace">
    {report.valuation_v2 ? <PriceWorkspace onMargin={onMargin} key={report.report_id + report.valuation_v2.primary_method}
      report={report} value={report.valuation_v2} open={open}/> : <EquitySensitivity report={report} points={points} open={open}/>}
    {!report.valuation_v2 && <RelativeValue report={report} open={open}/>}
    <PricingSection snapshot rows={observations} report={report} open={open}/>
    {multiples.length > 0 ? <Multiples rows={multiples} report={report} open={open}/> :
      <p className="valuation-limit">A share price alone cannot show how much investors pay for each unit of earnings.</p>}
    {chartsVisible && histories.length > 0 && <div className="dossier-chart-grid">
      {histories.map(({point, history, frequency}) => <ComparisonChart key={point.metric_id}
        title={label(point.metric) + ' history'} points={history} names={[point.metric]} unit="x" frequency={frequency!}/>)}
    </div>}
    <PricingSection rows={financials} report={report} open={open}/>
    {!report.valuation_v2 && !scenarios.length && !report.equity_ranges?.length && <p className="valuation-limit">
      Per-share models require three comparable years of supported equity cash flows or covered common dividends, with share counts.
    </p>}
    {scenarios.map(point => <Scenario key={report.report_id + point.metric_id} point={point} report={report} open={open}/>)}
  </div>
}

function scenarioInputs(point: Metric): ValuationInputs | null {
  const data = assumptionMap(point)
  const basis = data.cash_flow_basis
  if (!/^[A-Z]{3}$/.test(point.unit) || (basis !== 'fcff' && basis !== 'fcfe')) return null
  if (!data.discount_rate || !data.terminal_growth) return null
  try {
    const flows: unknown = JSON.parse(data.cash_flows)
    const discount = Number(data.discount_rate)
    const growth = Number(data.terminal_growth)
    if (!Array.isArray(flows) || !flows.length || flows.length > 25 || flows.at(-1) <= 0 ||
        !flows.every(n => typeof n === 'number' && Number.isFinite(n)) ||
        !Number.isFinite(discount) || !Number.isFinite(growth)) return null
    return {cash_flows: flows, discount, growth, basis, unit: point.unit}
  } catch {
    return null
  }
}

function Scenario({point, report, open}: Omit<Props, 'points'> & {point: Metric}) {
  const base = scenarioInputs(point)
  const basis = assumptionMap(point).cash_flow_basis
  const subject = basis === 'fcff' ? 'enterprise value' : basis === 'fcfe' ? 'total equity value' : 'unclassified basis'
  const band = report.scenario_sensitivity?.find(item => item.metric_id === point.metric_id && item.unit === point.unit)
  return <section className="valuation-scenario">
    <header>
      <h3>Discounted cash flow · {subject}</h3>
      <button type="button" className="button ghost" aria-haspopup="dialog" onClick={() => open(point)}>
        Inspect inputs and method <ArrowUpRight size={16} aria-hidden="true"/>
      </button>
    </header>
    <dl className="valuation-assumptions">
      <div><dt>Hypothetical estimate</dt><dd>{hasValue(point) ? financial(point.value, point.unit) : 'Unavailable'}</dd></div>
      {base && <>
        <div><dt>Forecast period</dt><dd>{base.cash_flows.length} {base.cash_flows.length === 1 ? 'year' : 'years'}</dd></div>
        <div><dt>{basis === 'fcff' ? 'Discount rate (WACC)' : 'Cost of equity'}</dt><dd>{percentage(base.discount)}%</dd></div>
        <div><dt>Terminal growth</dt><dd>{percentage(base.growth)}%</dd></div>
      </>}
    </dl>
    {basis === 'fcff' && <p>Enterprise value covers the whole business. Comparing it with a share price requires adjustments for debt, cash, other claims and share count.</p>}
    {basis === 'fcfe' && <p>This estimate covers all equity holders. A per-share comparison requires a consistent share count.</p>}
    {band && <div className="scenario-band">
      <span>{financial(band.low, band.unit)}</span><i/><span>{financial(band.high, band.unit)}</span>
      <small>Modeled range for a ±{band.rate_shift_percentage_points} percentage-point discount-rate change.</small>
    </div>}
    {base ? <SensitivityTest base={base} point={point}/> :
      <p className="valuation-limit">Sensitivity testing requires a defined cash flow basis, currency, rates and one to 25 annual projections ending in positive cash flow.</p>}
  </section>
}

const percentage = (fraction: number) => String(Number((fraction * 100).toPrecision(15)))

function ScenarioComparison({result, point}: {result: ValuationGrid; point: Metric}) {
  const values = result.cells.flat().filter((v): v is number => v != null && Number.isFinite(v))
  const format = (value: number) => financial(value, point.unit)
  return <div className="scenario-results">
    <h4 role="status">Test value {format(result.value)} · Saved value {financial(point.value, point.unit)}</h4>
    <p>Rows vary the discount rate. Columns vary terminal growth. The outline marks your test. A dash marks an unavailable combination.</p>
    {values.length > 0 && <div className="valuation-key">
      <span>Low {format(Math.min(...values))}</span>
      <i aria-hidden/>
      <span>High {format(Math.max(...values))}</span>
    </div>}
    <SensitivityTable result={result} unit={point.unit}/>
  </div>
}

function SensitivityTest({base, point}: {base: ValuationInputs; point: Metric}) {
  const [discount, setDiscount] = useState(percentage(base.discount))
  const [growth, setGrowth] = useState(percentage(base.growth))
  const [result, setResult] = useState<ValuationGrid>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  function clearResult() {
    setResult(undefined)
    setError('')
  }
  function reset() {
    clearResult()
    setDiscount(percentage(base.discount))
    setGrowth(percentage(base.growth))
  }
  async function calculate(event: FormEvent) {
    event.preventDefault()
    if (busy) return
    clearResult()
    if (Number(growth) >= Number(discount)) {
      setError('Enter terminal growth below the discount rate.')
      return
    }
    setBusy(true)
    try {
      setResult(await api.valuation({...base, discount: Number(discount) / 100, growth: Number(growth) / 100}))
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Scenario could not be calculated.')
    } finally {
      setBusy(false)
    }
  }

  return <details className="sensitivity-test">
    <summary>Explore sensitivity to growth and discount rates</summary>
    <p>Cash flow projections stay fixed. Changing these rates leaves the saved report unchanged.</p>
    <form className="scenario-form" onSubmit={calculate} onReset={reset} aria-busy={busy}>
      <label>{base.basis === 'fcff' ? 'Weighted average cost of capital' : 'Cost of equity'} (%)
        <input type="number" required min="0.01" max="100" step="any" value={discount}
          disabled={busy} onChange={event => {setDiscount(event.target.value); clearResult()}}/>
      </label>
      <label>Terminal growth (%)
        <input type="number" required min="-99.99" max="50" step="any" value={growth}
          disabled={busy} onChange={event => {setGrowth(event.target.value); clearResult()}}/>
      </label>
      <div>
        <button className="button ghost" type="submit" disabled={busy}>{busy ? 'Calculating…' : 'Test assumptions'}</button>
        <button className="button ghost" type="reset" disabled={busy}><RotateCcw size={14}/> Reset</button>
      </div>
    </form>
    {error && <p role="alert" className="notice">{error}</p>}
    {result && <ScenarioComparison result={result} point={point}/>}
  </details>
}

type Money = (value: number | string | null) => string
const positive = (n: number) => Number.isFinite(n) && n > 0
const pct = (n: number) => Number.isFinite(n) ? (n*100).toFixed(2) + '%' : 'Unavailable'

export function safety(fair:number, quote:number, expensive:number, mos:number) {
  if (!positive(fair) || !positive(quote) || !Number.isInteger(mos) || mos < 0 || mos > 50) return null
  const attractive = fair * (100-mos) / 100
  const current = (fair-quote)/fair
  const upside = (fair-quote)/quote
  const decline = Math.max(0,(quote-attractive)/quote)
  const meets = quote <= attractive
  const status = positive(expensive) && expensive > fair && quote > expensive ? 'Above the optimistic estimate'
    : quote > fair * 11 / 10 ? 'More than 10% above fair value'
    : meets ? 'Meets your margin'
    : quote >= fair * 9 / 10 ? 'Within 10% of fair value' : 'Below fair value'
  return {attractive, current, upside, decline, status, meets}
}

function PriceLadder({quote, fair, low, high, money}: {
  quote:number; fair:number; low:number; high:number; money:Money
}) {
  const floor = low*.8
  const ceiling = Math.max(high || 0, fair*1.2)*1.1
  const pos = (x:number) => 100*Math.max(0,Math.min(1,(x-floor)/(ceiling-floor)))+'%'
  const outside = quote < floor ? 'Below scale' : quote > ceiling ? 'Above scale' : ''
  return <div className="value-ladder">
    <div className="value-track" aria-hidden="true">
      <span style={{width:pos(low)}}/>
      {high>fair && <span className="value-premium" style={{left:pos(high)}}/>}
      <i style={{left:pos(fair)}}/>
      <b style={{left:pos(quote)}}/>
    </div>
    <div className="value-labels"><span>Safety margin met</span><span>Fair value</span>
      {high>fair && <span>Above bull case</span>}</div>
    <small>◆ Market price {money(quote)} {outside && ' · '+outside}</small>
  </div>
}

type Adjustment = {mos:number; setMos:(n:number)=>void}

function PercentageInput({mos,setMos,label}:Adjustment & {label:string}) {
  const [draft,edit] = useState<string|null>(null)
  function select(n:number) {
    if (!Number.isFinite(n)) return
    edit(null)
    setMos(Math.min(50, Math.max(0, Math.round(n))))
  }
  return <div>
      <label>{label}
        <span><input type="number" min="0" max="50" step="1" inputMode="numeric"
          aria-label={label+' percentage'} value={draft ?? mos}
          onBlur={()=>edit(null)}
          onChange={event=>event.target.value==='' ? edit('') : select(event.target.valueAsNumber)}/>%</span>
      </label>
      <input type="range" min="0" max="50" step="1" aria-label={label}
        aria-valuetext={mos+' percent'} value={mos} onChange={e=>select(e.target.valueAsNumber)}/>
      <div className="value-presets">{[10,15,20,25,30,40,50].map(n=>
        <button type="button" key={n} aria-pressed={mos===n} onClick={()=>select(n)}>{n}%</button>)}</div>
    </div>
}

function MarginControl({mos,setMos,metrics}:Adjustment & {metrics:NonNullable<ReturnType<typeof safety>>}) {
  return <div className="value-control">
    <PercentageInput mos={mos} setMos={setMos} label="Margin of safety"/>
    <dl aria-live="polite">
      <div><dt>Current safety margin</dt><dd>{pct(metrics.current)}</dd></div>
      <div><dt>Upside to fair value</dt><dd>{pct(metrics.upside)}</dd></div>
      <div><dt>Decline needed to meet margin</dt><dd>{pct(metrics.decline)}</dd></div>
    </dl>
  </div>
}

function Ranges({models,quote,money}:{models:PriceEstimate[];quote:number;money:Money}) {
  const values = models.flatMap(m=>[Number(m.bear?.price),Number(m.base.price),Number(m.bull?.price)])
  const min = Math.min(...values.filter(positive), positive(quote) ? quote : Infinity)*.92
  const max = Math.max(...values.filter(positive), positive(quote) ? quote : 0)*1.08
  const pos = (n:number)=>100*(n-min)/(max-min)+'%'
  return <div className="value-ranges">
    <h4>Scenario ranges</h4>
    <small>Line · bear to bull | Dot · base {positive(quote) && ' | Diamond · market price'}</small>
    {models.map(m=>{
      const a = Number(m.bear?.price)
      const b = Number(m.bull?.price)
      const base = Number(m.base.price)
      return <div className="value-range" key={m.method}>
        <span>{m.method}</span>
        <div className="value-track" aria-hidden="true">
          {positive(a) && positive(b) && <span style={{left:pos(Math.min(a,b)),right:pos(max-Math.max(a,b)+min)}}/>}
          <i style={{left:pos(base)}}/>
          {positive(quote) && <b style={{left:pos(quote)}}/>}
        </div>
        <strong>{money(base)}</strong>
      </div>
    })}
  </div>
}

function ScenarioTable({model,money}:{model:PriceEstimate;money:Money}) {
  return <div className="value-table" tabIndex={0} role="region" aria-label={model.method+' scenarios'}>
    <table>
      <caption>{model.method} · assumptions per case</caption>
      <thead><tr><th>Case</th><th>Price</th>
        {model.base.rate && <th>Cost of equity</th>}
        {model.base.growth && <th>Initial growth</th>}
        {model.base.terminal && <th>Terminal growth</th>}
        {model.base.roe && <th>Long-run ROE</th>}
        {model.base.multiple && <th>Multiple</th>}
      </tr></thead>
      <tbody>{(['bear','base','bull'] as const).map(key=>{
        const s = model[key]
        if (!s) return null
        return <tr key={key}><th scope="row">{key}</th>
          <td>{money(s.price)}</td>
            {s.rate && <td>{pct(Number(s.rate))}</td>}
            {s.growth && <td>{pct(Number(s.growth))}</td>}
            {s.terminal && <td>{pct(Number(s.terminal))}</td>}
            {s.roe && <td>{pct(Number(s.roe))}</td>}
            {s.multiple && <td>{financial(s.multiple,'x')}</td>}

        </tr>
      })}</tbody>
    </table>
  </div>
}

function EquityHeatmap({model,money}:{model:PriceEstimate;money:Money}) {
  const cells = model.sensitivity
  if (!cells.length) return null
  const rates = [...new Set(cells.map(c=>c.rate))]
  const terminals = [...new Set(cells.map(c=>c.terminal))]
  return <div className="value-table" role="region" tabIndex={0} aria-label="DCF sensitivity">
    <table>
      <caption>FCFE sensitivity · terminal value contributes {pct(Number(model.base.terminal_share))} of base value</caption>
      <thead><tr><th>Ke ↓ / growth →</th>{terminals.map(t=><th key={t}>{pct(Number(t))}</th>)}</tr></thead>
      <tbody>{rates.map(r=><tr key={r}>
        <th scope="row">{pct(Number(r))}</th>
        {terminals.map(t=>{
          const cell = cells.find(c=>c.rate===r && c.terminal===t)
          const relative = Number(cell?.price)/Number(model.base.price)
          const heat = !Number.isFinite(relative) ? undefined
            : relative < 0.8 ? 'lowest'
            : relative < 0.95 ? 'lower'
            : relative <= 1.05 ? 'base'
            : relative <= 1.2 ? 'higher' : 'highest'
          return <td key={t} data-heat={heat} data-base={model.base.rate===r && model.base.terminal===t}
            style={cell?.price ? {backgroundColor:'color-mix(in srgb, var(--accent) '+Math.max(4,Math.min(36,18+(relative-1)*55))+'%, transparent)'} : {}}>
            {money(cell?.price ?? null)}
          </td>
        })}
      </tr>)}</tbody>
    </table>
    <small>Initial growth held constant. Cells require cost of equity at least one percentage point above terminal growth.</small>
  </div>
}

type PriceProps = {report: Report; value: EquityValuation; open?:Props['open']; print?:boolean; onMargin?:(value:number)=>void}

function PublishedEstimate({report,value,open}:PriceProps) {
  const point = report.metrics.find(m=>m.metric_id === value.published_ref)
  if (!point || point.metric !== 'Published fair value' || point.kind !== 'observed' ||
      !positive(Number(point.value)) || point.unit !== value.currency + '/share' ||
      !point.period?.end || point.period.end > value.as_of ||
      !value.references.includes(point.metric_id)) return null
  const evidence = report.evidence.find(item=>item.evidence_id === point.evidence_id)
  const url = sourceURL(evidence?.source.url)
  if (!evidence || !url?.startsWith('https://') || !evidence.source.published_at) return null
  const publisher = new URL(url).hostname.replace(/^www\./,'')
  const publishers:Record<string,string> = {
    'morningstar.com':'Morningstar', 'morningstar.in':'Morningstar India', 'simplywall.st':'Simply Wall St'
  }
  if (publishers[publisher] !== evidence.source.name) return null
  const age = Date.parse(value.as_of)-Date.parse(point.period.end)
  const stamp = Date.parse(evidence.source.published_at)
  if (!Number.isFinite(age) || age<0 || age>90*86400000 || !Number.isFinite(stamp) ||
      new Date(stamp).toISOString().slice(0,10)!==point.period.end) return null
  return <aside className="published-price" aria-label="External valuation">
    <div>
      <small>Published fair value · external opinion</small>
      <strong>{financial(point.value,point.unit)}</strong>
      <a href={url} target="_blank" rel="noopener noreferrer">
        {evidence.source.name} ↗ · {date(point.period.end)}
      </a>
    </div>
    <div>
      <p>The publisher uses its own assumptions. FinPilot’s price thresholds require a supported primary model.</p>
      {open && <button type="button" onClick={()=>open(point)}>Inspect source</button>}
    </div>
  </aside>
}

function ValuationLimits({value}: {value:EquityValuation}) {
  const gaps = [...new Set(value.exclusions)].filter(x=>!value.check_method || !x.startsWith(value.check_method))
  if (!value.primary && !gaps.length && !value.confidence_notes?.length) return null
  return <div className="value-gaps">
    {value.primary && <p>A matching market quote is needed to compare your entry price.</p>}
    {(gaps.length>0 || !value.primary) && <details>
      <summary>Review the inputs</summary>
      {!value.primary && <p>{pricingBoundary(value)}</p>}
      <ul>{gaps.map(gap=><li key={gap}>{gap}</li>)}</ul>
    </details>}
  </div>
}

export function PriceWorkspace(props:PriceProps) {
  const {report,value} = props
  const identity = [report.report_id, value.version, value.primary_method, value.as_of, value.fair,
    value.quote_ref, value.comparison?.benchmark_ref].join('/')
  return <PricePanel key={identity} {...props}/>
}

function ModelDetails({model, currency, print}: {model:PriceEstimate; currency:string; print?:boolean}) {
  const bank = model.method === 'Residual income'
  if (!model.base.years?.length) return null
  const amount = (x:string)=>financial(x,currency,false)
  return <section className="projection">
    <h4>{model.method} · five-year calculation</h4>
    <p>{model.formula}. Amounts in {currency} per share.</p>
    {(['base','bear','bull'] as const).map(key=>{
      const c = model[key]
      if (!c?.years?.length || !c.terminal_value || !c.discounted_terminal) return null
      return <details open={print || key==='base'} key={key}>
        <summary>{key} · {amount(c.price)} · cost of equity {pct(Number(c.rate))}</summary>
        <div className="value-table" tabIndex={0} role="region" aria-label={key+' forecast'}>
          <table>
            <thead><tr><th>Year</th><th>Opening</th><th>Growth</th>{bank && <th>ROE</th>}
              <th>{bank?'Closing book':'Cash flow'}</th>{bank && <th>Residual income</th>}
              <th>Discount factor</th><th>Present value</th></tr></thead>
            <tbody>{c.years.map(y=><tr key={y.year}><th>{y.year}</th><td>{amount(y.opening)}</td>
              <td>{pct(Number(y.growth))}</td>{bank && <td>{pct(Number(y.roe))}</td>}
              <td>{amount(y.closing)}</td>{bank && <td>{amount(y.flow)}</td>}
              <td>{Number(y.factor).toFixed(4)}</td><td>{amount(y.present)}</td></tr>)}</tbody>
          </table>
        </div>
        <p>Terminal value {amount(c.terminal_value)} · Present value of terminal amount {amount(c.discounted_terminal)}</p>
      </details>
    })}
  </section>
}

function CashHistory({v,currency}:{v:EquityValuation;currency:string}) {
  const rows=v.cash_bridge
  if (!rows?.length) return null
  const amount=(x:string|null)=>x===null?'—':financial(x,currency)
  return <section className="projection">
    <h4>Cash available to equity holders</h4>
    <p>Operating cash less capital expenditure gives free cash flow. Add net borrowing and divide by diluted shares.</p>
    <div className="value-table" tabIndex={0} role="region" aria-label="FCFE components">
      <table><thead><tr><th>Period end</th><th>Operating cash</th><th>Capex</th><th>Free cash</th>
        <th>Net borrowing</th><th>Diluted shares</th><th>FCFE / share</th></tr></thead>
        <tbody>{rows.map(row=><tr key={row.end}><th>{date(row.end)} · {row.interim?'Interim':'Annual'}</th>
          <td>{amount(row.operating)}</td><td>{amount(row.capex)}</td><td>{amount(row.free_cash)}</td>
          <td>{amount(row.borrowing)}</td><td>{financial(row.diluted,'shares')}</td>
          <td>{amount(row.per_share)}</td></tr>)}</tbody></table>
    </div>
    {rows.filter(row=>row.flags.length).map(row=><p key={row.end}><strong>{date(row.end)}</strong> · {row.flags.join(' · ')}</p>)}
  </section>
}

function matchedComparison(report:Report, v:EquityValuation, quote?: Metric) {
  const c = v.comparison
  if (!c || !quote || !v.references.includes(c.input_ref) || !v.references.includes(c.benchmark_ref)) return
  const input = report.metrics.find(p=>p.metric_id===c.input_ref)
  const benchmark = report.metrics.find(p=>p.metric_id===c.benchmark_ref)
  if (!input || !benchmark || input.evidence_id!==quote.evidence_id || input.kind!=='observed' ||
      input.period?.end!==quote.period?.end || input.unit!==v.currency+'/share' || benchmark.unit!=='x' ||
      benchmark.period?.label!=='benchmark' || !quote.period || benchmark.period.end>quote.period.end) return
  const [group,basis] = benchmark.metric.split(' · ')
  if (!['5-year median','Peer median'].includes(group) ||
      !((basis==='Price / book' && input.metric==='Book value per share') ||
        (basis==='Trailing P/E' && input.metric==='Trailing EPS'))) return
  const history = group==='5-year median'
  const sample = Object.values(benchmark.operands ?? {}).map(Number).sort((a,b)=>a-b)
  if ((history ? sample.length!==20 : sample.length<3) || !sample.every(positive)) return
  const perShare = Number(input.value)
  const center = Number(c.median_price)
  const upper = Number(c.upper_price)
  // Verify that the saved view still reconciles with the cited sample, including ties.
  const at = (q:number)=>{
    const i=(sample.length-1)*q
    return sample[Math.floor(i)]+(i%1)*(sample[Math.ceil(i)]-sample[Math.floor(i)])
  }
  if (![perShare,center,Number(benchmark.value)].every(positive) ||
      Math.abs(at(.5)/Number(benchmark.value)-1)>1e-9 || Math.abs(at(.5)*perShare/center-1)>1e-9 ||
      (c.upper_price!=null && (!(upper>center) || !positive(upper) || Math.abs(at(.75)*perShare/upper-1)>1e-9))) return
  return {center,upper,input,benchmark,history,basis}
}

function PriceReference({report,value:v,open,print,mos,setMos,money,quote}:PriceProps & Adjustment & {
  money:Money; quote?:Metric
}) {
  const [entry,setEntry]=useState('')
  const age=quote?.period ? Date.parse(v.as_of)-Date.parse(quote.period.end) : NaN
  const closing = quote?.metric==='Unadjusted closing price' && quote.price_basis==='session_close' &&
    quote.period?.label==='daily' && v.closing_ref===quote.metric_id && !v.quote_ref
  const eligible=quote && (closing || (quote.metric==='Quote price' && quote.price_basis)) &&
    quote.kind==='observed' && quote.unit===report.brief.currency && quote.unit===v.currency &&
    v.references.includes(quote.metric_id) && age>=0 && age<=7*86400000 &&
    report.evidence?.some(e=>e.evidence_id===quote.evidence_id && e.source.listing===report.brief.ticker)
  const market = eligible ? Number(quote.value) : NaN
  const check = v.check && positive(Number(v.check.base.price)) ? v.check : null
  const multiple = !check && !closing && eligible ? matchedComparison(report,v,quote) : undefined
  const manual = !check && !positive(market)
  const relative = !!(check || multiple)
  const entered = /^\d{1,12}(\.\d{1,6})?$/.test(entry) ? Number(entry) : NaN
  const center = check ? Number(check.base.price) : multiple?.center ?? (manual ? entered : market)
  const high = check ? Number(check.bull?.price) : multiple?.upper ?? center*(100+mos)/100
  const lower = center*(100-mos)/100
  const ratio = multiple?.basis==='Price / book' ? 'P/B' : 'P/E'
  const title = check ? check.method+' cross-check' : multiple ?
    (multiple.history?'Five-year':'Peer')+' '+ratio+' comparison' : manual ? 'Your price scenario' : 'Market price scenario'
  const anchor = check ? 'Check estimate' : multiple ? 'Price at median '+ratio : manual ? 'Your assumption' :
    closing ? 'Last confirmed close' : 'Market quote'
  const showMarket = positive(market) && relative
  if (manual && print) return null
  return <section className="price-reference" aria-label="Price comparison">
    <header><h4>{title}</h4><small>{relative?'Indicative comparison':'Illustrative range'}</small></header>
    {manual && <div className="price-entry">
      <label>Assumed price per share {v.currency && '('+v.currency+')'}
        <input type="number" min="0" step="any" inputMode="decimal" value={entry}
          onChange={e=>setEntry(e.target.value)} aria-invalid={!!entry && !positive(entered)}/>
      </label>
      <p>{entry && !positive(entered) ? 'Enter a positive price with up to six decimal places.' :
        'No comparable quote passed the source checks. Enter a price to test a range. This assumption stays on this page.'}</p>
    </div>}
    {positive(center) && <>
      <div className="value-prices" aria-live="polite">
        <div><small>{mos}% below reference</small><strong>{money(lower)}</strong></div>
        <div><small>{anchor}</small><strong>{money(center)}</strong></div>
        {(high>center || !relative) ? <div>
          <small>{multiple?'Price at 75th percentile':check?'Check · bull case':mos+'% above reference'}</small>
          <strong>{money(high)}</strong>
        </div> : showMarket && <div><small>Market quote</small><strong>{money(market)}</strong></div>}
      </div>
      <p className="reference-caption">
        {showMarket && <><strong>Market quote {money(market)}</strong> · {date(quote?.period?.end)}. </>}
        {multiple ? <>Applying the {multiple.history?'historical':'peer'} median of {Number(multiple.benchmark.value).toFixed(2)}× to{' '}
          {multiple.basis==='Price / book'?'book value per share':'trailing EPS'} gives {money(center)} per share.
          {multiple.basis==='Price / book' && ' Book value can miss the value of intangible assets.'}
          {' '}These multiples do not establish intrinsic fair value.</> :
          check ? 'This independent estimate is shown separately because the primary model lacks enough inputs.' :
            <>The range uses the same percentage on either side of {manual?'your assumption':
              (closing?'the closing price on ':'the recorded quote on ')+date(quote?.period?.end)}.
              It shows price sensitivity only. Fair value remains undetermined.</>}
      </p>
      {!print && <div className="value-control">
        <PercentageInput mos={mos} setMos={setMos} label={relative?'Discount to reference':'Scenario width'}/>
        <dl>
          <div><dt>{relative?'Discount per share':'Move per share'}</dt><dd>{financial(center-lower,v.currency??'',false)}</dd></div>
          {showMarket && <div><dt>Quote vs. reference</dt><dd>{market>center?'+':''}{pct(market/center-1)}</dd></div>}
          {open && eligible && <div><dt>Price source</dt><dd><button type="button" onClick={()=>open(quote)}>Inspect ↗</button></dd></div>}
        </dl>
      </div>}
      {multiple && <div className="reference-inputs">
        {[multiple.input,multiple.benchmark].map(p=>{
          const source=report.evidence.find(e=>e.evidence_id===p.evidence_id)?.source
          const text=p.metric+' · '+p.value+' '+p.unit+' · '+date(p.period?.end)+' · '+(source?.name??'')
          return open ? <button key={p.metric_id} type="button" onClick={()=>open(p)}>{text} ↗</button> :
            <small key={p.metric_id}>{text}</small>
        })}
      </div>}
    </>}
  </section>
}

function PricePanel({report,value:v,open,print,onMargin}:PriceProps) {
  const selected=report.displayMargin ?? 20
  const [mos,setMos] = useState(print && Number.isInteger(selected) && selected>=0 && selected<=50 ? selected : 20)
  const inconclusive = v.version===4 && v.disagreement && !!v.check
  const byId = new Map(report.metrics.map(p=>[p.metric_id,p]))
  const quote = v.quote_ref ? byId.get(v.quote_ref) : undefined
  const currency = v.currency ?? ''
  const fair = Number(v.fair)
  const price = quote?.kind==='observed' && quote?.metric==='Quote price' && quote.unit===currency && !v.quote_reason ? Number(quote.value) : NaN
  const expensive = Number(v.expensive)>fair && v.expensive === v.primary?.bull?.price ? Number(v.expensive) : 0
  const result = safety(fair,price,expensive,mos)
  const money:Money = n=>positive(Number(n)) ? financial(n,currency,false) : 'Unavailable'
  const models = [v.primary,v.check].filter((m):m is PriceEstimate=>!!m)
  const policy = v.policy
  const inputs = v.references.filter(id=>byId.get(id)?.metric!=='Published fair value')
  const inconsistent = v.primary
    ? v.currency!==report.brief.currency || !positive(fair) || v.primary.method!==v.primary_method ||
      Number(v.primary.base.price)!==fair || Math.abs(Number(v.attractive)/fair-.8)>1e-9
    : v.fair!==null || v.attractive!==null
  if (![2,3,4].includes(v.version) || inconsistent || v.references.some(id=>!byId.has(id)))
    return <p className="valuation-limit">Insufficient data to reconcile the saved valuation.</p>
  return <section className="value-desk">
    <header><h3>{v.primary ? v.category+' · '+v.primary_method : 'Price scenarios'}</h3>
      <small>Per share · {currency} · {date(v.as_of)} · V{v.version}</small></header>
    {inconclusive && <div className="value-verdict">
      <strong>Inconclusive · indicative prices</strong>
      <p>{v.primary_method} gives {money(v.fair)} and {v.check?.method} gives {money(v.check!.base.price)}.
        The gap exceeds 25%. The prices below use only the primary model.</p>
    </div>}
    {!v.primary && <PriceReference report={report} value={v}
      quote={positive(price)?quote:v.closing_ref ? byId.get(v.closing_ref) : undefined}
      open={open} print={print} mos={mos} setMos={n=>{setMos(n);onMargin?.(n)}} money={money}/>}
    {v.primary && v.confidence_notes?.map(note=><p key={note} className="valuation-limit"><strong>Low confidence</strong> · {note}</p>)}
    {v.primary && <p aria-live="polite" className="value-answer">{inconclusive && result
      ? <>Market quote {money(price)} · Explore the primary model at a {mos}% margin.</> : result ?
      <><strong>{result.status}</strong> · The quote of {money(price)} is {pct(Math.abs(result.current))}
        {price===fair?' from ':price<fair?' below ':' above '}fair value and {result.meets?'meets':'does not meet'} your {mos}% margin.</>
      : <>{pricingBoundary(v)}</>}</p>}
    {!v.primary && v.version>=3 && v.published_ref &&
      <PublishedEstimate report={report} value={v} open={open} print={print}/>}
    {!result && <ValuationLimits value={v}/>}
    {v.primary && <div className="value-prices">
      <div><small>Attractive price · {result ? mos : 20}% margin</small><strong aria-live="polite">{money(result ? v.margin_prices?.[mos] ?? result.attractive : v.attractive)}</strong></div>
      <div><small>Fair value · base case</small><strong>{money(v.fair)}</strong>
        {v.implied != null && <small>Market-implied {v.initial_roe!=null?'long-run ROE':'starting growth'} · {pct(Number(v.implied))}</small>}
      </div>
      {expensive>0 && <div><small>Expensive above · bull case</small><strong>{money(expensive)}</strong></div>}
    </div>}
    {result && <PriceLadder quote={price} fair={fair} low={result.attractive} high={expensive} money={money}/>}
    {result && !print && <MarginControl mos={mos} setMos={n=>{setMos(n);onMargin?.(n)}} metrics={result}/>}
    {print && result && <p>Current margin {pct(result.current)} · Upside {pct(result.upside)} · Required decline {pct(result.decline)}</p>}

    {v.primary?.method==='Residual income' && v.primary.base.roe && v.primary.base.rate &&
      <p className="value-bank">At a long-run return on equity of {pct(Number(v.primary.base.roe))} and a
        required return of {pct(Number(v.primary.base.rate))}, the model
        {Number(v.primary.base.roe)<Number(v.primary.base.rate)
          ? ' subtracts the projected earnings shortfall from book value. A recovery in returns could materially change this estimate.'
          : ' values earnings relative to the cost of equity. Changes in returns or retention will affect the estimate.'}</p>}
    {v.implied!=null && <p className="implied-explainer">Holding the other inputs constant, the quote implies
      {v.initial_roe!=null?' a year-five ROE':' starting growth'} of {pct(Number(v.implied))}.
      The base model uses {pct(Number(v.initial_roe!=null?v.primary?.base.roe:v.primary?.base.growth))}.
      The implied rate is a reverse calculation, not a forecast.</p>}
    {v.disagreement && !inconclusive && <p className="valuation-limit">Models disagree by more than 25%. Only the primary model sets fair value.</p>}

    {v.primary && !expensive && <small>The optimistic case does not exceed the base estimate.</small>}
    {models.length>0 && <>
      <Ranges models={models} quote={price} money={money}/>
      {models.map(m=><ScenarioTable key={m.method} model={m} money={money}/>)}
      <CashHistory v={v} currency={currency}/>
      {models.map(model=><ModelDetails key={model.method} model={model} currency={currency} print={print}/>)}
      {models.map(m=><EquityHeatmap key={m.method} model={m} money={money}/>)}
    </>}
    {open && !inconclusive && report.valuation_assessment && <>
      <h3>Relative valuation · independent checks</h3>
      <RelativeValue report={report} open={open}/>
    </>}
    <details open={print}>
      <summary>How calculated · {inputs.length} {inputs.length===1 ? 'input' : 'inputs'}</summary>
      <p>{v.reason}</p>
      {models.map(m=><div key={m.method}>
        <strong>{m===v.primary?'Primary':'Independent check'} · {m.method}</strong>
        <p>{m.formula}</p>
        <p>{m.starting_basis} · {money(m.starting_value)}</p>
        {!!m.base.forecast.length && <p>Base years 1–5 · {m.base.forecast.map(n=>financial(n,currency,false)).join(' → ')}</p>}
      </div>)}
      {policy && models.some(m=>m.base.rate) && <>
        <p>Assumptions effective {date(policy.effective)} · Risk-free {pct(Number(policy.rf))} · Total ERP {pct(Number(policy.erp))}.
          {' '}Initial growth capped at {pct(Number(policy.growth_cap))}, fading over five years to {pct(Number(v.primary?.base.terminal ?? v.check?.base.terminal ?? policy.terminal))}.</p>
        <p>{policy.explanation}</p>
        {[policy.source,policy.premium_source].map((url,i)=>sourceURL(url) &&
          <a key={url} href={sourceURL(url)} target="_blank" rel="noopener noreferrer">{i?'Country premiums ↗':'Rate methodology ↗'} </a>)}
      </>}
      {v.primary && !!v.exclusions.length && <ul>
        {v.exclusions.map(note=><li key={note}>{note}</li>)}
      </ul>}
      {v.assumptions.filter(note => !/\bunavailable\b/i.test(note)).map(s => <p key={s}>{s}</p>)}
      {v.assumptions.some(note => /ROE x retention check unavailable/i.test(note)) &&
        <p>To compare growth with retained earnings, check common dividends across consecutive years.</p>}
      {v.version===4 && <ul className="value-sources">{[...new Set(inputs.map(id=>byId.get(id)!.evidence_id))].map(id=>{
        const item=report.evidence.find(e=>e.evidence_id===id)
        if (!item) return null
        const url=sourceURL(item.source.url)
        return <li key={id}>{url ? <a href={url} target="_blank" rel="noopener noreferrer">{item.source.name} ↗</a> : item.source.name}
          {' · '}{date(item.period?.end??item.source.published_at??item.source.retrieved_at)}
          {item.source.reference && <> · {item.source.reference}</>}
          {Object.entries(item.source.related_urls??{}).map(([key,raw])=>sourceURL(raw) &&
            <a href={sourceURL(raw)} key={key} target="_blank" rel="noopener noreferrer"> · {key} ↗</a>)}
        </li>
      })}</ul>}
      {open && <div className="value-inputs">{inputs.map(id=>{
        const p = byId.get(id)!
        return <button type="button" key={id} onClick={()=>open(p)}>
          <span>{p.metric} ↗<small>{date(p.period?.end)}</small></span><strong>{financial(p.value,p.unit)}</strong>
        </button>
      })}</div>}
    </details>
  </section>
}
