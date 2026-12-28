import { useState, type FormEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../services/api'
import type { MarketQuote, ValuationGrid, ValuationInputs, Source } from '../../types'
import { useMarketRead } from '../../hooks/useMarketRead'
import { companyPath, quoteFreshness, quoteTime, quoteValue, sessionName } from '../../utils/markets'
import { financial, signed } from '../../utils/financial'
import { sourceURL } from '../../utils/display'
import { CompanySearch } from './CompanySearch'
import { SensitivityTable } from '../charts/SensitivityTable'

const overview = (symbol:string) => api.overview([symbol])

export function ListingSource({source}:{source?:Source}) {
  const link = sourceURL(source?.url)
  const retrieved = Date.parse(source?.retrieved_at ?? '')
  const label = source?.name || (link ? 'Open source' : 'Source unavailable')
  return <small className="listing-source">
    {link ? <a href={link} target="_blank" rel="noopener noreferrer">{label}</a> : label}
    {Number.isFinite(retrieved)
      ? <time dateTime={source?.retrieved_at}>Retrieved {new Date(retrieved).toISOString().slice(0,16).replace('T',' ')} UTC</time>
      : <span>Retrieval time unavailable</span>}
  </small>
}

type CompareProps = {ticker:string; quote?:MarketQuote; desk?:string | null}
type QuoteRow = [string, (q:MarketQuote) => ReactNode]

function peerRows(multiples:string[]):QuoteRow[] {
  const rows:QuoteRow[] = [
    ['Company', q => q.company],
    ['Exchange', q => q.exchange],
    ['Sector', q => q.sector],
    ['Currency', q => q.currency],
    ['Price', q => q.currency ? quoteValue(q) : undefined],
    ['Change vs prior close', q => signed(q.change_percent)],
    ['Market cap', q => q.currency && financial(q.market_cap,q.currency)],
  ]
  for (const name of multiples) rows.push([name, q => financial(q.multiples?.[name],'x')])
  rows.push(
    ['Session', q => sessionName(q.market_state)],
    ['Quote timing', q => quoteFreshness(q)],
    ['As of', q => quoteTime(q)],
    ['Provider', q => <ListingSource source={q.source}/>],
  )
  return rows
}

export function ListingComparison({ticker,quote,desk}:CompareProps) {
  const [peer,setPeer] = useState('')
  const selected = peer && peer !== ticker ? peer : ''
  const other = useMarketRead(selected,overview,0,65000)
  const second = other.data?.find(row => row.ticker === selected)
  const multiples = [...new Set([...Object.keys(quote?.multiples ?? {}), ...Object.keys(second?.multiples ?? {})])]
  const suffix = desk ? '?' + new URLSearchParams({desk}) : ''
  const currencies = quote?.currency && second?.currency
  const mixed = currencies && quote?.currency !== second?.currency
  const loading = other.data === undefined && !other.error
  return <section className="listing-tools">
    <div className="company-caption">
      <h2>Compare {ticker} with another listing</h2>
      <CompanySearch select={item => setPeer(item.ticker)}/>
    </div>
    {!peer && <p>Search for a company or symbol, then choose the exchange you want to compare.</p>}
    {peer && <div className="peer-selection">
      <span role="status">{peer === ticker ? 'Select a different listing.' :
        loading ? 'Loading ' + peer + '…' : ticker + ' and ' + peer}</span>
      <button className="desk-inline" onClick={() => setPeer('')}>Clear comparison</button>
    </div>}
    {selected && !loading && <>
      {(other.error || second?.price == null) && <p role="status">
        {other.error || 'Quote unavailable for ' + selected + '.'}
        {other.error && second && ' Showing the last response.'}
        <button className="desk-inline" onClick={other.retry}>Retry {peer}</button>
      </p>}
      {second && <>
        <p>{mixed ? 'Different currencies. Prices and market caps are shown without conversion.' :
          currencies ? 'Amounts are in ' + currencies + '.' : 'Amounts without a confirmed currency are hidden.'}
          {' '}Sessions and timestamps can differ. A dash means data is unavailable.</p>
        <div className="table-wrap" role="region" aria-label="Listing comparison" tabIndex={0}>
          <table className="peer-table">
            <caption>Market snapshots · Select a symbol to open its overview</caption>
            <thead><tr><th scope="col">Measure</th>{[ticker,peer].map(symbol =>
              <th key={symbol} scope="col">
                <Link to={companyPath(symbol) + suffix}>{symbol}</Link>
              </th>)}</tr></thead>
            <tbody>{peerRows(multiples).map(([label,render]) =>
              <tr key={label}><th scope="row">{label}</th>
                <td>{quote && render(quote) || '—'}</td>
                <td>{render(second) || '—'}</td>
              </tr>)}</tbody>
          </table>
        </div>
        {!!multiples.length && <p>Multiples use provider definitions. Their measurement periods may differ.</p>}
      </>}
    </>}
  </section>
}

type Scenario = {inputs:ValuationInputs; grid:ValuationGrid}
type FieldError = {field:'flows' | 'discount' | 'growth'; message:string}

function validateScenario(input:ValuationInputs, lines:string[]):FieldError | undefined {
  if (lines.length > 25) return {field:'flows',message:'Use up to 25 projected years.'}
  const invalid = lines.findIndex((line,i) =>
    !/^[-+]?\d+(?:\.\d+)?$/.test(line.trim()) || !Number.isFinite(input.cash_flows[i]))
  if (invalid !== -1) {
    return {field:'flows',message:'Check year ' + (invalid+1) + '. Enter a number without commas, symbols or blank lines.'}
  }
  if (input.cash_flows.at(-1)! <= 0) {
    return {field:'flows',message:'The final annual cash flow must be positive.'}
  }
  if (!(input.discount > 0 && input.discount <= 1)) {
    return {field:'discount',message:'Enter a discount rate above 0% and at most 100%.'}
  }
  if (!(input.growth > -1 && input.growth <= 0.5)) {
    return {field:'growth',message:'Enter terminal growth above −100% and at most 50%.'}
  }
  if (input.growth >= input.discount) {
    return {field:'growth',message:'Terminal growth must be below the discount rate.'}
  }
}

function ScenarioResult({scenario}:{scenario:Scenario}) {
  const {inputs,grid} = scenario
  const {cash_flows,unit,discount,growth,basis} = inputs
  const missing = grid.cells.flat().some(cell => cell == null)
  const percent = new Intl.NumberFormat('en-US',{style:'percent',maximumSignificantDigits:15})
  const rounded = grid.rates[2] !== discount || grid.growth_rates[2] !== growth
  return <>
    <strong>{financial(grid.value,unit,false)}</strong>
    <dl>
      <div><dt>Projection</dt><dd>{cash_flows.length} {cash_flows.length === 1 ? 'year' : 'years'} · {basis.toUpperCase()}</dd></div>
      <div><dt>Final cash flow</dt><dd>{financial(cash_flows.at(-1),unit,false)}</dd></div>
      <div><dt>{basis === 'fcff' ? 'WACC' : 'Cost of equity'}</dt><dd>{percent.format(discount)}</dd></div>
      <div><dt>Terminal growth</dt><dd>{percent.format(growth)}</dd></div>
    </dl>
    <h3>Sensitivity in {unit}</h3>
    <p>Read across for terminal growth and down for discount rates.
      {rounded ? ' The outlined cell uses rounded rates and can differ from your estimate.' : ' The outlined cell uses your inputs.'}
      {missing && ' A dash marks an unavailable combination.'}</p>
    <SensitivityTable result={grid} unit={unit}/>
  </>
}

export function CashFlowCalculator({currency}:{currency?:string}) {
  const [basis,setBasis] = useState<ValuationInputs['basis']>('fcff')
  const [unit,setUnit] = useState<string>()
  const [result,setResult] = useState<Scenario>()
  const [busy,setBusy] = useState(false)
  const [issue,setIssue] = useState<FieldError>()
  const [error,setError] = useState('')
  const firm = basis === 'fcff'
  const native = currency && /^[A-Z]{3}$/.test(currency) ? currency : undefined
  const units = [...new Set(['USD','INR',...(native ? [native] : []),...(unit ? [unit] : [])])]
  const selected = unit ?? native ?? 'USD'

  function invalidate() {
    setResult(undefined)
    setIssue(undefined)
    setError('')
  }

  async function submit(event:FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = event.currentTarget
    const data = new FormData(form)
    const lines = String(data.get('flows')).trim().split(/\r?\n/)
    const inputs:ValuationInputs = {
      basis, unit:selected, cash_flows:lines.map(Number),
      discount:Number(data.get('discount') || NaN) / 100,
      growth:Number(data.get('growth') || NaN) / 100,
    }
    invalidate()
    const failure = validateScenario(inputs,lines)
    if (failure) {
      setIssue(failure)
      const field = form.elements.namedItem(failure.field)
      if (field instanceof HTMLElement) field.focus()
      return
    }
    setUnit(selected)
    setBusy(true)
    try {
      const grid = await api.valuation(inputs)
      setResult({inputs,grid})
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not calculate the scenario.')
    } finally {
      setBusy(false)
    }
  }

  return <section className="listing-tools">
    <h2>Discounted cash flow calculator</h2>
    <p>Use your own annual projections. This hypothetical scenario stays separate from saved research.</p>
    <div className="calculator-grid">
      <form onSubmit={submit} onChange={invalidate} noValidate>
        <fieldset disabled={busy}>
          <label>Cash flow basis<select value={basis} onChange={e => setBasis(e.target.value === 'fcff' ? 'fcff' : 'fcfe')}>
            <option value="fcff">To the firm (FCFF)</option>
            <option value="fcfe">To equity (FCFE)</option>
          </select></label>
          <label>Currency<select name="unit" value={selected} onChange={e => setUnit(e.target.value)}>
            {units.map(code => <option key={code}>{code}</option>)}
          </select></label>
          <label>Projected annual {basis.toUpperCase()}, year one first
            <textarea key={basis} required name="flows" rows={4} maxLength={600} placeholder="One full currency amount per line"
              onChange={() => setUnit(selected)} aria-invalid={issue?.field === 'flows'} aria-describedby="flow-format scenario-error"/>
          </label>
          <small id="flow-format">Enter 1–25 full {selected} amounts, one per line. Changing basis clears projections and the discount rate.</small>
          <div className="form-grid">
            <label>{firm ? 'WACC' : 'Cost of equity'} (%)
              <input key={basis} name="discount" type="number" step="any" required
                aria-invalid={issue?.field === 'discount'} aria-describedby="scenario-error"/></label>
            <label>Terminal growth (%)
              <input name="growth" type="number" step="any" required
                aria-invalid={issue?.field === 'growth'} aria-describedby="scenario-error"/></label>
          </div>
          {issue && <span id="scenario-error" role="alert">{issue.message}</span>}
          <button className="button primary">{busy ? 'Calculating…' : 'Calculate scenario'}</button>
        </fieldset>
      </form>
      <div className="issuer-block" aria-busy={busy}>
        <p className="desk-label">Scenario output</p>
        <h2>{firm ? 'Enterprise value' : 'Total equity value'}</h2>
        <p>{firm ? 'Firm cash flows use the weighted average cost of capital. Enterprise value includes claims beyond common equity.' :
          'Equity cash flows use the cost of equity. The result covers all shares together.'}</p>
        {error && <p role="alert">{error}</p>}
        <span className="sr-only" role="status">{result && 'Scenario calculated in ' + result.inputs.unit}</span>
        {result && <ScenarioResult scenario={result}/>}
      </div>
    </div>
  </section>
}

