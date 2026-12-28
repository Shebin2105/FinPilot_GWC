import { date, metricName, financial } from '../../utils/reportFormat'
import { useEffect, useRef } from 'react'
import { ArrowUp, ExternalLink, X } from 'lucide-react'
import type { Evidence, Metric, OriginalValue, Period, Report } from '../../types'
import { sourceURL, title } from '../../utils/display'
import { referenceIndex, refs } from '../../utils/financial'

export type Inspection = { point?: Metric; ids: string[] }
type CalculationInput = { label: string; value?: string; unit: string; period?: string; id?: string }
type Observation = OriginalValue & Pick<Metric, 'metric' | 'value' | 'unit' | 'period' | 'as_of' | 'method' | 'price_basis'>
type SourceRecord = Evidence & { observations?: Observation[]; value?: string; unit?: string }
const canonical = (report: Report, id: string) => report.evidence_aliases?.[id] ?? id

export function assumptionMap(point: Metric): Record<string, string> {
  return Object.fromEntries((point.assumptions ?? []).flatMap(term => {
    const split = term.indexOf('=')
    return split > 0 ? [[term.slice(0, split).trim(), term.slice(split + 1).trim()]] : []
  }))
}

const precise = (text?: string) =>
  text && /^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(text) ? text : undefined

export function calculationInputs(report: Report, point: Metric): CalculationInput[] {
  const params = assumptionMap(point)
  if (point.kind === 'scenario') {
    const flows = params.cash_flows?.match(/^\[([\s\d.,+eE-]+)\]$/)?.[1].split(',') ?? []
    const rate = params.cash_flow_basis === 'fcff' ? 'Weighted average cost of capital'
      : params.cash_flow_basis === 'fcfe' ? 'Cost of equity' : 'Discount rate'
    return [
      { label: rate, value: precise(params.discount_rate), unit: 'fraction' },
      { label: 'Terminal growth rate', value: precise(params.terminal_growth), unit: 'fraction' },
      ...flows.map((value, i) => ({
        label: 'Year ' + (i + 1) + ' projected cash flow', value: precise(value.trim()), unit: point.unit
      }))
    ]
  }

  const inputIds = (point.input_evidence_ids ?? []).map(id => canonical(report, id))
  const resultId = canonical(report, point.evidence_id)
  const ids = new Set([resultId, ...inputIds])
  const siblings = report.metrics.filter(p => ids.has(canonical(report, p.evidence_id)))
  const currencies = new Set(siblings.map(p => p.unit.split('/')[0]).filter(unit => /^[A-Z]{3}$/.test(unit)))
  const currency = currencies.size === 1 ? [...currencies][0] : ''
  const operands = Object.entries(point.operands ?? {}).map(([label, value]) => ({
    label: point.metric.includes('median ·') ? label : title(label), value,
    unit: point.metric.includes('median ·') ? 'x' : currency,
    period: point.metric.startsWith('5-year median') ? label : point.period?.end, id: resultId
  }))
  if (operands.length) return operands

  return ['numerator', 'denominator'].flatMap((key, index) => {
    const amount = precise(params[key])
    const id = inputIds[index] ?? (inputIds.length === 1 ? inputIds[0] : undefined)
    const field = point.assumptions?.find(term => term.toLowerCase().startsWith(key + ' source:'))?.split(' · ').at(-1)
    const earnings = point.metric === 'pe'
    const expected = index === 0 ? 'Quote price' : 'Diluted EPS'
    const matches = siblings.filter(p => canonical(report, p.evidence_id) === id && (!earnings || p.metric === expected) &&
      p.value != null && (amount == null ? earnings : Number(p.value) === Number(amount)))
    const source = matches.length === 1 ? matches[0] : undefined
    if (!amount && !source && !earnings) return []
    const label = earnings ? expected : field ?? source?.metric ?? title(key)
    return [{
      label, value: amount ?? source?.value, unit: source?.unit ?? currency,
      period: source?.period?.end, id
    }]
  })
}

function periodText(period?: Period) {
  if (!period?.end) return 'Period unavailable'
  const range = period.start ? date(period.start) + ' – ' + date(period.end) : date(period.end)
  return period.label ? title(period.label) + ' · ' + range : range
}

function Method({point}: {point: Metric}) {
  if (point.kind === 'scenario') {
    return <div className="discount-method">
      <h3>Discounted cash flow</h3>
      <p>Each projected cash flow arrives at year end. The last one sets the starting point for continuing growth.</p>
      <p>Terminal value = CFₙ × (1 + g) ÷ (r − g)</p>
      <p>Present value = Σ [CFₜ ÷ (1 + r)ᵗ] + terminal value ÷ (1 + r)ⁿ</p>
      <small>Sum years t = 1 through n. CF is annual cash flow, r is the discount rate and g is terminal growth. The model requires r above g.</small>
    </div>
  }
  const formulas: Record<string, string> = {
    pe: 'Observed share price ÷ diluted earnings per share',
    ev_multiple: 'Enterprise value ÷ the operating figure used in the calculation',
    ps: 'Market capitalization ÷ revenue',
    pb: 'Market capitalization ÷ book value of equity',
    ev_ebit: 'Enterprise value ÷ earnings before interest and taxes'
  }
  const method = point.method || formulas[point.metric]
  if (method) return <p>{method}</p>
  if (point.kind !== 'observed') return <p>The report omits the calculation method.</p>
  return null
}

function Original({row}: {row: OriginalValue}) {
  const value = [row.original_value, row.original_unit].filter(Boolean).join(' ')
  const text = [row.original_label, value].filter(Boolean).join(' · ')
  return text ? <small>As filed · {text}</small> : null
}

function ExactValues({point, inputs}: {point: Metric; inputs: CalculationInput[]}) {
  return <details className="exact-values">
    <summary>Exact values and methodology</summary>
    <dl>
      <div><dt>Saved result</dt><dd>{point.value ?? 'Unavailable'} {point.unit}<Original row={point}/></dd></div>
      {point.as_of && <div><dt>As of</dt><dd>{point.as_of}</dd></div>}
      {point.price_basis && <div><dt>Price basis</dt><dd>{title(point.price_basis)}</dd></div>}
      {inputs.map((input, index) => <div key={index}>
        <dt>{input.label}</dt>
        <dd>{input.value ?? 'Unavailable'} {input.unit}
          {input.id && <small>Evidence ID · {input.id}</small>}
        </dd>
      </div>)}
      <div><dt>Metric ID</dt><dd>{point.metric_id}</dd></div>
      <div><dt>Result evidence ID</dt><dd>{point.evidence_id}</dd></div>
    </dl>
    {!!point.assumptions?.length && <>
      <h4>Saved assumptions</h4>
      <ul>{point.assumptions.map((term, index) => <li key={index}>{term}</li>)}</ul>
    </>}
  </details>
}

function SourceDetails({item, number}: {item: SourceRecord; number: number}) {
  const {source, observations = []} = item
  const url = sourceURL(source.url)
  const links = Object.entries(source.related_urls ?? {}).flatMap(([label, raw]) => {
    const href = sourceURL(raw)
    return href && href !== url ? [{label, href}] : []
  })
  const heading = 'inspector-source-' + number
  const published = source.published_at || source.published_on
  const filing = [source.listing, source.form, source.reporting_basis].filter(Boolean).join(' · ')
  const fiscal = [source.fiscal_year, source.fiscal_quarter].filter(Boolean).join(' · ')
  return <article className="source-detail" tabIndex={-1} id={heading} aria-labelledby={heading + '-name'}>
    <h4 id={heading + '-name'}>Source {number} · {source.name}</h4>
    <p>{item.observation}</p>
    {item.value != null && <strong>{item.value} {item.unit}</strong>}
    {item.period && <p>{periodText(item.period)}</p>}
    {filing && <small>{filing}</small>}
    {published ? <small>Published {date(published)}</small>
      : (item.period?.label === 'annual' || item.period?.label === 'quarterly') &&
        <small>Publication date unavailable</small>}
    <small>Retrieved {date(source.retrieved_at)}</small>
    {url && <a href={url} target="_blank" rel="noopener noreferrer">
      Open {source.name} <ExternalLink size={16} aria-hidden="true"/>
    </a>}
    {!url && !links.length && <p>No public link supplied.</p>}
    <details>
      <summary>Source details{observations.length > 0 && ' · ' + observations.length + ' observations'}</summary>
      <dl>
        <div><dt>Evidence ID</dt><dd>{item.evidence_id}</dd></div>
        {source.reference && <div><dt>Reference</dt><dd>{source.reference}</dd></div>}
        {source.issuer_id && <div><dt>Issuer identifier</dt><dd>{source.issuer_id}</dd></div>}
        {source.accession && <div><dt>Filing identifier</dt><dd>{source.accession}</dd></div>}
        {fiscal && <div><dt>Fiscal period</dt><dd>{fiscal}</dd></div>}
        {!source.published_at && source.published_on && <div>
          <dt>Release date</dt><dd>{date(source.published_on)} · Time unknown</dd>
        </div>}
        {source.published_at && <div><dt>Publication time</dt><dd>{source.published_at}</dd></div>}
        <div><dt>Retrieval time</dt><dd>{source.retrieved_at || 'Unavailable'}</dd></div>
        {url && <div><dt>Source URL</dt><dd><a href={url} target="_blank" rel="noopener noreferrer">{url}</a></dd></div>}
        {links.map(link => <div key={link.label}>
          <dt>{title(link.label)}</dt>
          <dd><a href={link.href} target="_blank" rel="noopener noreferrer">{link.href}</a></dd>
        </div>)}
      </dl>
      {!!item.assumptions?.length && <ul>{item.assumptions.map((term, index) => <li key={index}>{term}</li>)}</ul>}
      {observations.length > 0 && <dl className="provider-values">
        {observations.map((row, index) => <div key={index}>
          <dt>{row.metric}</dt>
          <dd>{row.value ?? 'Unavailable'} {row.unit}
            <Original row={row}/>
            <small>{periodText(row.period)}</small>
            {row.as_of && <small>{row.as_of}</small>}
            {row.price_basis && <small>{title(row.price_basis)}</small>}
            {row.method && <small>{row.method}</small>}
          </dd>
        </div>)}
      </dl>}
    </details>
  </article>
}

export function EvidenceInspector({report, selection, close}: {
  report: Report; selection: Inspection | null; close: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const dismiss = useRef<HTMLButtonElement>(null)
  const opener = useRef<HTMLElement | null>(null)
  useEffect(() => {
    const element = dialog.current
    if (!element) return
    if (!selection) {
      if (element.open) element.close()
      if (opener.current?.isConnected) opener.current.focus({preventScroll:true})
      opener.current = null
      return
    }
    if (!element.open) {
      opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
      element.showModal()
    }
    element.scrollTop = 0
    dismiss.current?.focus({preventScroll:true})
  }, [selection])

  const point = selection?.point
  const ids = new Set([...(selection?.ids ?? []), ...(point ? refs(point) : [])].map(id => canonical(report, id)))
  const conflicts = (report.conflicts ?? []).filter(conflict =>
    conflict.evidence_ids.some(id => ids.has(canonical(report, id))))
  const related = new Set(conflicts.flatMap(conflict => conflict.evidence_ids.map(id => canonical(report, id))))
  const allIds = [...new Set([...ids, ...related])]
  const {numbers, resolve} = referenceIndex(report)
  const records = resolve(allIds).map(id => {
    const number = numbers.get(id)!
    return {item:report.evidence[number - 1], number}
  })
  const missing = allIds.filter(id => !numbers.has(id))
  const inputs = point ? calculationInputs(report, point) : []
  function goToSource(number: number) {
    const article = dialog.current?.querySelector<HTMLElement>('#inspector-source-' + number)
    article?.focus({preventScroll:true})
    article?.scrollIntoView({block:'start'})
  }

  return <dialog ref={dialog} className="evidence-drawer" aria-labelledby="inspector-title"
    onCancel={close} onClick={event => { if (event.target === event.currentTarget) close() }}>
    {selection && <div className="drawer-content">
      <header>
        <div><p className="overline">{point && point.kind !== 'observed' ? 'Calculation inspector' : 'Evidence inspector'}</p>
          <h2 id="inspector-title">{point ? metricName(point.metric) : 'Supporting sources'}</h2></div>
        <button ref={dismiss} type="button" className="icon" aria-label="Close evidence inspector" onClick={close}><X size={20}/></button>
      </header>
      {point && <>
        <div className="inspector-result">
          <small>{point.kind === 'scenario' ? 'Modeled scenario' : point.kind === 'observed' ? 'Observed figure' : 'Calculated figure'}</small>
          <strong>{financial(point.value, point.unit)}</strong>
          <p>{periodText(point.period)}</p>
        </div>
        <Method point={point}/>
        {inputs.length > 0 && <dl className="inspector-inputs">{inputs.map((input, index) => {
          const record = records.find(row => row.item.evidence_id === input.id)
          return <div key={index}>
            <dt>{input.label}</dt>
            <dd>{financial(input.value, input.unit)}
              {input.period && <small>{date(input.period)}</small>}
              {record && <button type="button" className="input-source" onClick={() => goToSource(record.number)}>
                Source {record.number}
              </button>}
            </dd>
          </div>
        })}</dl>}
        <ExactValues point={point} inputs={inputs}/>
      </>}
      {conflicts.map((conflict, i) => <div className="notice" key={i}>
        <strong>Conflicting evidence</strong>
        <p>{conflict.description}</p>
        {resolve(conflict.evidence_ids).map(id => <button key={id} type="button" className="input-source"
          onClick={() => goToSource(numbers.get(id)!)}>Source {numbers.get(id)}</button>)}
      </div>)}
      <h3>Sources{records.length > 0 && ' · ' + records.length}</h3>
      {records.length > 1 && <label className="source-jump">Jump to a record
        <select value="" onChange={event => goToSource(Number(event.target.value))}>
          <option value="" disabled>Choose a source</option>
          {records.map(({item, number}) => <option value={number} key={number}>
            {number} · {item.source.name} · {date(item.source.published_at ?? item.source.published_on ?? item.period?.end ?? item.source.retrieved_at)}
            {!ids.has(item.evidence_id) && ' · Conflicting record'}
          </option>)}
        </select>
      </label>}
      {records.map(({item, number}) => <SourceDetails key={item.evidence_id} item={item} number={number}/>)}
      {!ids.size && <p className="empty">No sources attached.</p>}
      {missing.map(id => <p key={id}>Source record unavailable · {id}</p>)}
      <button className="button ghost" type="button" onClick={() => {
        dismiss.current?.focus({preventScroll:true})
        dialog.current?.scrollTo({top:0})
      }}><ArrowUp size={16}/> Back to top</button>
    </div>}
  </dialog>
}
