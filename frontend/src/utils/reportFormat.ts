import type { Metric, Report } from '../types'
import publicationPolicy from '../../../backend/app/models/publication_policy.json'

const blocked = new RegExp(publicationPolicy.deny.join('|'), 'i')

function cleanSentence(raw: string) {
  const text = raw.trim().replace(/^Analyst interpretation:\s*/i, '')
  return blocked.test(text) ? '' : text
}
import { metricName as displayName, title } from './display'
import { financial as fallback } from './financial'

// Deliberately report-scoped. Charts and trading screens keep their own formatters.
type Input = string | number | null | undefined
type Denomination = { factor: number; label: string }
const symbols: Record<string, string> = { INR: '₹', USD: '$', GBP: '£', EUR: '€', CAD: 'CA$', AUD: 'A$', JPY: '¥' }
const usScales: Denomination[] = [
  { factor: 1e12, label: 'T' },
  { factor: 1e9, label: 'B' },
  { factor: 1e6, label: 'M' },
  { factor: 1e3, label: 'K' },
]
const plain = { factor: 1, label: '' }
const names: Record<string, string> = {
  roa: 'ROA',
  roe: 'ROE',
  ps: 'Price / sales',
  pb: 'Price / book',
  ev_ebit: 'Enterprise value / EBIT',
  interest_coverage: 'Interest coverage',
  current_ratio: 'Current ratio',
  debt_to_equity: 'Debt to equity',
  cagr: 'Compound annual growth rate',
}
export function metricName(metric: string) {
  return names[metric] ?? title(displayName(metric))
}

const dates = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC',
})
export function date(value?: string) {
  if (!value || !Number.isFinite(Date.parse(value))) return '—'
  return dates.format(new Date(value)).replace('Sept ', 'Sep ')
}

export function marketTimestamp(point: Metric, report: Report) {
  const stamp = point.as_of
  const fallbackDay = point.period?.end || stamp
  const timed = stamp && /T.*(Z|[+-]\d\d:\d\d)$/.test(stamp) && Number.isFinite(Date.parse(stamp))
  if (!timed) return fallbackDay ? date(fallbackDay) + ' · Time unavailable' : 'Observation time unavailable'
  const code = report.brief?.exchange ?? ''
  const indian = /^(?:NSE|BSE|NSI|BOM|BSE India)$/i.test(code) || /\.(?:NS|BO)$/i.test(report.brief?.ticker ?? '')
  const american = /^(?:NYSE|NASDAQ|NMS|NGM|NCM|NYQ|BATS|AMEX)/i.test(code)
  if (!indian && !american) return date(fallbackDay) + ' · Exchange time unavailable'
  const formatter = new Intl.DateTimeFormat('en-GB', {
    day: 'numeric', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
    timeZone: indian ? 'Asia/Kolkata' : 'America/New_York',
  })
  return formatter.format(new Date(stamp)).replace('Sept ', 'Sep ') + (indian ? ' IST' : ' ET')
}

function numeric(raw: Input) {
  if (raw == null || !String(raw).trim() || !Number.isFinite(Number(raw))) return undefined
  return Number(raw)
}

function denomination(unit: string, max: number) {
  if (unit === 'INR') {
    if (max >= publicationPolicy.lakhCrore) return { factor: publicationPolicy.lakhCrore, label: ' lakh crore' }
    if (max >= publicationPolicy.crore) return { factor: publicationPolicy.crore, label: ' crore' }
    return plain
  }
  if (unit === 'shares') return max >= 1e9 ? usScales[1] : max >= 1e6 ? usScales[2] : plain
  if (unit in symbols) return usScales.find(s => max >= s.factor) ?? plain
  return plain
}

function digits(value: number, unit: string, scale: Denomination) {
  const scaled = value / scale.factor
  const decimals = unit === 'shares' && scale.factor === 1 ? 0 : 2
  const minimum = unit === 'INR' && scale.factor > 1 && Number.isInteger(scaled) ? 0 : decimals
  return new Intl.NumberFormat(unit === 'INR' ? 'en-IN' : 'en-US', {
    minimumFractionDigits: minimum, maximumFractionDigits: decimals,
  }).format(scaled).replace(/^-/, '−')
}

export function financial(raw: Input, unit = '', compact = true, scale?: Denomination) {
  const value = numeric(raw)
  if (value == null) return '—'
  const negative = value < 0 ? '−' : ''
  const abs = Math.abs(value)
  if (unit === 'fraction' || unit === '%') {
    return negative + (abs * (unit === 'fraction' ? 100 : 1)).toFixed(publicationPolicy.percentDecimals) + '%'
  }
  if (unit === 'count' && Number.isInteger(value)) return negative + String(abs)
  if (unit === 'x') return negative + abs.toFixed(publicationPolicy.multipleDecimals) + '×'
  const currency = unit.replace(/\/share$/, '')
  const size = compact ? scale ?? denomination(unit, abs) : plain
  if (currency in symbols) {
    return negative + symbols[currency] + digits(abs, currency, size) + size.label + (currency !== unit ? '/share' : '')
  }
  if (unit === 'shares') return digits(value, unit, size) + size.label + ' shares'
  return fallback(raw, unit, compact).replace(/^-/, '−')
}

export function isPrice(point: Metric) {
  return /price|closing|per share|EPS|SMA|EMA|MACD|Bollinger|range\s*$|session (?:high|low)|ATR/i.test(point.metric) &&
    !/price\s*\/|price.to|multiple/i.test(point.metric)
}

export function formatted(point: Metric, compact = true) {
  return financial(point.value, point.unit, compact && !isPrice(point))
}

// Apply a common scale only when every non-zero amount remains visible at two decimals.
export function tableScale(points: Metric[]) {
  // A row may include ratios or per-share values. Keep their units explicit.
  const codes = [...new Set(points.map(p => p.unit))]
  const unit = codes.length === 1 ? codes[0] : ''
  const values = points.flatMap(point => {
    const amount = numeric(point.value)
    return amount ? [Math.abs(amount)] : []
  })
  let scale = denomination(unit, Math.max(0, ...values))
  if (points.some(isPrice)) scale = plain
  while (scale.factor > 1 && values.some(n => n / scale.factor < 0.005)) {
    scale = denomination(unit, scale.factor - 1)
  }
  const amountUnit = unit in symbols || unit === 'shares'
  const suffix = unit === 'shares' ? scale.label + ' shares' : scale.label
  const label = unit === 'shares' ? suffix.trim() :
    amountUnit ? unit + (unit !== 'INR' && suffix ? ' ' : '') + suffix : ''
  return {
    label,
    cell(point: Metric) {
      const value = numeric(point.value)
      if (value == null) return '—'
      return amountUnit ? digits(value, unit, scale) : formatted(point)
    },
    withSymbol(point: Metric, compact = true) {
      return amountUnit ? financial(point.value, point.unit, compact, scale) : formatted(point, compact)
    },
  }
}

export function prose(raw?: string) {
  if (!raw) return ''
  return cleanSentence(raw)
    .replace(/\b\d{4}-\d{2}-\d{2}\b/g, iso => date(iso))
    .replace(/(^|\s|\()-(?=\d)/g, '$1−')
    .replace(/\b(roa|roe)\b/gi, match => match.toUpperCase())
    .replace(/(\d+(?:\.\d+)?)\s*([TBMK])\s+(INR|USD)\b/g,
      (_, amount, label, unit) => financial(Number(amount) * usScales.find(s => s.label === label)!.factor, unit))
    .replace(/(\d+(?:\.\d+)?)\s+(INR|USD)\b/g, (_, amount, unit) => financial(amount, unit))
    .replace(/(\d+\.\d{2,})×/g, (_, n) => financial(n, 'x'))
    .replace(/(\d)\.00 (lakh crore|crore)\b/g, '$1 $2')
}

export function sourceLabel(observation: string, fallbackName: string) {
  const direct = names[observation] ?? (observation === 'pe' ? metricName(observation) : undefined)
  return direct ?? (prose(observation) || fallbackName)
}

/** Distinguish the data interval from the year of publication, including non-December fiscal years. */
export function statementPeriod(end:string, frequency:string) {
  const label = date(end)
  if (label === '—') return label
  return frequency === 'annual' ? 'FY' + end.slice(0,4) + ' · ' + label : label
}

export function publicationMethods(report:Report) {
  const view = report.publication
  if (!view) return []
  const items = [...view.findings, ...view.sections, ...view.risks]
  const methods: [string,string,string][] = [
    ['fcf_bridge','Free cash flow change','Change in operating cash flow less the change in capital spending. Capital spending is treated as an outflow.'],
    ['fcf_yield','Free cash flow yield','Latest annual free cash flow divided by market capitalisation at the observation date.'],
    ['quarterly_growth','Growth comparison','Year-over-year change for each period. A gap above five percentage points triggers a comparison.'],
    ['book_return','Return on equity','Annual net income divided by average opening and closing equity, or closing equity when the opening balance is missing.'],
    ['recent_trend','Price versus trend','Latest close divided by the arithmetic mean of the last 20 consecutive closing prices, less one.'],
    ['session_returns','Short-term returns','Latest unadjusted close divided by the close five or twenty sessions earlier, less one.'],
    ['session_volume','Trading activity','Mean volume in the latest five sessions divided by mean volume in the preceding fifteen, less one.'],
    ['drawdown','Drawdown','The largest decline from an earlier closing peak. Recovery requires a subsequent close at or above that peak.'],
    ['volatility','Volatility','Sample standard deviation of daily log returns multiplied by the square root of 252.'],
    ['multiple_change','Multiple comparison','Opening price divided by then-published diluted annual earnings per share, compared with the latest trailing ratio.'],
    ['margins','Margin movement','Difference between the current and prior annual margins, in percentage points.'],
  ]
  return methods.flatMap(([id,label,formula])=>{
    const item = items.find(row=>row.id===id)
    if (!item) return []
    return [{label,formula,refs:item.references}]
  })
}

export function riskLabel(report:Report, name:string, status:string) {
  if (status === 'evidence_available') return 'Evidence available'
  const publication = report.publication
  if (name === 'market' && publication &&
      [...publication.risks, ...publication.sections].some(item => item.id === 'drawdown')) {
    return 'Historical drawdown only'
  }
  return 'Unassessed'
}

export function valuationNotes(report:Report) {
  const insights = new Set(report.publication?.sections.map(row => row.id))
  return (report.valuation_assessment?.notes ?? []).filter(note => {
    if (insights.has('book_return') && /^Latest return on average equity was/i.test(note)) return false
    if (insights.has('annual_coverage') && /^Interest coverage was/i.test(note)) return false
    return true
  }).map(prose).filter(Boolean)
}

export function areaStatus(report: Report, area?: string) {
  const rows = report.publication?.coverage.filter(row => !area || row.area === area)
  if (!rows?.length) return area ? report.sections.find(s => s.specialist === area)?.status : report.status
  if (rows.every(row => row.status === 'supported')) return 'complete'
  if (rows.every(row => row.status === 'unavailable')) return 'unavailable'
  return 'partial'
}

export function roleLabels(report: Report) {
  const labels: Record<string, string> = {
    fundamental: 'Financial performance', news: 'Developments',
    risk: 'Risks', technical: 'Trading', valuation: 'Valuation',
  }
  return [...new Set((report.publication?.coverage ?? []).map(row => labels[row.area] ?? row.label))]
}

export function valuationMeaning(metric: string) {
  const meanings: Record<string, string> = {
    pe: 'Price per unit of diluted earnings for the last fiscal year',
    'Trailing P/E': 'Price per unit of earnings over the past 12 months',
    'Forward P/E': 'Price per unit of forecast earnings',
    'P/E': 'Price per unit of earnings, period unspecified',
    'P/B': 'Price relative to book value per share',
    'Price / book': 'Price relative to book value per share',
    pb: 'Price relative to book value per share',
    'PEG': 'Earnings multiple relative to expected growth',
    'EV/EBITDA': 'Business value relative to earnings before interest, tax, depreciation and amortisation',
    'Trailing P/S': 'Price per unit of sales over the past 12 months',
    'P/S': 'Price relative to sales per share',
    ps: 'Price relative to sales per share',
  }
  return meanings[metric]
}
