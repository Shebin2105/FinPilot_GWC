import type { DerivedInsight, EquityValuation, Metric, Publication, Report } from '../../types'
import { date, metricName } from '../../utils/reportFormat'

const diagnostics = [
  /\b(?:workflow|structured_summary|structured summary|token allowance|tool calls?|model synthesis|deterministic fallback)\b/i,
  /\b(?:provider returned|unverified numerical statement|verify missing|no usable findings|insufficient eligible|news review failed)\b/i,
  /\b(?:agent|specialist|model) (?:could not|failed|returned|was unable)\b/i,
  /\b(?:research|analysis|coverage|review) (?:is |was )?(?:partial|incomplete|unavailable|failed)\b/i,
  /\b(?:evidence supports \d+ of|no validated figures|no objectives could be assessed|no matching articles|not provided in the verified data)\b/i,
  /\b(?:lacked matching evidence|lacked sufficient evidence for inclusion|omitted from|only direct source observations)\b/i,
  /\b(?:available evidence is too limited|the report (?:omits|lacks)|not supplied by the provider)\b/i,
  /^(?:partial|completed?|failed|satisfied|observed|derived|unavailable|not assessed|not provided)[.!]?$/i,
]

function stalePricing(sentence: string, report: Report) {
  if (!report.valuation_v2?.fair) return false
  return /\b(?:DCF|fair value|intrinsic value|margin of safety)\b/i.test(sentence) &&
    /\b(?:no (?:DCF|fair value)|unavailable|not (?:provided|supplied|available)|undetermined|missing|absent)\b/i.test(sentence)
}

export function readerText(value: string | undefined, report: Report) {
  return (value ?? '').trim()
    .split(/(?<=[.!?])\s+(?=[A-Z])/)
    .filter(sentence => !diagnostics.some(pattern => pattern.test(sentence)))
    .filter(sentence => !stalePricing(sentence, report))
    .join(' ').trim()
}

function uniqueText(values: string[], report: Report) {
  const seen = new Set<string>()
  return values.flatMap(value => {
    const text = readerText(value, report)
    const key = text.toLocaleLowerCase().replace(/\s+/g, ' ').replace(/[.!]+$/, '')
    if (!key || seen.has(key)) return []
    seen.add(key)
    return [text]
  })
}

export function validAmount(point: Metric) {
  return point.value != null && String(point.value).trim() !== '' && Number.isFinite(Number(point.value))
}

function cleanPublication(report: Report, original: Publication): Publication {
  const seen = new Set<string>()
  const clean = (insights: DerivedInsight[]) => insights.flatMap(insight => {
    const text = readerText(insight.text, report)
    const key = text.toLowerCase()
    if (!text || seen.has(key)) return []
    seen.add(key)
    const caveats = uniqueText(insight.caveats ?? [], report)
    return [{...insight, text, caveats}]
  })
  const findings = clean(original.findings)
  const risks = clean(original.risks)
  const sections = clean(original.sections)
  const thesis = readerText(original.thesis, report)
  const first = !thesis && (findings.shift() ?? risks.shift())
  return {
    ...original,
    thesis: thesis || (first ? [first.text, ...first.caveats].join(' ') : ''),
    thesisReferences: first ? first.references : original.thesisReferences,
    findings,
    risks,
    sections,
    assumptions: uniqueText(original.assumptions, report),
    limitations: uniqueText(original.limitations, report),
    conditions: uniqueText(original.conditions, report),
    monitors: uniqueText(original.monitors, report),
  }
}

// Always create a display copy. A download, replay or saved comparison must retain the audit.
export function readerReport(raw: Report): Report {
  const view = raw.valuation_view
  const original = raw.valuation_v2
  const useView = view?.version === 4 && view.as_of === raw.brief.as_of &&
    view.currency === raw.brief.currency && (!original || (original.version === 4 &&
      (!original.primary || (!original.quote_ref && original.fair === view.fair)))) &&
    Array.isArray(view.references) && view.references.every(id=>raw.metrics.some(p=>p.metric_id===id))
  const publication = raw.publication && cleanPublication(raw, raw.publication)
  const analysis = raw.analysis.filter(row =>
    readerText(row.interpretation, raw) === row.interpretation.trim() &&
    readerText(row.uncertainty, raw) === (row.uncertainty ?? '').trim()
  )
  const claims = raw.claims.filter(row => readerText(row.statement, raw) === row.statement.trim())
  const ids = new Set([
    ...raw.metrics.filter(validAmount).map(p => p.metric_id),
    ...claims.map(c => c.claim_id),
  ])
  const sections = raw.sections.filter(section =>
    section.references.some(id => ids.has(id)) ||
    analysis.some(row => row.scope === section.specialist)
  )
  const executive_summary = raw.executive_summary.flatMap(item => {
    const text = readerText(item.text, raw)
    return text ? [{...item, text}] : []
  })
  const limitations = raw.limitations.filter(gap =>
    !gap.rejected_claim && readerText(gap.reason, raw) &&
    !/^(?:no evidence found|not included in|no matching|provider |the model )/i.test(gap.reason)
  )
  return {
    ...raw,
    publication,
    valuation_v2: useView ? view : original,
    valuation_assessment: raw.valuation_assessment?.verdict === 'Insufficient comparisons'
      ? {...raw.valuation_assessment, verdict:'Relative pricing'}
      : raw.valuation_assessment,
    executive_summary,
    sections,
    analysis,
    claims,
    limitations,
    summary: readerText(raw.summary, raw),
    outlook: readerText(raw.outlook, raw),
    assumptions: uniqueText(raw.assumptions ?? [], raw),
  }
}

export function pricingBoundary(model: EquityValuation): string {
  if (model.primary && model.quote_reason) {
    if (/currency[ _]mismatch/i.test(model.quote_reason)) {
      return 'Currency mismatch. Convert the quote and the estimate to the same currency before comparing them.'
    }
    return 'Treat the model estimate separately. A price comparison requires a matching quote date, currency and share basis.'
  }
  if (model.primary) return ''
  if (model.category === 'Nonpositive earnings') {
    return 'Losses make it difficult to anchor a share price to sustainable earnings.'
  }
  if (model.primary_method === 'Residual income') {
    return 'A residual income estimate depends on comparable book values and sustainable returns on equity.'
  }
  if (model.primary_method === 'Dividend discount') {
    return 'A dividend valuation depends on recurring payments and the capacity to fund them through a cycle.'
  }
  if (model.primary_method === 'Normalized P/E') {
    return 'An earnings valuation needs comparable diluted earnings and a multiple measured on the same basis.'
  }
  if (model.category === 'Specialized') {
    return 'The value of individual assets and business segments matters more here than a single company multiple.'
  }
  return 'A per-share cash flow estimate depends on sustainable cash generation and a consistent diluted share count.'
}

export interface Dispute {
  heading: string
  description: string
  references: string[]
  comparisons: { label: string; points: Metric[] }[]
}

function disputedPairs(report: Report, conflict: Report['conflicts'][number]) {
  const points = report.metrics.filter(p =>
    conflict.evidence_ids.includes(p.evidence_id) && validAmount(p) &&
    p.period?.end && p.period.end <= report.brief.as_of && p.kind !== 'scenario'
  )
  const groups = new Map<string, Metric[]>()
  for (const point of points) {
    if (!conflict.description.toLowerCase().includes(point.metric.toLowerCase())) continue
    const key = JSON.stringify([point.metric, point.unit, point.period?.label, point.period?.end])
    const rows = groups.get(key) ?? []
    if (!rows.some(p => p.evidence_id === point.evidence_id && p.value === point.value)) {
      rows.push(point)
    }
    groups.set(key, rows)
  }
  return [...groups.values()].flatMap(rows => {
    if (new Set(rows.map(p => p.evidence_id)).size < 2) return []
    if (new Set(rows.map(p => Number(p.value))).size < 2) return []
    const first = rows[0]
    return [{
      label: [metricName(first.metric), first.period?.label, date(first.period?.end)].filter(Boolean).join(' · '),
      points: rows,
    }]
  })
}

export function disputes(report: Report): Dispute[] {
  const seen = new Set<string>()
  return report.conflicts.flatMap(conflict => {
    const key = JSON.stringify([conflict.description, [...conflict.evidence_ids].sort()])
    if (seen.has(key)) return []
    seen.add(key)
    const comparisons = disputedPairs(report, conflict)
    return [{
      heading: comparisons.length ? 'Different reported values' : 'Source disagreement',
      description: conflict.description,
      references: conflict.evidence_ids,
      comparisons,
    }]
  })
}

export interface MonitoringItem {
  label: string
  instruction: string
  point?: Metric
}

const signals: [RegExp, string, string[]][] = [
  [/receivables|collections|cash conversion/i, 'Cash conversion', ['Operating cash flow', 'Net income']],
  [/borrow|maturit|debt|leverage/i, 'Funding', ['Total debt', 'Net debt']],
  [/capital spending|cash flow|capital expenditure/i, 'Reinvestment', ['Free cash flow', 'Capital expenditure']],
  [/margin|profitability/i, 'Profitability', ['Operating margin', 'Net margin']],
  [/sales|revenue/i, 'Demand', ['Revenue']],
  [/earnings|valuation|multiple/i, 'Valuation', ['Diluted EPS', 'Trailing P/E']],
  [/rolling|average|close/i, 'Market trend', ['20-session SMA', 'Unadjusted closing price']],
]

export function monitoringList(report: Report): MonitoringItem[] {
  const disputed = new Set(report.conflicts.flatMap(row => row.evidence_ids))
  const eligible = report.metrics.filter(p =>
    p.period?.end && p.period.end <= report.brief.as_of && validAmount(p) &&
    !disputed.has(p.evidence_id) && !p.input_evidence_ids?.some(ref => disputed.has(ref)) &&
    p.kind !== 'scenario'
  ).sort((a,b) => b.period!.end.localeCompare(a.period!.end))
  return (report.publication?.monitors ?? []).map(instruction => {
    const match = signals.find(([pattern]) => pattern.test(instruction))
    if (!match) return {label: 'Next disclosure', instruction}
    const [, label, names] = match
    const candidates = eligible.filter(p => names.includes(p.metric))
    const point = candidates[0]
    if (!point) return {label, instruction}
    const ambiguous = candidates.some(other =>
      other.metric === point.metric && other.period?.end === point.period?.end &&
      (other.unit !== point.unit || Number(other.value) !== Number(point.value))
    )
    return {label, instruction, point: ambiguous ? undefined : point}
  })
}
