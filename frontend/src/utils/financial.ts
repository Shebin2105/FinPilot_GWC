import type { Metric, Report } from '../types'

const currencyMark: Record<string,string> = {USD:'$', EUR:'€', GBP:'£', INR:'₹', JPY:'¥', CAD:'CA$', AUD:'A$', CHF:'CHF '}
const fmt = (n: number, digits = 2) => new Intl.NumberFormat('en-US', {minimumFractionDigits:digits, maximumFractionDigits:digits}).format(n)
export function financial(raw: string | number | null | undefined, unit = '', compact = true) {
  if (raw == null || (typeof raw === 'string' && !raw.trim()) || !Number.isFinite(Number(raw))) return '—'
  const n = Number(raw)
  if (unit === 'fraction' || unit === '%') return fmt(unit === 'fraction' ? n * 100 : n) + '%'
  if (unit === 'x') return fmt(n) + '×'
  if (unit === '0–100' || unit === '0-100') return fmt(n, 1)
  const currency = /^([A-Z]{3})(\/share)?$/.exec(unit)
  const denominations=currency?.[1]==='INR'?[[1e12,' lakh crore'],[1e7,' crore'],[1e5,' lakh']]:[[1e12,'T'],[1e9,'B'],[1e6,'M'],[1e3,'K']]
  const scale = compact && !currency?.[2] ? denominations.find(([size])=>Math.abs(n)>=Number(size)) : undefined
  if (currency) {
    const code = currency[1]
    return (n < 0 ? '−' : '') + (currencyMark[code] ?? code + ' ') + fmt(Math.abs(n) / Number(scale?.[0] ?? 1)) +
      (scale?.[1] ?? '') + (currency[2] ? '/share' : '')
  }
  return fmt(n / Number(scale?.[0] ?? 1), unit === 'shares' && !scale ? 0 : 2) + (scale?.[1] ?? '') + (unit ? ' ' + unit : '')
}
export function signed(n: number | undefined, unit = '%') {
  if (n == null || !Number.isFinite(n)) return '—'
  return (n > 0 ? '+' : n < 0 ? '−' : '') + fmt(Math.abs(n)) + (unit === 'pp' ? ' pp' : '%')
}
export function frequencyData(metrics: Metric[], names: readonly string[], frequency: string, unit?: string) {
  const selected = metrics.filter(p => p.value!=null && String(p.value).trim() && Number.isFinite(Number(p.value)) && names.includes(p.metric) && p.period?.label === frequency && (unit == null || p.unit === unit))
  const groups = new Map<string, Metric[]>()
  for (const point of selected) {
    const key = point.metric + ':' + point.period!.end
    groups.set(key, [...(groups.get(key) ?? []), point])
  }
  return [...groups.values()].filter(points => new Set(points.map(p => p.unit + ':' + p.kind + ':' + Number(p.value))).size === 1)
    .map(points => points[0]).sort((a,b) => a.period!.end.localeCompare(b.period!.end))
}
export function yearlyChange(report: Report, point: Metric) {
  const valid=(p:Metric)=>p.value!=null && !!String(p.value).trim() && Number.isFinite(Number(p.value))
  if (!valid(point) || point.kind==='scenario' || !point.period || !['annual','quarterly'].includes(point.period.label ?? '')) return undefined
  const conflict=report.metrics.some(p=>p.metric===point.metric && p.unit===point.unit && p.period?.end===point.period?.end &&
    p.period?.label===point.period?.label && p.kind===point.kind && p.method===point.method &&
    valid(p) && Number(p.value)!==Number(point.value))
  if(conflict)return undefined
  const candidates = report.metrics.filter(p => valid(p) && p.metric === point.metric && p.unit === point.unit && p.kind === point.kind &&
    p.method === point.method && p.period?.label === point.period?.label && p.period?.end && p.period.end < point.period!.end &&
    Boolean(p.period.start) === Boolean(point.period!.start) && (() => {
      const days = (Date.parse(point.period!.end) - Date.parse(p.period.end)) / 86400000
      return days >= 350 && days <= 380 && (!p.period.start || Math.abs(
        Date.parse(p.period.end)-Date.parse(p.period.start)-Date.parse(point.period!.end)+Date.parse(point.period!.start!)
      ) <= 8*86400000)
    })())
  const dates = new Set(candidates.map(p=>p.period!.end))
  const values = new Set(candidates.map(p=>Number(p.value)))
  if (dates.size !== 1 || values.size !== 1) return undefined
  const prior = candidates[0]
  const current = Number(point.value)
  const baseline = Number(prior.value)
  if (point.unit === 'fraction' || point.unit === '%') return {amount:(current-baseline)*(point.unit === 'fraction' ? 100 : 1), unit:'pp', prior}
  if (baseline <= 0) return undefined
  const checked = report.comparisons?.find(c => c.references[0] === prior.metric_id && c.references[1] === point.metric_id)
  return {amount:checked?.percent_change != null ? Number(checked.percent_change) : (current-baseline)/baseline*100, unit:'%', prior}
}
export const refs = (point: Metric) => [...new Set([point.evidence_id, ...(point.input_evidence_ids??[])])]
export const periodName = (raw: string, frequency: string) => frequency === 'annual' ? 'FY' + raw.slice(0,4) : raw

// Every view uses the snapshot's original evidence order, including filtered source lists.
export function referenceIndex(report:Report) {
  const numbers=new Map((report.evidence??[]).map((record,index)=>[record.evidence_id,index+1]))
  const byReference=new Map<string,string[]>()
  for(const metric of report.metrics??[])byReference.set(metric.metric_id,refs(metric))
  for(const claim of report.claims??[])byReference.set(claim.claim_id,claim.evidence_ids??[])
  function resolve(references:string[]){
    const result=new Set<string>()
    for(const ref of references){
      for(const id of byReference.get(ref)??[ref]){
        const canonical=report.evidence_aliases?.[id]??id
        if(numbers.has(canonical))result.add(canonical)
      }
    }
    return [...result].sort((a,b)=>numbers.get(a)!-numbers.get(b)!)
  }
  return {numbers,resolve}
}
