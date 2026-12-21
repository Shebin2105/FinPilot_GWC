export const labels: Record<string,string> = {
  fundamental: 'Fundamental analysis', technical: 'Technical analysis', news: 'News & sentiment',
  valuation: 'Valuation', risk: 'Risk assessment', needs_clarification: 'Awaiting answers',
  complete: 'Complete', partial: 'Partial', failed: 'Failed', queued: 'Queued', running: 'Running',
  unsupported: 'Unsupported',
}
export const title = (key: string) => labels[key] ?? key.replaceAll('_', ' ')
const metricLabels: Record<string, string> = {
  'Quote price': 'Observed market price', pe: 'Price / last fiscal-year earnings',
  ev_multiple: 'Enterprise-value multiple', DCF: 'Discounted cash flow scenario',
  'Recent versus prior 20-session average volume': 'Average volume change vs previous 20 sessions',
}
export const metricName = (name: string) => metricLabels[name] ?? name
export const date = (value?: string) => value ? new Intl.DateTimeFormat('en', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
}).format(new Date(value)) : '—'
export function value(amount: string | number, unit: string) {
  const n = Number(amount)
  if (!Number.isFinite(n)) return String(amount)
  if (unit === 'fraction' || unit === '%') return (unit === 'fraction' ? n * 100 : n).toLocaleString('en', {maximumFractionDigits: 2}) + '%'
  if (unit === 'x') return n.toLocaleString('en', {maximumFractionDigits: 2}) + '×'
  const compact = Math.abs(n) >= 1e6
  const result = n.toLocaleString('en', {notation: compact ? 'compact' : 'standard', maximumFractionDigits: 2})
  return unit === '0–100' || unit === '0-100' ? result + ' / 100' : result + ' ' + unit
}
export const sourceURL = (url?: string) => url && /^https?:\/\//i.test(url) ? url : undefined
