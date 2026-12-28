export const labels: Record<string,string> = {
  fundamental: 'Fundamental analysis', technical: 'Technical analysis', news: 'News & sentiment',
  valuation: 'Valuation', risk: 'Risk assessment', needs_clarification: 'Awaiting answers',
  complete: 'Complete', partial: 'Partial', failed: 'Failed', queued: 'Queued', running: 'Running',
  unsupported: 'Unsupported',
}
export const title = (key: string) => labels[key] ?? key.replaceAll('_', ' ')
const metricLabels: Record<string, string> = {
  'Quote price': 'Market price', pe: 'Price / last fiscal-year earnings',
  ev_multiple: 'Enterprise-value multiple', DCF: 'Discounted cash flow scenario',
  'Recent versus prior 20-session average volume': 'Average volume change vs previous 20 sessions',
}
export const metricName = (name: string) => metricLabels[name] ?? name
export const date = (value?: string) => value && Number.isFinite(Date.parse(value)) ? new Intl.DateTimeFormat('en', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
}).format(new Date(value)) : '—'
export {financial as value} from './financial'
export function sourceURL(raw?:string) {
  if (!raw) return undefined
  try {
    const url=new URL(raw)
    if (['https:','http:'].includes(url.protocol) && !url.username && !url.password) return url.href
  } catch { return undefined }
}
