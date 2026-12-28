import {accountFetch} from './account'
import type { Job, Report, MarketQuote, MarketArticle, MarketRegion, MarketStatement, PriceHistory, SearchMatch, ValuationGrid, ValuationInputs } from '../types'

export class RequestError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const controller = new AbortController()
  const abort = () => controller.abort()
  options.signal?.addEventListener('abort', abort, { once: true })
  if (options.signal?.aborted) abort()
  const timer = window.setTimeout(abort, 10000)
  try {
    const response = await accountFetch(path, { ...options, signal: controller.signal })
    const body = await response.json().catch(() => undefined)
    if (!response.ok || body === undefined) {
      throw new RequestError(body?.error?.message ?? 'The research backend is unavailable.', response.status)
    }
    return body as T
  } finally {
    clearTimeout(timer)
    options.signal?.removeEventListener('abort', abort)
  }
}

const path = (id: string) => '/analysis/jobs/' + encodeURIComponent(id)
const reads = new Map<string,{ time:number; task:Promise<unknown> }>()
function marketRead<T>(path: string): Promise<T> {
  const entry = reads.get(path)
  if (entry && Date.now()-entry.time < 55000) return entry.task as Promise<T>
  if (reads.size > 80) reads.delete(reads.keys().next().value!)
  const task = request<T>(path).then(data=>{
    if((data==null||Array.isArray(data)&&!data.length)&&reads.get(path)?.task===task)reads.delete(path)
    return data
  }).catch(error => {
    if (reads.get(path)?.task === task) reads.delete(path)
    throw error
  })
  reads.set(path,{time:Date.now(),task})
  return task
}
export const api = {
  health: (signal?: AbortSignal) => request<{ status: string }>('/health', { signal }),
  create: (body: {query: string; ticker?: string}, key: string) => request<Job>('/analysis/jobs', {
    method: 'POST', headers: {'Content-Type': 'application/json', 'Idempotency-Key': key}, body: JSON.stringify(body)
  }),
  job: (id: string, signal?: AbortSignal) => request<Job>(path(id), { signal }),
  reviewAnswer: (snapshot: Report, signal: AbortSignal) =>
    request<Report['investment_assessment']>('/answer/review', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(snapshot), signal,
    }),
  replayValuation: (snapshot: Report, signal: AbortSignal) =>
    request<Report>('/valuation/review', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(snapshot),
      signal,
    }),
  report: (id: string, signal?: AbortSignal) => request<Report>(path(id) + '/report', { signal }),
  clarify: (id: string, answers: Record<string,string>) => request<Job>(path(id) + '/clarification', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ answers })
  }),
  overview: (tickers: string[]) => marketRead<MarketQuote[]>('/market/overview?tickers='+encodeURIComponent(tickers.join(','))),
  history: (ticker:string) => marketRead<PriceHistory | null>('/market/history/'+encodeURIComponent(ticker)),
  search: (query:string, market:MarketRegion='global') => marketRead<SearchMatch[]>('/market/search?q='+encodeURIComponent(query)+'&market='+market),
  financials: (ticker:string) => marketRead<MarketStatement[]>('/market/financials/'+encodeURIComponent(ticker)),
  news: (ticker:string,company:string) => marketRead<MarketArticle[]>('/market/news/'+encodeURIComponent(ticker)+'?company='+encodeURIComponent(company)),
  valuation: (input: ValuationInputs) => request<ValuationGrid>('/market/valuation', {
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(input),
  }),
}
