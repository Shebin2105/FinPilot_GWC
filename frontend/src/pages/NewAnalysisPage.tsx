import { ArrowRight, FileText, Search } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import AgentProgress from '../components/agents/AgentProgress'
import { api } from '../services/api'
import { useJob } from '../hooks/useJob'
import { readLocal, useWorkspace, writeLocal } from '../context/workspace'
import { CompanySearch } from '../components/home/CompanySearch'
import { reportPath } from '../utils/markets'

const prompts = ['Comprehensive equity research on AAPL','Analyze MSFT earnings and cash flow','What do recent NVDA price trends show?']
const activeKey = 'finpilot_active_job'

export default function NewAnalysisPage() {
  const [params,setParams] = useSearchParams()
  const { preferences, reports, save } = useWorkspace()
  const [query,setQuery] = useState(params.get('q') ?? '')
  const [ticker,setTicker] = useState(params.get('t') ?? '')
  const [horizon,setHorizon] = useState(preferences.horizon)
  const [answers,setAnswers] = useState<Record<string,string>>({})
  const [busy,setBusy] = useState(false)
  const [issue,setIssue] = useState('')
  const pending = useRef(false)
  const submission = useRef<{payload:string; key:string}>()
  const id = params.get('job') ?? (params.has('q') || params.has('new') ? '' : readLocal(activeKey,''))
  const { job, error, refresh, setJob } = useJob(id)
  useEffect(() => { if (id) writeLocal(activeKey,id) }, [id])
  const available = job?.report_available
  const jobQuery = job?.query ?? ''
  const alreadySaved = reports.some(item => item.id === id)
  const duplicate = reports.find(item=>query.trim() && item.query?.trim().toLowerCase()===query.trim().toLowerCase() && (!ticker||item.ticker===ticker))
  useEffect(() => {
    if (!id || !available || alreadySaved) return
    const controller = new AbortController()
    api.report(id, controller.signal).then(report => {
      if (!controller.signal.aborted) save(report, jobQuery)
    }).catch(() => { /* The report page provides a manual retry. */ })
    return () => controller.abort()
  }, [id, available, alreadySaved, jobQuery, save])
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (pending.current || !query.trim()) return
    pending.current = true
    setBusy(true); setIssue('')
    try {
      const body = {query: query.trim() + (horizon ? ' Research horizon: ' + horizon + '.' : ''), ticker: ticker.trim().toUpperCase() || undefined}
      const payload = JSON.stringify(body)
      if (submission.current?.payload !== payload) submission.current = {payload,key:crypto.randomUUID()}
      const created = await api.create(body, submission.current.key)
      setJob(created); setParams({job: created.id}); refresh()
    } catch (exc) { setIssue(exc instanceof Error ? exc.message : 'Unable to start research.') }
    finally { pending.current = false; setBusy(false) }
  }
  async function clarify(event: FormEvent) {
    event.preventDefault()
    if (!job || pending.current) return
    pending.current = true
    setBusy(true); setIssue('')
    try {
      setJob(await api.clarify(job.id, Object.fromEntries(Object.keys(job.questions).map(key => [key,answers[key] ?? '']))))
      setAnswers({}); refresh()
    } catch (exc) { setIssue(exc instanceof Error ? exc.message : 'Unable to continue research.') }
    finally { pending.current = false; setBusy(false) }
  }
  function reset() {
    writeLocal(activeKey,''); setParams({new:'1'}); setJob(undefined); setAnswers({}); setQuery(''); setTicker(''); setIssue(''); submission.current = undefined
  }
  return <><div className="page-head"><h1>New Analysis</h1><p>Ask a question. Follow the evidence as FinPilot researches it.</p></div>
    {issue && <p role="alert" className="notice error">{issue}</p>}{error && <p role="alert" className="notice">{error}</p>}
    {(!id || (!job && error && !error.includes('Reconnecting'))) && <div className="analysis-desk"><form className="panel analysis-form" onSubmit={submit}>
      <label htmlFor="query"><Search size={17}/> What would you like to research?</label>
      <textarea id="query" maxLength={3900} rows={5} required placeholder="For example, how has Apple’s profitability changed, and what risks could affect its outlook?" value={query} onChange={e => setQuery(e.target.value)}/>
      <div className="prompt-chips">{prompts.map(prompt => <button key={prompt} type="button" onClick={() => setQuery(prompt)}>{prompt}</button>)}</div>
      <div className="form-grid"><label>Ticker <span>Optional</span><input value={ticker} onChange={e => setTicker(e.target.value.toUpperCase())} pattern="[A-Z0-9][A-Z0-9.\-]{0,19}" title="Enter a provider ticker, such as AAPL or RELIANCE.NS" maxLength={20} placeholder="AAPL or RELIANCE.NS"/></label>
      <label>Research horizon<select value={horizon} onChange={e => setHorizon(e.target.value)}><option value="">Use the question</option>{['3 months','6 months','12 months','3 years'].map(h => <option key={h}>{h}</option>)}</select></label></div>
      <button className="button primary" disabled={busy || !query.trim()}>{busy ? 'Starting…' : 'Start Research'} <ArrowRight size={17}/></button>
      {duplicate&&<p role="status">A matching report is saved. <Link to={reportPath(duplicate.id)}>Open existing research</Link></p>}
    </form><aside className="dossier-panel"><h2>Research listing</h2><p>Select a verified listing to disambiguate the company.</p><CompanySearch select={choice=>setTicker(choice.ticker)}/></aside></div>}
    {id && !job && !error && <div className="panel skeleton" aria-live="polite">Reconnecting to research…</div>}
    {job && <>
      <section className="panel job-banner"><div><h2>Research request</h2><p>{job.query}</p></div><button className="button ghost" onClick={reset}>New request</button></section>
      {job.brief&&<section className="dossier-panel research-brief"><h2>Research brief</h2><p>{[job.brief.company,job.brief.ticker,job.brief.exchange,job.brief.investment_horizon].filter(Boolean).join(' · ')}</p><ul>{job.brief.objectives.map(objective=><li key={objective}>{objective}</li>)}</ul></section>}
      {Object.keys(job.answers).length > 0 && <details className="panel"><summary>Previous answers</summary><dl>{Object.entries(job.answers).map(([key,answer]) => <div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{answer}</dd></div>)}</dl></details>}
      {job.status === 'needs_clarification' && <form className="panel analysis-form" onSubmit={clarify}><h2>Clarify your request</h2>{Object.entries(job.questions).map(([key,question]) => <label key={key}>{question}<input required maxLength={600} value={answers[key] ?? ''} onChange={e => setAnswers({...answers,[key]:e.target.value})}/></label>)}<button className="button primary" disabled={busy}>Continue research <ArrowRight size={17}/></button></form>}
      <AgentProgress job={job}/>
      {job.errors.length > 0 && <details className="notice">
        <summary>{job.errors.some(error => error.code === 'rate_limit') ? 'Provider rate limits reduced research coverage' :
          job.errors.some(error => error.code === 'malformed_output') ? 'Some model responses could not be validated' : 'Some research requests did not complete'}</summary>
        <ul>{[...new Set(job.errors.map(error => error.stage.replaceAll('_', ' ') + ' · ' + error.message))].map(message => <li key={message}>{message}</li>)}</ul>
      </details>}
      {job.report_available && <Link className="button primary" to={reportPath(job.id)}><FileText size={17}/> Open report</Link>}
      {['failed','unsupported'].includes(job.status) && !job.report_available && <p className="notice error">This run ended before a report could be generated.</p>}
    </>}
  </>
}
