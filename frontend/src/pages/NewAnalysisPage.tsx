import { ArrowRight, Check, FileText, Search, Sparkles, X } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useLocation, useSearchParams } from 'react-router-dom'
import { WorkflowMap } from '../components/home/WorkflowMap'
import AgentProgress from '../components/agents/AgentProgress'
import { api, RequestError } from '../services/api'
import { useJob } from '../hooks/useJob'
import { readLocal, useWorkspace, writeLocal } from '../context/workspace'
import { CompanySearch, validListings } from '../components/home/CompanySearch'
import { useMarketRead } from '../hooks/useMarketRead'
import { reportPath } from '../utils/markets'
import { date, title } from '../utils/display'
import type { Job } from '../types'
import '../components/agents/execution.css'

const prompts = [
  {
    ticker:'AAPL', horizon:'12 months', title:'Apple · Financial performance',
    detail:'Annual and quarterly results, valuation and risks.',
    question:'Research Apple (AAPL, NASDAQ) over the next 12 months. Compare the latest available annual and quarterly results, revenue growth, margins, cash flow and valuation multiples. Explain growth drivers, downside risks and evidence that could change the outlook. Label fiscal periods and currency.',
  },
  {
    ticker:'SOFI', horizon:'6 months', title:'SoFi · Credit and funding',
    detail:'Lending, credit quality and profitability.',
    question:'Analyze SoFi Technologies (SOFI, NASDAQ) over the next 6 months. Examine lending performance, profitability, funding costs and credit risks. Compare recent company developments with price momentum and valuation. Separate reported facts from expectations and highlight uncertainties.',
  },
  {
    ticker:'RELIANCE.NS', horizon:'12 months', title:'Reliance · Indian equities',
    detail:'Segments, leverage and catalysts in INR.',
    question:'Analyze Reliance Industries (RELIANCE.NS) over the next 12 months. Review financial performance and segment developments where available. Compare leverage, market trend, valuation and downside risks. Use INR, label fiscal periods and explain why recent catalysts matter.',
  },
  {
    ticker:'MSFT', horizon:'3 months', title:'Microsoft · Price and risk',
    detail:'Trend, momentum and drawdown in context.',
    question:'Review Microsoft (MSFT, NASDAQ) over the next 3 months. Evaluate price trends, volume, moving averages, RSI, MACD, drawdown and material downside risks. Connect technical observations with reported fundamentals and dated company news. Identify uncertainties.',
  },
]
const activeKey = 'finpilot_active_job'
const focuses = ['Fundamentals','Price trends','News','Valuation','Risks']
const specialists = ['fundamental','technical','news','valuation','risk']

export default function NewAnalysisPage() {
  const [params] = useSearchParams()
  const location = useLocation()
  const explicit = ['q','t','new'].some(name => params.has(name))
  const [active] = useState(() => readLocal<unknown>(activeKey, ''))
  const id = params.get('job') ?? (!explicit && typeof active === 'string' ? active : '')
  return <div className="execution">{id
    ? <ResearchRun key={id} id={id}/>
    : <RequestForm key={location.key} queryText={params.get('q') ?? ''} symbol={params.get('t') ?? ''}/>}
  </div>
}

function RequestForm({queryText,symbol}: {queryText:string; symbol:string}) {
  const [,setParams] = useSearchParams()
  const { preferences, reports } = useWorkspace()
  const { state } = useLocation()
  const copied = typeof state?.request === 'string' ? state.request : ''
  const [query,setQuery] = useState<string>(copied || queryText)
  const [ticker,setTicker] = useState(symbol.toUpperCase())
  const [selectedCompany,setSelectedCompany] = useState('')
  const [horizon,setHorizon] = useState(copied ? '' : preferences.horizon)
  const [focus,setFocus] = useState<string[]>([])
  const [busy,setBusy] = useState(false)
  const [issue,setIssue] = useState('')
  const pending = useRef(false)
  const submission = useRef<{payload:string; key:string}>()
  const question = useRef<HTMLTextAreaElement>(null)
  useEffect(() => () => { pending.current = false }, [])

  const timing = horizon && 'over the next '+horizon
  const request = [
    query.trim(),
    focus.length ? 'Research priorities: '+focus.join(', ')+'.' : '',
    timing && !query.includes(timing) ? 'Research horizon: '+horizon+'.' : '',
  ].filter(Boolean).join(' ')
  const duplicate = reports.find(item => query.trim() && item.query?.trim().toLowerCase() === request.toLowerCase() && (!ticker || item.ticker === ticker))
  const remaining = 4000 - request.length
  const valid = !!query.trim() && remaining >= 0

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (pending.current || !valid) return
    pending.current = true
    setBusy(true)
    setIssue('')
    try {
      const body = {query:request, ticker:ticker.trim().toUpperCase() || undefined}
      const payload = JSON.stringify(body)
      if (submission.current?.payload !== payload) submission.current = {payload,key:crypto.randomUUID()}
      const created = await api.create(body, submission.current.key)
      if (pending.current) setParams({job:created.id})
    } catch (exc) {
      setIssue(exc instanceof RequestError ? exc.message : 'Unable to confirm submission. Retry with the same details to check this request.')
    } finally {
      pending.current = false
      setBusy(false)
    }
  }

  function choosePrompt(prompt:typeof prompts[number]) {
    setQuery(prompt.question)
    setTicker(prompt.ticker)
    setSelectedCompany(prompt.title.split(' · ')[0] ?? '')
    setHorizon(prompt.horizon)
    setIssue('')
    setFocus([])
    question.current?.focus()
  }

  return <>
    <header className="page-head"><p className="overline">New research</p><h1>Build a research brief</h1></header>
    <div className="analysis-desk">
      <form className="panel analysis-form" onSubmit={submit} aria-busy={busy}>
        <label htmlFor="query"><Search size={17}/> What would you like to research?</label>
        {copied && <small>Review the previous wording, including any priorities or horizon. Confirm the listing before submitting a new request.</small>}
        <textarea id="query" ref={question} maxLength={4000} rows={6} aria-invalid={remaining<0} required disabled={busy}
          placeholder="For example, how has Apple’s profitability changed, and what risks could affect its outlook?"
          value={query} onChange={e => setQuery(e.target.value)} aria-describedby="request-limit"/>
        <fieldset disabled={busy}><legend>Research priorities · optional</legend>
          {focuses.map(name => <button key={name} type="button" aria-pressed={focus.includes(name)}
            onClick={() => setFocus(list => list.includes(name) ? list.filter(item => item!==name) : [...list,name])}>
            {focus.includes(name) && <Check size={13} aria-hidden/>}{name}</button>)}
        </fieldset>
        <div className="form-grid">
          <div className="ticker-field">
            <label>Ticker <span>Optional</span>
              <input value={ticker} disabled={busy} onChange={e => { setTicker(e.target.value.toUpperCase()); setSelectedCompany('') }}
                pattern="[A-Z0-9][A-Z0-9.\-]{0,19}" title="Enter a provider ticker, such as AAPL or RELIANCE.NS" maxLength={20} placeholder="AAPL or RELIANCE.NS"/>
            </label>
            {ticker && <span className="ticker-selected">
              {selectedCompany ? `${ticker} · ${selectedCompany}` : `Ticker · ${ticker}`}
              <button type="button" aria-label="Clear ticker" disabled={busy} onClick={() => { setTicker(''); setSelectedCompany('') }}><X size={13} aria-hidden/></button>
            </span>}
          </div>
          <label>Research horizon
            <select value={horizon} disabled={busy} onChange={e => {
              const next=e.target.value
              if(timing && next && prompts.some(p=>query.startsWith(p.question.split(' over the next ')[0]))) {
                setQuery(query.replace(timing,'over the next '+next))
              }
              setHorizon(next)
            }}>
              <option value="">Use the question</option>
              {['3 months','6 months','12 months','3 years'].map(h => <option key={h}>{h}</option>)}
            </select>
          </label>
        </div>
        {query.trim() && <div className="request-preview"><small>Request preview {ticker && ' · '+ticker}</small><p>{request}</p></div>}
        <small id="request-limit" role={remaining < 0 ? 'alert' : undefined}>{remaining < 0
          ? 'Shorten the request by '+(-remaining)+' characters, including priorities and horizon.'
          : !query.trim() ? 'Enter a company and a question, or insert an example.' : remaining.toLocaleString()+' characters available including priorities and horizon'}</small>
        {duplicate && <p role="status">A matching report is saved. <Link to={reportPath(duplicate.id)}>Open existing research</Link></p>}
        {issue && <p role="alert" className="notice error">{issue}</p>}
        {busy && <p role="status">Confirming your request. You’ll see the job here once accepted.</p>}
        <button className="button primary" disabled={busy || !valid}>{busy ? 'Starting…' : 'Start Research'} <ArrowRight size={17}/></button>
      </form>
      <aside className="request-ideas">
        <h2><Search size={18} aria-hidden/> Find a listing</h2>
        <CompanySearch select={choice => { if (!busy) { setTicker(choice.ticker); setSelectedCompany(choice.company ?? '') } }}/>
        <h3>Try a research question</h3>
        <p>Choose an example to edit. Research starts only when you submit.</p>
        {prompts.map(prompt => <button type="button" key={prompt.ticker} disabled={busy} onClick={() => choosePrompt(prompt)}>
          <span><strong>{prompt.title}</strong><small>{prompt.ticker} · {prompt.horizon}</small>{prompt.detail}</span>
          <ArrowRight size={16}/>
        </button>)}
        <p>For research and education only. These examples are not investment recommendations.</p>
        {!!reports.length && <h3>Recent research</h3>}
        {reports.slice(0,3).map(item => <Link key={item.id} to={reportPath(item.id)}>{item.company}<small>{date(item.timestamp)}</small></Link>)}
      </aside>
    </div>
  </>
}

const tickerQuestions = new Set(['ticker_selection', 'ticker', 'listing_exchange', 'company'])

function exchangeName(ticker:string, exchange?:string) {
  if (ticker.endsWith('.NS')) return 'NSE · India'
  if (ticker.endsWith('.BO')) return 'BSE · India'
  return exchange || ''
}

export function ListingChoices({job, field, question, value, disabled, choose}: {
  job:Job
  field:string
  question:string
  value:string
  disabled:boolean
  choose:(symbol:string)=>void
}) {
  const offered = validListings(job.listing_options)
  const restricted = field === 'ticker_selection'
  const [search, setSearch] = useState('')
  const [manual, setManual] = useState(false)
  const hint = (job.listing_hint || job.requested_ticker || '').trim()
  // Never send the research question, profile or free-form answers to search.
  const safeHint = /^[A-Za-z][A-Za-z.& -]{0,59}$/.test(hint) &&
    (hint === job.requested_ticker || job.query.toLowerCase().includes(hint.toLowerCase())) ? hint : ''
  const term = search.trim() || (offered.length ? '' : safeHint)
  const lookup = useMarketRead(restricted || manual ? '' : term, api.search, 350)
  const options = search.trim() || !offered.length
    ? validListings(lookup.data).filter(row => !row.ticker.startsWith('^'))
    : offered
  const locked = restricted && offered.length > 0
  const typed = manual || (restricted && !offered.length)
  return <fieldset className="listing-choices" disabled={disabled}>
    <legend>{locked ? 'Which listing should I research?' : question}</legend>
    {!restricted && !manual && <label>Find a company or ticker
      <div className="clarify-search-wrap">
        <input type="search" autoComplete="off" maxLength={100} value={search}
          placeholder={safeHint || 'Company name or ticker'}
          onKeyDown={event => { if (event.key === 'Enter') event.preventDefault() }}
          onChange={event => { setSearch(event.target.value); choose('') }}/>
        {search && <button type="button" className="search-clear" aria-label="Clear search"
          onClick={() => { setSearch(''); choose('') }}><X size={14} aria-hidden="true"/></button>}
      </div>
    </label>}
    {!typed && <>
      {lookup.key && <small role="status">{lookup.error ||
        (!lookup.data ? 'Looking up listings…' : options.length
          ? 'Select the ticker and exchange that match your request.'
          : 'No matches. Try another company name or enter the exact ticker.')}</small>}
      {options.map(row => {
        const currency = job.listing_options?.find(item => item.ticker === row.ticker)?.currency
        const details = [exchangeName(row.ticker, row.exchange), currency].filter(Boolean)
        return <label className="listing-choice" key={row.ticker}>
          <input type="radio" name={field} value={row.ticker} checked={value === row.ticker}
            onChange={() => choose(row.ticker)} required/>
          <span><strong>{row.ticker}</strong>{row.company && <small>{row.company}</small>}</span>
          {!!details.length && <span>{details.join(' · ')}</span>}
        </label>
      })}
    </>}
    {typed && field === 'company' && <label>Company name or exact ticker
      <input required maxLength={200} value={value} onChange={event => choose(event.target.value)}/>
    </label>}
    {typed && field !== 'company' && <label>Exact ticker including any exchange suffix
      <input required maxLength={20} pattern="[A-Za-z0-9][A-Za-z0-9.\-]{0,19}"
        placeholder="e.g. MSFT or INFY.NS" value={value} autoComplete="off"
        onChange={event => choose(event.target.value.toUpperCase().trim())}/>
    </label>}
    {!restricted && <button type="button" className="button ghost"
      onClick={() => { setManual(!manual); choose('') }}>
      {manual ? 'Return to listing search' : field === 'company' ? 'Enter company manually' : 'Enter exact ticker instead'}
    </button>}
  </fieldset>
}

function questionSuggestions(field: string, text: string): string[] {
  const hint = `${field} ${text}`.toLowerCase()
  if (/horizon|time|period|term|duration/.test(hint)) return ['3 months', '6 months', '12 months', '3 years']
  if (/risk|tolerance|profile/.test(hint)) return ['Conservative', 'Balanced', 'Growth-oriented']
  if (/goal|objective|focus|metric|aspect|research/.test(hint)) {
    return ['Fundamentals & valuation', 'Technical trend & risk', 'Full 5-agent overview']
  }
  return []
}

function Clarification({job,resume,refresh}: {job:Job; resume:(response:Job)=>void; refresh:()=>void}) {
  const questions = Object.entries(job.questions)
  const [answers,setAnswers] = useState<Record<string,string>>({})
  const [sending,setSending] = useState(false)
  const [message,setMessage] = useState('')
  const trimmed = Object.fromEntries(questions.map(([key]) => [key, answers[key]?.trim() ?? '']))
  const missing = questions.filter(([key]) => !trimmed[key] || trimmed[key].length > 600)
  const answeredCount = questions.length - missing.length
  const pct = questions.length ? Math.round((answeredCount / questions.length) * 100) : 0
  async function clarify(event: FormEvent) {
    event.preventDefault()
    if (sending || missing.length || !questions.length) return
    setSending(true)
    setMessage('')
    try {
      const response = await api.clarify(job.id, trimmed)
      if (response.id !== job.id) throw new Error()
      resume(response)
    } catch (exc) {
      setMessage(exc instanceof RequestError ? exc.message : 'Could not confirm the answers. Check the job before resubmitting.')
      refresh()
    } finally {
      setSending(false)
    }
  }
  if (!questions.length) return <div className="notice">No questions were returned. <button className="button ghost" onClick={refresh}>Check job</button></div>
  return <form className="panel analysis-form clarification-form" onSubmit={clarify} aria-busy={sending}>
    <div className="clarify-head">
      <h2>Clarify your request</h2>
      <span className="clarify-badge"><Sparkles size={13} aria-hidden/>Action needed · {answeredCount}/{questions.length} answered</span>
    </div>
    <p>Answer each question below (or pick a quick option) to continue research. Up to 600 characters per answer.</p>
    <div className="clarify-progress" aria-hidden="true"><i style={{width: pct + '%'}}/></div>
    {questions.map(([key,question], idx) => {
      const isAnswered = Boolean(trimmed[key] && trimmed[key].length <= 600)
      const chips = tickerQuestions.has(key) ? [] : questionSuggestions(key, question)
      return <div className="clarify-card" key={key} data-answered={isAnswered}>
        {tickerQuestions.has(key)
          ? <ListingChoices field={key} question={question} job={job} disabled={sending}
              value={answers[key] ?? ''} choose={symbol => setAnswers(prev => ({...prev,[key]:symbol}))}/>
          : <>
              <label className="clarify-q-label" htmlFor={'clarify-'+key}>
                <span className="clarify-num">{String(idx + 1).padStart(2, '0')}</span>
                <span>{question}</span>
              </label>
              <input id={'clarify-'+key} required maxLength={600} disabled={sending}
                placeholder="Type your answer or choose a quick option below…"
                value={answers[key] ?? ''} onChange={e => setAnswers({...answers,[key]:e.target.value})}/>
              {chips.length > 0 && <div className="clarify-suggestions" role="group" aria-label="Quick answer options">
                {chips.map(chip => <button key={chip} type="button" disabled={sending}
                  aria-pressed={trimmed[key] === chip}
                  onClick={() => setAnswers(prev => ({...prev, [key]: chip}))}>{chip}</button>)}
              </div>}
            </>}
      </div>
    })}
    <small role="status">{sending ? 'Submitting answers…' : missing.length ? missing.length+' unanswered' : 'All questions answered'}</small>
    {message && <p role="alert" className="notice error">{message}</p>}
    <button className="button primary" disabled={sending || missing.length > 0}>Continue research <ArrowRight size={17}/></button>
  </form>
}

function Diagnostics({job}:{job:Job}) {
  const recorded = new Set(job.events.filter(event => specialists.includes(event.stage)).map(event => event.stage))
  const sections = Object.entries(job.specialist_statuses ?? {})
  const gaps = sections.filter(([,status]) => status !== 'complete')
  const issues = new Map(job.errors.map(issue => [[issue.stage,issue.code,issue.message].join('|'),issue]))
  const latest = job.events.at(-1)
  const heading = job.errors.some(error => error.code === 'rate_limit') ? 'Provider rate limits'
    : job.errors.some(error => error.code === 'malformed_output') ? 'Unvalidated model responses' : 'Research issues'
  return <section className="run-diagnostics" aria-label="Recorded coverage">
    <p>{recorded.size ? 'Recorded specialist activity · '+Array.from(recorded,title).join(', ') : 'No specialist events recorded.'}</p>
    {latest && <small>Latest event · {title(latest.stage)} · {title(latest.event)} · <time dateTime={latest.at}>{new Date(latest.at).toLocaleTimeString()}</time></small>}
    {gaps.length > 0 && <p>Report limitations · {gaps.map(([role,status]) => title(role)+' ('+title(status)+')').join(', ')}</p>}
    {issues.size > 0 && <details className="notice">
      <summary>{heading} · {issues.size} distinct {issues.size === 1 ? 'issue' : 'issues'}</summary>
      <ul>{Array.from(issues,([key,issue]) => <li key={key}><strong>{title(issue.stage)}</strong> · {issue.message}
        {!issue.message.includes(issue.code) && <small> · {title(issue.code)}</small>}
      </li>)}</ul>
    </details>}
  </section>
}

function ResearchRun({id}:{id:string}) {
  const { reports, save } = useWorkspace()
  const { job, error, refresh, setJob } = useJob(id)
  const [attempt,retry] = useState(0)
  const [downloadError,setDownloadError] = useState('')
  const [explorerOpen, setExplorerOpen] = useState(false)
  const autoOpened = useRef(false)
  const saved = reports.some(item => item.id === id)
  const available = job?.report_available
  const query = job?.query
  const missing = !!error && !error.startsWith('Connection')
  const status = job?.status
  const isActiveRun = status === 'queued' || status === 'running'
  const answers = Object.entries(job?.answers ?? {})
  useEffect(() => {
    if (isActiveRun && !autoOpened.current) {
      autoOpened.current = true
      setExplorerOpen(true)
    }
  }, [isActiveRun])
  useEffect(() => {
    const pending = status === 'queued' || status === 'running' || status === 'needs_clarification'
    if (pending || (available && !saved)) writeLocal(activeKey,id)
    else if ((status || missing) && readLocal(activeKey,'') === id) writeLocal(activeKey,'')
  }, [status,id,missing,available,saved])
  useEffect(() => {
    if (!available || saved || query === undefined) return
    const controller = new AbortController()
    api.report(id,controller.signal).then(report => {
      if (controller.signal.aborted) return
      if (report.research_id !== id) throw new Error()
      save(report,query)
    }).catch(() => {
      if (!controller.signal.aborted) setDownloadError('The report could not be retrieved. Retry without starting another job.')
    })
    return () => controller.abort()
  }, [id,available,saved,query,save,attempt])

  const failed = job && ['failed','unsupported'].includes(job.status) && !available
  const clarificationFailed = job?.events.some(event => event.stage === 'clarifier' && event.event === 'failed')
    && job.errors.filter(issue => issue.stage === 'clarifier').at(-1)?.code === 'malformed_output'
  const loading = !job && !error
  const last = job?.events.at(-1)
  const announcement = job && [title(job.status),last && title(last.stage),saved && 'Report available'].filter(Boolean).join(' · ')
  return <>
    <header className="page-head">
      <p className="overline">Research activity</p>
      <h1>{job?.brief?.company ?? 'Research request'}</h1>
      <div className="dossier-actions">
        {saved && <Link className="button primary" to={reportPath(id)}><FileText size={17}/> Open report</Link>}
        <Link className="button ghost" to="/analysis?new=1">New request</Link>
      </div>
    </header>
    <div className="sr-only" role="status" aria-atomic="true">{announcement}</div>
    {loading && <p className="panel skeleton" role="status">Checking the latest saved progress for this request…</p>}
    {error && <div className="notice run-recovery" role="alert">
      <p>{error} {job && 'Showing the last recorded state.'}</p>
      {missing && <p>Jobs can expire after a server restart. <Link to="/reports">Browse saved reports</Link></p>}
      {(missing || error.startsWith('Connection lost')) && <button className="button ghost" onClick={refresh}>Reconnect</button>}
    </div>}
    {job && <>
      <blockquote>{job.query}</blockquote>
      {available && !saved && (downloadError
        ? <div className="notice run-recovery" role="alert">{downloadError}
            <button className="button ghost" onClick={() => { setDownloadError(''); retry(n => n+1) }}>Retry report</button>
          </div>
        : <p role="status">Retrieving the report and its research question…</p>)}
      {failed && <div className="notice run-recovery" role="alert">
        <p>{job.status === 'unsupported' ? 'This request is outside the supported research scope.'
          : clarificationFailed ? 'FinPilot could not validate the clarification response. Research stopped before briefing. Check the ticker and research question, then submit again.'
          : 'This run ended before a report could be generated.'}</p>
        <Link className="button ghost" to={'/analysis?'+new URLSearchParams({new:'1',t:job.brief?.ticker ?? job.requested_ticker ?? ''})} state={{request:job.query}}>Edit request</Link>
      </div>}
      {job.brief && <section className="dossier-panel research-brief">
        <h2>Research brief</h2>
        <p>{[job.brief.company,job.brief.ticker,job.brief.exchange,job.brief.investment_horizon].filter(Boolean).join(' · ')}</p>
        <ul>{job.brief.objectives.map(objective => <li key={objective}>{objective}</li>)}</ul>
      </section>}
      {answers.length > 0 && <details className="panel run-answers">
        <summary>Previous answers</summary>
        <dl>{answers.map(([key,answer]) => <div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{answer}</dd></div>)}</dl>
      </details>}
      {job.status === 'needs_clarification' && <Clarification key={JSON.stringify(job.questions)} job={job} refresh={refresh}
        resume={response => { setJob(response); refresh() }}/>}
      <Diagnostics job={job}/>
      <AgentProgress job={job}/>
      <details className="workflow-explorer" open={explorerOpen} onToggle={e => setExplorerOpen(e.currentTarget.open)}>
        <summary>Explore this run’s workflow {isActiveRun && <span className="workflow-live-pill"><i aria-hidden="true"/>Live</span>}</summary>
        <WorkflowMap job={job}/>
      </details>
    </>}
  </>
}
