import {storageScope} from '../services/account'
import { ArrowUpRight, BookOpen, Download, NotebookPen, Printer, Star, Trash2, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useSearchParams } from 'react-router-dom'
import { readLocal, useWorkspace } from '../context/workspace'
import { Status } from '../components/ui/Status'
import { ReportComparison } from '../components/report/ReportComparison'
import type { Saved } from '../types'
import { date, title } from '../utils/display'
import { reportPath } from '../utils/markets'
import { downloadReport } from '../utils/download'
import './management.css'

const sessionKey = ()=>'finpilot_library_filters:'+storageScope()
const sortOptions = { newest: 'Newest first', oldest: 'Oldest first', company: 'Company A–Z', ticker: 'Ticker A–Z' }
const filterLabels = {
  q: 'Search', favorites: 'Favorites', notes: 'With notes', status: 'Status',
  ticker: 'Ticker', exchange: 'Exchange', from: 'From', to: 'Through',
}
type Filter = keyof typeof filterLabels

function useLibraryFilters() {
  const { search } = useLocation()
  const [defaults] = useState(() => {
    if (search) return ''
    try { return sessionStorage.getItem(sessionKey()) ?? '' } catch { return '' }
  })
  const [params, setParams] = useSearchParams(defaults)
  useEffect(() => {
    try {
      if (params.size) sessionStorage.setItem(sessionKey(), params.toString())
      else sessionStorage.removeItem(sessionKey())
    } catch { /* Filters remain available in the URL when storage is blocked. */ }
  }, [params])

  function change(key: Filter | 'sort', value: string) {
    const next = new URLSearchParams(params)
    if (value) next.set(key, value)
    else next.delete(key)
    setParams(next, { replace: true })
  }
  const sort = params.get('sort') ?? ''
  const order = Object.hasOwn(sortOptions, sort) ? sort : 'newest'
  function clear() {
    setParams(order === 'newest' ? {} : { sort: order }, { replace: true })
  }
  const active = (Object.keys(filterLabels) as Filter[]).filter(key => params.get(key))
  return { params, order, active, change, clear }
}

const nameOf = (item: Saved) => item.company || item.ticker || 'Untitled report'
const timestamp = (item: Saved) => item.timestamp || item.report?.generated_at
const statusOf = (item: Saved) => item.report?.status ?? 'legacy'

function compareReports(a: Saved, b: Saved, order: string) {
  if (order === 'company') {
    const byCompany = nameOf(a).localeCompare(nameOf(b))
    if (byCompany) return byCompany
  }
  if (order === 'ticker') {
    const byTicker = (a.ticker || nameOf(a)).localeCompare(b.ticker || nameOf(b))
    if (byTicker) return byTicker
  }
  const first = Date.parse(timestamp(a) ?? '')
  const second = Date.parse(timestamp(b) ?? '')
  if (!Number.isFinite(first)) return Number.isFinite(second) ? 1 : 0
  if (!Number.isFinite(second)) return -1
  return order === 'oldest' ? first - second : second - first
}

function matchesDates(item: Saved, from: string, to: string) {
  if (!from && !to) return true
  const time = Date.parse(timestamp(item) ?? '')
  if (!Number.isFinite(time)) return false
  const day = new Date(time).toISOString().slice(0, 10)
  return (!from || day >= from) && (!to || day <= to)
}

function ReportCard({ item, selected, noted, preview }: {
  item: Saved
  selected: boolean
  noted: boolean
  preview: () => void
}) {
  const { favorites, toggleFavorite, remove } = useWorkspace()
  const { id, ticker, report } = item
  const favorite = favorites.includes(id)
  const requested = report?.coverage?.requested_areas?.length
  const label = ticker || nameOf(item)
  const path = reportPath(id)
  const description = item.query || report?.summary || report?.brief?.objectives?.join(' · ')
  function confirmRemoval() {
    const content = noted ? 'report and its notes' : 'report'
    if (window.confirm('Delete the ' + label + ' ' + content + ' from this browser?')) remove(id)
  }
  return <article className="library-report" data-selected={selected}>
    <div className="section-head">
      <div>
        <h2><Link to={path}>{nameOf(item)} <ArrowUpRight size={15}/></Link></h2>
        <p>{[ticker, report?.brief?.exchange, date(timestamp(item))].filter(Boolean).join(' · ')}</p>
      </div>
      <Status status={statusOf(item)}/>
    </div>
    {description && <p>{description}</p>}
    {requested ? <small>{report?.coverage?.covered_areas?.length ?? 0} of {requested} requested areas complete</small> : null}
    <div className="report-actions">
      <button className="button ghost" aria-controls="report-preview" onClick={preview}>Preview</button>
      {report?.brief && <Link className="button ghost" to={path + '#notes'}>
        <NotebookPen size={16}/>{noted ? 'View notes' : 'Add notes'}
      </Link>}
      {report?.brief && <Link className="icon" aria-label={'Print ' + label + ' report'} title="Print report" to={path + '/print'}>
        <Printer size={17}/>
      </Link>}
      <button className="icon" aria-label={'Download ' + label + ' report JSON'} title="Download JSON"
        onClick={() => downloadReport(report ?? item, label)}><Download size={17}/></button>
      <button className="icon favorite" aria-label={(favorite ? 'Remove favorite ' : 'Favorite ') + label}
        aria-pressed={favorite} title={favorite ? 'Remove favorite' : 'Add to favorites'} onClick={() => toggleFavorite(id)}>
        <Star size={17} fill={favorite ? 'currentColor' : 'none'}/>
      </button>
      <button className="icon" aria-label={'Delete ' + label + ' report'} title="Delete report" onClick={confirmRemoval}>
        <Trash2 size={17}/>
      </button>
    </div>
  </article>
}

function ReportPreview({ item }: { item: Saved }) {
  const { reports } = useWorkspace()
  const report = item.report
  const path = reportPath(item.id)
  const legacy = typeof item.executive_summary === 'string' ? item.executive_summary : ''
  const summary = report?.executive_summary?.[0]?.text || report?.summary || legacy || item.query
  return <aside id="report-preview" tabIndex={-1} className="dossier-panel library-preview" aria-label="Report preview">
    <p className="overline">{item.ticker} · {date(timestamp(item))}</p>
    <h2>{nameOf(item)}</h2>
    <p>{summary || 'No summary saved.'}</p>
    {report?.brief && <>
      <h3>Research coverage</h3>
      {report.sections?.length ? report.sections.map(section =>
        <Link className="management-row" key={section.specialist} to={path + '#' + section.specialist}>
          {title(section.specialist)}<Status status={section.status}/>
        </Link>) : <p>No specialist coverage recorded.</p>}
      <Link to={path + '#sources'}>{report.evidence?.length ?? 0} source records ↗</Link>
    </>}
    <Link className="button primary" to={path}>Read full report <ArrowUpRight size={15}/></Link>
    {report?.brief && <ReportComparison key={item.id} report={report} saved={reports}/>}
  </aside>
}

export default function ReportsPage() {
  const { reports, favorites } = useWorkspace()
  const { params, order, active, change, clear } = useLibraryFilters()
  const [preview, select] = useState('')
  const [advanced, setAdvanced] = useState(false)
  const query = params.get('q') ?? ''
  const term = query.trim().toLowerCase()
  const status = params.get('status')
  const ticker = params.get('ticker')
  const exchange = params.get('exchange')
  const from = params.get('from') ?? ''
  const to = params.get('to') ?? ''
  const invalidRange = Boolean(from && to && from > to)
  const onlyFavorites = active.includes('favorites')
  const onlyNotes = active.includes('notes')
  const detailCount = [status, ticker, exchange, from, to].filter(Boolean).length
  const exchanges = [...new Set(reports.map(item => item.report?.brief?.exchange).filter(Boolean))].sort()
  const tickers = [...new Set(reports.map(item => item.ticker).filter(Boolean))].sort()
  const noted = useMemo(() => new Set(reports.filter(item => {
    if (!item.report?.brief) return false
    const note = readLocal<unknown>('finpilot_note_' + item.id, '')
    return typeof note === 'string' && note.trim().length > 0
  }).map(item => item.id)), [reports])

  const visible = reports.filter(item => {
    if (onlyFavorites && !favorites.includes(item.id)) return false
    if (onlyNotes && !noted.has(item.id)) return false
    if (status && statusOf(item) !== status) return false
    if (ticker && item.ticker !== ticker) return false
    if (exchange && item.report?.brief?.exchange !== exchange) return false
    if (!matchesDates(item, from, to)) return false
    const fields = [item.company, item.ticker, item.query, ...item.report?.brief?.objectives ?? []]
    return !term || fields.some(text => typeof text === 'string' && text.toLowerCase().includes(term))
  }).sort((a, b) => compareReports(a, b, order))
  const selected = visible.find(item => item.id === preview) ?? visible[0]
  function openPreview(id: string) {
    select(id)
    document.getElementById('report-preview')?.focus()
  }

  return <>
    <header className="page-head library-head">
      <div><h1>Research library</h1><p>{reports.length} saved {reports.length === 1 ? 'report' : 'reports'} in this browser</p></div>
      <Link className="button primary" to="/analysis?new=1">New research <ArrowUpRight size={16}/></Link>
    </header>
    <section className="archive-tools" aria-label="Filter research reports">
      <label>Search<input type="search" value={query} onChange={e => change('q', e.target.value)} placeholder="Company, ticker or question"/></label>
      <label>Sort by<select value={order} onChange={e => change('sort', e.target.value)}>
        {Object.entries(sortOptions).map(([key, label]) => <option value={key} key={key}>{label}</option>)}
      </select></label>
      <button className="button ghost favorite-filter" aria-pressed={onlyFavorites} onClick={() => change('favorites', onlyFavorites ? '' : '1')}>
        <Star size={15} fill={onlyFavorites ? 'currentColor' : 'none'}/> Favorites
      </button>
      <button className="button ghost" aria-pressed={onlyNotes} onClick={() => change('notes', onlyNotes ? '' : '1')}>
        <NotebookPen size={15}/> With notes
      </button>
      <button className="button ghost" aria-expanded={advanced} aria-controls="archive-fields" onClick={() => setAdvanced(!advanced)}>
        Filters{detailCount > 0 && ' · ' + detailCount}
      </button>
      <button className="text-button" disabled={!active.length} onClick={clear}>Clear filters</button>
      {advanced && <div id="archive-fields" className="archive-fields">
        <label>Status<select value={status ?? ''} onChange={e => change('status', e.target.value)}>
          <option value="">All statuses</option>
          {['complete', 'partial', 'failed', 'legacy'].map(value => <option key={value} value={value}>{title(value)}</option>)}
        </select></label>
        <label>Ticker<select value={ticker ?? ''} onChange={e => change('ticker', e.target.value)}>
          <option value="">All companies</option>{tickers.map(value => <option key={value}>{value}</option>)}
        </select></label>
        <label>Exchange<select value={exchange ?? ''} onChange={e => change('exchange', e.target.value)}>
          <option value="">All exchanges</option>{exchanges.map(value => <option key={value}>{value}</option>)}
        </select></label>
        <label>From<input type="date" value={from} max={to} onChange={e => change('from', e.target.value)}/></label>
        <label>Through<input type="date" value={to} min={from} onChange={e => change('to', e.target.value)}/></label>
      </div>}
      {active.length > 0 && <div className="archive-applied" role="group" aria-label="Active filters">
        {active.map(key => {
          const label = key === 'favorites' || key === 'notes' ? filterLabels[key] : filterLabels[key] + ' · ' + params.get(key)
          return <button key={key} aria-label={'Remove filter ' + label} onClick={() => change(key, '')}>
            {label} <X size={14}/>
          </button>
        })}
      </div>}
    </section>
    {reports.length > 0 && <p className="overline" role="status">{visible.length} of {reports.length} reports</p>}
    {!selected ? <div className="empty">
      <BookOpen size={29}/>
      <h2>{reports.length ? 'No matching reports' : 'No reports saved yet'}</h2>
      {!reports.length ? <p>Start new research to save your first report in this browser.</p>
        : invalidRange ? <p>Choose a start date on or before the end date.</p>
        : onlyNotes && !noted.size ? <p>Remove the notes filter and choose Add notes on a report to start a private note.</p>
        : <p>Try another search or clear filters to see all saved reports.</p>}
    </div> : <div className="archive">
      <section aria-label="Saved reports">{visible.map(item =>
        <ReportCard key={item.id} item={item} selected={selected.id === item.id} noted={noted.has(item.id)}
          preview={() => openPreview(item.id)}/>)}
      </section>
      <ReportPreview item={selected}/>
    </div>}
  </>
}
