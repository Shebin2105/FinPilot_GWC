import { lazy, Suspense, useState } from 'react'
import { ArrowLeft, ArrowUpRight, Bookmark, Plus } from 'lucide-react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { useWorkspace } from '../context/workspace'
import { useMarketRead } from '../hooks/useMarketRead'
import { api } from '../services/api'
import { date, sourceURL } from '../utils/display'
import { financial, signed } from '../utils/financial'
import { instrumentName, quoteFreshness, quoteTime, quoteValue, reportPath, sessionName } from '../utils/markets'
import { CashFlowCalculator, ListingComparison, ListingSource } from '../components/home/ListingTools'
import { MarketNews } from '../components/home/MarketNews'
const overview=(ticker:string)=>api.overview([ticker])
const news=(ticker:string)=>api.news(ticker,instrumentName(ticker))
const TradingChart=lazy(()=>import('../components/charts/TradingChart').then(module=>({default:module.TradingChart})))
const categories:Record<string,string[]>={
  Income:['Revenue','Gross profit','Operating income','Net income','EBITDA','Diluted EPS'],
  'Balance sheet':['Total assets','Total liabilities','Stockholders equity','Cash and equivalents','Total debt','Net debt'],
  'Cash flow':['Operating cash flow','Capital expenditure','Free cash flow'],
  Ratios:['Gross margin','Operating margin','Net margin','Debt-to-equity','Net debt / EBITDA','Current ratio']
}

type Statement = import('../types').MarketStatement
type Observation = Statement['observations'][number] & {method?:string}
type Column = {end:string; start?:string; frequency?:string; points:Observation[]; source:Statement['source']}

function statementColumns(rows:Statement[]) {
  const columns:Column[] = []
  for (const row of rows) {
    const periods = new Map<string,Column>()
    for (const point of row.observations) {
      const {start,end = '',label} = point.period ?? {}
      const key = JSON.stringify([start,end,label])
      const column:Column = periods.get(key) ?? {end,start,frequency:label,points:[],source:row.source}
      column.points.push(point)
      periods.set(key,column)
    }
    columns.push(...periods.values())
  }
  return columns.sort((a,b) => a.end.localeCompare(b.end))
}

function formatPoint(point:Observation) {
  if (!point.unit?.trim()) return 'Unit unavailable'
  return financial(point.value,point.unit)
}

function FiscalTrend({columns,metric}:{columns:Column[];metric:string}) {
  const points = columns.flatMap(row => row.points.filter(p => p.metric === metric && financial(p.value) !== '—'))
  if (points.length < 2) return <p>At least two reported annual values are needed.</p>
  const dates = points.map(p => p.period?.end ?? '')
  const units = new Set(points.map(p => p.unit))
  const methods = new Set(points.map(p => p.method ?? ''))
  if (!points[0].unit?.trim() || units.size !== 1) return <p>Trend hidden because units are missing or differ.</p>
  if (methods.size !== 1) return <p>Calculation methods differ across periods.</p>
  if (new Set(dates).size !== dates.length) return <p>Multiple values share a date. Check the source columns below.</p>
  const comparable = points.every((p,i) => {
    if (p.period?.label !== 'annual' || date(dates[i]) === '—') return false
    const end = Date.parse(dates[i])
    if (p.period.start) {
      const duration = (end - Date.parse(p.period.start)) / 86400000
      if (!(duration >= 349 && duration <= 380)) return false
    }
    const days = (end - Date.parse(dates[i-1])) / 86400000
    return !i || (days >= 350 && days <= 380)
  })
  if (!comparable) return <p>Trend requires consecutive annual periods with valid fiscal dates.</p>
  const amounts = points.map(point => Number(point.value))
  const low = Math.min(0,...amounts)
  const span = Math.max(0,...amounts) - low || 1
  return <div className="annual-trend">
    {points.map((point,i) => <div key={dates[i]}>
      <time dateTime={dates[i]}>{date(dates[i])}</time>
      <span className="annual-bar" aria-hidden="true"><i style={{
        left:(Math.min(0,amounts[i])-low)/span*100+'%',
        width:Math.abs(amounts[i])/span*100+'%',
      }}/></span>
      <strong>{formatPoint(point)}</strong>
    </div>)}
  </div>
}

function FiscalHeader({column}:{column:Column}) {
  const {start,end,frequency,source} = column
  const link = sourceURL(source?.url)
  const label = end || 'Undated'
  return <th scope="col">
    {link ? <a href={link} target="_blank" rel="noopener noreferrer">{label} <ArrowUpRight size={12}/></a> : label}
    <small>{frequency || 'Frequency unknown'}{start && ' from ' + start}</small>
  </th>
}

type ReadStatus = {data?:unknown; error?:string; retry:()=>void}
function Missing({read,label}:{read:ReadStatus;label:string}) {
  if (read.data === undefined && !read.error) return <p role="status">Loading {label}…</p>
  return <div className="issuer-retry">
    <p role="status">No {label} available. {read.error}</p>
    <button className="desk-inline" onClick={read.retry}>Retry {label}</button>
  </div>
}

function AnnualBook({read}:{read:ReadStatus & {data?:Statement[]}}) {
  const [group,setGroup] = useState('Income')
  const [focus,select] = useState('')
  const [full,setFull] = useState(false)
  const columns = statementColumns(read.data ?? [])
  const reported = new Set(columns.flatMap(row => row.points.map(p => p.metric)))
  const available = Object.keys(categories).filter(k => categories[k].some(name => reported.has(name)))
  const current = available.includes(group) ? group : available[0]
  const names = (categories[current] ?? []).filter(name => reported.has(name))
  if (!names.length) return <Missing read={read} label="annual statements"/>
  const metric = names.includes(focus) ? focus : names[0]
  const selected = columns.flatMap(row => row.points.filter(p => p.metric === metric))
  const units = [...new Set(selected.map(p => p.unit || 'Unknown'))]
  const methods = [...new Set(selected.map(p => p.method).filter(Boolean))]
  return <section className="statement annual-book">
    <div className="company-caption">
      <h2>Annual statements</h2>
      <div className="segmented" role="group" aria-label="Statement type">
        {available.map(k => <button key={k} aria-pressed={current === k}
          onClick={() => {setGroup(k);select('')}}>{k}</button>)}
      </div>
    </div>
    <div className="annual-focus" aria-live="polite">
      <div>
        <p className="desk-label">Fiscal year trend</p>
        <h3>{metric}</h3>
        <p>Reported units · {units.join(', ')}</p>
        {methods.length > 0 && <p>{methods.join(' · ')}</p>}
      </div>
      <FiscalTrend columns={columns} metric={metric}/>
    </div>
    <div className="company-caption">
      <small>Select a metric for its trend. Linked dates open the original source.</small>
      <label><input type="checkbox" checked={full} onChange={e => setFull(e.target.checked)}/> Show full amounts</label>
    </div>
    <div className="table-wrap" tabIndex={0} role="region" aria-label={current + ' by fiscal period'}>
      <table>
        <caption>{current} · Period ending · A dash indicates missing data</caption>
        <thead><tr><th scope="col">Metric</th>{columns.map((column,i) => <FiscalHeader key={i} column={column}/>)}</tr></thead>
        <tbody>{names.map(name => <tr key={name}>
          <th scope="row"><button className="desk-inline" aria-pressed={metric === name} onClick={() => select(name)}>{name}</button></th>
          {columns.map((row,i) => {
            const matches = row.points.filter(item => item.metric === name)
            return <td key={i}>{matches.length ? matches.map((p,j) =>
              <div key={j}>{full && p.unit ? financial(p.value,p.unit,false) : formatPoint(p)}</div>) : '—'}</td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <details>
      <summary>Statement sources and retrieval times</summary>
      <ul>{columns.map((row,i) => <li key={i}>{row.end || 'Undated'} <ListingSource source={row.source}/></li>)}</ul>
    </details>
    <p>Net margin measures the share of revenue retained as profit. Free cash flow is cash remaining after capital spending.</p>
  </section>
}

export default function CompanyPage(){
  const {ticker:raw=''}=useParams()
  const [params,setParams]=useSearchParams()
  const desk=params.get("desk")
  const ticker=raw.toUpperCase()
  const valid=/^(?:\^[A-Z]{2,10}|[A-Z0-9][A-Z0-9.-]{0,19})$/.test(ticker)
  const {watch,toggleWatch,reports}=useWorkspace()
  const key=valid?ticker:''
  const index=ticker.startsWith('^')
  const market=useMarketRead(key,overview,0,65000)
  const history=useMarketRead(key,api.history)
  const financials=useMarketRead(index?'':key,api.financials)
  const headlines=useMarketRead(key,news)
  const q = market.data?.find(row => row.ticker === ticker)
  const loading = market.data === undefined && !market.error
  const tabs = index ? ['Overview','Technical','News','Research'] :
    ['Overview','Financials','Technical','News','Research','Compare','Calculator']
  const active = tabs.find(tab => tab.toLowerCase() === params.get('view')?.toLowerCase()) ?? 'Overview'
  function setView(view:string) {
    if (active === view) return
    const next = new URLSearchParams(params)
    if (view === 'Overview') next.delete('view')
    else next.set('view',view.toLowerCase())
    setParams(next)
  }
  const quoteLabel = q ? [quoteFreshness(q),quoteTime(q)].filter(Boolean).join(' · ') :
    loading ? 'Loading quote…' : 'Quote unavailable'
  const sessions = history.data?.ticker === ticker && history.data.points.length ? history.data : undefined
  const previous = reports.filter(item => typeof item?.ticker === 'string' && item.ticker.toUpperCase() === ticker)
  const saved=watch.includes(ticker)
  const title=instrumentName(ticker,q?.company)
  const research='/analysis?'+new URLSearchParams({t:ticker,q:'Research '+ticker}).toString()
  const savedList=<section className="issuer-block"><p className="desk-label">Research library</p>
    <h2>Previous research</h2>{previous.length?previous.map(item=><Link className="desk-story" key={item.id} to={reportPath(item.id)}>
      <strong>{item.query||item.company}</strong><small>{date(item.timestamp)} <ArrowUpRight size={14}/></small></Link>):
      <p>No saved reports for {ticker}.</p>}
    {!index&&<Link className="desk-inline" to={research}>Research {ticker} <ArrowUpRight size={14}/></Link>}
  </section>
  return <div className="company-workspace issuer">
    <Link to={desk?'/markets?'+new URLSearchParams(desk):'/markets'} className="back"><ArrowLeft size={16}/> Markets</Link>
    {!valid?<p role="alert">This ticker is invalid. Use market search to find a listing.</p>:<>
      <header className="company-banner company-mast">
        <div><p className="desk-label">{[ticker,q?.exchange,q?.currency].filter(Boolean).join(' / ')}</p><h1>{title}</h1>
          {q?.sector&&<small>{[q.sector,q.industry].filter(Boolean).join(' · ')}</small>}</div>
        <div className="issuer-price"><small>{index?'Index level':'Market price'}</small>
          <div><strong>{q && (q.currency || index) ? quoteValue(q) : loading ? '…' : '—'}</strong>
            {q?.change_percent != null && <span className={q.change_percent >= 0 ? 'positive' : 'negative'}>
              {signed(q.change_percent)} vs prior close</span>}
          </div>
          <small role="status">{quoteLabel} {market.error}</small>
          {!loading && (market.error || q?.price == null || (!index && !q.currency)) && <div>
            {market.error && q && <small>Showing the last response.</small>}
            <button className="desk-inline" onClick={market.retry}>Retry quote</button>
          </div>}
        </div>
        <div className="company-actions"><button className="button ghost" aria-pressed={saved} onClick={()=>toggleWatch(ticker)}><Bookmark size={16} fill={saved?'currentColor':'none'}/>{saved?'Following':'Follow'}</button>
          {!index&&<Link className="button primary" to={research}><Plus size={16}/> Start research</Link>}</div>
      </header>
      <nav className="company-nav" aria-label="Company views">{tabs.map(tab=><button key={tab} aria-pressed={active===tab} onClick={()=>setView(tab)}>{tab}{tab==='Research'?' ('+previous.length+')':''}</button>)}</nav>
      {(active === 'Overview' || active === 'Technical') && <div className={active === 'Overview' ? 'issuer-grid' : 'issuer-full'}>
        <div>{sessions ? <>
          <Suspense fallback={<p className="skeleton">Loading chart…</p>}>
            <TradingChart key={ticker} history={sessions} expanded={active === 'Technical'}/>
          </Suspense>
          <ListingSource source={sessions.source}/>
          {active === 'Overview' && <button className="desk-inline" onClick={() => setView('Technical')}>
            Explore technical indicators <ArrowUpRight size={15}/></button>}
        </> : <Missing read={history} label="completed sessions"/>}</div>
        {active==='Overview'&&<aside><section className="issuer-block"><p className="desk-label">Listing details</p><h2>Market snapshot</h2>
          <dl>{[['Exchange',q?.exchange],['Session',q&&sessionName(q.market_state)],['Currency',q?.currency],
            ...!index?[['Market cap',q?.market_cap!=null&&q.currency?financial(q.market_cap,q.currency):null]]:[],
            ...Object.entries(q?.multiples??{}).map(([name,value])=>[name,financial(value,'x')])].map(([name,value])=>
            <div key={name}><dt>{name}</dt><dd>{value||'—'}</dd></div>)}</dl>
          <ListingSource source={q?.source}/>
          {!index && <button className="desk-inline" onClick={() => setView('Financials')}>Annual statements <ArrowUpRight size={14}/></button>}
        </section>{savedList}</aside>}
      </div>}
      {active === 'Financials' && <AnnualBook key={ticker} read={financials}/>}
      {(active === 'Overview' || active === 'News') && (headlines.data?.length ?
        <MarketNews title={index ? 'Market coverage' : 'Company and market coverage'} articles={headlines.data}/> :
        <Missing read={headlines} label="dated articles"/>)}
      {active==='Research'&&savedList}
      {active==='Compare'&&<ListingComparison key={ticker} ticker={ticker} quote={q} desk={desk}/>}
      {active==='Calculator'&&<CashFlowCalculator key={ticker} currency={q?.currency}/>}
    </>}
  </div>
}
