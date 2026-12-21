import { lazy, Suspense } from 'react'
import { ArrowLeft, ArrowUpRight, Bookmark, Plus } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { useWorkspace } from '../context/workspace'
import { useMarketRead } from '../hooks/useMarketRead'
import { api } from '../services/api'
import { date, sourceURL } from '../utils/display'
import { financial, signed } from '../utils/financial'
import { instrumentName, quoteFreshness, quoteTime, quoteValue, reportPath, sessionName } from '../utils/markets'
import { MarketNews } from '../components/home/MarketNews'
const overview=(ticker:string)=>api.overview([ticker])
const news=(ticker:string)=>api.news(ticker,instrumentName(ticker))
const TradingChart=lazy(()=>import('../components/charts/TradingChart').then(module=>({default:module.TradingChart})))
const fields=['Revenue','Net income','Operating cash flow','Free cash flow','Total assets','Total liabilities','Stockholders equity','Diluted EPS','Net margin','Current ratio']

export default function CompanyPage(){
  const {ticker:raw=''}=useParams()
  const ticker=raw.toUpperCase()
  const valid=/^(?:\^[A-Z]{2,10}|[A-Z0-9][A-Z0-9.-]{0,19})$/.test(ticker)
  const {watch,toggleWatch,reports}=useWorkspace()
  const key=valid?ticker:''
  const index=ticker.startsWith('^')
  const market=useMarketRead(key,overview,0,65000)
  const history=useMarketRead(key,api.history)
  const financials=useMarketRead(index?'':key,api.financials)
  const headlines=useMarketRead(key,news)
  const q=market.data?.[0]
  const statements=financials.data??[]
  const names=fields.filter(name=>statements.some(row=>row.observations.some(p=>p.metric===name)))
  const previous=reports.filter(item=>item.ticker.toUpperCase()===ticker)
  const saved=watch.includes(ticker)
  const title=instrumentName(ticker,q?.company)
  const research='/analysis?'+new URLSearchParams({t:ticker,q:'Research '+ticker}).toString()
  return <div className="company-workspace">
    <Link to="/#market" className="back"><ArrowLeft size={16}/> Markets</Link>
    {!valid?<p role="alert">This ticker is invalid. Use market search to find a listing.</p>:<>
      <header className="company-banner dossier-panel">
        <div><p className="overline">{[ticker,q?.exchange,q?.currency].filter(Boolean).join(' / ')}</p><h1>{title}</h1>{q?.sector&&<p>{[q.sector,q.industry].filter(Boolean).join(' · ')}</p>}</div>
        <div className="dossier-actions"><button className="button ghost" aria-pressed={saved} onClick={()=>toggleWatch(ticker)}><Bookmark size={16}/>{saved?'Remove from watchlist':'Add to watchlist'}</button>
          {!index&&<Link className="button primary" to={research}><Plus size={16}/> Start research</Link>}</div>
      </header>
      <div className="company-stats dossier-panel">
        <div><small>{index?'Index level':'Market price'}</small><strong>{q?quoteValue(q):market.error?'—':'…'}</strong><span>{q?[quoteFreshness(q),sessionName(q.market_state)].join(' · '):market.error?'Quote service unavailable':'Loading quote'}</span>{q?.as_of&&<small>{quoteTime(q)}</small>}</div>
        {q?.change_percent!=null&&<div><small>Versus prior session</small><strong className={q.change_percent>=0?'positive':'negative'}>{signed(q.change_percent)}</strong></div>}
        {q?.market_cap!=null&&q.currency&&<div><small>Market capitalization</small><strong>{financial(q.market_cap,q.currency)}</strong></div>}
        {Object.entries(q?.multiples??{}).map(([name,value])=><div key={name}><small>{name}</small><strong>{financial(value,'x')}</strong></div>)}
        {sourceURL(q?.source?.url)&&<a href={sourceURL(q?.source?.url)} target="_blank" rel="noreferrer">{q?.source?.name} <ArrowUpRight size={14}/></a>}
      </div>
      {history.data?<Suspense fallback={<p className="skeleton">Loading chart…</p>}><TradingChart key={ticker} history={history.data}/></Suspense>:
        <p className="dossier-callout" role="status">{history.data===null||history.error?'Completed trading history unavailable.':'Loading completed sessions…'}</p>}
      {!index&&<section className="dossier-panel statement"><h2>Annual financial performance</h2>
        {!names.length?<p role="status">{financials.data||financials.error?'Annual statements unavailable for this listing.':'Loading annual statements…'}</p>:
          <div className="table-wrap"><table><thead><tr><th scope="col">Metric</th>{statements.map((row,i)=><th key={i} scope="col">{sourceURL(row.source.url)?<a href={sourceURL(row.source.url)} target="_blank" rel="noreferrer">{row.observations[0]?.period?.end} <ArrowUpRight size={12}/></a>:row.observations[0]?.period?.end}</th>)}</tr></thead>
          <tbody>{names.map(name=><tr key={name}><th scope="row">{name}</th>{statements.map((row,i)=>{const p=row.observations.find(item=>item.metric===name);return <td key={i}>{p?financial(p.value,p.unit):'—'}</td>})}</tr>)}</tbody></table></div>}
      </section>}
      {headlines.data?.length?<MarketNews title={index?'Market coverage':'Company and market coverage'} articles={headlines.data}/>:<p role="status">{headlines.error||headlines.data?'Dated articles unavailable.':'Loading news…'}</p>}
      <section className="dossier-panel"><h2>Previous FinPilot research</h2>{previous.length?<ul className="prompt-list">{previous.map(item=><li key={item.id}><Link to={reportPath(item.id)}>{item.query||item.company} · {date(item.timestamp)} <ArrowUpRight size={15}/></Link></li>)}</ul>:<p>No saved reports for {ticker}.</p>}</section>
    </>}
  </div>
}
