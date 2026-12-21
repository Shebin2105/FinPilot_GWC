import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Area, AreaChart, ResponsiveContainer, YAxis } from 'recharts'
import { api } from '../../services/api'
import { useWorkspace } from '../../context/workspace'
import { useMarketRead } from '../../hooks/useMarketRead'
import { date } from '../../utils/display'
import { signed } from '../../utils/financial'
import { companyPath, listings, instrumentName, quoteFreshness, quoteTime, quoteValue, regionNames, reportPath, sessionName } from '../../utils/markets'
import type { MarketRegion } from '../../types'
import { CompanySearch } from './CompanySearch'
import { MarketNews } from './MarketNews'

const overview=(key:string)=>api.overview(key.split(','))
const newsRead=(ticker:string)=>api.news(ticker,instrumentName(ticker))

export function MarketDashboard() {
  const {reports,watch,preferences}=useWorkspace()
  const [region,setRegion]=useState<MarketRegion>(preferences.market??'global')
  const [more,setMore]=useState(false)
  const [paused,setPaused]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const symbols=more?listings[region].slice(8):listings[region].slice(0,8)
  const market=useMarketRead(symbols.join(','),overview,0,65000)
  const news=useMarketRead(region==='india'?'^NSEI':'^GSPC',newsRead)
  const priced=(market.data??[]).filter(q=>q.price!=null)
  const movers=priced.filter(q=>!q.ticker.startsWith('^')&&q.change_percent!=null&&Date.now()-Date.parse(q.as_of??'')<4*86400000)
    .sort((a,b)=>Math.abs(b.change_percent!)-Math.abs(a.change_percent!)).slice(0,3)

  return <section className="market-desk home-section" id="market">
    <div className="dossier-heading"><div><h2>Market intelligence</h2><p>Browse listings and completed trading sessions.</p></div>
      <div className="segmented" role="group" aria-label="Market region">{(Object.keys(regionNames) as MarketRegion[]).map(key=><button key={key} aria-pressed={region===key} onClick={()=>{setRegion(key);setMore(false)}}>{regionNames[key]}</button>)}</div>
    </div>
    {!!priced.length&&<div className="ticker-wrap"><div className={'ticker-track'+(paused?' paused':'')}>
      {[0,1].map(run=><div className="ticker-row" key={run} aria-hidden={run===1}>{priced.map(q=><Link tabIndex={run===1?-1:0} to={companyPath(q.ticker)} key={q.ticker}>{instrumentName(q.ticker)} <strong>{quoteValue(q)}</strong>
        {q.change_percent!=null&&<em className={q.change_percent>=0?'positive':'negative'}>{signed(q.change_percent)}</em>}</Link>)}</div>)}
    </div><button className="text-button ticker-toggle" aria-pressed={paused} onClick={()=>setPaused(p=>!p)}>{paused?'Resume ticker':'Pause ticker'}</button></div>}
    {market.error&&<p role="status" className="dossier-callout">Market refresh unavailable. Check the quote timestamps below.</p>}
    <div className="market-grid">{symbols.map(ticker=>{
      const q=market.data?.find(row=>row.ticker===ticker)
      return <Link to={companyPath(ticker)} key={ticker} className="dossier-panel market-quote">
        <span>{instrumentName(ticker,q?.company)}<ArrowUpRight size={14}/></span><strong>{q?quoteValue(q):market.error?'—':'…'}</strong>
        <small>{q?.change_percent!=null&&<em className={q.change_percent>=0?'positive':'negative'}>{signed(q.change_percent)} · </em>}{q?quoteFreshness(q):market.error?'Quote unavailable':'Loading quote'}</small>
        {q?.market_state&&<small>{sessionName(q.market_state)}</small>}
        {q?.as_of&&<small>{quoteTime(q)} · {q.source?.name??'Market feed'}</small>}
        {!!q?.sparkline.length&&<div className="sparkline" aria-hidden="true"><ResponsiveContainer width="100%" height="100%"><AreaChart data={q.sparkline.map(close=>({close}))}><YAxis hide domain={['dataMin','dataMax']}/><Area dataKey="close" stroke="#63a6ff" fill="#3765a34d" strokeWidth={1.5} isAnimationActive={false}/></AreaChart></ResponsiveContainer></div>}
      </Link>
    })}</div>
    {listings[region].length>8&&<button className="button ghost desk-pagination" onClick={()=>setMore(v=>!v)}>{more?'First listings':'More listings'} <ArrowUpRight size={15}/></button>}
    <div className="desk-grid">
      <section className="dossier-panel"><h3>Find a company</h3><CompanySearch region={region}/>
        <h4>Watchlist</h4><div className="watchlist">{watch.slice(0,6).map(ticker=><Link className="button ghost" key={ticker} to={companyPath(ticker)}>{ticker}</Link>)}</div>
        <Link to="/watchlist">Manage watchlist <ArrowUpRight size={14}/></Link>
      </section>
      <section className="dossier-panel"><h3>Recent research</h3>{reports.length?<ul className="prompt-list">{reports.slice(0,3).map(item=><li key={item.id}><Link to={reportPath(item.id)}>{item.company} · {date(item.timestamp)}<ArrowUpRight size={15}/></Link></li>)}</ul>:<p>No saved reports yet.</p>}
        {!!movers.length&&<><h4>Largest moves among shown stocks</h4><ul className="prompt-list">{movers.map(q=><li key={q.ticker}><Link to={companyPath(q.ticker)}>{instrumentName(q.ticker,q.company)} <em className={q.change_percent!>=0?'positive':'negative'}>{signed(q.change_percent)}</em></Link></li>)}</ul></>}
      </section>
    </div>
    {news.data?.length?<MarketNews title={region==='india'?'India market headlines':region==='us'?'US market headlines':'Market headlines'} articles={news.data}/>:<p role="status">{news.error||news.data?'Dated market headlines are unavailable.':'Loading market headlines…'}</p>}
  </section>
}
