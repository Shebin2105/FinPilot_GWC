import {useState} from 'react'
import {Link} from 'react-router-dom'
import {ArrowUpRight, BookmarkMinus} from 'lucide-react'
import {readLocal,useWorkspace,writeLocal} from '../context/workspace'
import {useMarketRead} from '../hooks/useMarketRead'
import {api} from '../services/api'
import {CompanySearch} from '../components/home/CompanySearch'
import {companyPath,instrumentName,quoteFreshness,quoteTime,quoteValue} from '../utils/markets'
import {signed} from '../utils/financial'
import './management.css'

const overview=(key:string)=>api.overview(key.split(','))
export default function WatchlistPage(){
  const {watch,toggleWatch,reports}=useWorkspace()
  const [filter,setFilter]=useState('')
  const [message,setMessage]=useState('')
  const [page,setPage]=useState(0)
  const [order,setOrder]=useState(()=>{
    const stored=readLocal<string>('finpilot_watch_order','saved')
    return ['saved','recent','ticker','market'].includes(stored)?stored:'saved'
  })
  function sorted(items:string[]){
    const market=(ticker:string)=>ticker.endsWith('.NS')?'NSE':ticker.endsWith('.BO')?'BSE':'Other'
    if(order==='ticker')return items.sort()
    if(order==='recent')return items.reverse()
    if(order==='market')return items.sort((a,b)=>market(a).localeCompare(market(b))||a.localeCompare(b))
    return items
  }
  const visible=sorted(watch.filter(t=>t.includes(filter.trim().toUpperCase())))
  const current=Math.min(page,Math.max(0,Math.ceil(visible.length/8)-1))
  const tickers=visible.slice(current*8,current*8+8)
  const quotes=useMarketRead(tickers.join(','),overview,0,65000)
  const moves=(quotes.data??[]).flatMap(q=>q.change_percent==null?[]:[q.change_percent])
  const up=moves.filter(n=>n>0).length
  const down=moves.filter(n=>n<0).length
  return <><div className="watch-head"><div><h1>Watchlist</h1><p>{watch.length} listings saved in this browser</p></div>
    <section><h3>Add a company</h3><CompanySearch select={item=>{
      const exists=watch.includes(item.ticker)
      if(!exists)toggleWatch(item.ticker)
      setFilter('')
      const next=exists?[...watch]:[...watch,item.ticker]
      setPage(Math.floor(sorted(next).indexOf(item.ticker)/8))
      setMessage(item.ticker+(exists?' is already saved.':' added.'))
    }}/><small role="status">{message}</small></section></div>
    {quotes.error&&<p role="alert">{quotes.error}</p>}
    {!watch.length?<div className="empty"><h2>Your watchlist is empty</h2><Link to="/markets">Explore markets <ArrowUpRight size={15}/></Link></div>:
    <section className="statement watch-table"><div className="watch-head">
      <div><h2>Session moves</h2><small>Current page · versus each listing’s prior session</small>
      <div className="direction-strip"><span className="positive">↑ {up} up</span><span>{moves.length-up-down} flat</span><span className="negative">↓ {down} down</span><span>{tickers.length-moves.length} pending or unavailable</span></div>
      <div className="direction-bar" aria-hidden="true"><i style={{flex:up}}/><i style={{flex:moves.length-up-down}}/><i style={{flex:down}}/></div></div>
      <label>Sort listings<select value={order} onChange={event=>{
        setOrder(event.target.value);writeLocal('finpilot_watch_order',event.target.value);setPage(0)
      }}>
        <option value="saved">First saved</option><option value="recent">Last saved</option>
        <option value="ticker">Ticker A–Z</option><option value="market">Exchange suffix</option>
      </select></label>
      <label>Filter by ticker<input value={filter} onChange={event=>{setFilter(event.target.value);setPage(0)}}/></label></div>
      {!visible.length&&<p>No saved tickers match.</p>}
      <div className="table-wrap"><table><thead><tr><th scope="col">Listing</th><th scope="col">Price</th><th scope="col">Change</th><th scope="col">Quote time</th><th scope="col">Manage</th></tr></thead>
      <tbody>{tickers.map(ticker=>{const q=quotes.data?.find(item=>item.ticker===ticker)
        return <tr key={ticker}><th scope="row"><Link to={companyPath(ticker)}>{instrumentName(ticker,q?.company)} <ArrowUpRight size={14}/></Link><small>{ticker} {q?.exchange}</small></th>
          <td>{q&&(q.currency||ticker.startsWith('^'))?quoteValue(q):'—'}</td><td className={q?.change_percent==null?'':q.change_percent>=0?'positive':'negative'}>{signed(q?.change_percent)}</td>
          <td>{q?quoteFreshness(q):quotes.error||quotes.data?'Unavailable':'Loading'} {q?.as_of&&<small>{quoteTime(q)}</small>}</td>
          <td><div className="watch-actions">
            {reports.some(item=>item.ticker===ticker)&&<Link to={'/reports?ticker='+encodeURIComponent(ticker)}>Reports</Link>}
            {!ticker.startsWith('^')&&<Link to={'/analysis?'+new URLSearchParams({t:ticker,q:'Research '+ticker})}>Research ↗</Link>}
            <button className="icon" aria-label={'Remove '+ticker+' from watchlist'} onClick={()=>{if(toggleWatch(ticker))setMessage(ticker+' removed.')}}><BookmarkMinus size={18}/></button></div></td>
        </tr>})}</tbody></table></div>
      {visible.length>8&&<div className="dossier-actions"><button className="button ghost" disabled={current===0} onClick={()=>setPage(current-1)}>Previous</button><button className="button ghost" disabled={(current+1)*8>=visible.length} onClick={()=>setPage(current+1)}>Next</button></div>}
    </section>}
  </>
}
