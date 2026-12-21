import {useState} from 'react'
import {Link} from 'react-router-dom'
import {ArrowUpRight, BookmarkMinus} from 'lucide-react'
import {useWorkspace} from '../context/workspace'
import {useMarketRead} from '../hooks/useMarketRead'
import {api} from '../services/api'
import {CompanySearch} from '../components/home/CompanySearch'
import {companyPath,instrumentName,quoteFreshness,quoteTime,quoteValue} from '../utils/markets'
import {signed} from '../utils/financial'

const overview=(key:string)=>api.overview(key.split(','))
export default function WatchlistPage(){
  const {watch,toggleWatch}=useWorkspace()
  const [page,setPage]=useState(0)
  const current=Math.min(page,Math.max(0,Math.ceil(watch.length/8)-1))
  const tickers=watch.slice(current*8,current*8+8)
  const quotes=useMarketRead(tickers.join(','),overview,0,65000)
  return <><div className="page-head"><h1>Watchlist</h1><p>Follow your saved listings across markets.</p></div>
    <section className="dossier-panel"><h2>Add a company</h2><CompanySearch select={item=>{if(!watch.includes(item.ticker))toggleWatch(item.ticker)}}/></section>
    {!watch.length?<div className="empty"><h2>Your watchlist is empty</h2><Link to="/#market">Explore markets <ArrowUpRight size={15}/></Link></div>:
    <section className="dossier-panel statement"><h2>Saved listings</h2>
      <div className="table-wrap"><table><thead><tr><th scope="col">Listing</th><th scope="col">Price</th><th scope="col">Change</th><th scope="col">Quote time</th><th scope="col">Manage</th></tr></thead>
      <tbody>{tickers.map(ticker=>{const q=quotes.data?.find(item=>item.ticker===ticker)
        return <tr key={ticker}><th scope="row"><Link to={companyPath(ticker)}>{instrumentName(ticker,q?.company)} <ArrowUpRight size={14}/></Link><small>{ticker} {q?.exchange}</small></th>
          <td>{q?quoteValue(q):'—'}</td><td className={q?.change_percent==null?'':q.change_percent>=0?'positive':'negative'}>{signed(q?.change_percent)}</td>
          <td>{q?quoteFreshness(q):quotes.error?'Unavailable':'Loading'} {q?.as_of&&<small>{quoteTime(q)}</small>}</td>
          <td><button className="icon" aria-label={'Remove '+ticker+' from watchlist'} onClick={()=>toggleWatch(ticker)}><BookmarkMinus size={18}/></button></td>
        </tr>})}</tbody></table></div>
      {watch.length>8&&<div className="dossier-actions"><button className="button ghost" disabled={current===0} onClick={()=>setPage(current-1)}>Previous</button><button className="button ghost" disabled={(current+1)*8>=watch.length} onClick={()=>setPage(current+1)}>Next</button></div>}
    </section>}
  </>
}
