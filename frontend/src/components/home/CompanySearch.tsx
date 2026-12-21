import {Search} from 'lucide-react'
import {useState} from 'react'
import {Link} from 'react-router-dom'
import {useMarketRead} from '../../hooks/useMarketRead'
import {api} from '../../services/api'
import type {MarketRegion, SearchMatch} from '../../types'
import {companyPath} from '../../utils/markets'
const read=(key:string)=>{const [region,q]=JSON.parse(key) as [MarketRegion,string];return api.search(q,region)}
export function CompanySearch({region='global',select}:{region?:MarketRegion;select?:(choice:SearchMatch)=>void}){
  const [query,setQuery]=useState('')
  const result=useMarketRead(query.trim().length>=2?JSON.stringify([region,query.trim()]):'',read,320)
  return <div className="market-search">
    <label><Search size={16}/><input type="search" aria-label="Find a company by name or ticker" maxLength={100} placeholder="Company name or exchange ticker" value={query} onChange={e=>setQuery(e.target.value)}/></label>
    {result.error?<p role="status">Search is temporarily unavailable.</p>:result.key&&!result.data?<p role="status">Searching listings…</p>:result.data?.length===0?<p role="status">No matching listings.</p>:null}
    {!!result.data?.length&&<ul className="matches">{result.data.map(item=>{
      const label=<><strong>{item.ticker}</strong> {item.company} <small>{item.exchange}</small></>
      return <li key={item.ticker}>{select?<button type="button" onClick={()=>{select(item);setQuery('')}}>{label}</button>:<Link to={companyPath(item.ticker)}>{label}</Link>}</li>
    })}</ul>}
  </div>
}
