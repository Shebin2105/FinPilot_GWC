import {ArrowUpRight, BookOpen, Download, Printer, Star, Trash2} from 'lucide-react'
import {useState} from 'react'
import {Link,useSearchParams} from 'react-router-dom'
import {useWorkspace} from '../context/workspace'
import {Status} from '../components/ui/Status'
import {ReportComparison} from '../components/report/ReportComparison'
import {date} from '../utils/display'
import {reportPath} from '../utils/markets'
import {downloadReport} from '../utils/download'

export default function ReportsPage(){
  const {reports,remove,favorites,toggleFavorite}=useWorkspace()
  const [params,setParams]=useSearchParams()
  const [preview,select]=useState('')
  const status=params.get('status')??''
  const query=params.get('q')??''
  const exchange=params.get('exchange')??''
  const ticker=params.get('ticker')??''
  const start=params.get('from')??''
  const end=params.get('to')??''
  const onlyFavorites=params.has('favorites')
  const tab=(key:string,value:string)=>setParams(previous=>{
    const next=new URLSearchParams(previous)
    if(value)next.set(key,value);else next.delete(key)
    return next
  },{replace:true})
  const options=[...new Set(reports.flatMap(item=>item.report?.brief.exchange?[item.report.brief.exchange]:[]))].sort()
  const companies=[...new Set(reports.map(item=>item.ticker).filter(Boolean))].sort()
  const visible=reports.filter(item=>(!status||(item.report?.status??'legacy')===status)&&(!exchange||item.report?.brief.exchange===exchange)&&
    (!ticker||item.ticker===ticker)&&(!start||item.timestamp?.slice(0,10)>=start)&&(!end||item.timestamp?.slice(0,10)<=end)&&
    (!onlyFavorites||favorites.includes(item.id))&&[item.company,item.ticker,item.query].some(text=>text?.toLowerCase().includes(query.trim().toLowerCase())))
  const selected=visible.find(item=>item.id===preview)
  return <>
    <header className="page-head library-head"><div><h1>Research library</h1><p>{reports.length} saved {reports.length===1?'report':'reports'} in this browser</p></div><Link className="button primary" to="/analysis?new=1">New research <ArrowUpRight size={16}/></Link></header>
    <section className="dossier-panel library-filters" aria-label="Filter research reports">
      <label>Search<input type="search" value={query} onChange={e=>tab('q',e.target.value)} placeholder="Company, ticker or question"/></label>
      <label>Status<select value={status} onChange={e=>tab('status',e.target.value)}><option value="">All statuses</option>{['complete','partial','failed','legacy'].map(item=><option key={item}>{item}</option>)}</select></label>
      <label>Company<select value={ticker} onChange={e=>tab('ticker',e.target.value)}><option value="">All companies</option>{companies.map(item=><option key={item}>{item}</option>)}</select></label>
      <label>Exchange<select value={exchange} onChange={e=>tab('exchange',e.target.value)}><option value="">All exchanges</option>{options.map(item=><option key={item}>{item}</option>)}</select></label>
      <label>From<input type="date" value={start} onChange={e=>tab('from',e.target.value)}/></label><label>Through<input type="date" value={end} onChange={e=>tab('to',e.target.value)}/></label>
      <button type="button" className="button ghost favorite-filter" aria-pressed={onlyFavorites} onClick={()=>tab('favorites',onlyFavorites?'':'1')}><Star size={15}/> Favorites</button>
      <button type="button" className="text-button" disabled={!params.size} onClick={()=>setParams({})}>Clear filters</button>
    </section>
    {visible.length===0?<div className="empty"><BookOpen size={29}/><h2>{reports.length?'No matching reports':'No reports saved yet'}</h2></div>:
    <div className="library-body"><div className="report-list">{visible.map(item=>{
      const report=item.report
      const fav=favorites.includes(item.id)
      const requested=report?.coverage?.requested_areas?.length
      return <article className="dossier-panel library-report" key={item.id}>
        <div className="section-head"><div><h2><Link to={reportPath(item.id)}>{item.company||item.ticker} <ArrowUpRight size={15}/></Link></h2>
          <p>{[item.ticker,report?.brief.exchange,date(item.timestamp)].filter(Boolean).join(' · ')}</p></div><Status status={report?.status??'legacy'}/></div>
        <p>{item.query||report?.summary}</p>
        {requested?<small>{report?.coverage?.covered_areas?.length??0} of {requested} requested areas complete</small>:null}
        <div className="report-actions"><button className="button ghost" aria-expanded={preview===item.id} onClick={()=>select(preview===item.id?'':item.id)}>Preview</button>
          {report&&<Link className="icon" aria-label={'Print '+item.ticker+' report'} title="Print report" to={reportPath(item.id)+'/print'}><Printer size={17}/></Link>}
          <button className="icon" aria-label={'Download '+item.ticker+' report JSON'} title="Download JSON" onClick={()=>downloadReport(report??item,item.ticker)}><Download size={17}/></button>
          <button className="icon favorite" aria-label={(fav?'Remove favorite ':'Favorite ')+item.ticker} aria-pressed={fav} onClick={()=>toggleFavorite(item.id)}><Star size={17} fill={fav?'currentColor':'none'}/></button>
          <button className="icon" aria-label={'Delete '+item.ticker+' report'} onClick={()=>{if(window.confirm('Delete this browser-local report?'))remove(item.id)}}><Trash2 size={17}/></button>
        </div>
      </article>
    })}</div>
    {selected&&<aside className="dossier-panel library-preview" aria-label="Report preview"><h2>{selected.company}</h2><p>{selected.report?.executive_summary[0]?.text??selected.executive_summary??selected.query}</p>
      <Link className="button primary" to={reportPath(selected.id)}>Read full report <ArrowUpRight size={15}/></Link>
      {selected.report&&<ReportComparison report={selected.report} saved={reports}/>}
    </aside>}</div>}
  </>
}
