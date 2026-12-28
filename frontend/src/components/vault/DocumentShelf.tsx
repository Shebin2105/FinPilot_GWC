import {useRef,useState} from 'react'
import {Check, ChevronDown, FileText, FolderOpen, RefreshCw, Search, Trash2, UploadCloud} from 'lucide-react'
import type {Workspace} from '../../hooks/useVault'
import {problem,ready,working,type Version} from '../../services/vault'

const states: Record<string,string> = {
  ready:'Ready',partial:'Indexed',failed:'Interrupted',needs_ocr:'Needs OCR',
  queued:'Queued',rejected:'Rejected',cancelled:'Cancelled',validating:'Checking',
  extracting:'Reading',chunking:'Preparing text',indexing:'Indexing',verifying:'Verifying',uploading:'Uploading'
}
const categories=['All','Ready','Processing','Issues'] as const
export const size=(bytes:number)=>bytes>=1048576?(bytes/1048576).toFixed(1)+' MB':Math.max(1,Math.round(bytes/1024))+' KB'
export function statusNote(v:Version){
  if(v.stage==='needs_ocr')return 'Scanned pages need OCR. Upload a text-searchable copy.'
  if(v.stage==='rejected')return 'This file could not be read. Try an unlocked, text-based copy.'
  if(v.stage==='failed')return 'Indexing stopped. Retry or upload a clean version.'
  if(v.warnings.some(w=>/ocr|page_error|unreadable/.test(w)))return 'Some pages were unreadable. Check the source before relying on coverage.'
  if(v.warnings.includes('outside_body_or_tracked_content_excluded'))return 'Some tracked or non-body content was excluded.'
  if(v.warnings.includes('lexical_only'))return 'Keyword search only'
  return ''
}
export function DocumentShelf({w,done}:{w:Workspace;done?:()=>void}){
  const input=useRef<HTMLInputElement>(null)
  const target=useRef<string>()
  const [filter,setFilter]=useState<typeof categories[number]>('All')
  const [search,setSearch]=useState('')
  const [drag,setDrag]=useState(false)
  const [expanded,setExpanded]=useState<string[]>([])
  function choose(doc?:string){
    if(!input.current)return
    target.current=doc
    input.current.multiple=!doc
    input.current.click()
  }
  const matches=(v:Version)=>v.name.toLowerCase().includes(search.trim().toLowerCase())&&
    (filter==='All'||(filter==='Ready'?ready(v.stage):filter==='Processing'?working(v.stage):problem(v.stage)))
  function row(v:Version,prior=false){
    const selected=w.ids.includes(v.id)
    const disabled=!ready(v.stage)||w.pending||(!selected&&w.ids.length>=(w.policy?.selection_limit??0))
    const open=expanded.includes(v.document)
    const note=statusNote(v)
    const canCancel=working(v.stage)&&v.stage!=='uploading'
    return <div key={v.id} className={'rv-file'+(selected?' selected':'')+(prior?' previous':'')}>
      <label>
        <input type="checkbox" checked={selected} disabled={disabled} onChange={()=>w.toggle(v)} aria-label={'Select '+v.name}/>
        <span className="rv-check" aria-hidden>{selected&&<Check size={14}/>}</span>
        <span><strong>{v.name}</strong>
          <small>{v.name.split('.').at(-1)?.toUpperCase()} · {size(v.bytes)} · {v.current?'Current':prior?'Earlier':'New version'}</small>
          <small className={problem(v.stage)?'rv-error':ready(v.stage)?'rv-ready':''}>{states[v.stage]??'Processing'} · {new Date(v.created_at).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'})}</small>
        </span>
      </label>
      {note&&<p>{note}</p>}
      <div className="rv-file-tools">
        {!prior&&<button type="button" aria-expanded={open} aria-label={'Versions of '+v.name} onClick={()=>{
          setExpanded(list=>open?list.filter(d=>d!==v.document):[...list,v.document])
          if(!open)void w.modify(v,'versions')
        }}>Versions <ChevronDown size={13}/></button>}
        {canCancel&&<button aria-label={'Cancel indexing '+v.name} onClick={()=>w.modify(v,'cancel')}>Cancel</button>}
        {['failed','cancelled'].includes(v.stage)&&<button aria-label={'Retry indexing '+v.name} onClick={()=>w.modify(v,'retry')}>Retry</button>}
        {ready(v.stage)&&v.warnings.includes('lexical_only')&&w.policy?.retrieval==='hybrid'&&
          <button onClick={()=>w.modify(v,'reindex')}>Reindex</button>}
        {!prior&&<button className="rv-delete" aria-label={'Delete '+v.name} title="Delete document" onClick={()=>w.modify(v,'delete')}><Trash2 size={14}/></button>}
      </div>
    </div>
  }
  const files=w.all.filter(v=>v.latest&&matches(v))
  return <div className="rv-library">
    <div className="rv-row"><h2><FolderOpen size={18}/> Documents <small>{w.documents.length}</small></h2>
      <button className="rv-icon" aria-label="Refresh documents" onClick={w.refresh}><RefreshCw size={15}/></button>
    </div>
    <input hidden type="file" accept=".pdf,.txt,.docx,.md" ref={input} aria-label="Upload files"
      onChange={event=>{void w.add(Array.from(event.target.files??[]),target.current);event.target.value=''}}/>
    <button className={'rv-drop'+(drag?' dragging':'')} disabled={!!w.upload||!w.policy} onClick={()=>choose()}
      onDragOver={event=>{event.preventDefault();setDrag(true)}}
      onDragLeave={()=>setDrag(false)} onDrop={event=>{event.preventDefault();setDrag(false);void w.add(Array.from(event.dataTransfer.files))}}>
      <UploadCloud size={23}/>
      <strong>{w.upload?'Uploading…':'Add documents'}</strong>
      <small>Drop PDF, DOCX, TXT or MD here</small>
      {w.policy&&<small>Up to {size(w.policy.upload_bytes)} per file</small>}
    </button>
    <label className="rv-search"><Search size={16}/><input type="search" aria-label="Search documents" placeholder="Find a document" value={search} onChange={e=>setSearch(e.target.value)}/></label>
    <div className="rv-filters" role="group" aria-label="Filter documents">{categories.map(c=>
      <button key={c} aria-pressed={filter===c} onClick={()=>setFilter(c)}>{c}</button>)}</div>
    <div className="rv-files">
      {files.map(v=><div key={v.document}>{row(v)}
        {expanded.includes(v.document)&&<div className="rv-versions">
          {w.all.filter(r=>r.document===v.document&&!r.latest).map(r=>row(r,true))}
          <button disabled={!!w.upload} onClick={()=>choose(v.document)}>+ Add version</button>
        </div>}
      </div>)}
      {!files.length&&<div className="rv-quiet"><FileText size={20}/>{w.documents.length?'No documents match your filters.':'Your uploads will appear here.'}</div>}
    </div>
    {done&&<><p role={w.error?'alert':'status'}>{w.error||w.message}</p><button className="rv-primary" onClick={done}>Done · {w.ids.length} selected</button></>}
    {!done&&<p className="rv-storage">Stored in your private Supabase account until deleted.</p>}
  </div>
}
