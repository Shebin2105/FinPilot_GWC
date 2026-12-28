import {useCallback,useEffect,useMemo,useRef,useState} from 'react'
import {storageScope} from '../services/account'
import {describe,ready,vault,versions,VaultError,working} from '../services/vault'
import type {Ask,Depth,DocumentDetail,DocumentRow,History,Policy,Thread,Turn,Version} from '../services/vault'

const cursorKey=()=> 'fp.vault.thread.'+storageScope()
function remember(id?:string) {
  try {
    if(id) sessionStorage.setItem(cursorKey(),id)
    else sessionStorage.removeItem(cursorKey())
  } catch { /* The server's history remains available without session storage. */ }
}
function saved() {
  try { return sessionStorage.getItem(cursorKey()) } catch { return null }
}
export function useVault(){
  const [policy,setPolicy]=useState<Policy>()
  const [documents,setDocuments]=useState<DocumentRow[]>([])
  const [details,setDetails]=useState<Record<string,DocumentDetail>>({})
  const [threads,setThreads]=useState<Thread[]>([])
  const [next,setNext]=useState<number|null>(null)
  const [history,setHistory]=useState<History>()
  const [ids,setIds]=useState<string[]>([])
  const [pending,setPending]=useState(false)
  const [loading,setLoading]=useState(true)
  const [upload,setUpload]=useState('')
  const [message,setMessage]=useState('')
  const [error,setError]=useState('')
  const [retry,setRetry]=useState<{body:Ask; key:string}>()
  const [draft,setDraft]=useState('')
  const [depth,setDepth]=useState<Depth>('standard')
  const [remote,setRemote]=useState(false)
  const [broken,setBroken]=useState(false)
  const generation=useRef(0)
  const collection=useRef(0)
  const threadList=useRef(0)
  const asking=useRef(false)
  const uploading=useRef(false)
  const all=useMemo(()=>versions(documents,details),[documents,details])
  const selected=ids.map(id=>all.find(v=>v.id===id)).filter((v):v is Version=>!!v)
  const last=history?.items.at(-1)
  const active=last?.stage==='running'?last.id:undefined
  const processing=all.some(v=>working(v.stage))

  const clear=useCallback((selection:string[]=[])=>{
    generation.current++
    remember()
    setHistory(undefined)
    setIds(selection)
    setMessage('')
    setError('')
    setRetry(undefined)
    setDraft('')
    setBroken(false)
    setRemote(false)
    setPending(false)
    asking.current=false
  },[])

  const fail=useCallback((e:unknown)=>{
    if(e instanceof VaultError && [401,403,404,409].includes(e.status)){
      if(e.status!==409||e.code==='stale'){
        clear()
        collection.current++
        threadList.current++
        setDocuments([]);setDetails({});setThreads([]);setNext(null)
        if(e.status===403||e.status===401)setPolicy(undefined)
      }
    }
    setError(describe(e))
  },[clear])

  const refreshThreads=useCallback(async (cursor?:number,signal?:AbortSignal)=>{
    const ticket=++threadList.current
    const response=await vault.threads(cursor,signal)
    if(ticket!==threadList.current || signal?.aborted)return
    setThreads(list=>cursor?[...list,...response.items.filter(r=>!list.some(p=>p.id===r.id))]:response.items)
    setNext(response.next)
    return response.items
  },[])

  const library=useCallback(async (signal?:AbortSignal)=>{
    const ticket=++collection.current
    const items:DocumentRow[]=[]
    let after:string|undefined
    do {
      const page=await vault.documents(after,signal)
      if(ticket!==collection.current || signal?.aborted)return
      items.push(...page.documents)
      after=page.next??undefined
    } while(after)
    setDocuments(items)
    const prior=items.filter(row=>row.current_revision!==null && row.current_revision!==row.revision_id)
    const extra:Record<string,DocumentDetail>={}
    for(const row of prior) extra[row.id]=await vault.detail(row.id,signal)
    if(ticket!==collection.current || signal?.aborted)return
    const visible=new Set(items.map(row=>row.id))
    setDetails(old=>({...Object.fromEntries(Object.entries(old).filter(([id])=>visible.has(id))),...extra}))
    return items
  },[])

  const open=useCallback(async (thread:string,rows:DocumentRow[],signal?:AbortSignal)=>{
    clear()
    const ticket=generation.current
    setPending(true)
    try{
      const response=await vault.history(thread,undefined,signal)
      if(signal?.aborted||generation.current!==ticket)return
      // Older versions are fetched only when needed, including after reconnect.
      const missing=new Set(response.revision_ids.filter(id=>!rows.some(r=>r.revision_id===id)))
      const extra:Record<string,DocumentDetail>={}
      for(const doc of new Set([...missing].map(id=>response.documents[id]))){
        if(!doc)throw new VaultError(409,'stale','Selection changed')
        const detail=await vault.detail(doc,signal)
        if(signal?.aborted||generation.current!==ticket)return
        extra[doc]=detail
        for(const version of detail.revisions)missing.delete(version.id)
      }
      if(missing.size)throw new VaultError(409,'stale','Selection changed')
      setDetails(old=>({...old,...extra}))
      setHistory(response);setIds(response.revision_ids);remember(thread)
      setDepth(response.items.at(-1)?.depth??'standard')
    }catch(e){
      if(!signal?.aborted&&ticket===generation.current)fail(e)
    }finally{if(ticket===generation.current)setPending(false)}
  },[clear,fail])

  const init=useCallback(async(signal?:AbortSignal)=>{
    setError('');setLoading(true)
    try {
      const [settings,rows,previous]=await Promise.all([vault.policy(signal),library(signal),refreshThreads(undefined,signal)])
      if(signal?.aborted || !rows)return
      setPolicy(settings)
      const id=saved()??previous?.find(t=>t.stage==='running')?.id
      if(id)await open(id,rows,signal)
    }catch(e){if(!signal?.aborted)fail(e)}
    finally {if(!signal?.aborted)setLoading(false)}
  },[library,refreshThreads,open,fail])
  const invalidate=useCallback(()=>{
    generation.current++;collection.current++;threadList.current++
  },[])
  useEffect(()=>{
    const abort=new AbortController()
    void init(abort.signal)
    return ()=>{abort.abort();invalidate()}
  },[init,invalidate])

  useEffect(()=>{
    if(!processing)return
    const abort=new AbortController()
    const timer=setTimeout(()=>{void library(abort.signal).catch(e=>{if(!abort.signal.aborted)fail(e)})},2200)
    return ()=>{abort.abort();clearTimeout(timer)}
  },[processing,documents,library,fail])

  const update=useCallback((turn:Turn)=>{
    setHistory(h=>h && h.thread===turn.thread?{...h,items:h.items.map(item=>item.id===turn.id?turn:item)}:h)
    if(turn.stage!=='running'){
      setBroken(false)
      void refreshThreads().catch(fail)
    }
  },[refreshThreads,fail])

  useEffect(()=>{
    if(!active || broken)return
    const ticket=generation.current
    const abort=new AbortController()
    let timer:number
    const poll=async()=>{
      try{
        const turn=await vault.turn(active,abort.signal)
        if(ticket!==generation.current || abort.signal.aborted)return
        if(turn.stage==='running')timer=window.setTimeout(poll,2000)
        else update(turn)
      }catch(e){
        if(ticket===generation.current&&!abort.signal.aborted){setBroken(true);fail(e)}
      }
    }
    timer=window.setTimeout(poll,600)
    return ()=>{abort.abort();clearTimeout(timer)}
  },[active,broken,update,fail])

  useEffect(()=>{
    const abort=new AbortController()
    const refresh=async()=>{
      if(document.hidden||!policy||pending)return
      const ticket=generation.current
      try{
        await Promise.all([library(abort.signal),refreshThreads(undefined,abort.signal)])
        if(history && ticket===generation.current)await vault.history(history.thread,undefined,abort.signal)
      }catch(e){if(ticket===generation.current&&!abort.signal.aborted)fail(e)}
    }
    document.addEventListener('visibilitychange',refresh)
    return ()=>{abort.abort();document.removeEventListener('visibilitychange',refresh)}
  },[policy,pending,library,refreshThreads,history,fail])

  async function submit(replay?:{body:Ask;key:string}){
    if(!policy||!selected.length||selected.length!==ids.length||active||pending||asking.current)return
    const body:Ask=replay?.body??{question:draft.trim(),revision_ids:ids,thread_id:history?.thread,depth,
      processing:remote?'sarvam':'local',confirmed_model:remote?policy.model??undefined:undefined}
    if(!body.question)return
    if(body.processing==='sarvam'&&(!policy.writing||!window.confirm(
      'Send this question, resolved context, selected excerpts, footnotes and calculations to Sarvam ('+body.confirmed_model+')? Sensitive text may be included. One model request may incur a charge.')) )return
    const key=replay?.key??crypto.randomUUID()
    const ticket=generation.current
    asking.current=true
    setPending(true);setRetry(undefined);setMessage('');setError('')
    try{
      const accepted=await vault.ask(body,key)
      if(ticket!==generation.current)return
      remember(accepted.thread)
      const page=await vault.history(accepted.thread)
      if(ticket!==generation.current)return
      setHistory(old=>{
        if(!old||old.thread!==accepted.thread)return page
        return {...page,next:old.next,items:[...old.items.filter(t=>!page.items.some(x=>x.id===t.id)),...page.items]}
      })
      setDraft('');setRemote(false);setBroken(false)
      void refreshThreads().catch(fail)
    }catch(e){
      if(ticket===generation.current){
        if(!(e instanceof VaultError)||e.status>=500)setRetry({body,key})
        fail(e)
      }
    }finally{if(ticket===generation.current){asking.current=false;setPending(false)}}
  }

  async function add(files:File[],document?:string){
    if(!policy||uploading.current||!files.length)return
    uploading.current=true;setError('');setMessage('')
    const results:string[]=[]
    try {
      for(const file of files){
        setUpload(file.name)
        if(!/\.(pdf|docx|md|txt)$/i.test(file.name)||!file.size||file.size>policy.upload_bytes){
          results.push(file.name+' · Choose a nonempty PDF, DOCX, MD or TXT file under '+Math.round(policy.upload_bytes/1048576)+' MB.')
          continue
        }
        try{
          const item=await vault.upload(file,crypto.randomUUID(),document)
          results.push(file.name+(item.duplicate?' · Already in your library.':' · Uploaded. Select it once indexed.'))
        }catch(e){
          if(e instanceof VaultError && [401,403].includes(e.status))throw e
          results.push(file.name+' · '+describe(e))
        }
      }
      setMessage(results.join('\n'))
      await library()
    }catch(e){fail(e)}
    finally{uploading.current=false;setUpload('')}
  }

  async function modify(v:Version,action:'delete'|'versions'|'retry'|'cancel'|'reindex'){
    setError('');setMessage('')
    try{
      if(action==='versions'){
        const ticket=collection.current
        const data=await vault.detail(v.document)
        if(ticket!==collection.current)return
        setDetails(old=>({...old,[data.id]:data}));return
      }
      if(action==='delete'){
        if(!window.confirm('Delete '+v.name+', all its versions and conversations using it? This cannot be undone.'))return
        if(selected.some(r=>r.document===v.document))clear()
        const result=await vault.remove(v.document)
        const removed=new Set(all.filter(item=>item.document===v.document).map(item=>item.id))
        setDocuments(rows=>rows.filter(row=>row.id!==v.document))
        setThreads(rows=>rows.filter(thread=>!thread.revision_ids.some(id=>removed.has(id))))
        setDetails(old=>{const copy={...old};delete copy[v.document];return copy})
        setMessage(result.stage==='deleted'?'Document and dependent conversations deleted.':
          'Access removed. Storage cleanup is pending and will retry automatically.')
      }else{
        if(action==='reindex'){
          if(!window.confirm('Rebuilding this version invalidates earlier citation links. Existing conversations for this version will no longer be shown. Continue?'))return
          if(selected.some(r=>r.id===v.id))clear()
        }
        await vault.job(v.job_id,action)
      }
      await Promise.all([library(),refreshThreads()])
    }catch(e){fail(e)}
  }

  async function clearThread(thread:string){
    if(!window.confirm('Delete this conversation? The original documents will stay in your library.'))return
    try{
      await vault.clear(thread)
      if(history?.thread===thread)clear()
      await refreshThreads()
    }catch(e){fail(e)}
  }
  async function earlier(){
    if(!history?.next)return
    const ticket=generation.current
    try{
      const older=await vault.history(history.thread,history.next)
      if(ticket===generation.current)setHistory(h=>h&&h.next===history.next?
        {...h,items:[...older.items,...h.items],next:older.next}:h)
    }catch(e){if(ticket===generation.current)fail(e)}
  }
  const toggle=(v:Version)=>{
    if(!policy||!ready(v.stage))return
    if(!ids.includes(v.id)&&ids.length>=policy.selection_limit)return
    const question=draft
    clear(ids.includes(v.id)?ids.filter(id=>id!==v.id):[...ids,v.id])
    setDraft(question)
  }
  async function cancel(){
    if(!active)return
    try{update(await vault.cancel(active))}
    catch(e){fail(e)}
  }
  return {policy,documents,all,selected,ids,toggle,threads,history,next,pending,loading,active,
    draft,depth,setDepth,remote,setRemote,message,error,broken,upload,add,modify,submit,
    retry,clearThread,earlier,cancel,init,selectThread:(id:string)=>open(id,documents),
    more:()=>refreshThreads(next??undefined).catch(fail),clear,edit:(q:string)=>{setDraft(q);setRetry(undefined)},
    fail,refresh:()=>{setError('');setBroken(false);void Promise.all([library(),refreshThreads()]).catch(fail)},
    newThread:()=>clear(ids)}
}
export type Workspace = ReturnType<typeof useVault>
