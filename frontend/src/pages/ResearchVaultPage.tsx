import {useCallback,useEffect,useRef,useState,type ReactNode} from 'react'
import {ArrowUp,ArrowUpRight,BookOpenText,ChevronRight,Files,History,LockKeyhole,Plus,ShieldCheck,Trash2,X} from 'lucide-react'
import {Link} from 'react-router-dom'
import {privateSession} from '../services/account'
import {starterQuestions,type Depth,type Turn} from '../services/vault'
import {useVault,type Workspace} from '../hooks/useVault'
import {DocumentShelf} from '../components/vault/DocumentShelf'
import {SourceReader,VaultAnswer} from '../components/vault/VaultAnswer'
import '../components/vault/vault.css'

function Folios(){
  return <svg className="rv-illustration" viewBox="0 0 196 123" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden>
    <ellipse cx="98" cy="106" rx="85" ry="9" fill="var(--accent)" opacity=".08" stroke="none"/>
    <g transform="rotate(-12 82 65)" fill="var(--sidebar)">
      <rect x="39" y="20" width="72" height="83" rx="6"/>
      <path d="M50 36h47M50 43h31M50 50h36" opacity=".45"/>
    </g>
    <g transform="rotate(10 122 56)" fill="var(--surface)">
      <rect x="82" y="11" width="70" height="89" rx="6"/>
      <path d="M94 24h31M94 31h46M94 38h40M94 45h45M94 52h25" opacity=".6"/>
    </g>
    <rect x="59" y="26" width="75" height="82" rx="6" fill="var(--surface)"/>
    <path d="M71 40h27M71 47h49M71 94h50" strokeLinecap="round"/>
    <path d="M74 88V77m12 11V70m12 18V73m12 15V65m12 23V59" opacity=".32" strokeWidth="6"/>
    <circle cx="120" cy="77" r="20" fill="var(--surface)" strokeWidth="2.5"/>
    <path d="m108 82 7-7 7 4 11-11m2 24 17 16" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/>
    <path d="M26 38h10m-5-5v10m130 12h13m-6.5-6.5v13M54 9h6m-3-3v6" opacity=".8"/>
  </svg>
}

function Sheet({title,close,children}:{title:string;close:()=>void;children:ReactNode}){
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    const previous=document.activeElement
    const dialog=ref.current!
    dialog.showModal()
    return ()=>{
      dialog.close()
      if(previous instanceof HTMLElement && previous.isConnected)previous.focus({preventScroll:true})
    }
  },[])
  return <dialog className="rv-sheet" ref={ref} aria-label={title} onCancel={e=>{e.preventDefault();close()}}
    onClick={e=>{if(e.target===e.currentTarget)close()}}>
    <div><div className="rv-row rv-sheet-title"><h2>{title}</h2>
      <button className="rv-icon" aria-label="Close panel" onClick={close}><X size={18}/></button></div>
      {children}
    </div>
  </dialog>
}

function HistoryList({w,close}:{w:Workspace;close:()=>void}){
  return <div className="rv-history">
    {w.threads.length===0&&<p>Your conversations will appear here once you ask a question.</p>}
    {w.threads.map(t=><div key={t.id} className="rv-row">
      <button onClick={()=>{close();void w.selectThread(t.id)}}>
        <small>{new Date(t.created_at).toLocaleDateString()} · {t.revision_ids.length} selected {t.stage==='running'?' · Reading…':''}</small>
        <strong>{t.title}</strong>
      </button>
      <button className="rv-icon rv-delete" aria-label={'Delete conversation '+t.title} onClick={()=>w.clearThread(t.id)}><Trash2 size={16}/></button>
    </div>)}
    {w.next&&<button onClick={w.more}>Earlier conversations</button>}
    {w.error&&<p role="alert">{w.error}</p>}
  </div>
}

function Welcome({w,choose,edit}:{w:Workspace;choose:()=>void;edit:(text:string)=>void}){
  const prompts=starterQuestions(w.selected)
  return <div className="rv-welcome">
    <Folios/>
    <h2>{prompts.length?'What would you like to know?':'Start with a document'}</h2>
    <p>{prompts.length?'Ask a question in your own words or start with a suggestion.':
      'Explore a filing, an earnings transcript or your own notes. Check each finding against the original passage.'}</p>
    {prompts.length?<div className="rv-prompts">{prompts.map(p=><button key={p} onClick={()=>edit(p)}>{p}<ArrowUpRight size={16}/></button>)}</div>:
      <button className="rv-choose" onClick={choose}>{w.documents.length?'Choose documents':'Add your first document'} <ChevronRight size={16}/></button>}
  </div>
}

type Panel = {kind:'documents'} | {kind:'history'} | {kind:'source';turn:Turn;ref:string}

function Reader(){
  const w=useVault()
  const [panel,setPanel]=useState<Panel>()
  const input=useRef<HTMLTextAreaElement>(null)
  const scroll=useRef<HTMLDivElement>(null)
  const shelf=useRef<HTMLElement>(null)
  const lastId=w.history?.items.at(-1)?.id
  const close=()=>setPanel(undefined)
  const forget=w.fail
  const denied=useCallback((error:unknown)=>{
    setPanel(undefined)
    forget(error)
  },[forget])
  useEffect(()=>{
    if(!lastId||w.loading)return
    const view=scroll.current
    const last=view?.querySelector<HTMLElement>('.rv-turn:last-of-type')
    if(!view||!last)return
    let width=view.clientWidth
    const align=()=>{view.scrollTop=last.offsetTop-10}
    align()
    let top=view.scrollTop
    // Reflow can move the previous answer over a newly opened question. Once the
    // reader scrolls away, leave their reading position under browser control.
    const resize=new ResizeObserver(()=>{
      if(width===view.clientWidth)return
      width=view.clientWidth
      align()
      top=view.scrollTop
    })
    const release=()=>{
      if(width===view.clientWidth&&Math.abs(view.scrollTop-top)>2)resize.disconnect()
    }
    resize.observe(view)
    view.addEventListener('scroll',release)
    return ()=>{resize.disconnect();view.removeEventListener('scroll',release)}
  },[lastId,w.loading,w.active])
  useEffect(()=>{
    if(!w.policy||(panel?.kind==='source'&&!w.history?.items.some(t=>t.id===panel.turn.id)))setPanel(undefined)
  },[w.history,w.policy,panel])
  const edit=(text:string)=>{w.edit(text);input.current?.focus()}
  const inspect=(turn:Turn,ref:string)=>setPanel({kind:'source',turn,ref})
  const choose=()=>{
    if(!shelf.current?.offsetWidth){setPanel({kind:'documents'});return}
    if(!w.documents.length)shelf.current.querySelector<HTMLButtonElement>('.rv-drop')?.click()
    else (shelf.current.querySelector<HTMLInputElement>('input[type=checkbox]:enabled')??shelf.current.querySelector<HTMLInputElement>('input[type=search]'))?.focus()
  }
  const canAsk=!!w.ids.length && w.selected.length===w.ids.length && !w.pending&&!w.active&&!!w.policy
  return <div className="rv">
    <header className="rv-mast">
      <div><h1>Research <em>Vault</em></h1><span><LockKeyhole size={13}/> Private workspace</span></div>
      <div>
        <button className="rv-neutral" disabled={!w.policy||w.pending} onClick={()=>setPanel({kind:'history'})}><History size={16}/> History</button>
        <button className="rv-primary" disabled={!w.policy||w.pending} onClick={()=>{w.newThread();input.current?.focus()}}><Plus size={17}/> New chat</button>
      </div>
    </header>
    {w.loading?<p role="status" className="rv-loading">Opening your private library…</p>:!w.policy?
      <div className="rv-quiet"><p role="alert">{w.error||'Vault settings could not be loaded.'}</p><button onClick={()=>w.init()}>Retry connection</button></div>:
    <div className="rv-desk">
      <aside className="rv-shelf" aria-label="Document library" ref={shelf}><DocumentShelf w={w}/></aside>
      <section className="rv-reader" aria-label="Document analysis">
        <div className="rv-scope">
          <button className="rv-mobile-library" onClick={()=>setPanel({kind:'documents'})}><Files size={17}/> Documents</button>
          <strong>{w.ids.length} / {w.policy.selection_limit} selected</strong>
          <div>{w.selected.map(v=><button key={v.id} title={v.name} aria-label={'Remove '+v.name+' from selection'}
            disabled={w.pending} onClick={()=>w.toggle(v)}><span>{v.name}{v.current?'':' · '+v.id.slice(0,6)}</span><X size={12}/></button>)}</div>
          <small title="Search available for indexed documents">{w.policy.retrieval==='hybrid'?'Hybrid search':'Keyword search'}</small>
        </div>
        <div className="rv-reading" ref={scroll} tabIndex={0} role="region" aria-label="Conversation">
          {w.history?.next&&<button onClick={async()=>{
            const prev=scroll.current?.scrollHeight??0
            await w.earlier()
            requestAnimationFrame(()=>{if(scroll.current)scroll.current.scrollTop+=scroll.current.scrollHeight-prev})
          }}>Load earlier questions</button>}
          {!w.history&&!w.pending&&<Welcome w={w} choose={choose} edit={edit}/>}
          {w.history?.items.map(turn=><VaultAnswer key={turn.id} turn={turn} inspect={inspect} edit={edit} cancel={w.cancel}/>)}
          <span className="rv-sr" role="status">{lastId&&!w.active?'Conversation updated.':''}</span>
        </div>
        <div className="rv-bottom">
          {(w.message||w.upload||w.pending)&&<p className="rv-message" role="status">{w.pending?'Opening conversation…':w.upload?'Uploading '+w.upload:w.message}</p>}
          {w.error&&<div className="rv-message rv-error" role="alert">
            {w.error}
            {w.retry?<button onClick={()=>w.submit(w.retry)}>Recover request</button>:
              <button onClick={w.refresh}>{w.broken?'Reconnect':'Refresh'}</button>}
          </div>}
          <form className="rv-compose" onSubmit={e=>{e.preventDefault();void w.submit(w.retry)}}>
            <textarea ref={input} aria-label="Ask about your documents" rows={2} value={w.draft} maxLength={1200}
              placeholder={w.ids.length?'Ask about these documents…':'Select documents first…'}
              disabled={w.pending} onChange={e=>w.edit(e.target.value)} onKeyDown={e=>{
                if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){
                  e.preventDefault()
                  if(canAsk)void w.submit(w.retry)
                }
              }}/>
            <div className="rv-options">
              <select aria-label="Answer depth" value={w.depth} disabled={w.pending||!!w.retry} onChange={e=>w.setDepth(e.target.value as Depth)}>
                <option value="quick">Quick</option><option value="standard">Standard</option><option value="deep">Deep</option>
              </select>
              {w.policy.writing?<select aria-label="Processing choice" value={w.remote?'remote':'local'} disabled={w.pending||!!w.retry}
                onChange={e=>w.setRemote(e.target.value==='remote')}><option value="local">Local</option><option value="remote">Sarvam DeepSeek</option></select>:
                <span><ShieldCheck size={15}/> Local</span>}
              <button className="rv-send" disabled={!canAsk||!w.draft.trim()} aria-label="Ask question"><ArrowUp size={18}/></button>
            </div>
          </form>
          <small>{w.remote?'Confirm sharing with Sarvam before each request.':w.policy.writer_reason==='uncertain'?'External analysis paused while a charge is unresolved.':
            'Local analysis · No excerpts sent to an external model.'}</small>
        </div>
      </section>
    </div>}
    {panel&&<Sheet close={close} title={panel.kind==='documents'?'Your library':panel.kind==='history'?'Conversations':'Source evidence'}>
      {panel.kind==='documents'?<DocumentShelf w={w} done={close}/>:panel.kind==='history'?<HistoryList w={w} close={close}/>:
        <SourceReader turn={panel.turn} initial={panel.ref} denied={denied}/>}
    </Sheet>}
  </div>
}

export default function ResearchVaultPage(){
  const account=privateSession()
  if(account?.vault)return <Reader/>
  return <section className="rv rv-locked">
    <Folios/>
    <h1>Research <em>Vault</em></h1>
    <h2><LockKeyhole size={18}/> Private document analysis</h2>
    <p>{account?'The Vault is disabled on this server.':'This workspace is running in local stock research mode. Document uploads require a signed-in account.'}</p>
    <p>Enable authenticated Vault access on the backend to analyze filings, compare financial results and trace answers to their sources.</p>
    <Link className="rv-neutral" to="/reports"><BookOpenText size={16}/> Open saved reports</Link>
  </section>
}
