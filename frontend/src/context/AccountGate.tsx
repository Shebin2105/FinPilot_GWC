import {useEffect,useState,type ReactNode} from 'react'
import {Activity,LockKeyhole} from 'lucide-react'
import {importPrevious,loadSession,privateSession,signOut,type Session} from '../services/account'
import './accounts.css'

export function AccountGate({children}:{children:ReactNode}){
  const [mode,setMode]=useState<Session['mode']|'checking'|'error'>('checking')
  const [lost,setLost]=useState(false)
  useEffect(()=>{
    const abort=new AbortController()
    const clear=()=>window.location.replace('/')
    const fail=()=>setLost(true)
    const channel=typeof BroadcastChannel==='undefined'?null:new BroadcastChannel('finpilot-login')
    if(channel)channel.onmessage=clear
    window.addEventListener('finpilot-expired',clear)
    window.addEventListener('finpilot-save-error',fail)
    loadSession(abort.signal).then(s=>{if(!abort.signal.aborted)setMode(s.mode)})
      .catch(()=>{if(!abort.signal.aborted)setMode('error')})
    return ()=>{
      abort.abort()
      window.removeEventListener('finpilot-expired',clear)
      window.removeEventListener('finpilot-save-error',fail)
      channel?.close()
    }
  },[])
  if(mode==='account'||mode==='local')return <>
    {lost&&<p role="alert" className="notice">A workspace change could not be saved. Copy your changes before reloading.</p>}
    {children}
  </>
  return <main className="account-entry">
    <section className="panel">
      <span className="brand"><span className="brand-mark"><Activity/></span>FinPilot</span>
      <h1>Research, in your own workspace.</h1>
      {mode==='checking'?<p role="status">Checking your session…</p>:mode==='error'?<>
        <p role="alert">FinPilot could not open your workspace. Check the backend connection.</p>
        <button className="button" onClick={()=>location.reload()}>Try again</button>
      </>:<>
        <p>Sign in to access your reports, saved companies and private documents.</p>
        <a className="button primary" href="/api/v1/auth/google">Continue with Google <span aria-hidden>↗</span></a>
        <small><LockKeyhole size={15}/> Restricted to approved accounts</small>
      </>}
    </section>
  </main>
}

export function AccountControls(){
  const user=privateSession()
  const [busy,setBusy]=useState(false)
  const [files,setFiles]=useState<File[]>([])
  const [message,setMessage]=useState('')
  if(!user)return null
  async function migrate(){
    if(!window.confirm('Copy browser reports, preferences, favorites, notes and watchlist, plus selected files, to your private account? Existing cloud entries remain unchanged.'))return
    setBusy(true)
    try{
      const {imported,skipped}=await importPrevious(files)
      window.alert(imported+' entries copied. '+skipped+' invalid or mismatched reports skipped.')
      location.reload()
    }catch{setMessage('Import interrupted. Your originals remain available. Retry to copy remaining entries.')}
    finally{setBusy(false)}
  }
  return <section className="panel account-controls">
    <h3>Google account</h3>
    <button className="button" disabled={busy} onClick={()=>signOut().catch(()=>setMessage('Unable to sign out. Try again.'))}>Sign out</button>
    {user.owner&&<details><summary>Import previous workspace</summary>
      <p>Copy this browser’s original data. Optionally select local report JSON files. Existing cloud entries take precedence.</p>
      <input type="file" multiple accept=".json" aria-label="Previous report files" onChange={e=>setFiles(Array.from(e.target.files??[]))}/>
      <button className="button" disabled={busy} onClick={migrate}>{busy?'Importing…':'Review and import'}</button>
    </details>}
    {message&&<p role="alert">{message}</p>}
  </section>
}
