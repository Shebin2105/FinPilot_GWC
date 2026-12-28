import { readEntry, writeEntry, signedIn } from '../services/account'
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import type { Preferences, Report, Saved } from '../types'

const reportsKey = 'finpilot_stored_reports'
export function mergeSnapshots(stored: Saved[], snapshots: Saved[], imported: string[]) {
  const known = new Set([...imported, ...stored.map(item => item.id)])
  const additions = snapshots.filter(item => {
    const report = item?.report
    if (!report?.brief || !item.id || item.id !== report.research_id || known.has(item.id)) return false
    known.add(item.id)
    return true
  })
  return additions.length ? [...additions, ...stored] : stored
}

const preferencesKey = 'finpilot_v2_preferences'
export function readLocal<T>(key: string, fallback: T): T {
  return readEntry(key,fallback)
}
export function writeLocal(key: string, data: unknown) {
  return writeEntry(key,data)
}
const initial: Preferences = { name: '', interests: '', horizon: '', currency: '', theme: 'light', detail: 'full' }
type Workspace = { reports: Saved[]; save: (r: Report, query: string) => void; remove: (id: string) => void;
 watch: string[]; toggleWatch: (ticker:string)=>boolean; favorites:string[]; toggleFavorite:(id:string)=>void;
 preferences: Preferences; setPreferences: (p: Preferences) => void; storageWarning: boolean }
const Context = createContext<Workspace | null>(null)
export function WorkspaceProvider({children}: {children: ReactNode}) {
  const [reports, setReports] = useState<Saved[]>(() => {
    const stored = readLocal<Saved[]>(reportsKey, [])
    const library = Array.isArray(stored) ? stored.filter(item => item && typeof item.id === 'string') : []
    return library
  })
  const [preferences, setPrefs] = useState<Preferences>(() => recoverPreferences(readLocal(preferencesKey, initial)))
  const [watch,setWatch]=useState(()=>storedStrings('finpilot_market_watchlist',signedIn()?[]:['AAPL','MSFT','NVDA']))
  const [favorites,setFavorites]=useState(()=>storedStrings('finpilot_report_favorites',[]))
  const [storageWarning, setWarning] = useState(false)
  useEffect(() => { document.documentElement.dataset.theme = preferences.theme }, [preferences.theme])
  const last=useRef({reports,watch,favorites})
  useEffect(()=>{
    if(last.current.reports!==reports&&!writeLocal(reportsKey,reports))setWarning(true)
    if(last.current.watch!==watch&&!writeLocal('finpilot_market_watchlist',watch))setWarning(true)
    if(last.current.favorites!==favorites&&!writeLocal('finpilot_report_favorites',favorites))setWarning(true)
    last.current={reports,watch,favorites}
  },[reports,watch,favorites])
  const save = useCallback((report: Report, query: string) => setReports(previous => [
    { id: report.research_id, timestamp: report.generated_at, ticker: report.brief.ticker, company: report.brief.company, query, report },
    ...previous.filter(item => item.id !== report.research_id),
  ]), [])
  return <Context.Provider value={{ reports, save, storageWarning, preferences, watch, favorites,
    toggleWatch:ticker=>{
      if(watch.includes(ticker)&&!window.confirm('Remove '+ticker+' from your watchlist?'))return false
      setWatch(list=>toggle(list,ticker))
      return true
    }, toggleFavorite:id=>setFavorites(list=>toggle(list,id)),
    remove: id => {
      clearDraft('finpilot_note_'+id)
      if(readLocal('finpilot_active_job','')===id&&!writeLocal('finpilot_active_job',''))setWarning(true)
      if(!writeLocal('finpilot_note_'+id,null))setWarning(true)
      setReports(list => list.filter(item => item.id !== id));setFavorites(list=>list.filter(item=>item!==id))},
    setPreferences: next => { setPrefs(next); if (!writeLocal(preferencesKey, next)) setWarning(true) } }}>{children}</Context.Provider>
}
const toggle=(items:string[],value:string)=>items.includes(value)?items.filter(item=>item!==value):[...items,value]
function storedStrings(key:string,fallback:string[]) {
  const value=readLocal<unknown>(key,fallback)
  return Array.isArray(value)?[...new Set(value.filter((item):item is string=>typeof item==='string'))]:fallback
}
export function useWorkspace() { const context = useContext(Context); if (!context) throw new Error('Missing workspace'); return context }


function recoverPreferences(value:unknown):Preferences{
  if(!value||typeof value!=='object')return initial
  const settings=value as Partial<Preferences>
  const valid=(field:unknown,options:string[])=>typeof field==='string'&&options.includes(field)
  return {
    name:typeof settings.name==='string'?settings.name.slice(0,80):'',
    interests:typeof settings.interests==='string'?settings.interests.slice(0,600):'',
    market:valid(settings.market,['india','us','global'])?settings.market:'global',
    currency:valid(settings.currency,['INR','GBP','EUR','USD'])?settings.currency!:'',
    horizon:valid(settings.horizon,['3 months','6 months','12 months','3 years'])?settings.horizon!:'',
    detail:settings.detail==='summary'?'summary':'full',
    theme:settings.theme==='dark'||settings.theme==='contrast'?settings.theme:'light',
  }
}

const drafts=new Map<string,string>()
function clearDraft(key:string){
  drafts.delete(key)
  if(signedIn())return
  try{sessionStorage.removeItem('draft:'+key)}catch{/* Storage is optional. */}
}

export function useDraft<T extends Preferences|string>(key:string,base:T){
  const original=JSON.stringify(base)
  const [value,update]=useState<T>(()=>{
    try{
      const raw=drafts.get(key)??(signedIn()?null:sessionStorage.getItem('draft:'+key))
      if(raw){
        const data=JSON.parse(raw)
        if(data.base===original){
          if(typeof base==='string')return (typeof data.value==='string'?data.value:base) as T
          return recoverPreferences(data.value) as T
        }
      }
    }catch{/* Ignore corrupt or disabled session storage. */}
    return base
  })
  const dirty=JSON.stringify(value)!==original
  useEffect(()=>{
    if(!dirty){clearDraft(key);return}
    const data=JSON.stringify({base:original,value})
    drafts.set(key,data)
    if(!signedIn())try{sessionStorage.setItem('draft:'+key,data)}catch{/* Retain in memory on internal navigation. */}
    const protect=(event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue=true}
    window.addEventListener('beforeunload',protect)
    return ()=>window.removeEventListener('beforeunload',protect)
  },[key,original,dirty,value])
  return {value,update,dirty}
}
