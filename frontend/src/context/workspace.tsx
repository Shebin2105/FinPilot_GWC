import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import type { Preferences, Report, Saved } from '../types'

const reportsKey = 'finpilot_stored_reports'
const preferencesKey = 'finpilot_v2_preferences'
export function readLocal<T>(key: string, fallback: T): T {
  try { return JSON.parse(localStorage.getItem(key) ?? 'null') ?? fallback } catch { return fallback }
}
export function writeLocal(key: string, data: unknown) {
  try { localStorage.setItem(key, JSON.stringify(data)); return true } catch { return false }
}
const initial: Preferences = { name: '', interests: '', horizon: '', currency: '', theme: 'dark', detail: 'full' }
type Workspace = { reports: Saved[]; save: (r: Report, query: string) => void; remove: (id: string) => void;
 watch: string[]; toggleWatch: (ticker:string)=>void; favorites:string[]; toggleFavorite:(id:string)=>void;
 preferences: Preferences; setPreferences: (p: Preferences) => void; storageWarning: boolean }
const Context = createContext<Workspace | null>(null)
export function WorkspaceProvider({children}: {children: ReactNode}) {
  const [reports, setReports] = useState<Saved[]>(() => {
    const stored = readLocal<Saved[]>(reportsKey, [])
    return Array.isArray(stored) ? stored.filter(item => item && typeof item.id === 'string') : []
  })
  const [preferences, setPrefs] = useState<Preferences>(() => ({ ...initial, ...readLocal(preferencesKey, initial) }))
  const [watch,setWatch]=useState(()=>storedStrings('finpilot_market_watchlist',['AAPL','MSFT','NVDA']))
  const [favorites,setFavorites]=useState(()=>storedStrings('finpilot_report_favorites',[]))
  const [storageWarning, setWarning] = useState(false)
  useEffect(() => { document.documentElement.dataset.theme = preferences.theme }, [preferences.theme])
  useEffect(() => { if (!writeLocal(reportsKey, reports)) setWarning(true) }, [reports])
  useEffect(() => { if (!writeLocal('finpilot_market_watchlist', watch)) setWarning(true) }, [watch])
  useEffect(() => { if (!writeLocal('finpilot_report_favorites', favorites)) setWarning(true) }, [favorites])
  const save = useCallback((report: Report, query: string) => setReports(previous => [
    { id: report.research_id, timestamp: report.generated_at, ticker: report.brief.ticker, company: report.brief.company, query, report },
    ...previous.filter(item => item.id !== report.research_id),
  ]), [])
  return <Context.Provider value={{ reports, save, storageWarning, preferences, watch, favorites,
    toggleWatch:ticker=>setWatch(list=>toggle(list,ticker)), toggleFavorite:id=>setFavorites(list=>toggle(list,id)),
    remove: id => {setReports(list => list.filter(item => item.id !== id));setFavorites(list=>list.filter(item=>item!==id))},
    setPreferences: next => { setPrefs(next); if (!writeLocal(preferencesKey, next)) setWarning(true) } }}>{children}</Context.Provider>
}
const toggle=(items:string[],value:string)=>items.includes(value)?items.filter(item=>item!==value):[...items,value]
function storedStrings(key:string,fallback:string[]) {
  const value=readLocal<unknown>(key,fallback)
  return Array.isArray(value)?[...new Set(value.filter((item):item is string=>typeof item==='string'))]:fallback
}
export function useWorkspace() { const context = useContext(Context); if (!context) throw new Error('Missing workspace'); return context }
