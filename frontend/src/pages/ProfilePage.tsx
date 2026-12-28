import {AccountControls} from '../context/AccountGate'
import { useState, type FormEvent } from 'react'
import { Check } from 'lucide-react'
import { useDraft, useWorkspace } from '../context/workspace'
import { Link } from 'react-router-dom'
import type { MarketRegion,Preferences } from '../types'
import './management.css'
import {reportPath} from '../utils/markets'
import {date} from '../utils/display'

export default function ProfilePage() {
  const {preferences,setPreferences,reports,watch,favorites,storageWarning} = useWorkspace()
  const {value:draft,update:setDraft,dirty}=useDraft('preferences',preferences)
  const [saved,setSaved] = useState(false)
  function submit(event: FormEvent) { event.preventDefault(); setPreferences(draft); setSaved(true) }
  return <><div className="page-head profile-title"><h1>Profile & Settings</h1><p>Personalize your research workspace.</p></div>
    <div className="profile-desk"><aside>
      <h2>{preferences.name||'Researcher'}</h2>
      <AccountControls/>
      <Link className="management-row" to="/reports">Saved reports<strong>{reports.length}</strong></Link>
      <Link className="management-row" to="/reports?favorites=1">Favorites<strong>{favorites.length}</strong></Link>
      <Link className="management-row" to="/watchlist">Watchlist<strong>{watch.length}</strong></Link>
      <h3>Recent research</h3>
      {reports.slice(0,4).map(item=><Link className="management-row" key={item.id} to={reportPath(item.id)}>{item.ticker}<small>{date(item.timestamp)}</small></Link>)}
      {!reports.length&&<Link to="/analysis?new=1">Start your first analysis ↗</Link>}
    </aside>
    <form className="panel analysis-form" onSubmit={submit} onChange={() => setSaved(false)}>
      <h2>Research defaults</h2>
      <div className="form-grid"><label>Display name<input maxLength={80} value={draft.name} onChange={e=>setDraft({...draft,name:e.target.value})}/></label>
      <label>Preferred research horizon<select value={draft.horizon} onChange={e=>setDraft({...draft,horizon:e.target.value})}><option value="">Use the question</option>{['3 months','6 months','12 months','3 years'].map(h=><option key={h}>{h}</option>)}</select></label>
      <label>Theme<select value={draft.theme} onChange={e=>setDraft({...draft,theme:e.target.value as Preferences['theme']})}><option value="dark">Dark</option><option value="light">Light</option><option value="contrast">High contrast</option></select></label>
      <label>Default market<select value={draft.market??'global'} onChange={e=>setDraft({...draft,market:e.target.value as MarketRegion})}><option value="global">Global</option><option value="india">India</option><option value="us">United States</option></select></label>
      <label>Report detail<select value={draft.detail} onChange={e=>setDraft({...draft,detail:e.target.value === 'summary'?'summary':'full'})}><option value="full">Full report with charts</option><option value="summary">Text and tables</option></select></label>
      <label>Display currency preference<select value={draft.currency} onChange={e=>setDraft({...draft,currency:e.target.value})}><option value="">Source currency</option>{['USD','INR','EUR','GBP'].map(c=><option key={c}>{c}</option>)}</select></label></div>
      <small>Financial values use their source currency. Your preference is saved locally.</small>
      <label>Investment interests<textarea rows={3} maxLength={600} value={draft.interests} onChange={e=>setDraft({...draft,interests:e.target.value})} placeholder="Industries, themes or company types"/></label>
      <button className="button primary">Save preferences <Check size={16}/></button>{saved&&<p role="status">{storageWarning?'Preferences applied in this tab. Storage unavailable.':'Preferences saved.'}</p>}
      {dirty&&<p role="status">Unsaved changes. Return here in this tab to continue editing.</p>}
      <button type="button" className="text-button" disabled={!dirty} onClick={()=>{
        if(window.confirm('Discard your unsaved preferences?')){setSaved(false);setDraft(preferences)}
      }}>Discard changes</button>
    </form></div></>
}
