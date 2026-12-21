import { useState, type FormEvent } from 'react'
import { Check } from 'lucide-react'
import { useWorkspace } from '../context/workspace'
import { Link } from 'react-router-dom'
import type { MarketRegion,Preferences } from '../types'

export default function ProfilePage() {
  const {preferences,setPreferences,reports,watch,favorites} = useWorkspace()
  const [draft,setDraft] = useState(preferences)
  const [saved,setSaved] = useState(false)
  function submit(event: FormEvent) { event.preventDefault(); setPreferences(draft); setSaved(true) }
  return <><div className="page-head"><h1>Profile & Settings</h1><p>Personalize this browser’s workspace.</p></div>
    <div className="company-stats dossier-panel"><div><small>Saved reports</small><strong>{reports.length}</strong><Link to="/reports">Open library</Link></div><div><small>Favorites</small><strong>{favorites.length}</strong><Link to="/reports?favorites=1">Open favorites</Link></div><div><small>Saved listings</small><strong>{watch.length}</strong><Link to="/watchlist">Manage watchlist</Link></div></div>
    <form className="panel analysis-form" onSubmit={submit} onChange={() => setSaved(false)}>
      <div className="form-grid"><label>Display name<input maxLength={80} value={draft.name} onChange={e=>setDraft({...draft,name:e.target.value})}/></label>
      <label>Preferred research horizon<select value={draft.horizon} onChange={e=>setDraft({...draft,horizon:e.target.value})}><option value="">Use the question</option>{['3 months','6 months','12 months','3 years'].map(h=><option key={h}>{h}</option>)}</select></label>
      <label>Theme<select value={draft.theme} onChange={e=>setDraft({...draft,theme:e.target.value as Preferences['theme']})}><option value="dark">Dark</option><option value="light">Light</option><option value="contrast">High contrast</option></select></label>
      <label>Default market<select value={draft.market??'global'} onChange={e=>setDraft({...draft,market:e.target.value as MarketRegion})}><option value="global">Global</option><option value="india">India</option><option value="us">United States</option></select></label>
      <label>Report detail<select value={draft.detail} onChange={e=>setDraft({...draft,detail:e.target.value === 'summary'?'summary':'full'})}><option value="full">Full report with charts</option><option value="summary">Text and tables</option></select></label>
      <label>Display currency preference<select value={draft.currency} onChange={e=>setDraft({...draft,currency:e.target.value})}><option value="">Source currency</option>{['USD','INR','EUR','GBP'].map(c=><option key={c}>{c}</option>)}</select></label></div>
      <small>Financial values use their source currency. Your preference is saved locally.</small>
      <label>Investment interests<textarea rows={3} maxLength={600} value={draft.interests} onChange={e=>setDraft({...draft,interests:e.target.value})} placeholder="Industries, themes or company types"/></label>
      <button className="button primary">Save preferences <Check size={16}/></button>{saved && <p role="status">Preferences saved.</p>}
    </form></>
}
