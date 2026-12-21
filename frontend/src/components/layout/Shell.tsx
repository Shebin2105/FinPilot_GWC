import { Activity, BookOpen, Bookmark, ChevronLeft, ChevronRight, CircleUserRound, House, LibraryBig, Menu, Plus, X } from 'lucide-react'
import { Component, useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { api } from '../../services/api'
import { useWorkspace } from '../../context/workspace'

const links = [['/', 'Home', House], ['/analysis', 'New Analysis', Plus], ['/reports', 'Research Reports', BookOpen],
  ['/watchlist','Watchlist',Bookmark], ['/vault', 'Research Vault', LibraryBig], ['/settings', 'Profile & Settings', CircleUserRound]] as const

class PageBoundary extends Component<{children:ReactNode},{failed:boolean}> {
  state={failed:false}
  static getDerivedStateFromError(){return {failed:true}}
  render(){return this.state.failed?<section className="dossier-panel" role="alert"><h1>This page could not be displayed</h1><Link to="/">Return home</Link> · <button className="text-button" onClick={()=>this.setState({failed:false})}>Retry page</button></section>:this.props.children}
}

export function Shell() {
  const [health, setHealth] = useState<'checking' | 'online' | 'offline'>('checking')
  const [collapsed, setCollapsed] = useState(false)
  const [mobile, setMobile] = useState(false)
  const { preferences, storageWarning } = useWorkspace()
  const location = useLocation()
  const active = links.find(([to]) => to === '/' ? location.pathname === to : location.pathname.startsWith(to))
  useEffect(()=>{
    if(!location.hash)return
    const target=document.getElementById(location.hash.slice(1))
    if(target) target.scrollIntoView()
    else if(location.hash==='#market') {
      const observer=new MutationObserver(()=>{
        const market=document.getElementById('market')
        if(market){market.scrollIntoView();observer.disconnect()}
      })
      observer.observe(document.getElementById('main')!,{childList:true,subtree:true})
      return ()=>observer.disconnect()
    }
  },[location.pathname,location.hash])
  useEffect(() => {
    const controller = new AbortController()
    async function check() {
      try { const data = await api.health(controller.signal); if (!controller.signal.aborted) setHealth(data.status === 'ok' ? 'online' : 'offline') }
      catch { if (!controller.signal.aborted) setHealth('offline') }
    }
    void check()
    const timer = window.setInterval(check, 25000)
    return () => { controller.abort(); clearInterval(timer) }
  }, [])
  return <div className={'shell' + (collapsed ? ' collapsed' : '')}>
    <a className="skip" href="#main">Skip to content</a>
    <aside className={'sidebar' + (mobile ? ' opened' : '')} id="navigation">
      <Link to="/" className="brand" onClick={() => setMobile(false)}><span className="brand-mark"><Activity size={21}/></span><span>Fin<span>Pilot</span></span></Link>
      <nav aria-label="Main navigation">{links.map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === '/'} title={label} aria-label={label} onClick={() => setMobile(false)}><Icon size={18}/><span>{label}</span></NavLink>)}</nav>
      <div className="sidebar-bottom"><Link to="/settings" className="profile" onClick={() => setMobile(false)}><span className="avatar">{(preferences.name.trim()[0] ?? 'R').toUpperCase()}</span><span>{preferences.name || 'Researcher'}<small>Local preferences</small></span></Link>
      <button className="icon sidebar-toggle" onClick={() => setCollapsed(v => !v)} aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'}>{collapsed ? <ChevronRight size={18}/> : <ChevronLeft size={18}/>}</button></div>
    </aside>
    {mobile && <button className="scrim" aria-label="Close menu" onClick={() => setMobile(false)}/>}
    <div className="workspace" onKeyDown={event=>{if(event.key==='Escape')setMobile(false)}}>
      <header className="topbar"><div><button className="icon mobile-menu" aria-label={mobile ? 'Close menu' : 'Open menu'} aria-controls="navigation" aria-expanded={mobile} onClick={() => setMobile(v => !v)}>{mobile ? <X/> : <Menu/>}</button><span className="crumb">Workspace <ChevronRight size={13}/> <strong>{active?.[1] ?? (location.pathname.startsWith('/markets/')?'Company intelligence':'FinPilot')}</strong></span></div>
      <span className={'connection ' + health}><i/>{health === 'online' ? 'Backend connected' : health === 'offline' ? 'Backend unavailable' : 'Checking backend'}</span></header>
      <main id="main" tabIndex={-1} className="page" key={location.pathname}>{storageWarning && <p className="notice">Browser storage is unavailable. Changes are kept for this tab only.</p>}<PageBoundary><Outlet /></PageBoundary></main>
      <footer>FinPilot supports research and education. It does not provide investment advice.</footer>
    </div>
  </div>
}
