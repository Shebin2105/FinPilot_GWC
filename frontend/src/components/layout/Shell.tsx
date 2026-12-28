import { Activity, ChartCandlestick, BookOpen, Bookmark, CircleUserRound, House, LibraryBig, Menu, Plus, X } from 'lucide-react'
import { Component, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { api } from '../../services/api'
import { useWorkspace } from '../../context/workspace'

const links = [
  ['/', 'Home', House], ['/markets', 'Markets', ChartCandlestick], ['/reports', 'Reports', BookOpen],
  ['/watchlist', 'Watchlist', Bookmark], ['/vault', 'Research Vault', LibraryBig],
] as const

function Navigation({close}:{close?:()=>void}){
  return <nav aria-label="Main navigation" className="site-links">
    {links.map(([to,label,Icon])=><NavLink key={to} to={to} end={to==='/'} onClick={close}>
      <Icon size={17} aria-hidden/>{label}
    </NavLink>)}
  </nav>
}

class PageBoundary extends Component<{children:ReactNode},{failed:boolean}> {
  state={failed:false}
  static getDerivedStateFromError(){return {failed:true}}
  render(){return this.state.failed?<section className="dossier-panel" role="alert"><h1>This page could not be displayed</h1><Link to="/">Return home</Link> · <button className="text-button" onClick={()=>this.setState({failed:false})}>Retry page</button></section>:this.props.children}
}

export function Shell() {
  const [health, setHealth] = useState<'checking' | 'online' | 'offline'>('checking')
  const menu=useRef<HTMLDialogElement>(null)
  const [mobile,setMobile]=useState(false)
  const close=()=>menu.current?.close()
  useEffect(()=>{
    const desktop=window.matchMedia('(min-width:1021px)')
    const resize=()=>{if(desktop.matches)close()}
    desktop.addEventListener('change',resize)
    return ()=>desktop.removeEventListener('change',resize)
  },[])
  const { preferences, storageWarning } = useWorkspace()
  const location = useLocation()
  useEffect(()=>{
    close()
    if(!location.hash){window.scrollTo(0,0);return}
    const target=document.getElementById(location.hash.slice(1))
    if(target) target.scrollIntoView()
    else {
      const observer=new MutationObserver(()=>{
        const market=document.getElementById(location.hash.slice(1))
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
  useEffect(()=>{
    const main=document.getElementById('main')
    if(!main||!('IntersectionObserver' in window)||window.matchMedia('(prefers-reduced-motion: reduce)').matches)return
    const observed=new WeakSet<Element>()
    const reveal=new IntersectionObserver(entries=>{
      for(const entry of entries){
        if(!entry.isIntersecting)continue
        entry.target.classList.add('entered')
        reveal.unobserve(entry.target)
      }
    })
    function attach(){
      main?.querySelectorAll('.research-home>section,.edition .dossier-section').forEach(section=>{
        if(observed.has(section))return
        observed.add(section)
        reveal.observe(section)
      })
    }
    attach()
    const mounted=new MutationObserver(attach)
    if(location.pathname.startsWith('/reports/'))mounted.observe(main,{childList:true,subtree:true})
    return ()=>{mounted.disconnect();reveal.disconnect()}
  },[location.pathname])
  const connection=health==='online'?'Backend connected':health==='offline'?'Backend unavailable':'Checking backend'
  const settings=<NavLink className="user-settings" to="/settings" onClick={close} title="Profile and settings" aria-label="Profile and settings">
    {preferences.name.trim()?<strong>{preferences.name.trim()[0].toUpperCase()}</strong>:<CircleUserRound size={21}/>}
    <span>Settings</span>
  </NavLink>
  return <div className="workspace">
    <a className="skip" href="#main">Skip to content</a>
    <header className="site-bar">
      <div className="site-inner">
        <Link to="/" className="brand" aria-label="FinPilot home">
          <span className="brand-mark"><Activity size={24} aria-hidden/></span>
          <span>Fin<span>Pilot</span></span>
        </Link>
        <Navigation/>
        <div className="site-controls">
          <span role="status" className={'connection '+health} title={connection} aria-label={connection}>
            <i/><span>{health==='online'?'Connected':health==='offline'?'Offline':'Checking'}</span>
          </span>
          {settings}
          <NavLink to="/analysis" className="button primary launch"><Plus size={17}/>New research</NavLink>
          <button className="icon menu-trigger" aria-label="Open menu" aria-controls="navigation" aria-expanded={mobile}
            onClick={()=>{menu.current?.showModal();setMobile(true)}}><Menu/></button>
        </div>
      </div>
    </header>
    <dialog ref={menu} id="navigation" aria-label="Site navigation" onClose={()=>setMobile(false)}
      onClick={event=>{if(event.target===event.currentTarget)close()}}>
      <div className="menu-content">
        <div><strong>FinPilot</strong><button className="icon" aria-label="Close menu" onClick={close}><X/></button></div>
        <Navigation close={close}/>
        {settings}
        <span className={'connection '+health}><i/>{connection}</span>
      </div>
    </dialog>
    <main id="main" tabIndex={-1} className="page" key={location.pathname}>
      {storageWarning&&<p className="notice">Browser storage is unavailable. Changes are kept for this tab only.</p>}
      <PageBoundary><Outlet/></PageBoundary>
    </main>
    <footer className="site-footer">
      <span>FinPilot supports research and education. It does not provide investment advice.</span>
      <div><Link to="/markets">Markets</Link><Link to="/reports">Reports</Link><Link to="/settings">Settings</Link></div>
    </footer>
  </div>
}
