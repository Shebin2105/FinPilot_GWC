import { useState } from 'react'
import { ArrowRight, ArrowUpRight, BookOpenText, Star, Plus, Minus, ChartNoAxesCombined, Files, ListChecks, ScanSearch } from 'lucide-react'
import { Link } from 'react-router-dom'
import { MarketSnapshot } from '../components/home/MarketDashboard'
import { ResearchHero, SpecialistGuide } from '../components/home/ResearchHero'
import { WorkflowMap } from '../components/home/WorkflowMap'
import { MarketNews } from '../components/home/MarketNews'
import { Status } from '../components/ui/Status'
import { useWorkspace } from '../context/workspace'
import { reportPath } from '../utils/markets'
import { date, sourceURL } from '../utils/display'
import { financial } from '../utils/financial'
import type { Saved } from '../types'

const prompts = [
  ['Earnings quality','How have Apple’s margins and operating cash flow changed over the last three fiscal years?'],
  ['Market momentum','Review the price trend and trading volume for Infosys on NSE over the past six months.'],
  ['Business risk','Which recent developments and risks could affect NVIDIA’s outlook?'],
]

function FirstResearch(){
  return <div className="question-bank">
    <div><BookOpenText size={25}/><h3>Start with a question</h3>
      <p>Your saved reports and favorites will appear here in this browser. Pick a question to edit it before starting.</p>
    </div>
    <div>{prompts.map(([topic,prompt])=><Link key={topic} to={'/analysis?q='+encodeURIComponent(prompt)}>
      <strong>{topic}</strong><span>{prompt}</span><ArrowUpRight size={17}/>
    </Link>)}</div>
  </div>
}

function annualRevenue(report:Saved['report']){
  const annual=report?.metrics?.filter(point=>
    point.metric==='Revenue' && point.kind==='observed' && point.period?.label==='annual' &&
    Number.isFinite(Date.parse(point.period.end)) && point.unit && point.value!=null &&
    String(point.value).trim() && Number.isFinite(Number(point.value))
  )
  const sorted=annual?.sort((a,b)=>b.period!.end.localeCompare(a.period!.end))
  const latest=sorted?.[0]
  if(!latest)return
  const conflicting=sorted?.some(point=>point.period?.end===latest.period?.end &&
    (point.unit!==latest.unit || Number(point.value)!==Number(latest.value)))
  if(!conflicting)return latest
}

function LibraryEntry({item,featured=false}:{item:Saved;featured?:boolean}){
  const {favorites,toggleFavorite}=useWorkspace()
  const favorite=favorites.includes(item.id)
  const report=item.report
  const target=reportPath(item.id)
  const latest=annualRevenue(report)
  const lead=report?.executive_summary?.find(row=>row.topic==='Overall takeaway')?.text||
    report?.summary||(typeof item.executive_summary==='string'?item.executive_summary:'')
  const objective=report?.brief?.objectives?.join(' · ')
  return <article className={featured?'shelf-feature':'shelf-entry'}>
    <header>
      <span>{[item.ticker,report?.brief?.exchange,date(report?.brief?.as_of||item.timestamp)].filter(Boolean).join(' · ')}</span>
      {report?.status?<Status status={report.status}/>:<small>Legacy</small>}
      <button className="icon" onClick={()=>toggleFavorite(item.id)} aria-pressed={favorite}
        aria-label={'Favorite '+item.company+' '+date(item.timestamp)}>
        <Star fill={favorite?'currentColor':'none'} size={16}/>
      </button>
    </header>
    <h3><Link to={target}>{item.company||item.ticker} {!featured&&<ArrowUpRight size={16}/>}</Link></h3>
    {item.query&&<p className="shelf-query">{objective===item.query?'Objectives · ':''}{item.query}</p>}
    {featured&&<>
      {lead&&<p className="shelf-lead">{lead}</p>}
      {latest&&<p className="shelf-figure">Annual revenue <strong>{financial(latest.value,latest.unit)}</strong> · Year ended {date(latest.period?.end)}</p>}
      <Link to={target} className="desk-inline">Continue reading <ArrowRight size={15}/></Link>
    </>}
  </article>
}

function ResearchShelf(){
  const {reports,favorites}=useWorkspace()
  const [starred,setStarred]=useState(false)
  const ordered=reports.filter(item=>!starred||favorites.includes(item.id))
    .sort((a,b)=>(Date.parse(b.timestamp)||0)-(Date.parse(a.timestamp)||0))
  const [lead,...rest]=ordered
  return <section className="research-shelf" aria-labelledby="library-title">
    <header>
      <h2 id="library-title">From your library</h2>
      {reports.length>0&&<div role="group" aria-label="Research shelf">
        <button aria-pressed={!starred} onClick={()=>setStarred(false)}>Recent</button>
        <button aria-pressed={starred} onClick={()=>setStarred(true)}>Favorites</button>
      </div>}
      <Link className="desk-inline" to={starred?'/reports?favorites=1':'/reports'}>View all <ArrowUpRight size={15}/></Link>
    </header>
    {!reports.length?<FirstResearch/>:lead?<div className="shelf-content">
      <LibraryEntry item={lead} featured/>
      {rest.length>0&&<div>{rest.slice(0,3).map(item=><LibraryEntry key={item.id} item={item}/>)}</div>}
    </div>:<p role="status">No favorites yet. Select a star beside a recent report to keep it here.</p>}
  </section>
}

const questions=[
  ['What can I research with FinPilot?', 'Explore individual US and Indian equities using reported financial results, market history and dated news. FinPilot supports research and education. It does not manage portfolios or place trades.'],
  ['Do all five specialists run every time?', 'The supervisor assigns the relevant specialists. A price question may need only technical analysis. A broader brief can bring together fundamentals, technical analysis, news, valuation and risk, with targeted follow-up when the budget allows.'],
  ['What makes a useful research question?', 'Name the company and exchange, your time horizon and the comparisons that matter. For example, ask how Reliance Industries on NSE funded investment over its last three reported fiscal years and what that means for liquidity over the next year.'],
  ['Which exchanges and sources are supported?', 'Search US listings or use NSE and BSE symbols such as RELIANCE.NS and 500209.BO. Yahoo Finance supplies market and financial data. News can also use Finnhub when configured. Availability and timing vary by provider.'],
  ['How can I check a calculation?', 'In a report, select a figure or a numbered citation. The evidence panel shows the source and available dates, assumptions, inputs and method. Open the publisher link to read the underlying material when available.'],
  ['What does a partial report mean?', 'Some objectives remain incomplete. A specialist may have encountered a data gap or a provider limit. Check research coverage, conflicts and open questions before drawing conclusions.'],
  ['Is a valuation scenario a market price?', 'No. A quote records an observed price. A discounted cash flow scenario depends on projections and discount rates. Firm cash flows estimate enterprise value, while equity cash flows estimate total equity value. Neither is a per-share quote.'],
  ['Can I save, export or share my research?', 'Reports are saved in this browser when storage is available. Open a report to download JSON or select Export PDF and save from your print dialog. Your personal notes are excluded from both exports.'],
] as const

function Knowledge(){
  const [active,setActive]=useState<number>()
  return <section className="knowledge" id="faq">
    <header>
      <p className="desk-label">Questions &amp; answers</p>
      <h2>Before you begin</h2>
      <p>Understand the sources, the limits of each report and the difference between an observation and an estimate.</p>
      <Link to="/analysis?new=1" className="desk-inline">Build a research brief <ArrowRight size={16}/></Link>
    </header>
    <div>{questions.map(([question,answer],i)=><div className="faq-row" key={question}>
      <h3><button type="button" aria-expanded={active===i} aria-controls={'answer-'+i}
        onClick={()=>setActive(active===i?undefined:i)}>
        {question}{active===i?<Minus size={18}/>:<Plus size={18}/>}
      </button></h3>
      <p hidden={active!==i} id={'answer-'+i}>{answer}</p>
    </div>)}</div>
  </section>
}

const capabilities=[
  [ChartNoAxesCombined,'Explore markets','Compare listings and open a company’s reported statements.','/markets'],
  [ListChecks,'Guide the analysis','Set a horizon and choose the areas you want to investigate.','/analysis?new=1'],
  [Files,'Revisit your work','Compare saved research, inspect evidence and keep private notes.','/reports'],
] as const

function Capabilities(){
  return <section className="capability-band">
    <p className="desk-label">Your workspace</p>
    <h2>From a first look to a second opinion</h2>
    <div>{capabilities.map(([Icon,name,description,path])=><Link to={path} key={name}>
      <Icon size={26}/><ArrowUpRight size={18}/>
      <strong>{name}</strong><span>{description}</span>
    </Link>)}</div>
  </section>
}

function ReportPreview(){
  const {reports}=useWorkspace()
  const preview=reports.map(item=>({item,revenue:annualRevenue(item.report)}))
    .filter(entry=>entry.revenue)
    .sort((a,b)=>Date.parse(b.item.timestamp)-Date.parse(a.item.timestamp))[0]
  const saved=preview?.item
  const point=preview?.revenue
  const report=saved?.report
  const source=report?.evidence?.find(item=>item.evidence_id===point?.evidence_id)?.source
  const url=sourceURL(source?.url)
  const [inspect,setInspect]=useState(false)
  return <section className="report-teaser" id="preview">
    <div>
      <p className="desk-label">Inside a report</p>
      <h2>Follow a finding to its source</h2>
      <p>Start with the executive briefing. Check the underlying financial statements and the research gaps. Select a figure to see where it came from.</p>
      <Link className="desk-inline" to={saved?reportPath(saved.id)+'#fundamental':'/analysis?new=1'}>
        {saved?'Open saved research':'Create your first report'} <ArrowRight size={16}/>
      </Link>
    </div>
    <article>
      <header><span>{point?'Saved research':'Illustrative fixture · not market data'}</span>
        {report?.status&&<Status status={report.status}/>}</header>
      <h3>{saved?.company||'Example company'}</h3>
      <button aria-expanded={inspect} aria-controls="preview-origin" onClick={()=>setInspect(!inspect)}>
        <span>Annual revenue<small>Year ended {date(point?.period?.end??'2025-09-30')}</small></span>
        <strong>{point?financial(point.value,point.unit):financial(125000000,'USD')}</strong>
        <ScanSearch size={20} aria-hidden/>
      </button>
      <p id="preview-origin" hidden={!inspect}>{point?
        [source?.name||'Publisher unavailable',point.unit,'Retrieved '+date(source?.retrieved_at)].join(' · '):
        'Sample annual statement · USD · Demonstration values from the test fixture.'}
        {url&&<a className="desk-inline" href={url} target="_blank" rel="noopener noreferrer">
          Open source <ArrowUpRight size={14}/>
        </a>}
      </p>
      <small>{inspect?'Select the figure again to close.':'Select the figure to inspect the source.'}</small>
    </article>
  </section>
}

export default function HomePage(){
  return <div className="desk-home research-home">
    <ResearchHero/>
    <MarketSnapshot/>
    <MarketNews/>
    <section className="why-research">
      <div><p className="desk-label">Why FinPilot</p><h2>What changed, and how do we know?</h2></div>
      <p>A stock price alone tells you little about a business. FinPilot brings statements, trading history and company developments together. A supervisor reviews the evidence and can send a specific gap back for another look. Open questions stay visible.</p>
    </section>
    <WorkflowMap/>
    <SpecialistGuide/>
    <ReportPreview/>
    <ResearchShelf/>
    <Capabilities/>
    <Knowledge/>
    <section className="closing-question">
      <h2>What would you like to investigate?</h2>
      <Link to="/analysis?new=1" className="button primary">Start research <ArrowRight size={17}/></Link>
    </section>
  </div>
}
