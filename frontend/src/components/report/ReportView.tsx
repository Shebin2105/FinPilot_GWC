import {readEntry,writeEntry,signedIn} from '../../services/account'
import { AreaNarrative, ClosingNote, EvidenceLimits, ExecutiveNote } from './Editorial'
import './publication-print.css'
import { InvestmentAnswer, checkedAssessment } from './InvestmentAnswer'
import { date, metricName, financial, sourceLabel } from '../../utils/reportFormat'
import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { ArrowUpRight, BookOpen, ChevronLeft, ChevronRight, Download, Moon, Printer } from 'lucide-react'
import { Link } from 'react-router-dom'
import type { Metric, Report, Saved } from '../../types'
import { sourceURL, title } from '../../utils/display'
import { Citation } from './Citations'
import { referenceIndex } from '../../utils/financial'
import { readerReport } from './reader'
import { EvidenceInspector, type Inspection } from './EvidenceInspector'
import { FinancialPerformance, Kpi, statementFrequencies } from './FinancialPerformance'
import { ValuationWorkspace } from './ValuationWorkspace'
import { EditorialNews } from './EditorialNews'
import { ReportComparison } from './ReportComparison'
import { ResearchNote } from './ResearchNote'
import { PerformanceLedger } from './PerformanceLedger'
import { ComparisonChart } from '../charts/ComparisonChart'
import { downloadReport } from '../../utils/download'
import { reportPath } from '../../utils/markets'
import { Briefing, ResearchRequest, SpecialistText, Synthesis } from './Publication'

const TradingChart = lazy(() => import('../charts/TradingChart').then(module => ({ default: module.TradingChart })))
const ReportChart = lazy(() => import('../charts/ReportChart').then(module => ({ default: module.ReportChart })))

const readingKey='finpilot_reading_mode'
function readingMode(){
  if(signedIn())return readEntry<string>(readingKey,'light')==='charcoal'?'charcoal':'light'
  try{return localStorage.getItem(readingKey)==='charcoal'?'charcoal':'light'}
  catch{return 'light'}
}

function ReportNavigation({tabs}:{tabs:string[][]}) {
  const navigation=useRef<HTMLElement>(null)
  const [active,setActive]=useState('overview')
  const anchors=tabs.map(([id])=>id).join(' ')
  useEffect(()=>{
    const nav=navigation.current
    const article=nav?.closest('.edition')
    if(!article||!nav)return
    const sections=Array.from(article.querySelectorAll<HTMLElement>('.dossier-section[id]'))
    let threshold=0
    let frame=0
    const sync=()=>{
      frame=0
      const atEnd=window.scrollY>0&&Math.ceil(window.scrollY+window.innerHeight)>=document.documentElement.scrollHeight-1
      const next=sections.findIndex(section=>section.getBoundingClientRect().top>threshold)
      const current=atEnd||next<0 ? sections.at(-1) : sections[Math.max(0,next-1)]
      if(current)setActive(current.id)
    }
    const schedule=()=>{if(!frame)frame=requestAnimationFrame(sync)}
    const measure=()=>{
      const padding=parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop)||0
      const margin=sections.length ? parseFloat(getComputedStyle(sections[0]).scrollMarginTop)||0 : 0
      threshold=padding+Math.max(nav.offsetHeight,margin)+8
      schedule()
    }
    const observer=new ResizeObserver(measure)
    observer.observe(nav)
    sections.forEach(section=>observer.observe(section))
    measure()
    window.addEventListener('scroll',schedule,{passive:true})
    window.addEventListener('resize',measure)
    return ()=>{
      observer.disconnect()
      cancelAnimationFrame(frame)
      window.removeEventListener('scroll',schedule)
      window.removeEventListener('resize',measure)
    }
  },[anchors])
  useEffect(()=>{
    const nav=navigation.current
    const link=nav?.querySelector<HTMLElement>('a[aria-current]')
    if(!nav||!link||!link.offsetWidth)return
    if(link.offsetLeft<nav.scrollLeft||link.offsetLeft+link.offsetWidth>nav.scrollLeft+nav.clientWidth){
      nav.scrollLeft=link.offsetLeft-16
    }
  },[active])
  const position=tabs.findIndex(([id])=>id===active)
  const jump=(id:string)=>{
    if(window.location.hash==='#'+id)document.getElementById(id)?.scrollIntoView()
    else window.location.hash=id
  }
  return <nav ref={navigation} className="dossier-nav" aria-label="Research report sections">
    {tabs.map(([id,label])=><a href={'#'+id} key={id} aria-current={active===id?'location':undefined}>{label}</a>)}
    <div className="section-picker">
      <button aria-label="Previous section" disabled={position<=0} onClick={()=>jump(tabs[position-1][0])}><ChevronLeft size={18}/></button>
      <select aria-label="Go to report section" value={active} onChange={event=>jump(event.target.value)}>
        {tabs.map(([id,label,short],i)=><option key={id} value={id}>{i+1}. {short??label}</option>)}
      </select>
      <button aria-label="Next section" disabled={position>=tabs.length-1} onClick={()=>jump(tabs[position+1][0])}><ChevronRight size={18}/></button>
    </div>
  </nav>
}

function MarketSnapshot({points,open}:{points:Metric[];open:(point:Metric)=>void}){
  if(!points.length)return null
  return <div className="edition-prices" role="group" aria-label="Saved market observations">
    {points.map(point=>{
      const price=point.metric==='Quote price'
      const label=price?'Market price':'Market cap'
      const observed=date(point.period?.end??point.as_of)
      const basis=point.kind!=='observed'?'Calculated':price&&point.price_basis==='session_close'?'Close':'Market'
      return <button key={point.metric_id} onClick={()=>open(point)} title={'Inspect '+label.toLowerCase()}>
        <span>{label} {point.unit&&<b>{point.unit}</b>} <ArrowUpRight size={14} aria-hidden="true"/></span>
        <strong>{financial(point.value,point.unit,!price)}</strong>
        <small>{observed==='—'?basis:basis+' · '+observed}</small>
      </button>
    })}
  </div>
}

const calculationLabels:Record<string,string>={
  cagr:'Compound annual growth rate', growth:'Growth rate', return:'Rate of return',
  interest_coverage:'Interest coverage', debt_to_equity:'Debt to equity', current_ratio:'Current ratio',
}

export function CalculationIndex({report,open}:{report:Report;open:(point:Metric)=>void}){
  const points=report.metrics.filter(point=>point.kind==='calculated')
  if(!points.length)return null
  return <details className="calculation-index">
    <summary>Calculated figures ({points.length})</summary>
    <p>Select a result for exact inputs, calculation method and source records.</p>
    <ul>{points.map(point=>{
      const label=calculationLabels[point.metric]??title(metricName(point.metric))
      const period=[point.period?.start,point.period?.end??point.as_of].filter(Boolean)
      return <li key={point.metric_id}>
        <button type="button" aria-haspopup="dialog" onClick={()=>open(point)}>
          <span>{label}<small>{period.length ? period.map(date).join(' – ') : ''}</small></span>
          <strong>{financial(point.value,point.unit)}</strong>
          <ArrowUpRight size={15} aria-hidden/>
        </button>
      </li>
    })}</ul>
  </details>
}

export function ReportView({report:raw, compact, objective, saved=[]}: {report:Report;compact:boolean;objective?:string;saved?:Saved[]}) {
  const [answerPreview,setAnswerPreview]=useState<{id:string;source:Report['investment_assessment'];value:Report['investment_assessment']}>()
  const updated=answerPreview?.id===raw.report_id && answerPreview.source===raw.investment_assessment
    ? {...raw,investment_assessment:answerPreview.value} : undefined
  const report=readerReport(updated ?? raw)
  const [margin,setMargin]=useState(20)
  const original=saved.find(item=>item.id===report.research_id)?.report
  const review=updated ?? (original && original.valuation_v2?.version!==raw.valuation_v2?.version ? raw : undefined)
  const [inspection,setInspection]=useState<Inspection|null>(null)
  useEffect(()=>{
    let opened: HTMLDetailsElement[]=[]
    const before=()=>{opened=[...document.querySelectorAll<HTMLDetailsElement>('#findings details:not([open])')];opened.forEach(item=>{item.open=true})}
    const after=()=>{opened.forEach(item=>{item.open=false});opened=[]}
    window.addEventListener('beforeprint',before);window.addEventListener('afterprint',after)
    return ()=>{window.removeEventListener('beforeprint',before);window.removeEventListener('afterprint',after)}
  },[])
  const index=new Map(report.metrics.map(metric=>[metric.metric_id,metric]))
  const citations=referenceIndex(report)
  const evidence=citations.numbers
  const open=(point:Metric)=>setInspection({point,ids:[]})
  const inspect=(ids:string[])=>setInspection({ids})
  const citeRefs=(references:string[])=><Citation report={report} sources={citations} references={references} inspect={inspect}/>
  function sectionSources(role:string){
    const references=[
      ...(sections.get(role)?.references??[]),
      ...report.analysis.filter(row=>row.scope===role).flatMap(row=>row.references),
    ]
    if(role==='technical'&&report.price_history?.evidence_id)references.push(report.price_history.evidence_id)
    return <Citation report={report} sources={citations} references={references} section={title(role)} inspect={inspect}/>
  }
  const editorial = Boolean(report.publication)
  const hasArea = (area: string) => !!report.publication && (
    [...report.publication.findings, ...report.publication.risks, ...report.publication.sections].some(row => row.topic === area)
  )
  const narrative=(role:string)=>editorial
    ? <AreaNarrative area={role} report={report} cite={citeRefs}/>
    : <SpecialistText role={role} report={report} cite={citeRefs}/>
  const [mode,setMode]=useState(readingMode)
  const [search,setSearch]=useState('')
  const [filter,setFilter]=useState('')
  const [showCharts,toggleCharts]=useState(!compact)
  const changeMode=()=>{
    const next=mode==='light'?'charcoal':'light'
    setMode(next)
    if(signedIn())writeEntry(readingKey,next)
    else try{localStorage.setItem(readingKey,next)}catch{/* In-memory reading still works. */}
  }
  const recent=(name:string)=>report.metrics.filter(p=>p.metric===name && p.value!=null && String(p.value).trim() && Number.isFinite(Number(p.value)) && p.kind!=='scenario' && p.period?.label!=='quarterly')
    .sort((a,b)=>(b.period?.end??b.as_of??'').localeCompare(a.period?.end??a.as_of??'')||(b.as_of??'').localeCompare(a.as_of??''))[0]
  const snapshot=['Quote price','Market capitalization'].map(recent).filter(Boolean)
  const featured=['Revenue','Diluted EPS','Free cash flow','Net margin','pe'].map(recent).filter((point):point is Metric=>!!point).slice(0,4)
  const sections=new Map(report.sections.map(section=>[section.specialist,section]))
  const metrics=(name:string)=>sections.get(name)?.references.flatMap(ref=>index.get(ref)?[index.get(ref)!]:[])??[]
  const hasStatements=statementFrequencies(report).length>0
  const hasHistory=!!report.price_history?.points.some(point=>Number.isFinite(point.close))
  const technical = sections.has('technical')
  const showTechnical = technical || hasHistory || hasArea('technical')
  const technicalLabel = technical ? 'Technical analysis' : hasHistory ? 'Price history' : 'Price coverage'
  const valuation=sections.get('valuation')
  const risk=sections.get('risk')
  const valuationPoints=metrics('valuation')
  for(const point of report.metrics){
    if(point.kind==='scenario'&&!valuationPoints.includes(point))valuationPoints.push(point)
  }
  const showValuation=!!report.valuation_v2||valuation||valuationPoints.length>0||hasArea('valuation')
  const showRisk=risk||hasArea('risk')||!!report.earnings_variation
  const assessment = checkedAssessment(report)
  const tabs=[['overview','Overview'], ...(assessment ? [['assessment','Your answer']] : []), ...(hasStatements||sections.has('fundamental')||hasArea('fundamental')?[['fundamental','Fundamentals']]:[]),
    ...(hasStatements?[['statements','Financial Statements','Statements']]:[]),
    ...(sections.has('news')||hasArea('news')?[['news','News']]:[]), ...(showValuation?[['valuation','Valuation']]:[]),
    ...(showTechnical ? [['technical', technicalLabel, technical ? 'Technical' : technicalLabel]] : []),
    ...(showRisk?[['risk','Risk']]:[]), ['findings','Research Synthesis','Synthesis'],['sources','Evidence']]
  const annual=metrics('risk').filter(point=>point.period?.label==='annual')
  const riskCurrency=annual.find(point=>point.metric==='Total debt'||point.metric==='Cash and equivalents')?.unit
  const riskHighlights=['Total debt','Current debt','Cash / current debt','Net debt / EBITDA','Current ratio',
    'Interest coverage','Annualized volatility','Annualized downside deviation','Maximum drawdown','Beta',
    'Historical VaR (1 day, 95%)','Expected shortfall (1 day, 95%)'].flatMap(name=>{
    const rows=metrics('risk').filter(p=>p.metric===name).sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))
    return rows.length?[rows[0]]:[]
  })
  const priceIds=new Set(metrics('technical').filter(p=>['Unadjusted closing price','Daily trading volume'].includes(p.metric)).map(p=>p.metric_id))
  const savedPriceSeries=report.chart_series.filter(row=>row.length>1 && row.every(id=>priceIds.has(id)))
  const sources=report.evidence.filter((item,i)=>{
    const source=item.source
    const haystack=[i+1,item.observation,source.name,source.reference,item.period?.end,source.published_at].join(' ')
    return (!filter||source.name===filter)&&haystack.toLowerCase().includes(search.trim().toLowerCase())
  })
  const publishers=[...new Set(report.evidence.map(record=>record.source.name))].sort()
  const remaining=report.claims.filter(claim=>!report.sections.some(section=>section.references.includes(claim.claim_id)))
  const uncovered=report.analysis.filter(note=>!sections.has(note.scope)&&!['synthesis','outlook'].includes(note.scope))
  const listing=[report.brief.ticker,report.brief.exchange,report.brief.currency].filter(Boolean).join(' / ')
  return <article className="report dossier edition" data-reading={mode} aria-labelledby="edition-title">
    <header className="edition-header">
      <div className="edition-byline">
        <span className="desk-label">Equity research</span>
        {report.generated_at&&<time dateTime={report.generated_at}>{date(report.generated_at)}</time>}
        
      </div>
      <div className="dossier-actions" role="group" aria-label="Reading and export options">
        <button className="button ghost reading-toggle" onClick={changeMode} aria-pressed={mode==='charcoal'}><Moon size={15} aria-hidden="true"/> Charcoal</button>
        <button className="button ghost" aria-pressed={showCharts} onClick={()=>toggleCharts(v=>!v)}>{showCharts?'Hide charts':'Show charts'}</button>
        <button className="icon" aria-label="Download report JSON" title="Download JSON" onClick={()=>downloadReport(review??original??raw,report.brief.ticker)}>
          <Download size={16} aria-hidden="true"/><span>Download JSON</span>
        </button>
        <Link className="button primary" state={{id:report.research_id,review,margin}} to={reportPath(report.research_id)+'/print'}><Printer size={16}/> Export PDF</Link>
      </div>
      <div className="edition-identity">
        <div className="dossier-company">
          <h1 id="edition-title">{report.brief.company||report.brief.ticker||'Company research'}</h1>
          {listing&&<p className="desk-label">{listing}</p>}
        </div>
        <MarketSnapshot points={snapshot} open={open}/>
      </div>
    </header>
    <ResearchRequest report={report} query={objective}/>
    <ReportNavigation tabs={tabs}/>
    <section id="overview" className="dossier-section edition-overview" aria-label="Research overview">
      {editorial ? <ExecutiveNote report={report} cite={citeRefs} open={open}/> :
        <Briefing report={report} cite={citeRefs} open={open}/>}
      <div className="edition-links">
        <a href="#findings">Read the research synthesis <ArrowUpRight size={15} aria-hidden="true"/></a>
        {!!report.evidence.length&&<a href="#sources">Explore {report.evidence.length} evidence {report.evidence.length===1?'record':'records'} <ArrowUpRight size={15} aria-hidden="true"/></a>}
      </div>
      <aside className="edition-tools" aria-label="Report tools">
        {!!featured.length&&<details>
          <summary>Financial snapshot</summary>
          <PerformanceLedger report={report} points={featured} open={open}/>
        </details>}
        <ResearchNote key={report.research_id} id={report.research_id}/>
        <ReportComparison report={report} saved={saved}/>
        
      </aside>
    </section>
    {assessment && <InvestmentAnswer key={report.report_id} answer={assessment} cite={citeRefs}
      report={report} saved={raw} preview={!!updated}
      onPreview={value => setAnswerPreview(value
        ? {id:raw.report_id,source:raw.investment_assessment,value} : undefined)} />}
    {(hasStatements || sections.has('fundamental') || hasArea('fundamental')) && <><FinancialPerformance report={report} open={open} chartsVisible={showCharts} takeaway={<>{sectionSources('fundamental')}{narrative('fundamental')}</>}/></>}
    {(sections.has('news') || hasArea('news')) && <section id="news" className="dossier-section"><div className="dossier-heading"><div><h2>Company developments</h2><p>Dated source coverage and reported catalysts</p></div><div className="section-attribution">{sectionSources('news')}</div></div>{narrative('news')}<EditorialNews report={report} open={ids=>setInspection({ids})}/></section>}
    {showValuation && <section id="valuation" className="dossier-section"><div className="dossier-heading"><div><h2>Valuation workspace</h2><p>Market prices, sourced multiples and modeled scenarios</p></div><div className="section-attribution">{sectionSources('valuation')}</div></div>
      <ValuationWorkspace onMargin={setMargin} report={report} points={valuationPoints} open={open} chartsVisible={showCharts}/>{narrative('valuation')}</section>}
    {showTechnical && <section id="technical" className="dossier-section">
      <div className="dossier-heading"><div><h2>{technicalLabel}</h2>
        <p>{technical ? 'Price, market momentum and participation' : hasHistory
          ? 'Historical price movements and trading sessions.'
          : 'Trading indicators and market context.'}</p></div><div className="section-attribution">{sectionSources('technical')}</div></div>
      {(technical || report.publication?.sections.some(item=>item.topic==='technical')) && narrative('technical')}
      {showCharts && <Suspense fallback={<p className="skeleton dossier-panel">Loading chart…</p>}>
        {hasHistory && report.price_history ? <TradingChart history={report.price_history}/> : savedPriceSeries.length ?
          <div className="dossier-panel"><p className="dossier-callout">This saved snapshot contains dated endpoints. Candles and continuous indicators require a full historical series.</p><ReportChart report={{...report,chart_series:savedPriceSeries}}/></div> :
          null}
      </Suspense>}
      <div className="fin-kpis">{['14-session RSI','MACD histogram','20-session SMA','20-session EMA','20-session low','20-session high','Recent versus prior 20-session average volume','Annualized volatility','Maximum drawdown'].flatMap(name=>{
        const point=metrics('technical').filter(p=>p.metric===name).sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))[0]
        return point?[<Kpi key={point.metric_id} point={point} report={report} open={open}/>]:[]
      })}</div>
    </section>}
    {showRisk && <section id="risk" className="dossier-section"><div className="dossier-heading"><div><h2>Risk assessment</h2><p>Financial resilience and exposure to losses</p></div><div className="section-attribution">{sectionSources('risk')}</div></div>
      {narrative('risk')}
      {report.earnings_variation && <p>Annual net income varied by <strong>{financial(report.earnings_variation.standard_deviation,report.earnings_variation.currency)}</strong> measured by the sample standard deviation over three fiscal years.{' '}
        <button className="equity-price" onClick={()=>setInspection({ids:report.metrics.filter(p=>report.earnings_variation?.references.includes(p.metric_id)).map(p=>p.evidence_id)})}>Inspect earnings ↗</button></p>}
      {riskHighlights.some(p=>p.metric.startsWith('Historical VaR')) && <p>Historical one-day losses use 100 unadjusted returns.
        VaR marks the 95th percentile. Expected shortfall averages the five worst days. Positive values indicate losses.
</p>}
      {!!riskHighlights.length && <div className="fin-kpis">{riskHighlights.map(p=><Kpi key={p.metric_id} report={report} point={p} open={open}/>)}</div>}
      {showCharts && <div className="dossier-chart-grid">
        {riskCurrency && <ComparisonChart title="Debt and liquidity" points={annual} names={['Total debt','Cash and equivalents','Net debt']} unit={riskCurrency} frequency="annual" bars/>}
        <ComparisonChart title="Leverage and current ratio" points={annual} names={['Debt-to-equity','Current ratio','Net debt / EBITDA']} unit="x" frequency="annual"/>
        {!!report.price_history?.points.length && <ComparisonChart title="Drawdown from prior peak" points={report.price_history.points.filter(p=>p.drawdown!=null).map(p=>({
          metric_id:p.day,evidence_id:report.price_history?.evidence_id??'', metric:'Drawdown',value:String(p.drawdown),
          unit:'%',kind:'derived',period:{end:p.day,label:'daily'},assumptions:[],input_evidence_ids:[],
        }))} names={['Drawdown']} unit="%" frequency="daily"/>}
      </div>}

    </section>}
    <section id="findings" className="dossier-section"><div className="dossier-heading"><div><h2>Research synthesis</h2><p>Cross-specialist findings, open questions and evidence limits</p></div></div>
       {editorial ? <ClosingNote report={report} cite={citeRefs} open={open}/> : <>
      <Synthesis report={report} cite={citeRefs}/>
      {remaining.map(claim=><p key={claim.claim_id}>{claim.statement} {claim.implication} {claim.uncertainty} {citeRefs(claim.evidence_ids)}</p>)}
      {uncovered.map((item,i)=><p key={i}>{item.interpretation} {item.uncertainty} {citeRefs(item.references)}</p>)}
      {!!report.assumptions?.length&&<details><summary>Research assumptions</summary>
        <ul>{report.assumptions.map((assumption,i)=><li key={i}>{assumption}</li>)}</ul>
      </details>}
      </>}
    </section>
    <section id="sources" className="dossier-section"><div className="dossier-heading"><div><h2>Evidence & sources</h2></div><BookOpen size={19}/></div>
      <EvidenceLimits report={report}/>
      <CalculationIndex report={report} open={open}/>
      <div className="dossier-panel evidence-register">
      {!!report.evidence.length&&<div className="source-filters">
        <label>Find a source<input type="search" value={search} placeholder="Observation, number or date" onChange={e=>setSearch(e.target.value)}/></label>
        {publishers.length>1&&<label>Publisher<select value={filter} onChange={e=>setFilter(e.target.value)}>
          <option value="">All publishers</option>
          {publishers.map(name=><option key={name}>{name}</option>)}
        </select></label>}
        <span role="status">{sources.length} of {report.evidence.length}</span>
        {(search||filter)&&<button className="text-button" onClick={()=>{setSearch('');setFilter('')}}>Reset</button>}
      </div>}
      {sources.map(item=>{
        const n=evidence.get(item.evidence_id)!
        const link=sourceURL(item.source.url)
        return <div className="source-row" id={'source-'+n} key={item.evidence_id}>
          <button className="text-button evidence-index" onClick={()=>setInspection({ids:[item.evidence_id]})} aria-label={'Inspect source '+n}>{String(n).padStart(2,'0')}</button>
          <div><strong>{sourceLabel(item.observation,item.source.name)}</strong>
            <p>{item.source.name} · {item.period?'Period ended '+date(item.period.end):item.source.published_at?'Published '+date(item.source.published_at):'Retrieved '+date(item.source.retrieved_at)}</p>
          </div>
          {link&&<a href={link} target="_blank" rel="noopener noreferrer" aria-label={'Open '+item.source.name}><ArrowUpRight size={16}/></a>}
        </div>
      })}
      {!!report.evidence.length&&!sources.length&&<p>No records match this filter. Reset to see all evidence.</p>}
      {!report.evidence.length && <p>No source records available.</p>}
    </div></section>
    <EvidenceInspector report={report} selection={inspection} close={()=>setInspection(null)}/>
  </article>
}
