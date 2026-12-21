import { lazy, Suspense, useEffect, useState } from 'react'
import { ArrowUpRight, BookOpen, Download, FileText, Printer, ShieldCheck } from 'lucide-react'
import { Link } from 'react-router-dom'
import type { Metric, Report, Saved } from '../../types'
import { date, sourceURL, title } from '../../utils/display'
import { financial, refs } from '../../utils/financial'
import { Status } from '../ui/Status'
import { EvidenceInspector, type Inspection } from './EvidenceInspector'
import { FinancialPerformance, Kpi, statementFrequencies } from './FinancialPerformance'
import { ValuationWorkspace } from './ValuationWorkspace'
import { EditorialNews } from './EditorialNews'
import { ReportComparison } from './ReportComparison'
import { ComparisonChart } from '../charts/ComparisonChart'
import { downloadReport } from '../../utils/download'
import { reportPath } from '../../utils/markets'

const TradingChart = lazy(() => import('../charts/TradingChart').then(module => ({ default: module.TradingChart })))
const ReportChart = lazy(() => import('../charts/ReportChart').then(module => ({ default: module.ReportChart })))

export function ReportView({report, compact, objective, saved=[]}: {report:Report;compact:boolean;objective?:string;saved?:Saved[]}) {
  const [inspection,setInspection]=useState<Inspection|null>(null)
  const [active,setActive]=useState('overview')
  useEffect(()=>{
    let opened: HTMLDetailsElement[]=[]
    const before=()=>{opened=[...document.querySelectorAll<HTMLDetailsElement>('#findings details:not([open])')];opened.forEach(item=>{item.open=true})}
    const after=()=>{opened.forEach(item=>{item.open=false});opened=[]}
    window.addEventListener('beforeprint',before);window.addEventListener('afterprint',after)
    return ()=>{window.removeEventListener('beforeprint',before);window.removeEventListener('afterprint',after)}
  },[])
  const index=new Map(report.metrics.map(metric=>[metric.metric_id,metric]))
  const claims=new Map(report.claims.map(claim=>[claim.claim_id,claim]))
  const evidence=new Map(report.evidence.map((item,i)=>[item.evidence_id,i+1]))
  const open=(point:Metric)=>setInspection({point,ids:[]})
  const cite=(items:string[])=>items.length ? <span className="evidence-pins">{[...new Set(items)].map(id=>{
    const n=evidence.get(id)
    return n && <button className="citation" key={id} onClick={()=>setInspection({ids:[id]})} aria-label={'Inspect source '+n}>{n}</button>
  })}</span>:null
  const citeRefs=(references:string[])=>cite(references.flatMap(ref=>{
    const point=index.get(ref)
    return point?refs(point):claims.get(ref)?.evidence_ids??[]
  }))
  const recent=(name:string)=>report.metrics.filter(p=>p.metric===name && p.kind!=='scenario' && p.period?.label!=='quarterly')
    .sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))[0]
  const price=recent('Quote price'),cap=recent('Market capitalization')
  const featured=['Revenue','Diluted EPS','Free cash flow','Net margin','pe'].map(recent).filter((point):point is Metric=>!!point).slice(0,4)
  const sections=new Map(report.sections.map(section=>[section.specialist,section]))
  const metrics=(name:string)=>sections.get(name)?.references.flatMap(ref=>index.get(ref)?[index.get(ref)!]:[])??[]
  const hasStatements=statementFrequencies(report).length>0
  const tabs=[['overview','Overview'], ...(hasStatements||sections.has('fundamental')?[['fundamental','Fundamentals']]:[]),
    ...(hasStatements?[['statements','Financial Statements']]:[]), ...(sections.has('technical')?[['technical','Technical Analysis']]:[]),
    ...(sections.has('news')?[['news','News']]:[]), ...(sections.has('valuation')?[['valuation','Valuation']]:[]),
    ...(sections.has('risk')?[['risk','Risk']]:[]), ['findings','Research Synthesis'],['sources','Evidence']]
  const notes=(scope:string)=>report.analysis.filter(item=>item.scope===scope).map((item,i)=>
    <div className="analysis-note" key={i}><p>{item.interpretation} {item.uncertainty} {citeRefs(item.references)}</p></div>)
  const annual=metrics('risk').filter(point=>point.period?.label==='annual')
  const riskCurrency=annual.find(point=>point.metric==='Total debt'||point.metric==='Cash and equivalents')?.unit
  const riskHighlights=['Total debt','Net debt / EBITDA','Current ratio','Annualized volatility','Maximum drawdown'].flatMap(name=>{
    const rows=metrics('risk').filter(p=>p.metric===name).sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))
    return rows.length?[rows[0]]:[]
  })
  const priceIds=new Set(metrics('technical').filter(p=>['Unadjusted closing price','Daily trading volume'].includes(p.metric)).map(p=>p.metric_id))
  const savedPriceSeries=report.chart_series.filter(row=>row.every(id=>priceIds.has(id)))
  const notesByRole=Array.from(new Map(report.limitations.map(g=>[(g.specialist??'research')+':'+g.reason.trim().toLowerCase(),g])).values())
  const mainGaps=notesByRole.filter(g=>!g.rejected_claim && g.item!=='structured_summary')
  const auditNotes=notesByRole.filter(g=>g.rejected_claim || g.item==='structured_summary')
  return <article className="report dossier">
    <header className="dossier-header">
      <div className="dossier-company"><span className="company-mark"><FileText size={24}/></span><div>
        <p className="overline">{[report.brief.ticker,report.brief.exchange,report.brief.currency].filter(Boolean).join(' / ')}</p>
        <h1>{report.brief.company}</h1><p className="dossier-date">Research snapshot · {date(report.brief.as_of)}</p></div></div>
      <div className="dossier-actions"><Status status={report.status}/><button className="icon" aria-label="Download report JSON" title="Download JSON" onClick={()=>downloadReport(report,report.brief.ticker)}><Download size={16}/></button><Link className="button primary" to={reportPath(report.research_id)+'/print'}><Printer size={16}/> Export PDF</Link></div>
    </header>
    <div className="dossier-market">{[price,cap].filter((p):p is Metric=>!!p).map(point=><button key={point.metric_id} onClick={()=>open(point)}>
      <span>{point.metric==='Quote price'?'Market price':'Market capitalization'}</span><strong>{financial(point.value,point.unit)}</strong>
      <small>{point.price_basis==='session_close'?'Session close':'Recorded market observation'} · {date(point.period?.end)}</small></button>)}</div>
    <nav className="dossier-nav" aria-label="Research report sections">{tabs.map(([id,label])=>
      <a href={'#'+id} key={id} onClick={()=>setActive(id)} aria-current={active===id?'location':undefined}>{label}</a>)}</nav>
    <section id="overview" className="dossier-section">
      <div className="dossier-heading"><div><h2>Executive overview</h2>{objective && <p>{objective}</p>}{report.brief.investment_horizon&&<small>Research horizon · {report.brief.investment_horizon}</small>}</div></div>
      {!!featured.length && <div className="fin-kpis">{featured.map(p=><Kpi key={p.metric_id} report={report} point={p} open={open}/>)}</div>}
      <div className="editorial-grid"><div className="dossier-panel executive-list">
        {report.executive_summary.length ? report.executive_summary.map(item=><div key={item.topic}><h3>{item.topic}</h3><p>{item.text} {citeRefs(item.references)}</p></div>) : <p>{report.summary}</p>}
      </div><aside className="dossier-panel coverage-card"><ShieldCheck size={22}/><h3>Research coverage</h3>
        <dl><div><dt>Workflow</dt><dd>{title(report.execution_status)}</dd></div><div><dt>Research</dt><dd><Status status={report.status}/></dd></div>
        <div><dt>Source records</dt><dd>{report.evidence.length}</dd></div>
        {report.coverage?.requested_areas?.length ? <div><dt>Areas complete</dt><dd>{report.coverage.covered_areas?.length??0} / {report.coverage.requested_areas.length}</dd></div> : null}</dl>
        {report.status==='partial' && <p>Some conclusions have limited evidence. Review the coverage gaps before relying on them.</p>}
        <a href="#findings">Review limitations <ArrowUpRight size={14}/></a>
      </aside></div>
      <ReportComparison report={report} saved={saved}/>
    </section>
    {(hasStatements || sections.has('fundamental')) && <><FinancialPerformance report={report} open={open} chartsVisible={!compact}/>{notes('fundamental')}</>}
    {sections.has('technical') && <section id="technical" className="dossier-section">
      <div className="dossier-heading"><div><h2>Technical analysis</h2><p>Price, market momentum and participation</p></div><Status status={sections.get('technical')!.status}/></div>
      {!compact && <Suspense fallback={<p className="skeleton dossier-panel">Loading chart…</p>}>
        {report.price_history?.points.length ? <TradingChart history={report.price_history}/> : savedPriceSeries.length ?
          <div className="dossier-panel"><p className="dossier-callout">This saved snapshot contains dated endpoints. Candles and continuous indicators require a full historical series.</p><ReportChart report={{...report,chart_series:savedPriceSeries}}/></div> :
          <p className="dossier-callout">Historical sessions are unavailable for this snapshot.</p>}
      </Suspense>}
      <div className="fin-kpis">{['14-session RSI','MACD histogram','20-session SMA','20-session EMA','20-session low','20-session high'].flatMap(name=>{
        const point=metrics('technical').filter(p=>p.metric===name).sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))[0]
        return point?[<Kpi key={point.metric_id} point={point} report={report} open={open}/>]:[]
      })}</div>{notes('technical')}
    </section>}
    {sections.has('news') && <section id="news" className="dossier-section"><div className="dossier-heading"><div><h2>Company developments</h2><p>Dated source coverage and reported catalysts</p></div><Status status={sections.get('news')!.status}/></div><EditorialNews report={report} open={ids=>setInspection({ids})}/>{notes('news')}</section>}
    {sections.has('valuation') && <section id="valuation" className="dossier-section"><div className="dossier-heading"><div><h2>Valuation workspace</h2><p>Observed prices, sourced multiples and modeled scenarios</p></div><Status status={sections.get('valuation')!.status}/></div>
      <ValuationWorkspace report={report} points={metrics('valuation')} open={open}/>{notes('valuation')}</section>}
    {sections.has('risk') && <section id="risk" className="dossier-section"><div className="dossier-heading"><div><h2>Risk dashboard</h2><p>Financial resilience and coverage across risk categories</p></div><Status status={sections.get('risk')!.status}/></div>
      {!!riskHighlights.length && <div className="fin-kpis">{riskHighlights.map(p=><Kpi key={p.metric_id} report={report} point={p} open={open}/>)}</div>}
      {!compact && <div className="dossier-chart-grid">
        {riskCurrency && <ComparisonChart title="Debt and liquidity" points={annual} names={['Total debt','Cash and equivalents','Net debt']} unit={riskCurrency} frequency="annual" bars/>}
        <ComparisonChart title="Leverage and current ratio" points={annual} names={['Debt-to-equity','Current ratio','Net debt / EBITDA']} unit="x" frequency="annual"/>
        {report.price_history?.points.length && <ComparisonChart title="Drawdown from prior peak" points={report.price_history.points.map(p=>({
          metric_id:p.day,evidence_id:report.price_history?.evidence_id??'', metric:'Drawdown',value:String(p.drawdown),
          unit:'%',kind:'derived',period:{end:p.day,label:'daily'},assumptions:[],input_evidence_ids:[],
        }))} names={['Drawdown']} unit="%" frequency="daily"/>}
      </div>}
      {report.coverage?.risk_categories && <dl className="risk-coverage dossier-panel">{Object.entries(report.coverage.risk_categories).map(([name,status])=>
        <div key={name}><dt>{title(name)}</dt><dd>{status==='evidence_available'?'Evidence available':'Unassessed'}</dd></div>)}</dl>}
      {sections.get('risk')?.references.flatMap(ref=>{
        const claim=claims.get(ref)
        return claim?[<div className="analysis-note" key={ref}>{claim.severity&&<strong>{title(claim.severity)} severity · </strong>}{claim.statement} {claim.implication} {claim.uncertainty} {cite(claim.evidence_ids)}</div>]:[]
      })}{notes('risk')}
    </section>}
    <section id="findings" className="dossier-section"><div className="dossier-heading"><div><h2>Research synthesis</h2><p>Cross-specialist findings, open questions and evidence limits</p></div></div>
      {notes('synthesis')}{notes('outlook')}{!report.analysis.some(item=>item.scope==='synthesis'||item.scope==='outlook') && <p>{report.summary}</p>}
      {report.conflicts.map((item,i)=><p className="dossier-callout" key={i}>{item.description} {cite(item.evidence_ids)}</p>)}
      {!!mainGaps.length && <div className="dossier-panel coverage-details"><h3>Unresolved research questions</h3>{[...new Set(mainGaps.map(g=>g.specialist??'research'))].map(role=>
        <details key={role}><summary>{title(role)}</summary><ul>{mainGaps.filter(g=>(g.specialist??'research')===role).map((g,i)=><li key={i}>{g.reason} {cite(g.evidence_ids)}</li>)}</ul></details>)}</div>}
      {!!auditNotes.length && <details className="dossier-panel audit-details"><summary>Validation notes</summary><ul>{auditNotes.map((g,i)=><li key={i}>{g.reason} {cite(g.evidence_ids)}</li>)}</ul></details>}
    </section>
    <section id="sources" className="dossier-section"><div className="dossier-heading"><div><h2>Evidence & sources</h2></div><BookOpen size={19}/></div><div className="dossier-panel evidence-register">
      {report.evidence.map((item,i)=><div className="source-row" key={item.evidence_id}><button className="text-button evidence-index" onClick={()=>setInspection({ids:[item.evidence_id]})} aria-label={'Inspect source '+(i+1)}>{String(i+1).padStart(2,'0')}</button>
        <div><strong>{item.observation}</strong><p>{item.source.name} · {item.period?'Period ended '+date(item.period.end):item.source.published_at?'Published '+date(item.source.published_at):'Retrieved '+date(item.source.retrieved_at)}</p></div>
        {sourceURL(item.source.url) && <a href={sourceURL(item.source.url)} target="_blank" rel="noreferrer" aria-label={'Open '+item.source.name}><ArrowUpRight size={16}/></a>}
      </div>)}
      {!report.evidence.length && <p>No source records available.</p>}
    </div></section>
    <EvidenceInspector report={report} selection={inspection} close={()=>setInspection(null)}/>
  </article>
}
