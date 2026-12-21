import { Printer } from 'lucide-react'
import type { Metric,Report } from '../../types'
import { date,metricName,sourceURL,title } from '../../utils/display'
import { financial,frequencyData,refs } from '../../utils/financial'
import { ComparisonChart } from '../charts/ComparisonChart'

const tables=[
  ['Income and cash flow',['Revenue','Gross profit','Operating income','Net income','Diluted EPS','Operating cash flow','Free cash flow']],
  ['Balance sheet and liquidity',['Total assets','Total liabilities','Stockholders equity','Total debt','Cash and equivalents','Net debt','Current ratio']],
] as const
const metrics=['Revenue','Net income','Diluted EPS','Free cash flow','Net margin','Market capitalization']

export function PrintReport({report}:{report:Report}){
  const records=new Map(report.evidence.map((item,i)=>[item.evidence_id,i+1]))
  const references=new Map([...report.metrics.map(p=>[p.metric_id,refs(p)] as const),...report.claims.map(p=>[p.claim_id,p.evidence_ids] as const)])
  const cite=(ids:string[])=><sup className="paper-citations">{[...new Set(ids.flatMap(id=>records.has(id)?[id]:references.get(id)??[]))].map(id=>{
    const n=records.get(id)
    return n?<a key={id} href={'#paper-source-'+n} aria-label={'Source '+n}>[{n}]</a>:null
  })}</sup>
  const recent=(name:string)=>report.metrics.filter(p=>p.metric===name&&p.kind!=='scenario'&&p.period?.label!=='quarterly').sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))[0]
  const kpis=metrics.map(recent).filter((p):p is Metric=>!!p)
  const annual=frequencyData(report.metrics,['Revenue','Net income'],'annual')
  const currency=annual.find(p=>p.metric==='Revenue')?.unit
  const prices=(report.price_history?.points??[]).map(p=>({metric_id:p.day,evidence_id:report.price_history?.evidence_id??'',metric:'Session close',value:String(p.close),unit:report.price_history!.currency,
    kind:'observed',period:{end:p.day,label:'daily'},assumptions:[],input_evidence_ids:[]}))
  const gaps=[...new Map(report.limitations.filter(item=>!item.rejected_claim).map(item=>[(item.specialist??'')+item.reason,item])).values()]
  const sections=report.sections.filter(section=>section.specialist!=='fundamental')
  const sourceNumber=4+sections.length

  return <>
    <div className="paper-controls"><button className="button primary" onClick={()=>window.print()}><Printer size={16}/> Print or save PDF</button></div>
    <article className="paper-report">
      <header><p>FinPilot · Equity research</p><h1>{report.brief.company}</h1><p>{[report.brief.ticker,report.brief.exchange,report.brief.currency,date(report.brief.as_of)].filter(Boolean).join(' · ')}</p>
        <p>Research {report.status} · Workflow {report.execution_status}{report.brief.investment_horizon?' · Horizon '+report.brief.investment_horizon:''}</p>
      </header>
      <section><h2>1. Executive overview</h2>
        {report.executive_summary.length?report.executive_summary.map(item=><div key={item.topic}><h3>{item.topic}</h3><p>{item.text} {cite(item.references)}</p></div>):<p>{report.summary}</p>}
        {!!kpis.length&&<table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th><th scope="col">Period end</th><th scope="col">Evidence</th></tr></thead>
          <tbody>{kpis.map(p=><tr key={p.metric_id}><th scope="row">{metricName(p.metric)}</th><td>{financial(p.value,p.unit)}</td><td>{date(p.period?.end)}</td><td>{cite([p.metric_id])}</td></tr>)}</tbody></table>}
      </section>
      <section><h2>2. Financial performance</h2>
        {currency&&<ComparisonChart title="Revenue and net income" points={annual} names={['Revenue','Net income']} unit={currency} frequency="annual" bars/>}
        {tables.map(([label,names])=>{
          const points=frequencyData(report.metrics,names,'annual')
          if(!points.length)return null
          const dates=[...new Set(points.map(p=>p.period!.end))].slice(-4)
          return <table key={label}><caption>{label} · fiscal-year ends</caption><thead><tr><th scope="col">Metric</th>{dates.map(day=><th key={day} scope="col">{day}</th>)}</tr></thead>
            <tbody>{names.filter(name=>points.some(p=>p.metric===name)).map(name=><tr key={name}><th scope="row">{name}</th>{dates.map(day=>{
              const p=points.find(p=>p.metric===name&&p.period?.end===day)
              return <td key={day}>{p?<>{financial(p.value,p.unit)} {cite([p.metric_id])}</>:'—'}</td>
            })}</tr>)}</tbody></table>
        })}
        {!annual.length&&<p>Annual revenue and earnings series are unavailable in this snapshot.</p>}
        {report.analysis.filter(item=>item.scope==='fundamental').map((item,i)=><p key={i}>{item.interpretation} {item.uncertainty} {cite(item.references)}</p>)}
      </section>
      {sections.map((section,i)=>{
        const points=report.metrics.filter(p=>section.references.includes(p.metric_id))
        const claims=report.claims.filter(p=>section.references.includes(p.claim_id))
        const important=points.filter(p=>!['annual','quarterly','daily'].includes(p.period?.label??'')||p.kind==='scenario').slice(0,12)
        return <section key={section.specialist}><h2>{i+3}. {title(section.specialist)}</h2><p>{section.objective} · {section.status}</p>
          {section.specialist==='technical'&&prices.length>1&&<ComparisonChart title="Daily session closes" points={prices} names={['Session close']} unit={report.price_history!.currency} frequency="daily"/>}
          {report.analysis.filter(item=>item.scope===section.specialist).map((item,j)=><p key={j}>{item.interpretation} {item.uncertainty} {cite(item.references)}</p>)}
          {!!important.length&&<table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th><th scope="col">Basis</th><th scope="col">Evidence</th></tr></thead><tbody>
            {important.map(p=><tr key={p.metric_id}><th scope="row">{metricName(p.metric)}</th><td>{financial(p.value,p.unit)}</td><td>{p.kind==='scenario'?'Modeled scenario':p.kind==='observed'?'Observed':'Calculated'} · {date(p.period?.end)}</td><td>{cite([p.metric_id])}</td></tr>)}
          </tbody></table>}
          {!!claims.length&&<ul>{claims.map(p=><li key={p.claim_id}>{p.statement} {p.implication} {p.uncertainty} {cite([p.claim_id])}</li>)}</ul>}
        </section>
      })}
      <section><h2>{sourceNumber-1}. Synthesis and research limitations</h2>
        {report.analysis.filter(p=>p.scope==='synthesis'||p.scope==='outlook').map((p,i)=><p key={i}>{p.interpretation} {p.uncertainty} {cite(p.references)}</p>)}
        {report.conflicts.map((p,i)=><p key={i}>{p.description} {cite(p.evidence_ids)}</p>)}
        {!!gaps.length&&<ul>{gaps.map((p,i)=><li key={i}>{p.specialist?title(p.specialist)+' · ':''}{p.reason} {cite(p.evidence_ids)}</li>)}</ul>}
      </section>
      <section><h2>{sourceNumber}. Evidence register</h2><ol>
        {report.evidence.map((item,i)=><li key={item.evidence_id} id={'paper-source-'+(i+1)}><strong>{item.observation}</strong> · {sourceURL(item.source.url)?<a href={sourceURL(item.source.url)}>{item.source.name}</a>:item.source.name} · {date(item.source.published_at??item.source.retrieved_at)}</li>)}
      </ol></section>
      <footer>FinPilot supports research and education. It does not provide investment advice.</footer>
    </article>
  </>
}
