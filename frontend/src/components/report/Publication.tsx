import { date, metricName, financial, roleLabels } from '../../utils/reportFormat'
import type { ReactNode } from 'react'
import type { Report } from '../../types'
import { title } from '../../utils/display'
import { frequencyData, signed, yearlyChange } from '../../utils/financial'
import './synthesis.css'

type CopyProps = {report:Report; cite:(references:string[])=>ReactNode; paper?:boolean}
const topics:Record<string,string>={
  fundamental:'Business performance',technical:'Price and trading',news:'Recent developments',
  valuation:'Valuation',risk:'Main risks',
}

function statedHorizon(question: string): string | undefined {
  const units = new Map([['one',1],['two',2],['three',3],['five',5],['six',6],['twelve',12]])
  const explicit = /\b(one|two|three|five|six|twelve|[1-9]\d?)[ -](year|month)s?\s+(?:investment horizon|research (?:review|horizon|outlook)|investment outlook|forward outlook)\b/gi
  const choices = new Set<string>()
  for (const match of question.matchAll(explicit)) {
    const before = question.slice(0, match.index).trim()
    if (/\b(?:past|last|prior|previous|trailing|historical|excluding|not a)$/i.test(before)) continue
    const n = units.get(match[1].toLowerCase()) ?? Number(match[1])
    choices.add(n + ' ' + match[2].toLowerCase() + (n === 1 ? '' : 's'))
  }
  return choices.size === 1 ? [...choices][0] : undefined
}

export function request(report:Report,saved=''){
  const objectives=(report.brief.objectives??[]).filter(Boolean).join(' · ')
  const text=saved.trim()
  const original=text===objectives || text===report.brief.company && !objectives ? '' : text
  const suffix=original.match(/ Research horizon: (3 months|6 months|12 months|3 years)\.$/)
  const trimmed=suffix ? original.slice(0,suffix.index) : original
  const priorities=trimmed.match(/ Research priorities: ((?:Fundamentals|Price trends|News|Valuation|Risks)(?:, (?:Fundamentals|Price trends|News|Valuation|Risks))*)\.$/)
  const question=priorities ? trimmed.slice(0,priorities.index) : trimmed
  return {question,objectives,labels:priorities?.[1].split(', ')??[],horizon:suffix?.[1]||report.brief.investment_horizon||statedHorizon(question)}
}

export function historyLabel(report:Report){
  const sessions=report.price_history?.points?.map(point=>point.day)??[]
  const endpoints=report.metrics.flatMap(p=>p.metric==='Unadjusted closing price' && p.period?.end && p.value!=null ? [p.period.end] : [])
  const days=[...new Set(sessions.length?sessions:endpoints)].filter(day=>
    /^\d{4}-\d{2}-\d{2}$/.test(day)&&Number.isFinite(Date.parse(day))&&
    new Date(day).toISOString().startsWith(day)&&(!report.brief.as_of || day<=report.brief.as_of)
  ).sort()
  if(!days.length)return 'No dated price history'
  const window=days.length===1?date(days[0]):date(days[0])+' – '+date(days.at(-1))
  return window+(sessions.length?' · '+days.length+' sessions':' · saved observations')
}

export function ResearchRequest({report,query}:{report:Report;query?:string}){
  const {question,objectives,labels,horizon}=request(report,query)
  const hasPrices=report.sections?.some(s=>s.specialist==='technical')||report.price_history?.points?.length
  const showObjective=!report.publication&&objectives&&objectives!==question
  const labelsToShow = labels.length ? labels : roleLabels(report)
  return <div className="publication-request">
    <div className="request-subject">
      {question && <><span>Research question</span><h2>{question}</h2></>}
      {showObjective && (question
        ? <details><summary>Research objectives</summary><p>{objectives}</p></details>
        : <><span>Research objectives</span><h2>{objectives}</h2></>)}

      {!!labelsToShow.length&&<div className="request-tags"><b>Priorities</b>{labelsToShow.map(label=><span key={label}>{label}</span>)}</div>}
    </div>
    <dl>
      {horizon && <div><dt>Requested horizon</dt><dd>{horizon}</dd></div>}
      <div><dt>Research cutoff</dt><dd>{date(report.brief.as_of)}</dd></div>
      {hasPrices?<div><dt>Price evidence</dt><dd>{historyLabel(report)}</dd></div>:null}
    </dl>
  </div>
}

export { Briefing } from './Briefing'
export { SpecialistText } from './SpecialistText'

const connectionNames:Record<string,string>={
  risk_context:'Risk exposure and related findings',
  valuation_context:'Valuation in context',
  different_periods:'Different reporting periods',
  reviewed_conflict:'Unresolved disagreement',
}

function RelatedEvidence({report,cite,paper}:CopyProps){
  const groups=new Map((report.insights??[])
    .filter(item=>item.kind!=='observed_change' && new Set(item.references).size>1)
    .map(item=>[JSON.stringify([item.kind,[...item.references].sort()]),item]))
  if(!groups.size)return null
  const metrics=new Map(report.metrics.map(point=>[point.metric_id,point]))
  const claims=new Map(report.claims?.map(claim=>[claim.claim_id,claim]))
  return <div className="close-links">
    <h3>Related evidence</h3>
    {Array.from(groups,([key,item])=>{
      const roles=report.sections.filter(section=>item.references.some(id=>section.references.includes(id)))
      const names=new Set(item.references.flatMap(id=>metrics.get(id)?.metric??[]))
      const label=connectionNames[item.kind]??'Linked findings'
      return <details key={key} open={paper}>
        <summary>{label}{names.size>0&&' · '+[...names].map(metricName).join(' / ')}</summary>
        {item.references.map(id=>{
          const point=metrics.get(id)
          const claim=claims.get(id)
          if(point)return <p key={id}>{metricName(point.metric)} · {financial(point.value,point.unit)}
            {point.period?.end&&' · '+date(point.period.end)}{point.kind==='scenario'&&' · Hypothetical scenario'}</p>
          if(claim)return <p key={id}>{claim.statement} {claim.uncertainty}</p>
          return null
        })}
        <div className="close-origins">
          {roles.map(({specialist})=><a key={specialist} href={'#'+specialist}>{title(specialist)}</a>)}
          {cite(item.references)}
        </div>
      </details>
    })}
  </div>
}

// Only compare operating measures with an explicit saved comparison and matching fiscal periods.
function operatingChanges(report:Report){
  const focus=['Revenue','Net margin','Operating cash flow','Free cash flow']
  const annual=frequencyData(report.metrics.filter(point=>point.kind!=='scenario'),focus,'annual')
  return focus.flatMap(name=>{
    const point=annual.filter(item=>item.metric===name).at(-1)
    if(!point)return []
    const change=yearlyChange(report,point)
    if(!change || !Number.isFinite(change.amount) || Math.abs(change.amount)<0.005)return []
    const prior=change.prior
    const comparison=report.comparisons?.find(({references})=>references[0]===prior.metric_id&&references[1]===point.metric_id)
    if(!comparison || Math.sign(Number(comparison.difference))!==Math.sign(change.amount))return []
    return [{name,change,point,prior}]
  })
}

type Finding={role:string;text:string;references:string[];qualification?:string}
function specialistFindings(report:Report){
  const findings:Finding[]=[]
  const monitor:Finding[]=[]
  const risks:Finding[]=[]
  const claims=new Map(report.claims?.map(claim=>[claim.claim_id,claim]))
  const seen=new Set<string>()
  for(const section of report.sections){
    const role=section.specialist
    const notes=report.analysis.filter(note=>note.scope===role && note.interpretation.trim())
    const records=section.references.flatMap(id=>claims.get(id)??[])
    const risk=records.find(claim=>claim.risk_category||claim.severity)
    const first=records[0]
    const finding=notes[0]
    if(risk){
      risks.push({role,text:risk.statement,references:[risk.claim_id],qualification:risk.uncertainty})
    }
    if(finding){
      findings.push({role,text:finding.interpretation,references:finding.references,qualification:finding.uncertainty})
    }else if(first && first!==risk){
      findings.push({role,text:first.statement,references:[first.claim_id],qualification:first.uncertainty})
    }
    const candidates=[
      ...notes.map(note=>({text:note.uncertainty,references:note.references})),
      ...records.map(claim=>({text:claim===risk?claim.implication:claim.uncertainty,references:[claim.claim_id]})),
    ]
    const candidate=candidates.find(item=>item.text?.trim() && !seen.has(item.text))
    if(candidate?.text){
      seen.add(candidate.text)
      monitor.push({role,text:candidate.text,references:candidate.references})
    }
  }
  return {findings,monitor,risks}
}

type Gap=Report['limitations'][number]
function EvidenceLimits({report,cite,paper}:CopyProps){
  const groups=new Map<string,Map<string,Gap[]>>()
  for(const gap of report.limitations){
    const role=gap.rejected_claim||gap.item==='structured_summary'?'Validation notes':gap.specialist||'Research'
    const grouped=groups.get(role)??new Map<string,Gap[]>()
    const key=JSON.stringify([gap.specialist,gap.reason,[...gap.evidence_ids].sort()])
    const entries=grouped.get(key)??[]
    entries.push(gap)
    grouped.set(key,entries)
    groups.set(role,grouped)
  }
  if(!groups.size)return null
  return <div className="close-limits">
    <h3>Evidence limitations</h3>

    {Array.from(groups,([role,grouped])=><details key={role} open={paper}>
      <summary>{title(role)} · {grouped.size} {grouped.size===1?'note':'notes'}</summary>
      <ul>{Array.from(grouped,([key,items])=>{
        const first=items[0]
        const fields=new Set(items.map(item=>item.item).filter(name=>/^\d{4}-\d{2}-\d{2} /.test(name)))
        return <li key={key}>
          {role==='Validation notes'&&first.specialist&&<b>{title(first.specialist)} · </b>}
          {first.reason} {fields.size>0 ? <span>({[...fields].map(title).join(', ')})</span> :
            items.length>1 && <span>({items.length} records)</span>} {cite(first.evidence_ids)}
        </li>
      })}</ul>
    </details>)}
  </div>
}

export function Synthesis({report,cite,paper,query}:CopyProps&{query?:string}){
  const {question,objectives,horizon}=request(report,query)
  const lead=report.executive_summary.find(item=>['Overall takeaway','Overall assessment'].includes(item.topic)&&item.text.trim())
  const notes=report.analysis.filter(item=>item.scope==='synthesis'&&item.interpretation.trim())
  const outlook=report.analysis.filter(item=>item.scope==='outlook'&&item.interpretation.trim())
  const linked=report.insights?.some(item=>item.kind!=='observed_change'&&new Set(item.references).size>1)
  const {findings,monitor,risks}=specialistFindings(report)
  const changes=operatingChanges(report)
  const rising=changes.filter(row=>row.change.amount>0)
  const falling=changes.filter(row=>row.change.amount<0)
  const qualifications=notes.filter(item=>item.uncertainty?.trim())
  const hasCautions=falling.length+qualifications.length+risks.length+report.conflicts.length>0
  const historical=historyLabel(report)
  const showPrices=report.sections.some(section=>section.specialist==='technical')||historical!=='No dated price history'
  function comparisonRows(rows:typeof changes){
    return rows.map(({point,prior,name,change})=><div className="close-change" key={name}>
      <span>{name}</span>
      <strong>{signed(change.amount,change.unit)} {cite([prior.metric_id,point.metric_id])}</strong>
      <small>Years ended {date(prior.period?.end)} and {date(point.period?.end)}</small>
    </div>)
  }
  function findingRow(item:Finding){
    return <div className="close-finding" key={item.role}>
      <a href={'#'+item.role}>{topics[item.role]??title(item.role)}</a>
      <p>{item.text} {cite(item.references)}</p>
      {item.qualification&&<p className="close-note">{item.qualification}</p>}
    </div>
  }
  return <div className="research-close">
    <div className="close-request">
      <strong>{[report.brief.company,report.brief.ticker].filter(Boolean).join(' · ')}</strong>
      {(question||objectives)&&<p><b>{question?'Research question':'Research objectives'}</b> {question||objectives}</p>}
    </div>
    <div className="close-assessment">
      <h3>Overall assessment</h3>
      {notes.map((note,i)=><p key={i}>{note.interpretation} {cite(note.references)}</p>)}
      {!notes.length && (lead?<p>{lead.text} {cite(lead.references)}</p>:<p>{report.summary||'No overall assessment was supplied.'}</p>)}
    </div>
    <div className="close-balance">
      {!!rising.length&&<div className="close-support">
        <h3>Supporting findings</h3>
        {comparisonRows(rising)}
        {report.sections.some(section=>section.specialist==='fundamental')&&<a href="#fundamental">Review operating results</a>}
      </div>}
      {hasCautions&&<div className="close-caution">
        <h3>Counterbalancing findings</h3>
        {comparisonRows(falling)}
        {qualifications.map((note,i)=><p key={i}>{note.uncertainty} {cite(note.references)}</p>)}
        {risks.map(findingRow)}
        {report.conflicts.map((item,i)=><p key={i}><b>Conflicting evidence</b> {item.description} {cite(item.evidence_ids)}</p>)}
      </div>}
    </div>
    {!!findings.length&&<details open={paper||(!changes.length&&!notes.length)}>
      <summary>Saved findings</summary>
      {findings.map(findingRow)}
    </details>}
    <RelatedEvidence report={report} paper={paper} cite={cite}/>
    {!notes.length&&!linked&&<p className="close-note">The research established no separate cross-specialist conclusion. Evaluate the individual findings independently.</p>}
    {!notes.length&&linked&&<p className="close-note">The report links these records without a separate interpretation.</p>}
    <div className="close-outlook">
      <h3>Research outlook</h3>
      <dl>
        {horizon && <div><dt>Requested horizon</dt><dd>{horizon}</dd></div>}
        {showPrices&&<div><dt>Historical price evidence</dt><dd>{historical}</dd></div>}
      </dl>
      {outlook.map((note,i)=><div key={i}><p>{note.interpretation} {cite(note.references)}</p>
        {note.uncertainty&&<p className="close-note">{note.uncertainty}</p>}</div>)}
      {report.outlook&&!outlook.some(note=>note.interpretation===report.outlook)&&<p>{report.outlook}</p>}
      <p className="close-note">{horizon?
        'Historical observations alone cannot establish whether these findings extend over '+horizon+'.':
        'No research horizon was recorded. The timing of potential outcomes remains uncertain.'}</p>
    </div>
    {!!monitor.length&&<div className="close-monitor">
      <h3>Factors to monitor</h3>
      {monitor.map(findingRow)}
    </div>}
    <EvidenceLimits report={report} paper={paper} cite={cite}/>
  </div>
}
