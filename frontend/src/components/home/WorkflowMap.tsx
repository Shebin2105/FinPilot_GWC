import {useState} from 'react'
import {ArrowDown, ArrowRight, CheckCheck, ChartCandlestick, FileBarChart2, FileCheck2, FileText, GitBranch, HelpCircle, Layers3, MessageSquare, Newspaper, RotateCcw, ShieldAlert, Wallet} from 'lucide-react'

const input=[
  ['Question',MessageSquare,'Start with a company, question and optional investment horizon.','Request · User question and optional ticker'],
  ['Clarification',HelpCircle,'Pause and ask the user when a key requirement is missing or ambiguous.','Output · Clarified scope and answers'],
  ['Briefing',FileText,'Resolve the listing and turn the request into objectives, requirements and research context.','Tools · Company search and market quote'],
  ['Supervisor',GitBranch,'Build a bounded plan and dispatch the specialists needed for the request.','Output · Work assignments and evidence requirements'],
] as const
const roles=[
  ['Fundamental',Wallet,'Research earnings, financial statements and profitability.','Tools · Financial statements and calculator'],
  ['Technical',ChartCandlestick,'Evaluate trends, volume and price movements over dated sessions.','Tools · Historical prices and technical indicators'],
  ['News & sentiment',Newspaper,'Find dated developments and distinguish company news from broader coverage.','Tools · Company news search'],
  ['Valuation',FileBarChart2,'Review observed multiples and calculate scenarios when assumptions are supported.','Tools · Market data, statements and calculator'],
  ['Risk',ShieldAlert,'Assess market, financial, business and regulatory exposures where evidence supports them.','Tools · Statements, price data and news'],
] as const
const output=[
  ['Supervisor review',RotateCcw,'Evaluate gaps and conflicting conclusions. Assign targeted follow-up research within the configured limits.','Output · Reviewed findings, remaining gaps and targeted tasks'],
  ['Aggregation',Layers3,'Combine structured findings while preserving their source records and reporting periods.','Output · Consolidated evidence and comparable metrics'],
  ['Report generation',FileBarChart2,'Explain what the evidence supports and surface material limitations.','Output · Executive overview and research sections'],
  ['Validation',CheckCheck,'Check numerical claims, periods and citation references before publication.','Output · Verified narrative or deterministic fallback'],
  ['Final report',FileCheck2,'Present the research, source references, disagreements and coverage.','Output · Research snapshot with citations'],
] as const

export function WorkflowMap(){
  const [selected,select]=useState<string>('Supervisor')
  const node=[...input,...roles,...output].find(item=>item[0]===selected)!
  function buttons(items:ReadonlyArray<(typeof input|typeof roles|typeof output)[number]>,directional:boolean){
    return items.map(([name,Icon],i)=><div className="graph-node" key={name}><button type="button" aria-pressed={selected===name} aria-controls="workflow-detail" onClick={()=>select(name)}><Icon size={19}/>{name}</button>
      {directional&&i<items.length-1&&<ArrowRight className="graph-arrow" aria-hidden="true" size={15}/>}</div>)
  }
  return <section className="dossier-panel workflow-map" id="architecture">
    <div className="dossier-heading"><div><h2>How FinPilot researches</h2><p>Explore the workflow and the evidence each stage produces.</p></div></div>
    <div className="graph-step">{buttons(input,true)}</div>
    <div className="graph-connector"><ArrowDown aria-hidden="true" size={17}/><span>Independent research runs in parallel</span></div>
    <div className="graph-step graph-roles">{buttons(roles,false)}</div>
    <div className="graph-connector"><ArrowDown aria-hidden="true" size={17}/><span>Findings return to the supervisor</span></div>
    <div className="graph-step">{buttons(output,true)}</div>
    <button type="button" className="graph-loop" aria-controls="workflow-detail" onClick={()=>select('Supervisor review')}><RotateCcw size={15}/> Targeted follow-up returns to the relevant specialist</button>
    <div className="graph-detail" id="workflow-detail" aria-live="polite"><h3>{node[0]}</h3><p>{node[2]}</p><small>{node[3]}</small></div>
  </section>
}
