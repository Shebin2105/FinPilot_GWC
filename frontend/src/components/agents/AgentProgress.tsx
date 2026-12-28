import { Activity, ChartCandlestick, Check, Layers3, Newspaper, ScanLine, ShieldAlert, Wallet } from 'lucide-react'
import { Status } from '../ui/Status'
import type { Event, Job } from '../../types'
import { title } from '../../utils/display'
import { useEffect, useState } from 'react'

const roles = [
  ['fundamental','Statements and financial performance',Wallet], ['technical','Price history and market momentum',ChartCandlestick],
  ['news','Developments and catalysts',Newspaper], ['valuation','Multiples and scenario assumptions',ScanLine],
  ['risk','Financial and business exposure',ShieldAlert],
] as const
const activity = (event: Event) => event.event === 'tool_call' ? 'Tool requested · ' + title(event.code ?? 'financial data') :
  event.event === 'model_call' ? 'Model request' : event.event === 'targeted_research' ? 'Targeted follow-up requested' : title(event.event)
const phases = [
  {label:'Clarification', stages:['clarifier','clarification']},
  {label:'Brief & plan', stages:['briefing','supervisor'], event:'planned'},
  {label:'Parallel research', stages:roles.map(role=>role[0])},
  {label:'Review & follow-up', stages:['supervisor'], event:'reviewed'},
  {label:'Aggregation', stages:['aggregation']},
  {label:'Your answer', stages:['answering']},
  {label:'Report generation', stages:['report_generation']},
  {label:'Report validation', stages:['report_validation'], event:'validated'},
]
export default function AgentProgress({job}: {job: Job}) {
  const events = job.events
  const [selected,select]=useState('supervisor')
  const history=events.filter(event=>event.stage===selected||(event.event==='targeted_research'&&event.task_id?.startsWith(selected)))
  const start=Date.parse(job.created_at)
  const offset=(event:Event)=>Date.parse(event.at)-start
  const running = ['queued','running'].includes(job.status)
  const [now,setNow]=useState(Date.now)
  useEffect(()=>{
    if(!running)return
    const timer=window.setInterval(()=>setNow(Date.now()),1000)
    return ()=>clearInterval(timer)
  },[running])
  const end=job.finished_at??(!running?events.at(-1)?.at:undefined)
  const seconds=Math.max(0,Math.floor(((end?Date.parse(end):now)-Date.parse(job.created_at))/1000))
  const duration=Math.max(1,seconds*1000,...events.map(offset))
  const position=(event:Event)=>Math.max(0,Math.min(100,offset(event)/duration*100))
  const groups=new Map<string,Event[]>()
  events.forEach(event=>{
    const key=event.task_id??event.stage
    groups.set(key,[...(groups.get(key)??[]),event])
  })
  const finishedRoles = roles.filter(([role]) => {
    const reviewed = job.specialist_statuses?.[role]
    const last = events.filter(e => e.stage === role).at(-1)
    return Boolean(reviewed || (last && ['complete','partial','failed','skipped'].includes(last.event)))
  }).length
  const latestStage = events.at(-1)?.stage
  return <section className="agent-progress"><div className="section-head"><div><h2>Research activity</h2><p>{running ? `${finishedRoles}/5 specialists finished · ` : ''}{Math.floor(seconds/60)}m {seconds%60}s elapsed{job.evidence_count!=null?' · '+job.evidence_count+' evidence records':''}{job.claim_count!=null?' · '+job.claim_count+' validated claims':''}{job.usage?.measured_tokens?' · '+job.usage.measured_tokens.toLocaleString()+' measured tokens':''}</p></div><Status status={job.status}/></div>
    <ol className="workflow-stages dossier-panel" aria-label="Workflow stages">{phases.map(phase=>{
      const active=events.filter(event=>phase.stages.includes(event.stage)&&(!phase.event||event.event===phase.event))
      const last=active.at(-1)
      const done = Boolean(last && ['complete','validated','planned','reviewed','completed','drafted'].includes(last.event))
      const isLive = running && !done && (Boolean(last) || Boolean(latestStage && phase.stages.includes(latestStage)))
      return <li key={phase.label} className={last?'recorded':''} data-stage-state={isLive?'active':done?'done':'idle'}>{done?<Check size={14}/>:<Layers3 size={14}/>}<span>{phase.label}<small>{last ? new Date(last.at).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}) : isLive ? 'In progress…' : 'No recorded event'}</small></span></li>
    })}</ol>
    <div className="execution-board">
    <div className="execution-lanes">
      <div className="lane-caption"><h3>Specialist activity</h3><small>Bars show task duration. Marks show events.</small></div>
      {roles.map(([role, description, Icon]) => {
      const updates = events.filter(event => event.stage === role)
      const last = updates.at(-1)
      const followups = events.filter(event => event.event === 'targeted_research' && event.task_id?.startsWith(role))
      const followup = followups.at(-1)
      const latest = followup && (!last || followup.at > last.at) ? followup : last
      const reviewed = job.specialist_statuses?.[role]
      const status = reviewed ?? (latest && ['complete','partial','failed'].includes(latest.event) ? latest.event : latest && running ? 'running' : running ? 'queued' : 'skipped')
      const retained = reviewed && reviewed !== 'failed' && latest?.event === 'failed'
      const isLaneLive = status === 'running'
      return <button type="button" key={role} className="event-lane" data-running={isLaneLive || undefined} aria-pressed={selected===role} onClick={()=>select(role)} title={description}>
        <span><Icon size={15}/>{title(role)}</span>
        <span className="event-track" aria-hidden="true">
          {updates.filter(e=>e.event==='specialist_started'&&e.task_id).map(begin=>{
            const finish=groups.get(begin.task_id!)?.find(e=>e.stage===role&&['complete','partial','failed','skipped'].includes(e.event))
            if(!finish&&!running)return null
            const left=position(begin)
            return <b key={begin.task_id} data-live={!finish && running || undefined} style={{left:left+'%',width:Math.max(0,(finish?position(finish):100)-left)+'%'}}/>
          })}
          {[...updates,...followups].map((event,i)=><i key={i} data-event={event.event} style={{left:position(event)+'%'}}/>)}
        </span>
        <Status status={status}/>
        <small>{retained ? 'Earlier evidence retained' : latest ? activity(latest) : running ? 'Waiting for assignment' : job.report_available && !reviewed ? 'Outside this research scope' : 'No execution events recorded'}
          {followups.length>0&&' · '+followups.length+' targeted follow-up'+(followups.length===1?'':'s')}</small>
      </button>
    })}
    <div className="lane-caption"><small>0 s</small><small>Time from submission</small><small>{(duration/1000).toFixed(1)} s</small></div>
    </div>
    <aside>
      <button className="text-button" aria-pressed={selected==='supervisor'} onClick={()=>select('supervisor')}>Supervisor reviews · {events.filter(e=>e.event==='reviewed').length}</button>
      <h3>{selected==='supervisor'?'Supervisor':title(selected)}</h3>
      {!history.length&&<p>No recorded activity.</p>}
      <ol>{history.slice().reverse().map((event,i)=><li key={i}>
        <time dateTime={event.at}>+{(offset(event)/1000).toFixed(1)}s</time>
        {activity(event)}{event.event==='targeted_research'&&event.task_id&&' · '+title(event.task_id.split(':')[0])}
      </li>)}</ol>
    </aside>
    </div>
    {groups.size > 0 && <details className="panel timeline"><summary><Activity size={16}/> Execution log by stage and attempt</summary>
      {[...groups.entries()].reverse().map(([key,updates])=>{
        const last=updates.at(-1)!
        const member=updates.find(event=>roles.some(role=>role[0]===event.stage))
        const count=updates.filter(event=>event.event==='tool_call').length
        return <details className="execution-group" key={key}><summary>{title(member?.stage??last.stage)}{last.iteration!=null?' · Iteration '+(last.iteration+1):''} <small>{activity(last)} · {count} tool requests</small></summary>
          <ol>{updates.filter((event,i)=>event.event!=='model_call'||updates.findIndex(item=>item.event==='model_call')===i).map((event,index) => <li key={event.at + index}><strong>{title(event.stage)}</strong><span>{activity(event)}</span><time dateTime={event.at}>{new Date(event.at).toLocaleTimeString()}</time></li>)}</ol></details>
      })}
    </details>}
  </section>
}
