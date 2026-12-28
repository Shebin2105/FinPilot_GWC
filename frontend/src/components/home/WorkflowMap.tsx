import { type CSSProperties, type KeyboardEvent, useEffect, useId, useRef, useState } from 'react'
import {
  ChartCandlestick, CheckCheck, CircleHelp, FileBarChart2, FileCheck2, FileText,
  Layers3, MessageSquare, Newspaper, Pause, Play, RotateCcw, ScanSearch, ShieldAlert,
  StepBack, StepForward, Wallet, Waypoints, type LucideIcon,
} from 'lucide-react'
import type { Job } from '../../types'
import { title } from '../../utils/display'
import '../agents/execution.css'

interface Stage {
  name: string
  icon: LucideIcon
  purpose: string
  tools: string
  input: string
  output: string
  evidence: string
  sample: string
}

const stages = {
  question: {
    name: 'Question', icon: MessageSquare,
    purpose: 'Set the company and the decision you want research to inform. The clarifier checks the scope.',
    tools: 'Research request form', input: 'Your question and optional ticker',
    output: 'A structured research request',
    evidence: 'The question defines what to check. Any figures in it still need support.',
    sample: '“Evaluate Apple (AAPL) margins, valuation, and key risks over a 2-year horizon.”',
  },
  clarifier: {
    name: 'Clarification', icon: CircleHelp,
    purpose: 'Identify missing details. A clear request proceeds to briefing. Ambiguity can pause the run for your answers.',
    tools: 'Request checks and clarification prompts', input: 'Question and any earlier answers',
    output: 'Resolved scope or specific questions',
    evidence: 'User answers narrow the scope. The briefing agent still needs to verify the listing.',
    sample: 'Clear scope → proceeds directly. Missing company or horizon → asks 1–3 targeted questions.',
  },
  briefing: {
    name: 'Briefing', icon: FileText,
    purpose: 'Identify the listing and give the supervisor a shared set of research objectives.',
    tools: 'Company lookup and market data', input: 'Clarified request and ticker hints',
    output: 'Research brief with listing, date and objectives',
    evidence: 'The ticker must match a verified listing. An ambiguous match can require another answer.',
    sample: 'Verified: Apple Inc. · AAPL · NasdaqGS · USD with 5 specialist task briefs.',
  },
  supervisor: {
    name: 'Research supervisor', icon: Waypoints,
    purpose: 'Select specialists for the brief and assign objectives. Independent tasks run in parallel. Dependent tasks wait for earlier findings.',
    tools: 'Task planner and workflow scheduler', input: 'Brief, requirements and execution budget',
    output: 'Prioritized tasks with dependencies',
    evidence: 'Assignments specify what to substantiate. Time, call and token limits can restrict coverage.',
    sample: 'Dispatches 5 parallel specialist lanes under bounded call, timeout, and token limits.',
  },
  fundamental: {
    name: 'Fundamental', icon: Wallet,
    purpose: 'Check earnings, margins and cash generation. Return period-specific findings to the supervisor.',
    tools: 'Market data, statements and financial metrics', input: 'Listing, assignment and fiscal scope',
    output: 'Cited statement figures and calculated ratios',
    evidence: 'Retain the currency, units and fiscal period. Missing inputs can leave a comparison open.',
    sample: 'Annual income, balance sheet & cash flow lines linked to fiscal period evidence IDs.',
  },
  technical: {
    name: 'Technical', icon: ChartCandlestick,
    purpose: 'Describe price direction, volume and momentum over the requested window for supervisor review.',
    tools: 'Market data, price history, indicators and financial metrics', input: 'Ticker, dates and trend objective',
    output: 'Dated market observations and indicators',
    evidence: 'Indicators require enough trading sessions. Historical patterns cannot establish future returns.',
    sample: 'Daily OHLCV window + SMA, EMA, RSI, and MACD computed deterministically.',
  },
  news: {
    name: 'News', icon: Newspaper,
    purpose: 'Identify developments that could affect the company and send dated coverage to the supervisor.',
    tools: 'Market data and news search', input: 'Verified company and coverage window',
    output: 'Sourced developments and possible implications',
    evidence: 'Tie claims to published coverage. Limited results may leave events or sentiment unresolved.',
    sample: 'Recent dated headlines, publishers, and direct article URLs tagged with catalysts.',
  },
  valuation: {
    name: 'Valuation', icon: FileBarChart2,
    purpose: 'Assess observed multiples and model scenarios when the inputs support them. Share assumptions for review.',
    tools: 'Market data, statements, financial metrics and discounted cash flow', input: 'Assignment and available cash flow inputs',
    output: 'Multiples or conditional valuation scenarios',
    evidence: 'Separate sourced inputs from assumptions. A scenario depends on its growth and discount rates.',
    sample: 'P/E & EV multiples alongside explicit DCF discount rate and terminal growth inputs.',
  },
  risk: {
    name: 'Risk', icon: ShieldAlert,
    purpose: 'Look for financial, market, operating and regulatory exposure. A supervisor follow-up can narrow the question to a single gap.',
    tools: 'Market data, statements, price history, news and financial metrics', input: 'Brief, risk objective and any follow-up evidence',
    output: 'Cited risks, implications and coverage gaps',
    evidence: 'State the basis for each exposure. Missing coverage leaves uncertainty about the risk.',
    sample: 'Leverage ratios, volatility/drawdown, and regulatory disclosures—plus retry if incomplete.',
  },
  review: {
    name: 'Supervisor review', icon: ScanSearch,
    purpose: 'Check coverage and conflicting findings. Send an actionable gap back to its specialist while review rounds, follow-ups, time, calls and tokens remain.',
    tools: 'Coverage checks and bounded reassignment', input: 'Plan, findings, evidence and prior gaps',
    output: 'Targeted task or handoff for aggregation',
    evidence: 'Each specialist can retry once. Stop when no eligible gap or budget remains. Unresolved differences stay visible.',
    sample: 'Detects a missing risk disclosure → routes 1 targeted follow-up to Risk before merging.',
  },
  aggregation: {
    name: 'Aggregation', icon: Layers3,
    purpose: 'Combine reviewed findings for the writer. Preserve earlier usable evidence, conflicting observations and partial coverage.',
    tools: 'Structured evidence and claim checks', input: 'Reviewed outputs and source records',
    output: 'Report material with evidence IDs and limitations',
    evidence: 'Keep periods, units and source links attached. Gaps stay explicit when a specialist cannot finish.',
    sample: 'Deduplicates evidence IDs across specialists and surfaces any conflicting numbers.',
  },
  answering: {
    name: 'Your answer', icon: MessageSquare,
    purpose: 'Connect verified findings to the original question, time horizon, risk tolerance and goal.',
    tools: 'Local evidence filters and valuation checks',
    input: 'Reviewed findings and stated preferences',
    output: 'A direct answer with supporting evidence, objections and conditions to monitor',
    evidence: 'One bounded decision. Rebuild from verified evidence if the selection fails validation.',
    sample: 'Direct thesis summary tied to your 2-year horizon, supporting evidence, and counter-risks.',
  },
  report_generation: {
    name: 'Report generation', icon: FileText,
    purpose: 'Explain the findings and open questions. Send the draft to validation, with a structured fallback if drafting fails.',
    tools: 'Narrative generator and deterministic fallback', input: 'Consolidated claims, figures and limitations',
    output: 'Draft summary and analysis with references',
    evidence: 'Use supplied evidence and preserve citations. Incomplete research limits the conclusions.',
    sample: 'Structured sections citing verified evidence IDs while preserving explicit limitations.',
  },
  report_validation: {
    name: 'Validation', icon: CheckCheck,
    purpose: 'Check the draft against the research records before release. A failed check can trigger correction or a fallback.',
    tools: 'Numerical and reference checks', input: 'Draft and structured report material',
    output: 'Validated report, correction request or failure',
    evidence: 'Check cited IDs and numerical support. These checks cannot verify the accuracy of an external provider.',
    sample: 'Verifies every claim points to an existing evidence ID with matching units and figures.',
  },
  workflow: {
    name: 'Final report', icon: FileCheck2,
    purpose: 'Present the validated research with findings, citations and remaining questions for the reader.',
    tools: 'Report reader and evidence inspector', input: 'Validated report and coverage status',
    output: 'A dated research snapshot',
    evidence: 'Trace claims to sources and inspect conflicts. Partial reports can contain gaps. No trades are placed.',
    sample: 'Interactive dossier ready to inspect with clickable citations, charts, and source links.',
  },
} satisfies Record<string, Stage>

type Key = keyof typeof stages
const specialists = ['fundamental', 'technical', 'news', 'valuation', 'risk'] as const
const sequence = [
  ['question', 'A research question enters the workflow.'],
  ['clarifier', 'Clarification resolves any missing details.'],
  ['briefing', 'The brief identifies the listing and objectives.'],
  ['supervisor', 'The supervisor assigns five independent tasks.'],
  ['fundamental', 'All five specialists work in parallel in this example.'],
  ['review', 'Findings and citations return for review.'],
  ['review', 'The supervisor finds a gap in risk coverage.'],
  ['risk', 'Only Risk receives a follow-up assignment.'],
  ['review', 'The supervisor reviews the additional evidence.'],
  ['aggregation', 'Evidence, conflicts and limitations come together.'],
  ['answering', 'The analyst connects the evidence to your question.'],
  ['report_generation', 'The writer drafts a cited analysis.'],
  ['report_validation', 'Figures and citation references are checked.'],
  ['workflow', 'The research report is ready to read.'],
] as const

const spotlights: Record<Key, [string, string]> = {
  question: ['18%', '14%'], clarifier: ['50%', '14%'], briefing: ['82%', '14%'],
  supervisor: ['50%', '33%'],
  fundamental: ['12%', '52%'], technical: ['31%', '52%'], news: ['50%', '52%'], valuation: ['69%', '52%'], risk: ['88%', '52%'],
  review: ['50%', '71%'],
  aggregation: ['13%', '89%'], answering: ['31%', '89%'], report_generation: ['50%', '89%'], report_validation: ['69%', '89%'], workflow: ['87%', '89%'],
}

function history(job: Job, key: Key) {
  return job.events.filter(item => {
    if (key === 'supervisor') return item.stage === 'supervisor' && item.event === 'planned'
    if (key === 'review') return item.stage === 'supervisor' && ['reviewed', 'targeted_research'].includes(item.event)
    if (key === 'clarifier' && item.stage === 'clarification') return true
    return item.stage === key
  })
}

function status(job: Job, key: Key) {
  if (key === 'question') return 'Submitted'
  if (key === 'clarifier' && job.status === 'needs_clarification') return 'Awaiting answers'
  if (key === 'workflow') return job.report_available ? title(job.status) : 'No report'
  const label = job.specialist_statuses?.[key] ?? history(job, key).at(-1)?.event
  return label ? title(label) : 'No event'
}

function Details({ selected, job, id }: { selected: Key; job?: Job; id: string }) {
  const stage = stages[selected]
  const records = job ? history(job, selected) : []
  const tools = new Set(records.flatMap(item => item.event === 'tool_call' && item.code ? [title(item.code)] : []))
  const latest = records.at(-1)
  return <aside id={id} className="flow-details" aria-live="polite" tabIndex={-1}>
    <div key={selected} className="flow-details-body">
      <span className="desk-label">{job ? status(job, selected) : 'Stage guide'}</span>
      <h3><stage.icon size={22} aria-hidden/>{stage.name}</h3>
      <p>{stage.purpose}</p>
      {!job && <div className="flow-sample"><strong>In practice</strong>{stage.sample}</div>}
      <dl>
        <dt>Inputs</dt><dd>{stage.input}</dd>
        <dt>Available tools</dt><dd>{stage.tools}</dd>
        <dt>Output</dt><dd>{stage.output}</dd>
        <dt>Evidence & limits</dt><dd>{stage.evidence}</dd>
      </dl>
      {latest && <small>{records.length} recorded · Last update {new Date(latest.at).toLocaleTimeString()}</small>}
      {!!tools.size && <p>Tools requested · {[...tools].join(', ')}</p>}
    </div>
  </aside>
}

function Branches({ merge, active, recheck }: { merge?: boolean; active?: boolean; recheck?: boolean }) {
  return <svg className={merge ? 'flow-merge' : 'flow-split'} viewBox="0 0 1000 48" preserveAspectRatio="none" aria-hidden>
    {specialists.map((role, index) => {
      const x = index * 200 + 100
      const path = merge ? 'M'+x+' 0 C'+x+' 36 500 12 500 48' : 'M500 0 C500 36 '+x+' 12 '+x+' 48'
      return <path key={role} d={path} pathLength={100} vectorEffect="non-scaling-stroke"/>
    })}
    {specialists.map((role, index) => {
      const x = index * 200 + 100
      const path = merge ? 'M'+x+' 0 C'+x+' 36 500 12 500 48' : 'M500 0 C500 36 '+x+' 12 '+x+' 48'
      const pulseOn = Boolean(active || (recheck && role === 'risk'))
      return <path key={role + '-pulse'} className="flow-wire-pulse" data-active={pulseOn} d={path} pathLength={100} vectorEffect="non-scaling-stroke"/>
    })}
  </svg>
}

interface DiagramProps {
  job?: Job
  selected: Key
  choose: (key: Key) => void
  showRetry?: () => void
  phase?: 'dispatch' | 'return' | 'retry' | 'recheck'
  done?: Set<Key>
  live?: Set<Key>
}

function Diagram({ job, selected, choose, phase, showRetry, done, live }: DiagramProps) {
  const detailId = useId()
  const retries = job?.events.filter(e => e.event === 'targeted_research').map(e => e.task_id?.split(':')[0]).filter(Boolean)
  const [spotX, spotY] = phase === 'dispatch' ? ['50%', '52%'] : spotlights[selected]
  const canvasStyle = { '--spot-x': spotX, '--spot-y': spotY } as CSSProperties
  const jobActive = Boolean(job && ['queued', 'running'].includes(job.status))
  const topActive = !job || (jobActive && Boolean(done?.has('briefing') || live?.has('supervisor')))
  const splitActive = !job || (jobActive && (phase === 'dispatch' || specialists.some(role => live?.has(role))))
  const mergeActive = !job || (jobActive && (phase === 'return' || Boolean(done?.has('review'))))
  const bottomActive = !job || (jobActive && Boolean(done?.has('review') || live?.has('aggregation') || live?.has('answering') || live?.has('report_generation')))
  function node(key: Key) {
    const { name, icon: Icon } = stages[key]
    const isLive = Boolean(live?.has(key))
    const isDone = Boolean(done?.has(key) && key !== selected && !isLive)
    return <button type="button" key={key} data-stage={key} data-done={isDone || undefined} data-live={isLive || undefined}
      aria-controls={detailId} aria-pressed={key === selected} onClick={() => choose(key)}>
      <span className="flow-live-dot" aria-hidden/>
      <Icon size={20} aria-hidden/>{name}
      {job && <small>{status(job, key)}</small>}
    </button>
  }
  return <div className="flow-layout">
    <div className="flow-canvas" data-phase={phase} style={canvasStyle}>
      <div className="flow-row">{node('question')}{node('clarifier')}{node('briefing')}</div>
      <svg className="flow-bend" viewBox="0 0 1000 32" preserveAspectRatio="none" aria-hidden>
        <path d="M833 0 V6 Q833 16 822 16 H511 Q500 16 500 26 V32" pathLength={100}/>
        <path className="flow-wire-pulse" data-active={topActive} d="M833 0 V6 Q833 16 822 16 H511 Q500 16 500 26 V32" pathLength={100}/>
      </svg>
      {node('supervisor')}
      <span className="flow-caption">Parallel specialists</span>
      <Branches active={splitActive}/>
      <div className="flow-branches">{specialists.map(node)}</div>
      <Branches merge active={mergeActive} recheck={phase === 'recheck'}/>
      {node('review')}
      <button type="button" className="flow-loop" aria-controls={detailId} onClick={showRetry ?? (() => choose('review'))}>
        {!job && <svg className="flow-retry" viewBox="0 0 100 112" preserveAspectRatio="none" aria-hidden>
          <path d="M0 111 H95 Q99 111 99 103 V11 Q99 4 95 4 H90 V0" vectorEffect="non-scaling-stroke"/>
        </svg>}
        <RotateCcw size={16} aria-hidden/>
        {job ? retries?.length ? 'Targeted follow-up · '+retries.join(', ') : 'Bounded review policy' : 'Targeted follow-up · Risk ×1'}
      </button>
      <svg className="flow-bend" viewBox="0 0 1000 32" preserveAspectRatio="none" aria-hidden>
        <path d="M500 0 V6 Q500 16 489 16 H136 Q125 16 125 26 V32" pathLength={100}/>
        <path className="flow-wire-pulse" data-active={bottomActive} d="M500 0 V6 Q500 16 489 16 H136 Q125 16 125 26 V32" pathLength={100}/>
      </svg>
      <div className="flow-row">{node('aggregation')}{node('answering')}{node('report_generation')}{node('report_validation')}{node('workflow')}</div>
    </div>
    <Details id={detailId} selected={selected} job={job}/>
  </div>
}

const milestones=[
  ['Question',0],['Brief',2],['Plan',3],['Research',4],['Review',5],['Combine',9],['Report',10],['Ready',12],
] as const

function Demonstration() {
  const [index, setIndex] = useState(0)
  const [playing, play] = useState(false)
  const [visible, setVisible] = useState(false)
  const [inspection, inspect] = useState<Key>()
  const container = useRef<HTMLElement>(null)
  const last = sequence.length - 1
  const [key, caption] = sequence[index]
  const running = playing && visible && index < last
  useEffect(() => {
    if(typeof IntersectionObserver==='undefined'){
      setVisible(true)
      return
    }
    let inView=false
    const sync=()=>setVisible(inView&&!document.hidden)
    const observer=new IntersectionObserver(([entry])=>{
      inView=entry.isIntersecting
      sync()
    },{rootMargin:'-8% 0px'})
    observer.observe(container.current!)
    document.addEventListener('visibilitychange',sync)
    return ()=>{
      observer.disconnect()
      document.removeEventListener('visibilitychange',sync)
    }
  }, [])
  useEffect(() => {
    if (!running) return
    const timer = window.setTimeout(() => setIndex(index + 1), 3600)
    return () => window.clearTimeout(timer)
  }, [running, index])

  function move(next: number, start = false) {
    inspect(undefined)
    setIndex(next)
    play(start)
  }
  function choose(stage: Key) {
    const parallel = specialists.some(role => role === stage)
    move(sequence.findIndex(([name]) => name === (parallel ? 'fundamental' : stage)))
    inspect(stage)
  }
  function handleKeys(event: KeyboardEvent<HTMLElement>) {
    if (event.key === 'ArrowRight' && index < last) {
      event.preventDefault()
      move(index + 1)
    } else if (event.key === 'ArrowLeft' && index > 0) {
      event.preventDefault()
      move(index - 1)
    }
  }
  const pause = playing && index < last
  const current=milestones.filter(([,step])=>step<=index).length-1
  const phase = inspection ? undefined : index === 4 ? 'dispatch' : index === 5 ? 'return' :
    index === 7 ? 'retry' : index === 8 ? 'recheck' : undefined
  const done = new Set<Key>(sequence.slice(0, index).map(([stageKey]) => stageKey))
  if (index >= 5) specialists.forEach(role => done.add(role))
  return <section id="architecture" className="flow-map" data-mode="demo" data-running={running} ref={container} onKeyDown={handleKeys}>
    <header>
      <div><span className="desk-label">Interactive architecture demonstration</span>
        <h2>How FinPilot researches</h2></div>
      <div className="flow-controls" role="group" aria-label="Demonstration playback">
        <button type="button" onClick={() => move(pause || index < last ? index : 0, !pause)}>
          {pause ? <Pause size={16}/> : <Play size={16}/>}{pause ? 'Pause' : 'Play'}
        </button>
        <button type="button" aria-label="Step backward" disabled={!index} onClick={() => move(index - 1)}><StepBack size={17}/></button>
        <button type="button" aria-label="Step forward" disabled={index === last} onClick={() => move(index + 1)}><StepForward size={17}/></button>
        <button type="button" onClick={() => move(0, true)}><RotateCcw size={15}/>Replay</button>
      </div>
    </header>
    <ol className="flow-track" aria-label="Walkthrough stages">
      {milestones.map(([label,step],i)=><li key={label} data-state={i<current?'done':i===current?'current':'next'}>
        <button type="button" aria-current={i===current?'step':undefined} onClick={()=>move(step)}>
          <span>{String(i+1).padStart(2,'0')}</span>{label}
        </button>
      </li>)}
    </ol>
    <div className="flow-readout" role="status">
      <strong>{index + 1} / {sequence.length}</strong>
      <span>{inspection ? 'Exploring '+stages[inspection].name : caption}</span>
      <span className="flow-readout-hint">Click any node · ← / → to step</span>
      {running && <span className="flow-progress" aria-hidden><i key={index}/></span>}
    </div>
    <Diagram selected={inspection ?? key} choose={choose} phase={phase} done={done} showRetry={() => move(7)}/>
  </section>
}

function jobState(job: Job) {
  const done = new Set<Key>(['question'])
  const live = new Set<Key>()
  const running = ['queued', 'running'].includes(job.status)
  const evs = job.events
  const has = (stage: string, kind?: string) => evs.some(e => e.stage === stage && (!kind || e.event === kind))
  if (job.status !== 'needs_clarification' && (has('clarifier') || has('clarification') || job.brief)) done.add('clarifier')
  if (job.brief || has('briefing', 'complete')) done.add('briefing')
  if (has('supervisor', 'planned')) done.add('supervisor')
  specialists.forEach(role => {
    const rev = job.specialist_statuses?.[role]
    const roleEvents = evs.filter(e => e.stage === role)
    const last = roleEvents.at(-1)
    if (rev || (last && ['complete', 'partial', 'failed', 'skipped'].includes(last.event))) done.add(role)
    else if (running && last) live.add(role)
  })
  if (has('supervisor', 'reviewed')) done.add('review')
  for (const stage of ['aggregation', 'answering', 'report_generation', 'report_validation'] as const) {
    if (evs.some(e => e.stage === stage && ['complete', 'completed', 'drafted', 'validated', 'partial'].includes(e.event))) done.add(stage)
  }
  if (job.report_available) done.add('workflow')
  if (job.status === 'needs_clarification') live.add('clarifier')
  else if (running && !live.size) {
    const raw = evs.at(-1)?.stage
    const mapped = (raw === 'clarification' ? 'clarifier' : raw) as Key | undefined
    if (mapped && mapped in stages && !done.has(mapped)) live.add(mapped)
    else if (!done.has('clarifier')) live.add('clarifier')
    else if (!done.has('briefing')) live.add('briefing')
    else if (!done.has('supervisor')) live.add('supervisor')
  }
  const phase: DiagramProps['phase'] = live.size > 1 ? 'dispatch' : live.has('risk') && has('supervisor', 'targeted_research') ? 'retry' : undefined
  return { done, live, phase }
}

function RecordedWorkflow({ job }: { job: Job }) {
  const [selected, select] = useState<Key>('supervisor')
  const { done, live, phase } = jobState(job)
  return <section className="flow-map" data-mode="job" data-running={['queued', 'running'].includes(job.status)}>
    <header><h2>Recorded workflow</h2><span>Job · {title(job.status)}</span></header>
    <Diagram selected={selected} choose={select} job={job} done={done} live={live} phase={phase}/>
  </section>
}

export function WorkflowMap({ job }: { job?: Job }) {
  return job ? <RecordedWorkflow job={job} key={job.id}/> : <Demonstration/>
}
