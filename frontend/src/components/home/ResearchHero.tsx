import { useEffect, useId, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity, ArrowDown, ArrowRight, ArrowUpRight, Calculator, ChartCandlestick,
  Landmark, Newspaper, Pause, Play, ShieldCheck,
} from 'lucide-react'

const width = 500
const height = 360
const center = { x: width / 2, y: height / 2 }

const specialists = [
  {
    label: 'Fundamentals',
    icon: Landmark,
    x: 250, y: 43,
    curve: 'C250 110 250 120 250 142',
    ticker: 'AAPL',
    question: 'How has Apple’s operating cash flow changed over the past three fiscal years?',
  },
  {
    label: 'Technicals',
    icon: ChartCandlestick,
    x: 427, y: 125,
    curve: 'C350 125 372 180 288 180',
    ticker: 'INFY.NS',
    question: 'How has trading volume tracked the price of Infosys on the NSE over six months?',
  },
  {
    label: 'News',
    icon: Newspaper,
    x: 360, y: 289,
    curve: 'C296 289 333 217 279 206',
    ticker: 'MSFT',
    question: 'What themes and shifts in sentiment appear in recent coverage of Microsoft?',
  },
  {
    label: 'Valuation',
    icon: Calculator,
    x: 140, y: 289,
    curve: 'C204 289 167 217 221 206',
    ticker: 'TCS.NS',
    question: 'How sensitive is a valuation of TCS on the NSE to growth and discount rates?',
  },
  {
    label: 'Risk',
    icon: ShieldCheck,
    x: 73, y: 125,
    curve: 'C150 125 128 180 212 180',
    ticker: 'NVDA',
    question: 'Which regulatory and supply chain risks could affect NVIDIA’s operations?',
  },
]

type Specialist = typeof specialists[number]

function stagger(index: number): CSSProperties {
  return { animationDelay: index * 120 + 'ms' }
}

function nodeStyle(node: Specialist, index: number): CSSProperties {
  return {
    left: node.x / width * 100 + '%',
    top: node.y / height * 100 + '%',
    ...stagger(index),
  }
}

function useDiagramPlayback() {
  const diagram = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false)
  const [paused, setPaused] = useState(false)

  useEffect(() => {
    const element = diagram.current
    if (!element) return
    let inView = typeof IntersectionObserver === 'undefined'
    const sync = () => setVisible(inView && !document.hidden)
    const observer = inView ? null : new IntersectionObserver(entries => {
      inView = entries[entries.length - 1].isIntersecting
      sync()
    })
    observer?.observe(element)
    document.addEventListener('visibilitychange', sync)
    sync()
    return () => {
      observer?.disconnect()
      document.removeEventListener('visibilitychange', sync)
    }
  }, [])

  return {
    diagram,
    paused,
    playing: visible && !paused,
    toggle: () => setPaused(previous => !previous),
  }
}

function Convergence({ selected }: { selected?: Specialist }) {
  const id = useId()
  return <svg className="research-circuit" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
    <defs>
      <linearGradient id={id} x1="0" x2="0.8" y1="0" y2="1">
        <stop stopColor="var(--accent)" stopOpacity=".24" />
        <stop offset="1" stopColor="var(--accent)" stopOpacity=".03" />
      </linearGradient>
    </defs>
    <g className="research-rings" transform={`translate(${center.x} ${center.y})`}>
      <ellipse rx="186" ry="137" strokeDasharray="2 6" />
      <circle r="104" />
      <circle r="74" strokeDasharray="1 5" />
      {Array.from({ length: 24 }, (_, tick) => (
        <line key={tick} transform={`rotate(${tick * 15})`} y1="104" y2={tick % 3 ? 108 : 114} />
      ))}
    </g>
    {specialists.map((node, index) => {
      const path = `M${node.x} ${node.y} ${node.curve}`
      const delay = stagger(index)
      return <g className="research-track" data-selected={selected === node} key={node.label}>
        <path d={path} />
        <path d={path} style={delay} className="research-flow" pathLength="100" />
        <path d={path} style={delay} className="research-signal" pathLength="100" />
      </g>
    })}
    <path className="research-price" pathLength="100"
      d="M6 248 L28 237 36 240 56 222 70 230 78 221 86 225 116 196 127 200 135 194
         150 206 161 199 174 205 191 184 200 188 215 177 250 180 286 171 302 163
         316 168 333 146 344 152 352 143 372 162 388 159 406 177 416 172 429 182
         442 164 450 169 463 155 472 160 494 135" />
    <g className="research-core" transform={`translate(${center.x} ${center.y})`}>
      <g className="research-pulse">
        <circle r="56" fill={`url(#${id})`} stroke="currentColor" strokeOpacity=".35" />
        <rect x="-40" y="-40" width="80" height="80" rx="22" fill="var(--surface)" />
        <rect x="-40" y="-40" width="80" height="80" rx="22" fill={`url(#${id})`} stroke="currentColor" />
        <Activity x="-24" y="-24" size={48} strokeWidth={1.8} />
      </g>
    </g>
  </svg>
}

function QuestionPreview({ specialist }: { specialist?: Specialist }) {
  if (!specialist) {
    return <div className="research-hint">
      <strong>Explore the five specialists</strong>
      Select a role to see a sample research question.
    </div>
  }
  const query = new URLSearchParams({ q: specialist.question, t: specialist.ticker })
  return <div className="research-example">
    <span>{specialist.question}</span>
    <Link to={`/analysis?${query}`}>
      Edit this question <ArrowUpRight size={14} aria-hidden="true" />
    </Link>
  </div>
}

function ResearchDiagram() {
  const { diagram, paused, playing, toggle } = useDiagramPlayback()
  const [selected, setSelected] = useState<Specialist>()
  const previewId = useId()
  const playbackLabel = paused ? 'Resume illustration' : 'Pause illustration'

  function navigate(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const count = specialists.length
    let next: number
    switch (event.key) {
      case 'ArrowUp':
      case 'ArrowLeft':
        next = (index + count - 1) % count
        break
      case 'ArrowDown':
      case 'ArrowRight':
        next = (index + 1) % count
        break
      case 'Home':
        next = 0
        break
      case 'End':
        next = count - 1
        break
      case 'Escape':
        setSelected(undefined)
        return
      default:
        return
    }
    event.preventDefault()
    diagram.current?.querySelectorAll('button')[next]?.focus()
  }

  return <figure className="research-illustration" aria-label="Illustration of how five specialists contribute to one report">
    <div className="research-network" ref={diagram} data-playing={playing}
      role="group" aria-label="Select a specialist to explore a sample question">
      <Convergence selected={selected} />
      {specialists.map((node, index) => (
        <button type="button" key={node.label} className="research-node"
          aria-pressed={selected === node} aria-controls={previewId}
          style={nodeStyle(node, index)}
          onClick={() => setSelected(selected === node ? undefined : node)}
          onKeyDown={event => navigate(event, index)}>
          <node.icon size={21} aria-hidden="true" />
          <span>{node.label}</span>
        </button>
      ))}
    </div>
    <figcaption>
      <div id={previewId} aria-live="polite" aria-atomic="true">
        <QuestionPreview specialist={selected} />
      </div>
      <button className="icon research-playback" type="button" title={playbackLabel}
        aria-label={playbackLabel} onClick={toggle}>
        {paused ? <Play size={16} aria-hidden="true" /> : <Pause size={16} aria-hidden="true" />}
      </button>
    </figcaption>
  </figure>
}

function SignalMark(){
  const paint=useId()
  return <div className="signal-mark" aria-hidden="true">
    <svg viewBox="0 0 1000 136" fill="none">
      <defs>
        <linearGradient id={paint}>
          <stop stopColor="currentColor" stopOpacity="0"/>
          <stop offset=".23" stopColor="currentColor" stopOpacity=".45"/>
          <stop offset=".5" stopColor="currentColor"/>
          <stop offset=".77" stopColor="currentColor" stopOpacity=".45"/>
          <stop offset="1" stopColor="currentColor" stopOpacity="0"/>
        </linearGradient>
      </defs>
      <g stroke={'url(#'+paint+')'}>
        {Array.from({length:18},(_,i)=><path key={i} strokeWidth={i===4?2:1} opacity={i===4?1:.38}
          d={`M0 ${52+i*3} C140 ${-80+9*i} 174 ${170-5*i} 268 ${99-2*i}
            S380 ${-25+8*i} 500 68 C632 ${162-8*i} 632 ${55+3*i} 735 ${33+3*i}
            S877 ${156-7*i} 1000 ${42-i}`}/>)}
      </g>
      <circle cx="268" cy="91" r="5" stroke="var(--surface)" strokeWidth="2" fill="currentColor"/>
      <circle cx="735" cy="45" r="5" stroke="var(--surface)" strokeWidth="2" fill="currentColor"/>
    </svg>
    <span className="brand-mark"><Activity strokeWidth={1.8} size={46}/></span>
  </div>
}

export function ResearchHero(){
  return <header className="hero research-hero">
    <p className="desk-label">FinPilot · India &amp; US equities</p>
    <h1>Equity research you can <em>trace.</em></h1>
    <SignalMark/>
    <p className="research-description">
      Ask about a company. Five AI specialists examine its financials, market trends,
      news, valuation and risks in one report with sources you can inspect.
    </p>
    <div className="research-actions">
      <Link to="/analysis?new=1" className="button primary">New research <ArrowRight size={17}/></Link>
      <Link to="/markets" className="button ghost">Explore markets <ArrowUpRight size={17}/></Link>
    </div>
    <Link className="research-method" to="/#architecture">
      How it works <ArrowDown size={15} aria-hidden="true"/>
    </Link>
  </header>
}

const responsibilities = [
  'Compare revenue, margins and cash flow across compatible statement periods.',
  'Read trend and momentum from dated closes, trading volume and indicators.',
  'Separate what a publisher reported from what a headline might suggest.',
  'Check the earnings basis of a multiple or test a cash flow scenario.',
  'Look at leverage and drawdowns, then identify exposures the evidence leaves open.',
]

export function SpecialistGuide(){
  return <section className="specialist-guide" id="specialists">
    <div>
      <p className="desk-label">The research team</p>
      <h2>Five views of one company</h2>
      <dl>{specialists.map(({label,icon:Icon},i)=><div key={label}>
        <dt><Icon size={18}/>{label}</dt><dd>{responsibilities[i]}</dd>
      </div>)}</dl>
    </div>
    <ResearchDiagram/>
  </section>
}
