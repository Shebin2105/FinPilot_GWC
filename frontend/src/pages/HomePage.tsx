import { ArrowRight, ArrowUpRight, ChartCandlestick, FileCheck2, Newspaper, ScanLine, ShieldAlert, Wallet } from 'lucide-react'
import { Link } from 'react-router-dom'
import { lazy, Suspense } from 'react'
import { ResearchHero } from '../components/home/ResearchHero'
import { WorkflowMap } from '../components/home/WorkflowMap'

const MarketDashboard = lazy(() => import('../components/home/MarketDashboard').then(module=>({default:module.MarketDashboard})))

const specialists = [
  ['Fundamental', 'Financial statements, growth and margins.', Wallet],
  ['Technical', 'Price trends, momentum and trading activity.', ChartCandlestick],
  ['News', 'Company developments and catalysts.', Newspaper],
  ['Valuation', 'Market multiples and scenario assumptions.', ScanLine],
  ['Risk', 'Financial, business and regulatory exposure.', ShieldAlert],
] as const

const prompts = ['Analyze Apple’s annual revenue, margins and cash flow.', 'Review Microsoft’s price trend and momentum over 12 months.', 'Assess Nvidia’s recent news, valuation and key risks.']

export default function HomePage() {
  return <>
    <ResearchHero />
    <Suspense fallback={<p className="dossier-callout">Loading market workspace…</p>}><MarketDashboard /></Suspense>
    <section className="home-section"><div className="section-head"><div><h2>Five lenses. One report.</h2><p>Independent specialists use financial tools while a supervisor coordinates research and follows up on gaps.</p></div><FileCheck2 className="section-icon" size={25}/></div>
      <div className="specialists">{specialists.map(([name,desc,Icon]) => <article key={name}><Icon size={19}/><h3>{name}</h3><p>{desc}</p></article>)}</div>
    </section>
    <WorkflowMap/>
    <section className="panel home-section"><h2>Ask a research question</h2><ul className="prompt-list">{prompts.map(prompt => <li key={prompt}><Link to={'/analysis?q=' + encodeURIComponent(prompt)}>{prompt}<ArrowUpRight size={16}/></Link></li>)}</ul></section>
    <section className="future"><div><h2>Research Vault</h2><p>Document research and GWC-assisted evidence aggregation are planned capabilities.</p></div><Link to="/vault">View roadmap <ArrowRight size={15}/></Link></section>
  </>
}
