import { ArrowRight, ArrowUpRight, ChartNoAxesCombined, Layers3, ShieldCheck } from 'lucide-react'
import { Link } from 'react-router-dom'

export function ResearchHero() {
  return <section className="hero">
    <div className="hero-copy"><span className="hero-label"><span/> EQUITY RESEARCH WORKSPACE</span>
      <h1>Research with<br/> <em>conviction.</em></h1>
      <p>Five specialists investigate a company, challenge the findings, and turn the evidence into one clear research report.</p>
      <div className="hero-actions"><Link to="/analysis?new=1" className="button primary">Start Research <ArrowRight size={17}/></Link>
        <Link to="/#market" className="button ghost">Explore India and US markets <ArrowUpRight size={16}/></Link></div>
    </div>
    <div className="hero-art" aria-hidden="true">
      <div className="art-glow"/><div className="art-grid"/><div className="art-orbit one"/><div className="art-orbit two"/><div className="art-orbit three"/>
      <div className="art-signal bars">{[24,36,28,45,54,42,61,76,67,88,79,105,116,102,141].map((h,i) => <i key={i} style={{height:h}}/>)}</div>
      <span className="art-chip chip-top"><ChartNoAxesCombined size={24}/></span>
      <span className="art-chip chip-right"><ShieldCheck size={20}/></span>
      <span className="art-chip chip-bottom"><Layers3 size={22}/></span>
    </div>
  </section>
}
