import { ExternalLink } from 'lucide-react'
import type { Report } from '../../types'
import { date, sourceURL } from '../../utils/display'

export function EditorialNews({report,open}:{report:Report;open:(ids:string[])=>void}) {
  const sources=new Map(report.evidence.map(item=>[item.evidence_id,item]))
  const ids=new Set(report.sections.find(section=>section.specialist==='news')?.references??[])
  const cards=report.claims.filter(claim=>ids.has(claim.claim_id)&&claim.kind==='source_observation').flatMap(claim=>{
    const evidence=sources.get(claim.evidence_ids[0])
    return evidence?.source.published_at?[{claim,source:evidence.source}]:[]
  }).sort((a,b)=>b.source.published_at!.localeCompare(a.source.published_at!))
  const interpretations=report.claims.filter(claim=>ids.has(claim.claim_id)&&claim.kind!=='source_observation')
  return <>
    {cards.length ? <div className="news-timeline">{cards.map(({claim,source})=><article key={claim.claim_id} className="dossier-panel news-card">
      <div className="news-meta">{source.name} · {date(source.published_at)}</div><h3>{claim.statement}</h3>
      {claim.implication && <p>{claim.implication}</p>}
      <div className="news-actions">{sourceURL(source.url) && <a href={sourceURL(source.url)} target="_blank" rel="noreferrer">Read source <ExternalLink size={13}/></a>}
      <button className="text-button" onClick={()=>open(claim.evidence_ids)}>Evidence</button></div>
    </article>)}</div> : <p className="dossier-callout">This snapshot has no verified dated company headlines.</p>}
    {interpretations.length>0 && <div className="analysis-notes">{interpretations.map(claim=><div className="analysis-note" key={claim.claim_id}>
      <p>{claim.statement} {claim.implication} {claim.uncertainty}</p><button className="text-button" onClick={()=>open(claim.evidence_ids)}>Evidence</button>
    </div>)}</div>}
  </>
}
