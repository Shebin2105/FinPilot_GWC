import { date, prose } from '../../utils/reportFormat'
import { ExternalLink } from 'lucide-react'
import type { Claim, Evidence, Report } from '../../types'
import type { ReactNode } from 'react'
import { sourceURL } from '../../utils/display'
import { referenceIndex } from '../../utils/financial'
import './specialists.css'

type Inspect = (ids: string[]) => void
type Actions = { open: Inspect; cite?: never } | { cite: (ids: string[]) => ReactNode; open?: never }
type Commentary = Report['analysis'][number]
type Story = {
  headline: string
  observations: Claim[]
  sources: Evidence[]
  interpretations: Claim[]
  commentary: Commentary[]
}

function normalize(text: string) {
  return text.trim().toLowerCase().replace(/[“”]/g, '"').replace(/[‘’]/g, "'")
    .replace(/\s+/g, ' ').replace(/[.]+$/, '')
}

function headlineOf(claim: Claim) {
  return claim.statement.replace(/^Published headline \(\d{4}-\d{2}-\d{2}\):\s*/i, '').trim()
}

// Keep independently written findings, removing only literal copies of timeline headlines.
export function withoutReportedHeadlines(text: string, claims: Claim[]) {
  for (const claim of claims) {
    if (claim.kind !== 'source_observation') continue
    for (const value of [claim.statement, headlineOf(claim)]) {
      const quoted = value.replace(/\.+$/, '')
      text = text.replace(/Reported on \d{4}-\d{2}-\d{2}: “(.*?)”\./g,
        (whole, headline: string) => headline === quoted ? '' : whole)
      text = text.replace(/The feed reported [“"](.*?)[”"]\./g,
        (whole, headline: string) => normalize(headline) === normalize(quoted) ? '' : whole)
      if (normalize(text) === normalize(value)) return ''
    }
  }
  return text.trim()
}

function publication(item: Evidence) {
  const parsed = Date.parse(item.source.published_at ?? item.source.published_on ?? '')
  return Number.isFinite(parsed) ? parsed : -Infinity
}

function uniqueBylines(sources: Evidence[]) {
  const bylines = new Map<string, Evidence>()
  for (const item of sources) {
    const { name, url, published_at } = item.source
    const key = JSON.stringify([name, sourceURL(url), published_at])
    if (!bylines.has(key)) bylines.set(key, item)
  }
  return [...bylines.values()]
}

function buildTimeline(report: Report) {
  const refs = new Set(report.sections.filter(section => section.specialist === 'news')
    .flatMap(section => section.references))
  const claims = report.claims.filter(claim => refs.has(claim.claim_id)).map(claim => ({
    ...claim,
    evidence_ids: claim.evidence_ids.map(id => report.evidence_aliases?.[id] ?? id),
  }))
  const evidence = new Map(report.evidence.map(item => [item.evidence_id, item]))
  const groups = new Map<string, Story>()
  const separate: Claim[] = []

  for (const claim of claims) {
    if (claim.kind !== 'source_observation') continue
    const headline = headlineOf(claim)
    const key = normalize(headline)
    const sources = claim.evidence_ids.flatMap(id => evidence.get(id) ?? [])
    if (!key || !sources.length) {
      separate.push(claim)
      continue
    }
    const story: Story = groups.get(key) ?? {
      headline,
      observations: [],
      sources: [],
      interpretations: [],
      commentary: [],
    }
    story.observations.push(claim)
    for (const item of sources) {
      if (!story.sources.includes(item)) story.sources.push(item)
    }
    groups.set(key, story)
  }

  const stories = [...groups.values()]
  for (const story of stories) {
    story.sources.sort((a, b) => publication(b) - publication(a))
  }
  stories.sort((a, b) => publication(b.sources[0]) - publication(a.sources[0]))

  // A shared citation alone cannot establish that a finding concerns one story.
  for (const claim of claims) {
    if (claim.kind === 'source_observation') continue
    const matches = stories.filter(story => claim.evidence_ids.length &&
      claim.evidence_ids.every(id => story.sources.some(source => source.evidence_id === id)))
    if (matches.length === 1) matches[0].interpretations.push(claim)
    else separate.push(claim)
  }

  const context: Commentary[] = []
  for (const note of report.analysis.filter(item => item.scope === 'news')) {
    const matches = stories.filter(story => {
      const ids = new Set([...story.observations, ...story.interpretations].map(item => item.claim_id))
      return note.references.length && note.references.every(id => ids.has(id))
    })
    if (matches.length === 1) matches[0].commentary.push(note)
    else context.push(note)
  }
  const common = new Map<string, string>()
  if (stories.length > 1) {
    const warnings = stories.map(story => new Set([...story.observations, ...story.interpretations]
      .map(claim => normalize(claim.uncertainty ?? ''))))
    for (const claim of [...stories[0].observations, ...stories[0].interpretations]) {
      const note = claim.uncertainty?.trim()
      if (note && warnings.every(set => set.has(normalize(note)))) common.set(normalize(note), note)
    }
  }
  return { stories, common, separate, context }
}

// These labels describe wording. Publisher names alone cannot verify an issuer release.
function framing(headline: string) {
  if (/\b(rumou?rs?|speculation|reportedly|might|could|unconfirmed)\b/i.test(headline)) {
    return 'Speculation'
  }
  if (/\b(analysts? (says?|expects?|predicts?|sees?|rates?|warns?|upgrades?|downgrades?)|price target)\b/i.test(headline)) {
    return 'Analyst opinion'
  }
  if (/^(opinion|commentary|editorial|analysis)\s*[:–-]/i.test(headline)) return 'Opinion or analysis'
  if (/\b(forecast|predicts?|prediction|projects?|expects?|outlook)\b/i.test(headline)) return 'Outlook'
  if (/\b(announces?|announcement|press release)\b/i.test(headline)) return 'Reported announcement · unverified'
  return 'News coverage'
}

function Byline({ item }: { item: Evidence }) {
  const { source } = item
  const link = sourceURL(source.url)
  const publisher = source.name?.trim() || 'Source record'
  return <div className="story-byline">
    {link ? <a href={link} target="_blank" rel="noopener noreferrer" aria-label={publisher + ' (opens in a new tab)'}>
      {publisher} <ExternalLink size={14} aria-hidden="true"/>
    </a> : <span>{publisher}</span>}
    {Number.isFinite(publication(item))
      ? <time dateTime={source.published_at ?? source.published_on ?? undefined}>{date(source.published_at ?? source.published_on ?? undefined)}</time>
      : null}
  </div>
}

function Citation({ evidence, actions }: { evidence: string[]; actions: Actions }) {
  const ids = [...new Set(evidence)]
  if (!ids.length) return <small>No citation attached</small>
  if (actions.cite) return actions.cite(ids)
  return <button type="button" aria-haspopup="dialog" onClick={() => actions.open(ids)}>
    Inspect evidence ({ids.length})
  </button>
}

function Finding({ claim, actions }: { claim: Claim; actions: Actions }) {
  return <div className="story-finding">
    <strong>{claim.kind === 'source_observation' ? 'Reported event' : 'Interpretation'}</strong>
    <p>{claim.statement}</p>
    {claim.implication && <p><strong>Potential significance</strong> {claim.implication}</p>}
    {claim.uncertainty && <p className="story-qualification">{claim.uncertainty}</p>}
    {claim.assumptions?.map((item, i) => <p key={i}><strong>Assumption</strong> {item}</p>)}
    <Citation evidence={claim.evidence_ids} actions={actions}/>
  </div>
}

function storyNotes(story: Story, common: Map<string, string>) {
  const seen = new Set([normalize(story.headline), ...common.keys()])
  const notes: { label: string; text: string }[] = []
  function add(label: string, raw?: string) {
    const text = prose(raw)
    if (!text || seen.has(normalize(text)) || /the company feed establishes|a published headline alone/i.test(text)) return
    seen.add(normalize(text))
    notes.push({ label, text })
  }

  for (const claim of [...story.observations, ...story.interpretations]) {
    if (claim.kind !== 'source_observation') add('Interpretation', claim.statement)
    add('Potential significance', claim.implication)
    add('Qualification', claim.uncertainty)
    for (const item of claim.assumptions ?? []) add('Assumption', item)
  }
  for (const note of story.commentary) {
    add('Analyst interpretation', note.interpretation)
    add('Qualification', note.uncertainty)
  }
  return notes
}

function questionForEvent(headline:string) {
  if (/\b(dispute|settlement|lawsuit|penalty)\b/i.test(headline)) {
    return 'Check the payment schedule and existing provisions before estimating any additional cash outflow.'
  }
  if (/\b(demerger|spin.off)\b/i.test(headline)) {
    return 'Check which businesses would remain in the group before comparing future results with past earnings.'
  }
  if (/\b(production|output|capacity)\b/i.test(headline)) {
    return 'Check the company’s share of production and the investment required before estimating incremental cash flow.'
  }
}

function Article({ story, common, actions }: {
  story: Story
  common: Map<string, string>
  actions: Actions
}) {
  const [lead, ...others] = uniqueBylines(story.sources)
  const available = new Set(story.sources.map(item => item.evidence_id))
  const incomplete = story.observations.some(claim =>
    claim.evidence_ids.some(id => !available.has(id)))
  const event = lead?.event
  const headlineOnly = story.sources.every(item => !item.observation ||
    normalize(item.observation) === normalize(story.headline) ||
    story.observations.some(claim => normalize(claim.statement) === normalize(item.observation)))
  const notes = storyNotes(story, common).filter(note =>
    !headlineOnly || event?.excerpt || note.label === 'Qualification')
  return <article>
    <header>
      <Byline item={lead}/>
      <div className="story-kind">
        <span>{event?.category?.replaceAll("_"," ") ?? framing(story.headline)}</span>
        {event ? <span>{event.authority.replaceAll("_"," ")} · {event.publisher_host}</span> : headlineOnly && <span>Headline only</span>}
        {event?.event_date && <span>Event · {date(event.event_date)}</span>}
      </div>
      <h3>{story.headline} {actions.cite && <Citation evidence={[...available]} actions={actions}/>}</h3>
    </header>
    {!actions.cite && event?.excerpt && <details>
      <summary>Read source excerpt</summary><p>{event.excerpt}</p></details>}
    {event?.authority === 'speculation' && <p className="story-qualification">Unconfirmed. Excluded from verified event coverage.</p>}
    {!notes.length && event && !['speculation','commentary'].includes(event.authority) &&
      questionForEvent(story.headline) && <p>What to check · {questionForEvent(story.headline)}</p>}
    {incomplete && <p className="story-qualification">
      Some cited records are missing from this report.
    </p>}
    {notes.length > 0 && <dl>
      {notes.map(({ label, text }) => <div key={text}>
        <dt>{label}</dt>
        <dd>{text}</dd>
      </div>)}
    </dl>}
    {others.length > 0 && <details open={actions.cite ? true : undefined}>
      <summary>Additional sources ({others.length})</summary>
      {others.map(source => <Byline key={source.evidence_id} item={source}/>)}
    </details>}
    {actions.open && <Citation evidence={[...available]} actions={actions}/>}
  </article>
}

export function EditorialNews({ report, ...actions }: { report: Report } & Actions) {
  const { stories: retrieved, common, separate, context } = buildTimeline(report)
  const stories = retrieved.filter(story => !/\b(?:biography|net worth|who is|profile of|top \d+|things to know)\b/i.test(story.headline))
  if (!stories.length && !separate.length && !context.length) return null
  const { resolve } = referenceIndex(report)
  return <div className="editorial-stories">

    {context.map((note, i) => <div className="story-finding" key={i}>
      <strong>Analyst interpretation</strong>
      <p>{note.interpretation}</p>
      {note.uncertainty && <p className="story-qualification">{note.uncertainty}</p>}
      <Citation evidence={resolve(note.references)} actions={actions}/>
    </div>)}
    {stories.length > 0 && <ol aria-label="Company developments, latest first">
      {stories.map(story => <li key={story.observations[0].claim_id}>
        <Article story={story} common={common} actions={actions}/>
      </li>)}
    </ol>}
    {common.size > 0 && <aside>
      <h3>Limits across these stories</h3>
      {[...common.values()].map(note => <p key={note}>{note}</p>)}
    </aside>}
    {separate.length > 0 && <div>
      <h3>Other news findings</h3>
      {separate.map(claim => <Finding key={claim.claim_id} actions={actions}
        claim={{ ...claim, evidence_ids: resolve([claim.claim_id]) }}/>)}
    </div>}
    {stories.length > 0 && <small>
      Dates show publication unless an event date is identified separately. Categories are inferred from the reporting. Commentary and speculation do not establish outcomes.
    </small>}
  </div>
}
