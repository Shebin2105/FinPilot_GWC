import { useId, useState } from 'react'
import { ArrowUpRight, ChevronDown, ChevronUp, RefreshCw } from 'lucide-react'
import { useMarketRead } from '../../hooks/useMarketRead'
import { api } from '../../services/api'
import type { MarketArticle } from '../../types'
import { date, sourceURL } from '../../utils/display'
import { instrumentName, regionNames } from '../../utils/markets'

const filters = [
  { key: 'both', label: 'India + US' },
  { key: 'india', label: regionNames.india },
  { key: 'us', label: regionNames.us },
] as const
type Filter = typeof filters[number]['key']
type Region = Exclude<Filter, 'both'>
const symbols = { india: '^NSEI', us: '^GSPC' }
const previewSize = 4

type Story = {
  headline: string
  publisher: string
  coverage: string
  link?: string
  published: string
  timestamp: number
  retrieved?: string
}

const clock = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'UTC', hour: '2-digit', minute: '2-digit',
})

function validDate(value?: string): value is string {
  if (typeof value !== 'string' || !Number.isFinite(Date.parse(value))) return false
  const day = value.slice(0, 10)
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return false
  if (new Date(day).toISOString().slice(0, 10) !== day) return false
  return value === day || /T\d{2}:\d{2}.*(?:Z|[+-]\d{2}:\d{2})$/i.test(value)
}

function NewsTime({ value }: { value: string }) {
  const time = value.length > 10 ? ' · ' + clock.format(new Date(value)) + ' UTC' : ''
  return <time dateTime={value}>{date(value)}{time}</time>
}

function prepareStories(articles: MarketArticle[], feed?: string) {
  const stories: Story[] = []
  if (!Array.isArray(articles)) return stories
  for (const row of articles) {
    const source = row?.source
    if (typeof row?.headline !== 'string' || !row.headline.trim()) continue
    if (typeof source?.name !== 'string' || !source.name.trim()) continue
    if (!validDate(source.published_at)) continue
    const raw = source.url
    const link = typeof raw === 'string' && /^https?:\/\/[^/\s\\]/i.test(raw)
      ? sourceURL(raw) : undefined
    stories.push({
      headline: row.headline.trim(),
      publisher: source.name.trim(),
      coverage: feed || (row.direct ? 'Company coverage' : 'Related coverage'),
      published: source.published_at,
      timestamp: Date.parse(source.published_at),
      retrieved: validDate(source.retrieved_at) ? source.retrieved_at : undefined,
      link,
    })
  }
  return stories
}

// Use canonical URLs only for comparison. Preserve the publisher's actual destination.
function articleKey(link: string) {
  const url = new URL(link)
  url.hash = ''
  for (const key of [...url.searchParams.keys()]) {
    if (/^(utm_|fbclid$|gclid$)/i.test(key)) url.searchParams.delete(key)
  }
  url.searchParams.sort()
  return url.href
}

function orderedStories(rows: Story[]) {
  const links = new Set<string>()
  const headlines = new Set<string>()
  return [...rows].sort((a, b) => b.timestamp - a.timestamp || Number(!!b.link) - Number(!!a.link))
    .filter(story => {
      const key = story.link && articleKey(story.link)
      const title = story.headline.normalize('NFKC').toLowerCase().replace(/\s+/g, ' ')
      if ((key && links.has(key)) || headlines.has(title)) return false
      headlines.add(title)
      if (key) links.add(key)
      return true
    })
}

function Headline({ story }: { story: Story }) {
  if (!story.link) return <>{story.headline}</>
  return <a href={story.link} target="_blank" rel="noopener noreferrer"
    aria-label={story.headline + ' (opens in a new tab)'}>
    {story.headline} <ArrowUpRight aria-hidden="true" size="1em" />
  </a>
}

function StoryByline({ story }: { story: Story }) {
  return <p className="news-byline">
    <strong>{story.publisher}</strong>
    <span>Published <NewsTime value={story.published} /></span>
    {!story.link && <span>Article link unavailable</span>}
  </p>
}

type ListingProps = { articles: MarketArticle[]; title: string }

function ListingNews({ articles, title }: ListingProps) {
  const feed = title === 'Market coverage' ? 'Market coverage' : undefined
  const stories = orderedStories(prepareStories(articles, feed))
  return <section className="market-editorial">
    <h3>{title}</h3>
    {!stories.length && <p role="status">No dated articles with a named source.</p>}
    <div className="market-news">
      {stories.map(story => <article key={story.headline} className="dossier-panel news-card">
        <p className="news-meta">{story.coverage}</p>
        <h4><Headline story={story} /></h4>
        <StoryByline story={story} />
      </article>)}
    </div>
  </section>
}

async function fetchFeed(key: string) {
  const [ticker] = key.split(':')
  const name = instrumentName(ticker)
  const articles = await api.news(ticker, name)
  if (!Array.isArray(articles)) throw new Error('Invalid news response')
  return prepareStories(articles, name + ' feed')
}

function useFeed(region: Region) {
  const [attempt, setAttempt] = useState(0)
  const result = useMarketRead(symbols[region] + ':' + attempt, fetchFeed)
  return {
    region,
    label: regionNames[region],
    stories: result.data ?? [],
    loading: !result.data && !result.error,
    error: result.error,
    retry: () => setAttempt(n => n + 1),
  }
}

function FeedStatus({ feed }: { feed: ReturnType<typeof useFeed> }) {
  if (feed.stories.length) return null
  const message = feed.loading ? 'Loading headlines…' : feed.error || 'No dated headlines returned.'
  return <div className="news-status">
    <span role="status"><strong>{feed.label}</strong> · {message}</span>
    {feed.error && <button className="button ghost" onClick={feed.retry}>
      <RefreshCw size={14} aria-hidden="true" /> Retry {feed.label}
    </button>}
  </div>
}

function Edition({ stories }: { stories: Story[] }) {
  const [expanded, setExpanded] = useState(false)
  const listId = useId()
  const [lead, ...rest] = stories
  if (!lead) return null
  const visible = expanded ? rest : rest.slice(0, previewSize - 1)
  const hidden = stories.length - previewSize
  const ToggleIcon = expanded ? ChevronUp : ChevronDown
  return <div className="news-edition">
    <article className="news-lead">
      <p className="desk-label">Latest headline · {lead.coverage}</p>
      <h3><Headline story={lead} /></h3>
      <StoryByline story={lead} />
    </article>
    {rest.length > 0 && <div className="news-list">
      <ol id={listId}>
        {visible.map(story => <li key={story.headline}>
          <article>
            <p className="desk-label">{story.coverage}</p>
            <h3><Headline story={story} /></h3>
            <StoryByline story={story} />
          </article>
        </li>)}
      </ol>
      {hidden > 0 && <button className="news-more button ghost" aria-controls={listId}
        aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        {expanded ? 'Show fewer headlines' : 'Show ' + hidden + ' more'}
        <ToggleIcon size={16} aria-hidden="true" />
      </button>}
    </div>}
  </div>
}

function MarketHeadlines() {
  const [region, setRegion] = useState<Filter>('both')
  const india = useFeed('india')
  const us = useFeed('us')
  const feeds = [india, us].filter(feed => region === 'both' || feed.region === region)
  const rows = feeds.flatMap(feed => feed.stories)
  const stories = orderedStories(rows)
  const retrieved = rows.map(row => row.retrieved).filter(validDate)
    .sort((a, b) => Date.parse(b) - Date.parse(a))[0]
  return <section className="market-editorial" aria-label="Market headlines">
    <header className="news-masthead">
      <h2>Market headlines</h2>
      <div className="news-regions" role="group" aria-label="News region">
        {filters.map(({ key, label }) => <button key={key} aria-pressed={region === key}
          onClick={() => setRegion(key)}>{label}</button>)}
      </div>
    </header>
    {feeds.map(feed => <FeedStatus key={feed.region} feed={feed} />)}
    <Edition key={region} stories={stories} />
    {stories.length > 0 && <p className="news-footnote" role="status">
      <span>{stories.length} {stories.length === 1 ? 'headline' : 'headlines'} · Newest first</span>
      {retrieved && <span>Last retrieved <NewsTime value={retrieved} /></span>}
    </p>}
  </section>
}

export function MarketNews(props: ListingProps | { articles?: never; title?: never }) {
  return props.articles === undefined ? <MarketHeadlines /> : <ListingNews {...props} />
}
