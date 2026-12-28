import { Search, X } from 'lucide-react'
import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react'
import { Link } from 'react-router-dom'
import { readLocal, writeLocal } from '../../context/workspace'
import { useMarketRead } from '../../hooks/useMarketRead'
import { api } from '../../services/api'
import type { MarketRegion, SearchMatch } from '../../types'
import { companyPath, listings, regionNames } from '../../utils/markets'

interface SearchProps {
  region?: MarketRegion
  select?: (choice: SearchMatch) => void
  desk?: string
}

const recentKey = 'finpilot_recent_listings'
const recentLimit = 8
const indices = new Set([...listings.india, ...listings.us].filter(ticker => ticker.startsWith('^')))

function labelText(value: unknown) {
  return typeof value === 'string' ? value.trim().slice(0, 200) || undefined : undefined
}

// Keep the same symbol restrictions as the quote endpoint, including Yahoo listing suffixes.
export function validListings(data: unknown): SearchMatch[] {
  if (!Array.isArray(data)) return []
  const unique = new Map<string, SearchMatch>()
  for (const row of data) {
    if (typeof row?.ticker !== 'string') continue
    const ticker = row.ticker.trim().toUpperCase()
    if (!indices.has(ticker) && !/^[A-Z0-9][A-Z0-9.-]{0,19}$/.test(ticker)) continue
    if (!unique.has(ticker)) {
      unique.set(ticker, { ticker, company: labelText(row.company), exchange: labelText(row.exchange) })
    }
    if (unique.size === recentLimit) break
  }
  return [...unique.values()]
}

function loadRecent() {
  return validListings(readLocal<unknown>(recentKey, []))
}

function inRegion({ticker, exchange}: SearchMatch, region: MarketRegion) {
  if (region === 'global') return true
  if (indices.has(ticker)) return listings[region].includes(ticker)
  if (ticker.endsWith('.NS') || ticker.endsWith('.BO')) return region === 'india'
  return region === 'us' && /NASDAQ|NYSE|NMS|NGM|NCM|BATS/i.test(exchange ?? '')
}

async function searchListings(key: string) {
  const [region, term] = JSON.parse(key) as [MarketRegion, string, number]
  const response = await api.search(term, region)
  return validListings(response)
}

function groupListings(rows: SearchMatch[], term: string) {
  const groups = new Map<string, SearchMatch[]>()
  const exact = rows.find(row => row.ticker === term.toUpperCase())
  if (exact) groups.set('Exact ticker', [exact])
  for (const row of rows) {
    if (row === exact) continue
    const heading = !term ? 'Recent selections' : indices.has(row.ticker)
      ? 'Indices' : row.exchange ?? 'Exchange unavailable'
    const items = groups.get(heading) ?? []
    items.push(row)
    groups.set(heading, items)
  }
  return [...groups.entries()]
}

function matchLabel(row: SearchMatch, heading: string) {
  const exchange = row.exchange ?? 'Exchange unavailable'
  const detail = [
    indices.has(row.ticker) && heading !== 'Indices' && 'Index',
    exchange !== heading && exchange,
  ].filter(Boolean).join(' · ')
  return <>
    <strong>{row.ticker}</strong>
    <span>{row.company || 'Name unavailable'}</span>
    {detail && <small>{detail}</small>}
  </>
}

export function CompanySearch({ region = 'global', select, desk }: SearchProps) {
  const listId = useId()
  const container = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const [composing, setComposing] = useState(false)
  const [active, setActive] = useState('')
  const [removing, setRemoving] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [recent, setRecent] = useState(loadRecent)
  const [storageFailed, setStorageFailed] = useState(false)
  const term = query.trim().replace(/\s+/g, ' ')
  const ready = open && !composing && term.length >= 2
  const key = ready ? JSON.stringify([region, term, attempt]) : ''
  const result = useMarketRead(key, searchListings, 320)
  const history = recent.filter(row => inRegion(row, region))
  const matches = result.error ? [] : result.data ?? []
  const source = term ? matches : history
  const available = source.filter(row => !select || !indices.has(row.ticker))
  const groups = groupListings(available, term)
  const ordered = groups.flatMap(([, rows]) => rows)
  const expanded = open && !composing && ordered.length > 0
  const current = ordered.find(row => row.ticker === active)
  const optionId = (ticker: string) => listId + '-' + ticker
  const activeId = expanded && current ? optionId(current.ticker) : undefined
  const suffix = desk ? '?' + new URLSearchParams({ desk }) : ''

  let message = ''
  if (open && !composing && term) {
    if (!ready) message = 'Enter at least two characters.'
    else if (result.error) message = result.error
    else if (!result.data) message = 'Searching listings…'
    else if (!available.length) message = 'No matching listings. Try a company name or a ticker with its exchange suffix.'
  }

  useEffect(() => {
    if (!open) return
    function outside(event: PointerEvent) {
      if (event.target instanceof Node && !container.current?.contains(event.target)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open])

  function show() {
    if (!storageFailed) setRecent(loadRecent())
    setActive('')
    setRemoving(false)
    setOpen(true)
  }

  function updateRecent(rows: SearchMatch[]) {
    const next = rows.slice(0, recentLimit)
    setRecent(next)
    setStorageFailed(!writeLocal(recentKey, next))
  }

  function choose(row: SearchMatch) {
    const previous = storageFailed ? recent : loadRecent()
    updateRecent([row, ...previous.filter(item => item.ticker !== row.ticker)])
    setQuery('')
    setOpen(false)
    setActive('')
    select?.(row)
  }

  function forget(items: SearchMatch[]) {
    const removed = new Set(items.map(row => row.ticker))
    const saved = storageFailed ? recent : loadRecent()
    input.current?.focus()
    updateRecent(saved.filter(item => !removed.has(item.ticker)))
    setRemoving(false)
    setActive('')
  }

  function toggleRemoval() {
    input.current?.focus()
    setActive('')
    setRemoving(!removing)
  }

  function retry() {
    input.current?.focus()
    setAttempt(previous => previous + 1)
  }

  function handleKey(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing || composing || event.ctrlKey || event.metaKey || event.shiftKey) return
    if (event.key === 'Enter' && expanded && (current || term)) {
      const choice = current ?? ordered[0]
      event.preventDefault()
      document.getElementById(optionId(choice.ticker))?.click()
      return
    }
    const direction = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0
    const endpoint = event.key === 'Home' || event.key === 'End'
    if (!direction && !(current && expanded && endpoint)) return
    event.preventDefault()
    if (!open) show()
    if (!ordered.length) return
    const last = ordered.length - 1
    const index = current ? ordered.indexOf(current) : -1
    let next = event.key === 'End' ? last : 0
    if (direction > 0) next = index === last ? 0 : index + 1
    if (direction < 0) next = index <= 0 ? last : index - 1
    const ticker = ordered[next].ticker
    setActive(ticker)
    document.getElementById(optionId(ticker))?.scrollIntoView({ block: 'nearest' })
  }

  function renderOption(row: SearchMatch, heading: string) {
    const attributes = {
      id: optionId(row.ticker),
      role: 'option',
      'aria-selected': current === row,
      tabIndex: -1,
      onClick: () => choose(row),
    }
    const content = matchLabel(row, heading)
    if (removing) {
      return <button key={row.ticker} type="button" {...attributes} onClick={() => forget([row])}>
        Remove {content}
      </button>
    }
    return select
      ? <button type="button" key={row.ticker} {...attributes}>{content}</button>
      : <Link key={row.ticker} to={companyPath(row.ticker) + suffix} {...attributes}>{content}</Link>
  }

  return <div className="market-search" ref={container}
    onBlur={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false)
    }}
    onKeyDown={event => {
      if (event.key !== 'Escape' || !open || event.nativeEvent.isComposing) return
      event.preventDefault()
      input.current?.focus()
      setOpen(false)
    }}>
    <label>
      <Search size={16} aria-hidden="true"/>
      <input ref={input} type="search" role="combobox" autoComplete="off" maxLength={100}
        aria-label="Find a company by name or ticker" aria-autocomplete="list"
        aria-expanded={expanded} aria-controls={expanded ? listId : undefined}
        aria-activedescendant={activeId} placeholder="Company name or exchange ticker"
        value={query} onKeyDown={handleKey} onFocus={show}
        onClick={() => { if (!open) show() }}
        onCompositionStart={() => setComposing(true)}
        onCompositionEnd={() => setComposing(false)}
        onChange={event => {
          setQuery(event.target.value)
          setActive('')
          setRemoving(false)
          setOpen(true)
        }}/>
      {query && <button type="button" className="search-clear" aria-label="Clear search"
        onClick={() => { setQuery(''); setActive(''); input.current?.focus() }}><X size={14} aria-hidden="true"/></button>}
    </label>
    <div aria-live="polite" aria-atomic="true">
      {expanded && <span className="sr-only">
        {ordered.length} {term ? 'matching' : 'recent'} {ordered.length === 1 ? 'listing' : 'listings'}.
        Use the arrow keys and Enter to {removing ? 'remove' : 'select'} a listing.
      </span>}
      {message && <div className="matches" onMouseDown={event => event.preventDefault()}>
        {message}
        {result.error && <button type="button" onClick={retry}>Retry search</button>}
      </div>}
      {open && storageFailed && <small>Recent changes could not be saved in this browser.</small>}
    </div>
    {expanded && <div className="matches" onMouseDown={event => event.preventDefault()}>
      <div id={listId} role="listbox" aria-label={regionNames[region] + ' listings'}>
        {groups.map(([heading, rows]) => <div key={heading} role="group" aria-label={heading}>
          <div className="match-heading" aria-hidden="true">{heading}</div>
          {rows.map(row => renderOption(row, heading))}
        </div>)}
      </div>
      {!term && <div className="match-actions">
        <button type="button" onClick={toggleRemoval}>{removing ? 'Cancel' : 'Remove a listing'}</button>
        <button type="button" onClick={() => forget(ordered)}>Clear shown</button>
      </div>}
    </div>}
  </div>
}
