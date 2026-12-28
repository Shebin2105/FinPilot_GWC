import { lazy, Suspense, useState } from 'react'
import { ArrowUpRight, Bookmark, ChevronRight, Pause, Play } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { CompanySearch } from './CompanySearch'
import { api } from '../../services/api'
import { useWorkspace } from '../../context/workspace'
import { useMarketRead } from '../../hooks/useMarketRead'
import { date, sourceURL } from '../../utils/display'
import { financial, signed } from '../../utils/financial'
import {
  companyPath, listings, instrumentName, quoteFreshness, quoteTime, quoteValue, regionNames, sessionName
} from '../../utils/markets'
import type { ChartPoint, MarketRegion, MarketQuote, Source } from '../../types'

const SessionPriceChart = lazy(() => import('../charts/TradingChart').then(module => ({default:module.SessionPriceChart})))
const overview = (key:string) => api.overview(key.split(','))
const periods = [5, 22, 63, 126, 0]
const regions = Object.keys(regionNames) as MarketRegion[]
const pageSize = 8
const moveClass = (n?:number) => n == null || n === 0 ? '' : n > 0 ? 'positive' : 'negative'
const hasPrice = (quote?:MarketQuote): quote is MarketQuote & {price:number} =>
  quote?.price != null && Number.isFinite(quote.price) && quote.price > 0

export function useMarketDesk() {
  const { preferences } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const preferred = regions.find(key => key === preferences.market) ?? 'global'
  const region = regions.find(key => key === params.get('region')) ?? preferred
  const universe = listings[region]
  const pageCount = Math.ceil(universe.length / pageSize)
  const requestedPage = Number(params.get('page'))
  const requestedTicker = params.get('ticker')?.toUpperCase() ?? ''
  const tickerPage = Math.floor(universe.indexOf(requestedTicker) / pageSize) + 1
  const page = Number.isInteger(requestedPage) && requestedPage > 0 && requestedPage <= pageCount
    ? requestedPage : tickerPage || 1
  const symbols = universe.slice((page - 1) * pageSize, page * pageSize)
  const ticker = symbols.includes(requestedTicker) ? requestedTicker : symbols[0]
  const period = periods.find(n => String(n) === params.get('period')) ?? 63
  const movers = params.get('movers') === '1'
  const state = { region, ticker, period:String(period), movers:movers ? '1' : '0', page:String(page) }
  const query = new URLSearchParams(state).toString()
  const company = (symbol:string) => companyPath(symbol) + '?' + new URLSearchParams({desk:query})

  function update(change:Partial<typeof state>) {
    const next = { ...state, ...change }
    if (next.region !== region) next.page = '1'
    if (next.region !== region || next.page !== state.page) {
      next.ticker = listings[next.region][(Number(next.page) - 1) * pageSize]
    }
    if (new URLSearchParams(next).toString() !== query) setParams(next)
  }
  return { region, ticker, period, movers, page, pageCount, symbols, query, company, update }
}

type Desk = ReturnType<typeof useMarketDesk>

function SourceLink({source}:{source?:Source}) {
  const url = sourceURL(source?.url)
  const name = source?.name || 'Source unavailable'
  return url ? <a href={url} target="_blank" rel="noopener noreferrer">{name} ↗</a> : <>{name}</>
}

function quoteDetails(quote:MarketQuote) {
  const time = Date.parse(quote.as_of ?? '')
  const timing = time > Date.now() ? 'Check provider timestamp' : quoteFreshness(quote)
  const details = Number.isFinite(time) ? timing + ' · ' + quoteTime(quote) : 'Quote time unavailable'
  return quote.ticker.startsWith('^') || quote.currency ? details : details + ' · Currency unavailable'
}

function recentMove(quote:MarketQuote) {
  const age = Date.now() - Date.parse(quote.as_of ?? '')
  return Number.isFinite(quote.change_percent) && age >= 0 && age < 4 * 86400000
}

// A conflicting close is a gap. Preserve its position in the session sequence.
function orderedCloses(points:ChartPoint[]) {
  const days = new Map<string, number | null>()
  let undated = 0
  for (const {day, close} of points) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || !Number.isFinite(Date.parse(day)) ||
        new Date(day).toISOString().slice(0,10) !== day) {
      undated++
      continue
    }
    const valid = Number.isFinite(close) && close > 0 && (!days.has(day) || days.get(day) === close)
    days.set(day, valid ? close : null)
  }
  const series = Array.from(days, ([day, close]) => ({day, close})).sort((a,b) => a.day.localeCompare(b.day))
  return { series, undated }
}

function SessionChart({desk}:{desk:Desk}) {
  const { ticker, period, update } = desk
  const history = useMarketRead(ticker, api.history, 160)
  if (history.error) return <p className="chart-message" role="status">{history.error} Session history unavailable.</p>
  if (history.data === undefined) return <p className="chart-message" role="status">Loading completed sessions…</p>
  if (!history.data?.points?.length || history.data.ticker !== ticker) {
    return <p className="chart-message" role="status">No matching session history for {ticker}.</p>
  }

  const { currency, source } = history.data
  const { series, undated } = orderedCloses(history.data.points)
  const points = period ? series.slice(-period) : series
  const prices = points.flatMap(point => point.close == null ? [] : [point.close])
  const controls = <div className="sessions">
    <strong>Session closes</strong>
    <div role="group" aria-label="Trading sessions">
      {periods.map(n => <button key={n} aria-pressed={period === n}
        onClick={() => update({period:String(n)})}>{n || 'All'}</button>)}
    </div>
  </div>
  if (!prices.length) return <>{controls}<p className="chart-message" role="status">No reliable dated closes for this period.</p></>
  const first = points[0]
  const last = points[points.length - 1]
  const change = first.close && last.close && points.length > 1 ? (last.close / first.close - 1) * 100 : undefined
  const index = ticker.startsWith('^')
  const amount = (n:number | null) => n == null ? '—' : index ? financial(n, '', false) + ' pts' : financial(n, currency, false)
  const range = [
    ['First close', first.close], ['Lowest close', Math.min(...prices)],
    ['Highest close', Math.max(...prices)], ['Last close', last.close]
  ] as const
  const missing = points.length - prices.length
  const label = date(first.day) + ' – ' + date(last.day)
  const unit = index ? 'Index points' : currency || 'Currency unavailable'

  return <>{controls}<figure aria-label={ticker + ' session closes'}>
    {prices.length > 1 ? <div className="market-canvas">
      <Suspense fallback={<span role="status">Preparing the session chart…</span>}>
        <SessionPriceChart points={points} amount={amount} missing={missing}/>
      </Suspense>
    </div> : <p role="status">A trend needs at least two dated closes.</p>}
    <figcaption className="quote-timestamp" aria-live="polite">
      {label} · {unit} · <SourceLink source={source}/>
      {change != null && <span className={moveClass(change)}> · {signed(change)} first to last close</span>}
      {period > points.length && <div>Only {points.length} of {period} requested sessions available.</div>}
      {missing > 0 && <div>{missing} missing or conflicting closes in this range.</div>}
      {undated > 0 && <div>Excluded {undated} records with invalid dates.</div>}
    </figcaption>
  </figure>
    <dl className="close-range">
      {range.map(([label, price]) => <div key={label}><dt>{label}</dt><dd>{amount(price)}</dd></div>)}
    </dl>
    <details className="session-details">
      <summary>View dated closes ({prices.length})</summary>
      <div className="session-scroll" tabIndex={0} role="region" aria-label="Session values">
        <table aria-label={ticker + ' · ' + unit}>
          <thead><tr><th scope="col">Session</th><th scope="col">Close</th><th scope="col">From first</th></tr></thead>
          <tbody>{points.slice().reverse().map(({day, close}) => <tr key={day}>
            <th scope="row">{date(day)}</th>
            <td>{amount(close)}</td>
            <td>{first.close && close ? signed((close / first.close - 1) * 100) : '—'}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </details>
  </>
}

function MarketFocus({desk, quote, loading}:{desk:Desk; quote?:MarketQuote; loading:boolean}) {
  const {ticker, company} = desk
  const path = company(ticker)
  const details = [ticker, quote?.exchange, sessionName(quote?.market_state)].filter(Boolean)
  return <section className="focus-market" aria-labelledby="selected-listing">
    <div className="focus-top">
      <div>
        <Link id="selected-listing" className="focus-title" to={path}>
          {instrumentName(ticker, quote?.company)} <ArrowUpRight size={16}/>
        </Link>
        <p>{details.join(' · ')}</p>
      </div>
      <Link to={path} className="desk-inline">Full chart <ChevronRight size={14}/></Link>
    </div>
    <div className="quote-headline">
      <strong>{hasPrice(quote) ? quoteValue(quote) : '—'}</strong>
      {hasPrice(quote) && Number.isFinite(quote.change_percent) &&
        <span className={moveClass(quote.change_percent)}>{signed(quote.change_percent)} <small>vs prior close</small></span>}
    </div>
    <p className="quote-timestamp" role="status">
      {hasPrice(quote) ? <>{quoteDetails(quote)} · <SourceLink source={quote.source}/></>
        : loading ? 'Awaiting provider quote…' : 'Quote unavailable for ' + ticker}
    </p>
    <SessionChart key={ticker} desk={desk}/>
  </section>
}

function MiniChart({quote}:{quote?:MarketQuote}) {
  const closes = quote?.sparkline
  if (!closes || closes.length < 2 || closes.some(n => !Number.isFinite(n) || n <= 0)) {
    return <small aria-label="Trend unavailable">—</small>
  }
  const delta = (closes[closes.length - 1] / closes[0] - 1) * 100
  const label = 'Last ' + closes.length + ' closes · ' + signed(delta)
  const low=Math.min(...closes)
  const range=Math.max(...closes)-low
  const line=closes.map((price,i)=>{
    const x=i*140/(closes.length-1)
    const y=range ? 28-26*((price-low)/range) : 15
    return x+','+y
  }).join(' ')
  return <div className="tape-mini" role="img" aria-label={label} title={label}>
    <svg viewBox="0 0 140 30" width="100%" height="30" preserveAspectRatio="none" aria-hidden>
      <polygon points={'0,30 '+line+' 140,30'} fill="var(--blue)" fillOpacity=".08"/>
      <polyline points={line} fill="none" stroke="var(--blue)" strokeWidth="1.5" vectorEffect="non-scaling-stroke"/>
    </svg>
  </div>
}

function TickerStrip({quotes, company}:{quotes:MarketQuote[]; company:Desk['company']}) {
  const [paused, setPaused] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  return <div className="ticker-wrap">
    <div className={'ticker-track' + (paused ? ' paused' : '')}>
      {[0,1].map(run => <div className="ticker-row" key={run} aria-hidden={run === 1}>
        {quotes.map(q => <Link tabIndex={run === 1 ? -1 : 0} to={company(q.ticker)} key={q.ticker} title={quoteDetails(q)}>
          {instrumentName(q.ticker)} <strong>{quoteValue(q)}</strong>
          {Number.isFinite(q.change_percent) && <em className={moveClass(q.change_percent)}>{signed(q.change_percent)}</em>}
        </Link>)}
      </div>)}
    </div>
    <button className="ticker-toggle" aria-label={paused ? 'Resume ticker' : 'Pause ticker'} onClick={() => setPaused(p => !p)}>
      {paused ? <Play size={14}/> : <Pause size={14}/>}
    </button>
  </div>
}

export function MarketDashboard({desk}:{desk:Desk}) {
  const { watch, toggleWatch } = useWorkspace()
  const { region, ticker, symbols, page, pageCount, movers, update, company } = desk
  const market = useMarketRead(symbols.join(','), overview, 0, 65000)
  const loading = market.data === undefined && !market.error
  const quotes = new Map((market.data ?? []).map(q => [q.ticker, q]))
  const priced = symbols.map(symbol => quotes.get(symbol)).filter(hasPrice)
  const ranked = priced.filter(recentMove)
    .sort((a,b) => Math.abs(b.change_percent!) - Math.abs(a.change_percent!))
  const rows = movers ? ranked.map(q => q.ticker) : symbols
  const status = loading ? 'Loading quotes…' : priced.length + ' of ' + symbols.length + ' quotes'

  return <section id="market" aria-label="Market overview">
    <header className="region-bar">
      <div role="group" aria-label="Market region">
        {regions.map(key => <button key={key} aria-pressed={region === key}
          onClick={() => update({region:key})}>{regionNames[key]}</button>)}
      </div>
      <span role="status">India &amp; US equities · {status}</span>
    </header>
    {priced.length > 0 && <TickerStrip quotes={priced} company={company}/>}
    {market.error && <p className="notice" role="alert">
      {market.error} {priced.length ? 'Showing previous quotes. Check timestamps.' : 'Quotes unavailable.'}
    </p>}
    <div className="market-grid market-board">
      <MarketFocus desk={desk} quote={quotes.get(ticker)} loading={loading}/>
      <section className="tape" aria-label="Listings">
        <div className="sessions">
          <h2>Listings</h2>
          <div role="group" aria-label="Listing order">
            <button aria-pressed={!movers} onClick={() => update({movers:'0'})}>All</button>
            <button aria-pressed={movers} onClick={() => update({movers:'1'})}>Top moves</button>
          </div>
        </div>
        <div className="tape-row tape-key"><span>Instrument</span><span>Trend</span><span>Last / change</span></div>
        {rows.map(symbol => {
          const q = quotes.get(symbol)
          const saved = watch.includes(symbol)
          const index = symbol.startsWith('^')
          const name = instrumentName(symbol, q?.company)
          const price = hasPrice(q) ? quoteValue(q) : loading ? '…' : '—'
          const change = hasPrice(q) ? q.change_percent : undefined
          const timestamp = hasPrice(q) ? quoteDetails(q) : loading ? 'Loading quote' : 'Quote unavailable'
          return <div className={'tape-row' + (ticker === symbol ? ' chosen' : '')} key={symbol}>
            <button className="pick-listing" aria-label={'Chart ' + symbol} aria-pressed={ticker === symbol}
              title={name} aria-controls="selected-listing" onClick={() => update({ticker:symbol})}>
              <strong>{index ? name : symbol}</strong>
              <small>{index ? symbol : name}</small>
            </button>
            <MiniChart quote={q}/>
            <Link to={company(symbol)} title={timestamp} aria-label={'Open ' + symbol + ' overview'}
              aria-description={[price, signed(change), timestamp].join(' · ')}>
              {price}<small className={moveClass(change)}>{signed(change)}</small>
            </Link>
            <button aria-label={(saved ? 'Remove ' : 'Save ') + symbol} aria-pressed={saved} onClick={() => toggleWatch(symbol)}>
              <Bookmark size={15} fill={saved ? 'currentColor' : 'none'}/>
            </button>
          </div>
        })}
        {!rows.length && <p role="status">{loading ? status : 'No recent price movements available.'}</p>}
        {pageCount > 1 && <button className="text-button" onClick={() => update({page:String(page % pageCount + 1)})}>
          {page === pageCount ? 'First listings' : 'More Indian listings'} <ArrowUpRight size={14}/>
        </button>}
        <small>
          {movers && 'Ranked by absolute percentage change on this page. Quotes older than four days are excluded. '}
          Select a name to chart it or a price to open the listing. Quotes may be delayed.
        </small>
      </section>
    </div>
    <section className="desk-columns market-following">
      <div>
        <h2>Following</h2>
        {watch.length ? <div className="desk-watch">
          {watch.map(symbol => <Link key={symbol} to={company(symbol)}>{symbol} <ArrowUpRight size={12}/></Link>)}
        </div> : <p>Use the bookmark beside a listing to follow it here.</p>}
        <Link className="desk-inline" to="/watchlist">Manage watchlist <ArrowUpRight size={15}/></Link>
      </div>
    </section>
  </section>
}

const homeSymbols={
  global:['^GSPC','^IXIC','^NSEI','^BSESN'],
  india:['^NSEI','^BSESN','^NSEBANK','RELIANCE.NS'],
  us:['^GSPC','^IXIC','^DJI','AAPL'],
}

export function MarketSnapshot(){
  const {preferences}=useWorkspace()
  const [region,setRegion]=useState<MarketRegion>(preferences.market??'global')
  const symbols=homeSymbols[region]
  const {data,error,retry}=useMarketRead(symbols.join(','),overview)
  const quotes=symbols.map(symbol=>data?.find(quote=>quote.ticker===symbol))
  const moves=quotes.filter(hasPrice).filter(recentMove)
  const up=moves.filter(quote=>quote.change_percent!>0).length
  const down=moves.filter(quote=>quote.change_percent!<0).length
  return <section id="overview-market" className="market-snapshot" aria-label="Market snapshot">
    <header>
      <h2>Market snapshot</h2>
      <div role="group" aria-label="Market region">
        {regions.map(key=><button key={key} aria-pressed={region===key} onClick={()=>setRegion(key)}>
          {key==='global'?'India + US':regionNames[key]}
        </button>)}
      </div>
      <CompanySearch key={region} region={region} desk={'region='+region}/>
    </header>
    <div className="snapshot-strip">{symbols.map((symbol,i)=>{
      const quote=quotes[i]
      const priced=hasPrice(quote)
      return <Link key={symbol} to={companyPath(symbol)+'?desk='+encodeURIComponent('region='+region+'&ticker='+symbol)}>
        <span>{instrumentName(symbol)} <ArrowUpRight size={14}/></span>
        <div><strong>{priced&&(symbol.startsWith('^')||quote.currency)?quoteValue(quote):'—'}</strong>
          {priced&&Number.isFinite(quote.change_percent)&&<b className={moveClass(quote.change_percent)}>{signed(quote.change_percent)}</b>}
        </div>
        {priced&&<MiniChart quote={quote}/>}
        <small>{priced?quoteDetails(quote):data||error?'Quote unavailable':'Checking quote…'}</small>
        {quote?.source?.name&&<small>{quote.source.name}</small>}
      </Link>
    })}</div>
    <div className="snapshot-caption">
      <span role="status">{error||(!data?'Loading market data…':moves.length?
        up+' up · '+down+' down · '+(moves.length-up-down)+' flat across '+moves.length+' recent quotes vs prior close':
        'No recent session changes to compare. Check observation dates.')}</span>
      {(error||data?.length===0)&&<button className="text-button" onClick={retry}>Retry quotes</button>}
      <Link to={'/markets?region='+region} className="desk-inline">Open Market Desk <ArrowUpRight size={15}/></Link>
    </div>
  </section>
}
