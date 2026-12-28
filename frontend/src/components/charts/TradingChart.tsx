import { useId, useState } from 'react'
import { Area, AreaChart, Bar, Brush, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ChartPoint, PriceHistory } from '../../types'
import { financial } from '../../utils/financial'
import { date, sourceURL } from '../../utils/display'

type CandleProps = { x:number;y:number;width:number;height:number;payload:ChartPoint }
function candle(properties:unknown) {
  const {x,y,width,height,payload} = properties as CandleProps
  if (payload.open == null || payload.high == null || payload.low == null || !Number.isFinite(height)) return <g/>
  const pixel=(value:number)=>payload.high === payload.low ? y : y + height*(payload.high!-value)/(payload.high!-payload.low!)
  const a=pixel(payload.open), b=pixel(payload.close)
  const color=payload.close>=payload.open ? 'var(--accent)' : 'var(--danger)'
  return <g stroke={color} fill={color}><line x1={x+width/2} x2={x+width/2} y1={y} y2={y+height}/>
    <rect x={x+1} y={Math.min(a,b)} width={Math.max(1,width-2)} height={Math.max(1,Math.abs(a-b))} rx={1}/></g>
}

const ticks = { fontSize: 11, fill: 'var(--muted)' }
const tooltip = { background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 8 }
const cursor = { stroke: 'var(--muted)', strokeDasharray: '3 4' }
const ranges = [[30,'1M'], [90,'3M'], [180,'6M'], [0,'All']] as const
const overlays = [
  ['sma', 'SMA', 'var(--gold)', undefined],
  ['ema', 'EMA', 'var(--text)', '6 3'],
  ['upper', 'Upper band', 'var(--muted)', '2 4'],
  ['lower', 'Lower band', 'var(--muted)', '2 4'],
] as const
const columns = {
  open:'Open', high:'High', low:'Low', close:'Close', volume:'Volume',
  sma:'SMA', ema:'EMA', upper:'Upper band', lower:'Lower band',
  rsi:'RSI', macd:'MACD', signal:'Signal', histogram:'Histogram',
  return_percent:'Price change', drawdown:'Drawdown',
}
type Field = keyof typeof columns
type Panel = 'volume' | 'rsi' | 'macd' | 'return_percent' | 'drawdown'

function unitFor(field: Field, unit: string) {
  if (field === 'volume') return 'shares'
  if (field === 'rsi') return ''
  if (field === 'drawdown' || field === 'return_percent') return '%'
  return unit
}

function SessionTable({ data, unit, baseline }: { data: ChartPoint[]; unit: string; baseline: string }) {
  const fields = (Object.keys(columns) as Field[]).filter(field =>
    data.some(point => point[field] != null))
  return <details>
    <summary>Session data and indicator values</summary>
    <div className="table-wrap" role="region" aria-label="Scrollable session data" tabIndex={0}>
      <table>
        <caption>Selected sessions · Price change from {baseline} · A dash indicates unavailable data.</caption>
        <thead><tr>
          <th scope="col">Date</th>
          {fields.map(field => <th scope="col" key={field}>{columns[field]}</th>)}
        </tr></thead>
        <tbody>{data.map(point => <tr key={point.day}>
          <th scope="row">{point.day}</th>
          {fields.map(field => <td key={field}>
            {financial(point[field], unitFor(field, unit), false)}
          </td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </details>
}

function IndicatorPanel({ title, data, id, kind, unit, latest }: {
  title: string
  data: ChartPoint[]
  id: string
  kind: Panel
  unit: string
  latest: ChartPoint
}) {
  if (!data.some(point => point[kind] != null)) return null
  const denomination = unitFor(kind, unit)
  const axis = kind === 'volume' ? '' : denomination
  const volume = kind === 'volume'
  return <div className="indicator">
    <h4>{title} <span>{latest.day} · {financial(latest[kind], denomination, false)}</span></h4>
    {kind === 'macd' && <small>
      Dashed signal {financial(latest.signal, unit, false)} · Histogram {financial(latest.histogram, unit, false)}
    </small>}
    <div><ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} syncId={id} margin={{right:14,left:0}}>
        <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="3 5"/>
        <XAxis dataKey="day" hide/>
        <YAxis width={76} tick={ticks} domain={kind === 'rsi' ? [0,100] : volume ? [0,'auto'] : ['auto','auto']}
          tickFormatter={n => financial(n, axis)}/>
        <Tooltip contentStyle={tooltip} cursor={cursor} formatter={(n:number) => financial(n, denomination, false)}/>
        {volume && <Bar dataKey="volume" name="Volume" fill="var(--accent)" isAnimationActive={false}/>}
        {kind === 'rsi' && [30,70].map(level =>
          <ReferenceLine key={level} y={level} stroke="var(--muted)" strokeDasharray="3 3"/>)}
        {kind !== 'rsi' && !volume && <ReferenceLine y={0} stroke="var(--muted)" strokeDasharray="3 3"/>}
        {kind === 'macd' && <>
          <Bar dataKey="histogram" name="Histogram" fill="var(--muted)" isAnimationActive={false}/>
          <Line dataKey="signal" name="Signal" stroke="var(--gold)" strokeDasharray="6 3" dot={false} isAnimationActive={false}/>
        </>}
        {!volume && <Line dataKey={kind} name={columns[kind]} stroke="var(--accent)" strokeWidth={2}
          dot={data.filter(row => row[kind] != null).length < 4} isAnimationActive={false}/>}
      </ComposedChart>
    </ResponsiveContainer></div>
  </div>
}

function IndicatorGuide() {
  return <details className="session-guide">
    <summary>How to read these indicators</summary>
    <dl>
      <dt>Trend · 20 sessions</dt>
      <dd>The simple moving average (SMA) weights closes equally. The exponential average (EMA) gives more weight to recent closes.</dd>
      <dt>Volatility · 20 sessions</dt>
      <dd>Bollinger bands sit two standard deviations above and below the SMA. Wider bands indicate more dispersion in recent closing prices.</dd>
      <dt>Momentum · 14 sessions</dt>
      <dd>The relative strength index (RSI) compares recent gains and losses on a 0–100 scale. The dashed guides mark 30 and 70.</dd>
      <dt>Moving average convergence divergence (MACD)</dt>
      <dd>MACD subtracts the 26-session EMA from the 12-session EMA. The signal averages MACD over nine sessions. The histogram shows MACD minus the signal.</dd>
      <dt>Participation and drawdown</dt>
      <dd>Volume counts shares traded per session. Drawdown measures the percentage decline from the highest close so far in this history.</dd>
    </dl>
  </details>
}

export function TradingChart({ history, expanded = true }: { history: PriceHistory; expanded?: boolean }) {
  const syncId = useId()
  const [range, setRange] = useState(0)
  const [mode, setMode] = useState<'candles' | 'close'>('candles')
  const [showTrend, setShowTrend] = useState(false)
  const [zoom, setZoom] = useState<{ startIndex?: number; endIndex?: number }>({})
  const series = history.points
  const last = series.at(-1)
  const first = series[0]
  const index = history.ticker.startsWith('^')
  const unit = index ? '' : history.currency
  const label = index ? 'Index points' : unit || 'Currency unavailable'
  if (!last || !first) return <p className="empty">Completed sessions are unavailable.</p>
  if (series.length < 2) return <p>Only one completed session is available · {last.day} · {financial(last.close, unit, false)}</p>

  const span = (Date.parse(last.day) - Date.parse(first.day)) / 86400000
  const lower = Date.parse(last.day) - range * 86400000
  const data = series.filter(p => !range || Date.parse(p.day) >= lower).map(p => ({
    ...p, band: p.low != null && p.high != null && p.open != null ? [p.low, p.high] : null,
  }))
  const visible = data.slice(zoom.startIndex ?? 0, (zoom.endIndex ?? data.length - 1) + 1)
  const latest = visible.at(-1) ?? last
  const candles = data.length > 1 && data.every(point => point.band)
  const useCandles = mode === 'candles' && candles
  const available = overlays.filter(([field]) => data.some(point => point[field] != null))
  const link = sourceURL(history.source.url)
  const panels: [Panel, string][] = [
    ['volume', 'Trading volume · shares'],
    ['rsi', 'RSI · 14 sessions'],
    ['macd', 'MACD · 12 / 26 / 9 sessions'],
    ['return_percent', 'Price change since ' + first.day],
    ['drawdown', 'Drawdown from running peak since ' + first.day],
  ]

  function selectRange(days: number) {
    setRange(days)
    setZoom({})
  }

  return <figure className="dossier-panel trading-figure">
    <div className="chart-toolbar">
      <div>
        <h3>{history.ticker} price action</h3>
        <small>{label} · {history.source.name} · Unadjusted closes</small>
      </div>
      {span >= 30 && <div className="segmented" role="group" aria-label="Chart period">
        {ranges.filter(([days]) => days <= span).map(([days, name]) =>
          <button key={days} type="button" aria-pressed={days === range}
            title={days ? 'Last ' + days + ' calendar days' : 'Full history'}
            onClick={() => selectRange(days)}>{name}</button>)}
      </div>}
    </div>
    <div className="chart-options">
      {candles ? <div className="segmented" role="group" aria-label="Price series type">
        <button type="button" aria-pressed={useCandles} onClick={() => setMode('candles')}>Candles</button>
        <button type="button" aria-pressed={!useCandles} onClick={() => setMode('close')}>Close</button>
      </div> : <small>Close only · Incomplete candle data</small>}
      {available.length > 0 && <label>
        <input type="checkbox" checked={showTrend} onChange={event => setShowTrend(event.target.checked)}/>
        Moving averages &amp; bands
      </label>}
    </div>
    <div className="session-readout" aria-live="polite">
      <span>{visible[0]?.day} to {latest.day} · {visible.length} sessions</span>
      <strong>Close {financial(latest.close, unit, false)}</strong>
    </div>
    {showTrend && available.length > 0 && <div className="session-legend">
      {available.map(([field, name, color, dash]) => <span key={field}>
        <svg width="24" height="8" aria-hidden="true"><path d="M0 4H24" stroke={color} strokeWidth="2" strokeDasharray={dash}/></svg>
        {name} · 20 sessions · {financial(latest[field], unit, false)}
      </span>)}
    </div>}
    <div className="price-chart"><ResponsiveContainer width="100%" height="100%">
      <ComposedChart key={range} data={data} syncId={syncId} margin={{top:12,right:14,bottom:0,left:0}}>
        <CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 5"/>
        <XAxis dataKey="day" tick={ticks} minTickGap={28} tickLine={false} axisLine={false}/>
        <YAxis domain={['auto','auto']} tick={ticks} width={76} tickFormatter={n => financial(n, unit)}/>
        <Tooltip cursor={cursor} contentStyle={tooltip} formatter={(raw:number | number[], name) => [
          Array.isArray(raw) ? raw.map(n => financial(n, unit, false)).join(' – ') : financial(raw, unit, false), name,
        ]}/>
        {useCandles && <>
          <Bar dataKey="band" name="Session low / high" shape={candle} isAnimationActive={false} maxBarSize={12}/>
          <Line dataKey="open" name="Open" stroke="var(--text)" strokeOpacity={0} dot={false} activeDot={false} isAnimationActive={false}/>
        </>}
        <Line dataKey="close" name="Close" stroke="var(--accent)" strokeWidth={2}
          strokeOpacity={useCandles ? 0 : 1} dot={!useCandles && visible.length < 4} isAnimationActive={false}/>
        {showTrend && available.map(([field, name, color, dash]) =>
          <Line key={field} dataKey={field} name={name} stroke={color} strokeDasharray={dash} dot={false} isAnimationActive={false}/>)}
        {data.length > 10 && <Brush dataKey="day" height={26} stroke="var(--muted)" fill="var(--surface)"
          travellerWidth={12} onChange={setZoom}/>}
      </ComposedChart>
    </ResponsiveContainer></div>
    {expanded && panels.map(([kind, title]) => <IndicatorPanel key={kind + range} kind={kind}
      title={title} data={data} id={syncId} latest={latest} unit={unit}/>)}
    {(expanded || available.length > 0) && <IndicatorGuide/>}
    <SessionTable data={visible} unit={unit} baseline={first.day}/>
    <figcaption>
      Completed sessions only. Zooming keeps the original indicator windows and price baseline.
      {' '}{link && <a href={link} target="_blank" rel="noopener noreferrer">{history.source.name} price history</a>}
    </figcaption>
  </figure>
}

export function SessionPriceChart({points,amount,missing}:{
  points:{day:string;close:number|null}[]
  amount:(price:number)=>string
  missing:number
}){
  return (
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={points} accessibilityLayer margin={{top:14,right:10,left:0,bottom:0}}>
          <CartesianGrid stroke="var(--line)" strokeDasharray="3 5" vertical={false}/>
          <XAxis dataKey="day" axisLine={false} tickLine={false} minTickGap={24} tickMargin={10}
            tickFormatter={day => date(day).split(',')[0]} tick={{fill:'var(--muted)',fontSize:11}}/>
          <YAxis orientation="right" axisLine={false} tickLine={false} domain={['auto','auto']}
            tickFormatter={v => v.toLocaleString('en-US',{maximumFractionDigits:2})} tick={{fill:'var(--muted)',fontSize:11}} width={68}/>
          <Tooltip contentStyle={{background:'var(--surface)',border:'1px solid var(--line)'}}
            labelFormatter={day => date(day)} formatter={(v:number) => [amount(v),'Close']}/>
          <Area dataKey="close" type="linear" connectNulls={false} dot={missing > 0} strokeWidth={2.3}
            stroke="var(--accent)" fill="var(--accent)" fillOpacity={0.09} isAnimationActive={false} baseValue="dataMin"/>
        </AreaChart>
      </ResponsiveContainer>
  )
}
