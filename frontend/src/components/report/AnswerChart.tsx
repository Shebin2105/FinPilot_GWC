import { useId, useState, type ReactNode } from 'react'
import type { AnswerSection, AnswerSeries, Metric } from '../../types'
import { date, formatted, metricName } from '../../utils/reportFormat'

type Metrics = Map<string, Metric>
type Plot = { series: AnswerSeries; points: Metric[]; latest: Metric; previous: Metric }

export function resolveSeries(series: AnswerSeries, metrics: Metrics): Plot | null {
  if (!series || !Array.isArray(series.references) || series.references.length < 2 ||
    series.references.length > 5 || typeof series.change !== 'string' || !series.change.trim()) return null
  const points: Metric[] = []
  for (const ref of series.references) {
    const point = metrics.get(ref)
    if (!point?.period?.end || !Number.isFinite(Date.parse(point.period.end)) ||
      !['annual','quarterly'].includes(point.period.label ?? '') ||
      !['observed','derived'].includes(point.kind) || point.value == null ||
      !String(point.value).trim() || !Number.isFinite(Number(point.value))) return null
    const prior = points.at(-1)
    if (prior && (prior.metric !== point.metric || prior.unit !== point.unit ||
      prior.kind !== point.kind || prior.method !== point.method ||
      !prior.period || prior.period.label !== point.period.label || prior.period.end >= point.period.end)) return null
    points.push(point)
  }
  const previous = points.slice(0,-1).find(p => p.metric_id === series.comparison)
  return previous ? { series, points, previous, latest: points[points.length - 1] } : null
}

function Trend({ plot, print }: { plot: Plot; print: boolean }) {
  const id = useId()
  const [hover, setHover] = useState<number>()
  const { points, latest, previous } = plot
  const values = points.map(p => Number(p.value))
  const high = Math.max(...values), low = Math.min(...values)
  const span = high - low
  const scale = (v: number) => span ? 81 - 65 * (v - low) / span : 48
  const coords = values.map((v, i) => ({ x: 8 + 364 * i / (values.length - 1), y: scale(v) }))
  const path = coords.map(({x,y}, i) => (i ? 'L' : 'M') + x + ',' + y).join(' ')
  const active = print || hover == null ? latest : points[hover] ?? latest
  const summary = points.map(p => date(p.period?.end) + ' ' + formatted(p)).join(', ')
  return <figure className="ans-trend">
    <figcaption>
      <span>{metricName(latest.metric)}<small>{date(active.period?.end)}</small></span>
      <strong>{formatted(active)}</strong>
    </figcaption>
    <div className="ans-plot" onPointerLeave={() => setHover(undefined)}>
      <svg viewBox="0 0 380 100" preserveAspectRatio="none" role="img"
        aria-label={metricName(latest.metric) + ' · ' + summary}>
        <defs>
          <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop stopColor="currentColor" stopOpacity=".24"/>
            <stop offset="100%" stopColor="currentColor" stopOpacity=".015"/>
          </linearGradient>
        </defs>
        {[16,48,81].map(y => <path key={y} d={'M8 ' + y + 'H372'} stroke="currentColor"
          strokeOpacity=".22" strokeDasharray="3 5"/>)}
        {low < 0 && high > 0 && <path d={'M8 ' + scale(0) + 'H372'} stroke="var(--muted)"/>}
        <path d={path + ' L372 98 H8 Z'} fill={'url(#' + id + ')'}/>
        <path d={path} fill="none" stroke="currentColor" strokeWidth="2.3" vectorEffect="non-scaling-stroke"/>
        {coords.map(({x,y},i) => <circle key={i} cx={x} cy={y} r={active === points[i] ? 4.6 : 3.4}
          stroke="currentColor" strokeWidth={2} fill={active === points[i] ? 'currentColor' : 'var(--surface)'}/>)}
      </svg>
      {!print && points.map((p,i) => {
        const step = 100 / (points.length - 1)
        return <button key={p.metric_id} type="button" aria-label={date(p.period?.end) + ', ' + formatted(p)}
          style={{left: Math.max(0,(i-.5)*step)+'%', right: Math.max(0,(points.length-i-1.5)*step)+'%'}}
          onPointerEnter={() => setHover(i)} onFocus={() => setHover(i)}
          onClick={() => setHover(i)} onBlur={() => setHover(undefined)}/>
      })}
    </div>
    <div className="ans-axis">
      <span>{date(points[0].period?.end)}</span>
      <span>{date(latest.period?.end)}</span>
    </div>
    <div className="ans-comparison">
      <span>{formatted(previous)} → {formatted(latest)}</span>
      <span>{plot.series.change}</span>
    </div>
  </figure>
}

export function AnswerChart({ section, metrics, cite, print=false }: {
  section: AnswerSection; metrics: Metrics; cite: (ids: string[]) => ReactNode; print?: boolean
}) {
  const [selection, select] = useState(0)
  const plots = section.series.map(s => resolveSeries(s,metrics)).filter((p): p is Plot => !!p)
  const active = plots[selection] ?? plots[0]
  if (!active) return null
  const [title, period] = section.title.split(' · ')
  return <div className="ans-panel">
    <h3>{title}</h3>
    <div className="ans-range">{period}</div>
    <p>{section.text} {cite(section.references)}</p>
    <Trend key={active.latest.metric_id} plot={active} print={print}/>
    <div className="ans-measures">
      {plots.map(({latest,previous,series}, i) => {
        const change = series.change
        const label = <><span>{metricName(latest.metric)}</span>
          {print && <span>{formatted(previous)}</span>}
          <strong>{formatted(latest)}</strong>
          <span className={change.startsWith('-') ? 'ans-fall' : 'ans-change'}>{change}</span></>
        return <div className="ans-measure" key={latest.metric_id}>
          {print ? <div>{label}</div> :
            <button type="button" aria-pressed={i===selection} onClick={() => select(i)}>
              {label}
            </button>}
          {cite([series.comparison, latest.metric_id])}
        </div>
      })}
    </div>
  </div>
}
