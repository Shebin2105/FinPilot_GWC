import { useState } from 'react'
import { Bar, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Metric } from '../../types'
import { date, metricName } from '../../utils/display'
import { financial, frequencyData, periodName } from '../../utils/financial'

interface ChartDefinition {
  title: string
  unit: string
  frequency: string
  bars?: boolean
}

interface ChartProps extends ChartDefinition {
  points: Metric[]
  names: string[]
}

interface Series {
  name: string
  color: string
  values: Map<string, number>
}

function unitLabel(unit: string) {
  if (unit === 'fraction' || unit === '%') return 'Percent'
  if (unit === 'x') return 'Multiple'
  return unit
}

function comparable(point: Metric, latest: Metric) {
  if (point.method !== latest.method || point.kind !== latest.kind) return false
  if (point.price_basis !== latest.price_basis) return false
  const period = point.period!
  const basis = latest.period!
  if (!period.start || !basis.start) return !period.start && !basis.start
  const duration = Date.parse(period.end) - Date.parse(period.start)
  const reference = Date.parse(basis.end) - Date.parse(basis.start)
  return Math.abs(duration - reference) <= 8 * 86400000
}

function chartHistory({ points, names, frequency, unit }: ChartProps) {
  const candidates = points.filter(p => p.period?.label === frequency &&
    names.includes(p.metric) && p.unit === unit && p.kind !== 'scenario' &&
    !!p.period.end && Number.isFinite(Date.parse(p.period.end)))
  const records = frequencyData(candidates, names, frequency, unit)
  const series: Series[] = []
  for (const name of names) {
    const history = records.filter(p => p.metric === name)
    const latest = history.at(-1)
    if (!latest) continue
    const values = new Map<string, number>()
    for (const point of history) {
      if (comparable(point, latest)) values.set(point.period!.end, Number(point.value))
    }
    if (values.size < 2) continue
    series.push({ name, values, color: 'var(--plot-' + (series.length % 3 + 1) + ')' })
  }
  const included = new Set(series.map(s => s.name))
  // Retain a missing or conflicting observation as a gap, including on single-series lines.
  const days = [...new Set(candidates.filter(p => included.has(p.metric)).map(p => p.period!.end))].sort()
  return { days, series }
}

interface ChartWindow {
  days: string[]
  visible: Series[]
}

function ChartValues({ days, visible, title, unit }: ChartWindow & Pick<ChartDefinition, 'title' | 'unit'>) {
  return <details className="comparison-data">
    <summary>View chart data</summary>
    <div className="table-wrap" tabIndex={0} role="region" aria-label={title + ' data'}>
      <table>
        <caption>{title} · {unitLabel(unit)} · selected series</caption>
        <thead>
          <tr>
            <th scope="col">Period end</th>
            {visible.map(line => <th key={line.name} scope="col">{metricName(line.name)}</th>)}
          </tr>
        </thead>
        <tbody>
          {days.map(day => <tr key={day}>
            <th scope="row"><time dateTime={day}>{date(day)}</time></th>
            {visible.map(line => {
              const amount = line.values.get(day)
              return <td key={line.name}>
                {amount == null ? 'Unavailable' : financial(amount, unit, false)}
              </td>
            })}
          </tr>)}
        </tbody>
      </table>
    </div>
  </details>
}

function HistoryWindow({ days, daily, limit, onChange }: {
  days: string[]
  daily: boolean
  limit: number
  onChange: (limit: number) => void
}) {
  const options = (daily ? [20, 60, 120] : [4, 8]).filter(n => n < days.length)
  if (!options.length) return null
  return <label className="comparison-window">Show
    <select value={options.includes(limit) ? limit : 0} onChange={event => onChange(Number(event.target.value))}>
      {options.map(n => <option key={n} value={n}>Last {n} {daily ? 'sessions' : 'periods'}</option>)}
      <option value={0}>All {days.length}</option>
    </select>
  </label>
}

function SeriesLegend({ series, visible, onToggle, title }: {
  series: Series[]
  visible: Series[]
  onToggle: (name: string) => void
  title: string
}) {
  return <div className="comparison-key" role="group" aria-label={title + ' series'}>
    {series.map(line => {
      const active = visible.includes(line)
      const locked = active && visible.length === 1
      return <label key={line.name}>
        {series.length > 1 && <input type="checkbox"
          checked={active}
          aria-disabled={locked}
          onChange={() => { if (!locked) onToggle(line.name) }}
        />}
        <svg width="10" height="10" aria-hidden="true">
          <rect width="10" height="10" rx="2" fill={line.color}/>
        </svg>
        {metricName(line.name)}
      </label>
    })}
  </div>
}

function axisLabel(value: number, unit: string) {
  const label = financial(value, unit)
  if (label.length <= 13 || !/^[A-Z]{3}$/.test(unit)) return label
  // Long crore and lakh labels otherwise spill beyond the plot on small screens.
  return new Intl.NumberFormat(unit === 'INR' ? 'en-IN' : 'en-US', {
    notation: 'compact',
    maximumSignificantDigits: 4,
  }).format(value)
}

function Plot({ days, visible, bars, unit, frequency }: ChartWindow & Omit<ChartDefinition, 'title'>) {
  const data = days.map(day => ({
    day,
    ...Object.fromEntries(visible.map(s => [s.name, s.values.get(day) ?? null])),
  }))
  const amounts = visible.flatMap(s => days.flatMap(day => s.values.get(day) ?? []))
  const minimum = Math.min(0, ...amounts)
  const maximum = Math.max(0, ...amounts)
  const zeroCrossing = minimum < 0 && maximum > 0
  const repeatedYear = frequency === 'annual' && new Set(days.map(day => day.slice(0, 4))).size < days.length
  const tick = { fontSize: 11, fill: 'var(--muted)' }
  const daily = frequency === 'daily'
  return <div className="dossier-chart" aria-hidden="true">
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} margin={{top: 12, right: 14, bottom: 4, left: 0}}>
        <CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 5"/>
        <XAxis dataKey="day" minTickGap={20} tick={tick}
          tickFormatter={day => repeatedYear ? day : periodName(day, frequency)}
          axisLine={false} tickLine={false}
        />
        <YAxis width={92} tick={tick}
          domain={bars ? [minimum, maximum || (minimum === 0 ? 1 : 0)] : ['auto', 'auto']}
          tickFormatter={n => axisLabel(n, unit)}
          axisLine={false} tickLine={false}
        />
        {zeroCrossing && <ReferenceLine y={0} stroke="var(--muted)"/>}
        <Tooltip formatter={(n: number) => financial(n, unit)}
          labelFormatter={day => date(String(day))}
          contentStyle={{background:'var(--surface)', border:'1px solid var(--line)', borderRadius:8}}
          itemStyle={{color:'var(--text)'}}
          cursor={{fill:'var(--line)', fillOpacity:0.4, stroke:'var(--muted)'}}
        />
        {visible.map((line, index) => bars
          ? <Bar key={line.name} dataKey={line.name} name={metricName(line.name)}
              fill={line.color} maxBarSize={42} isAnimationActive={false}/>
          : <Line key={line.name} dataKey={line.name} name={metricName(line.name)}
              stroke={line.color} strokeWidth={2} strokeDasharray={['', '7 3', '2 3'][index]}
              dot={daily ? false : {r:3}} connectNulls={false} isAnimationActive={false}/>
        )}
      </ComposedChart>
    </ResponsiveContainer>
  </div>
}

export function ComparisonChart(props: ChartProps) {
  const { title, frequency, unit, bars } = props
  const { series, days } = chartHistory(props)
  if (!series.length) return null
  const identity = [frequency, unit, ...series.map(s => s.name), days[0], days.at(-1)].join('|')
  return <ComparisonFigure key={identity} series={series} history={days}
    title={title} frequency={frequency} unit={unit} bars={bars}/>
}

function ComparisonFigure({ title, frequency, unit, bars, series, history }:
  ChartDefinition & { series: Series[]; history: string[] }) {
  const daily = frequency === 'daily'
  const [limit, setLimit] = useState(daily ? 0 : 8)
  const [hidden, setHidden] = useState<string[]>([])
  const days = limit ? history.slice(-limit) : history
  const visible = series.filter(line => !hidden.includes(line.name))
  const missing = visible.some(line => days.some(day => !line.values.has(day)))
  const hasTrend = visible.some(line => days.filter(day => line.values.has(day)).length > 1)
  function toggle(name: string) {
    setHidden(current => current.includes(name) ? current.filter(item => item !== name) : [...current, name])
  }
  return <figure className="dossier-panel finance-figure" aria-label={title}>
    <div className="comparison-heading">
      <h3>{title}</h3>
      <HistoryWindow days={history} daily={daily} limit={limit} onChange={setLimit}/>
    </div>
    <SeriesLegend series={series} visible={visible} title={title} onToggle={toggle}/>
    {hasTrend
      ? <Plot days={days} visible={visible} frequency={frequency} unit={unit} bars={bars}/>
      : <p role="status">Fewer than two comparable values in this selection. Check the data below.</p>}
    <ChartValues days={days} visible={visible} title={title} unit={unit}/>
    <figcaption aria-live="polite">
      {unitLabel(unit)} · {frequency} · {days[0]} – {days.at(-1)}
      {missing && <span>Some dates lack a comparable value.</span>}
    </figcaption>
  </figure>
}
