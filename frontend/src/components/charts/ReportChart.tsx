import { useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Metric, Report } from '../../types'
import { value } from '../../utils/display'

export function ReportChart({report}: {report: Report}) {
  const [selected,setSelected] = useState(0)
  const index = new Map(report.metrics.map(m => [m.metric_id,m]))
  const series = report.chart_series.map(row => row.map(ref => index.get(ref)).filter((point): point is Metric => Boolean(point)))
    .filter(row => row.length > 1 && row.every(point => point.period && point.value!=null && point.unit===row[0].unit && point.metric===row[0].metric && Number.isFinite(Number(point.value))))
  const points = series[selected] ?? series[0]
  if (!points) return <p className="empty">Comparable dated values are unavailable for charting.</p>
  const { metric, unit, period } = points[0]
  const data = points.map(point => ({ day: point.period!.end, amount: Number(point.value) }))
  return <div className="panel report-chart">
    <label>Chart series<select value={selected} onChange={event => setSelected(Number(event.target.value))}>
      {series.map((row,i) => <option key={row[0].metric_id} value={i}>{row[0].metric} · {row[0].period?.label ?? 'dated observations'} · {row[0].unit}</option>)}</select></label>
    <figure aria-label={metric + ' chart in ' + unit}>
      <div className="chart-size"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 16, left: 2, right: 18, bottom: 4 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="day" tickMargin={9} tick={{fontSize:11,fill:'var(--muted)'}} />
        <YAxis width={78} domain={['auto','auto']} tickFormatter={n => value(n,unit)} tick={{fontSize:10,fill:'var(--muted)'}} />
        <Tooltip formatter={n => [value(Number(n),unit), metric]} contentStyle={{background:'var(--surface)',border:'1px solid var(--line)',borderRadius:8}}/>
        <Line dataKey="amount" name={metric} type="linear" stroke="var(--accent)" strokeWidth={0} dot={{r:4}} isAnimationActive={false}/>
      </LineChart></ResponsiveContainer></div>
      <figcaption>{metric} · {period?.label ?? 'dated observations'}. {points.map(p=>p.period!.end+' · '+value(p.value,p.unit)).join(' / ')}</figcaption>
    </figure>
  </div>
}
