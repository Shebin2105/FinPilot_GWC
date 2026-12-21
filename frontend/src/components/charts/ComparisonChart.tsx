import { Bar, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Metric } from '../../types'
import { financial, periodName } from '../../utils/financial'

const colors = ['#6da5ff','#32d6a2','#ffae67']
export function ComparisonChart({title,points,names,unit,frequency,bars=false}: {
  title:string; points:Metric[]; names:string[]; unit:string; frequency:string; bars?:boolean
}) {
  const rows=points.filter(p=>p.unit===unit && names.includes(p.metric) && p.period && Number.isFinite(Number(p.value)))
  const series=names.filter(name=>rows.some(p=>p.metric===name))
  const orderedDays=[...new Set(rows.map(p=>p.period!.end))].sort()
  const days=frequency==='daily'?orderedDays:orderedDays.slice(-8)
  if (days.length<2 || !series.length) return null
  const data=days.map(day=>Object.fromEntries([['day',day],...rows.filter(p=>p.period!.end===day).map(p=>[p.metric,Number(p.value)])]))
  return <figure className="dossier-panel finance-figure"><h3>{title}</h3><div className="dossier-chart">
    <ResponsiveContainer width="100%" height="100%"><ComposedChart data={data} margin={{top:14,right:16,bottom:4,left:2}}>
      <CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 5"/>
      <XAxis dataKey="day" minTickGap={30} tickFormatter={day=>periodName(day,frequency)} tick={{fontSize:11,fill:'var(--muted)'}} axisLine={false} tickLine={false}/>
      <YAxis width={70} domain={bars ? [Math.min(0,...rows.map(p=>Number(p.value))), 'auto'] : ['auto','auto']} tickFormatter={n=>financial(n,unit)} tick={{fontSize:10,fill:'var(--muted)'}} axisLine={false} tickLine={false}/>
      <Tooltip formatter={(n:number)=>financial(n,unit)} labelFormatter={day=>String(day)} contentStyle={{background:'var(--surface)',border:'1px solid var(--line)',borderRadius:8}}/>
      <Legend iconType="circle" iconSize={7} wrapperStyle={{fontSize:11}}/>
      {series.map((name,i)=>bars ? <Bar key={name} dataKey={name} fill={colors[i]} radius={[4,4,0,0]} maxBarSize={42} isAnimationActive={false}/> :
        <Line key={name} dataKey={name} stroke={colors[i]} strokeWidth={2} dot={frequency==='daily'?false:{r:3}} connectNulls={false} isAnimationActive={false}/>)}
    </ComposedChart></ResponsiveContainer>
  </div><figcaption>{unit === 'fraction' || unit === '%' ? 'Percent' : unit === 'x' ? 'Multiple' : unit} · dates shown on hover</figcaption></figure>
}
