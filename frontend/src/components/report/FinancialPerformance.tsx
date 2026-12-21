import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, ChevronRight } from 'lucide-react'
import type { Metric, Report } from '../../types'
import { date, metricName } from '../../utils/display'
import { financial, frequencyData, periodName, signed, yearlyChange } from '../../utils/financial'
import { ComparisonChart } from '../charts/ComparisonChart'

const statements = [
  { title:'Income statement', names:['Revenue','Gross profit','Operating income','Net income','Diluted EPS','EBITDA'] },
  { title:'Cash flow statement', names:['Operating cash flow','Free cash flow','Capital expenditure'] },
  { title:'Balance sheet', names:['Cash and equivalents','Total debt','Net debt','Stockholders equity','Total assets','Total liabilities'] },
  { title:'Profitability and liquidity', names:['Gross margin','Operating margin','Net margin','ROE','ROA','Current ratio','Debt-to-equity','Net debt / EBITDA'] },
]
const statementNames = statements.flatMap(group=>group.names)
export function statementFrequencies(report:Report) {
  return ['annual','quarterly'].filter(f=>frequencyData(report.metrics,statementNames,f).length>0)
}

export function Kpi({ point, report, open }: { point: Metric; report: Report; open:(point:Metric)=>void }) {
  const movement = yearlyChange(report,point)
  const series = point.period?.label && ['annual','quarterly'].includes(point.period.label)
    ? frequencyData(report.metrics,[point.metric],point.period.label,point.unit)
        .filter(p=>p.kind===point.kind && p.period!.end<=point.period!.end).slice(-6).map(p=>Number(p.value)) : []
  const min=Math.min(...series),max=Math.max(...series)
  const line=series.map((n,i)=>`${i*42/(series.length-1)},${max===min?9:16-(n-min)/(max-min)*14}`).join(' ')
  return <button className="fin-kpi" onClick={()=>open(point)}>
    <span>{metricName(point.metric)}<ChevronRight size={14}/></span>
    <strong>{financial(point.value,point.unit)}</strong>
    <small className={movement && movement.amount !== 0 ? movement.amount > 0 ? 'positive':'negative':''}>
      {movement ? <>{movement.amount > 0 ? <ArrowUpRight size={14}/> : movement.amount < 0 ? <ArrowDownRight size={14}/> : null}{signed(movement.amount,movement.unit)} <span>YoY</span></> : date(point.period?.end)}
    </small>
    {series.length>1 && series.every(Number.isFinite) && <svg className="kpi-spark" viewBox="0 0 42 18" aria-hidden="true"><polyline points={line} fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round"/></svg>}
  </button>
}

function chooseUnit(points: Metric[], names: readonly string[]) {
  const relevant = points.filter(point=>names.includes(point.metric) && /^[A-Z]{3}$/.test(point.unit))
  const units = new Set(relevant.map(p=>p.unit))
  return units.size === 1 ? relevant[0].unit : undefined
}

export function FinancialPerformance({report,open,chartsVisible}: {report:Report;open:(p:Metric)=>void;chartsVisible:boolean}) {
  const frequencies = statementFrequencies(report)
  const [selected,setSelected] = useState('annual')
  const frequency = frequencies.includes(selected) ? selected : frequencies[0]
  const names = ['Revenue','Net income','Operating cash flow','Free cash flow']
  const points = frequency ? frequencyData(report.metrics, statementNames, frequency) : []
  const latest = names.map(name=>points.filter(p=>p.metric===name).at(-1)).filter((p):p is Metric=>!!p)
  const coreUnit = chooseUnit(points,names)
  return <>
    <section id="fundamental" className="dossier-section">
      <div className="dossier-heading"><div><h2>Financial performance</h2><p>{frequency ? (frequency === 'annual' ? 'Fiscal years' : 'Fiscal quarters') + ' · company-reported periods' : 'No validated statement periods in this snapshot.'}</p></div>
        {frequencies.length > 1 && <div className="segmented" role="group" aria-label="Financial statement frequency">{frequencies.map(f=><button key={f} aria-pressed={frequency===f} onClick={()=>setSelected(f)}>{f === 'annual' ? 'Annual' : 'Quarterly'}</button>)}</div>}</div>
      {latest.length > 0 && <div className="fin-kpis">{latest.map(p=><Kpi key={p.metric_id} point={p} report={report} open={open}/>)}</div>}
      {chartsVisible && !!frequency && <div className="dossier-chart-grid">
        {coreUnit && <ComparisonChart title="Revenue & earnings" points={points} names={['Revenue','Net income']} unit={coreUnit} frequency={frequency} bars/>}
        <ComparisonChart title="Margin evolution" points={points} names={['Gross margin','Operating margin','Net margin']} unit="fraction" frequency={frequency}/>
        {coreUnit && <ComparisonChart title="Operating & free cash flow" points={points} names={['Operating cash flow','Free cash flow']} unit={coreUnit} frequency={frequency} bars/>}
        {coreUnit && <ComparisonChart title="Debt & cash" points={points} names={['Total debt','Cash and equivalents']} unit={coreUnit} frequency={frequency} bars/>}
        {coreUnit && <ComparisonChart title="Assets, liabilities & equity" points={points} names={['Total assets','Total liabilities','Stockholders equity']} unit={coreUnit} frequency={frequency} bars/>}
        <ComparisonChart title="Return on equity & assets" points={points} names={['ROE','ROA']} unit={points.find(p=>p.metric==='ROE'||p.metric==='ROA')?.unit ?? '%'} frequency={frequency}/>
      </div>}
    </section>
    {!!frequency && <section id="statements" className="dossier-section"><div className="dossier-heading"><div><h2>Financial statements</h2><p>Choose a value to inspect the underlying evidence.</p></div></div>
      {statements.map(group => <StatementTable key={group.title} report={report} points={points} names={group.names} title={group.title} frequency={frequency} open={open}/>)}
    </section>}
  </>
}

function StatementTable({report,points,names,title,frequency,open}: {report:Report;points:Metric[];names:string[];title:string;frequency:string;open:(p:Metric)=>void}) {
  const dates = [...new Set(points.filter(point=>names.includes(point.metric)).map(point=>point.period!.end))].slice(-4)
  const rows = names.filter(name=>points.some(p=>p.metric===name))
  if (!rows.length) return null
  return <div className="dossier-panel statement"><h3>{title}</h3><p>{frequency === 'annual' ? 'Annual periods' : 'Quarterly periods'} · source currencies and units</p>
    <div className="table-wrap"><table aria-label={title}><thead><tr><th scope="col">Metric</th>{dates.map(day=><th scope="col" key={day} title={date(day)}>{periodName(day,frequency)}</th>)}<th scope="col">YoY</th></tr></thead>
      <tbody>{rows.map(name=>{
        const series=points.filter(p=>p.metric===name)
        const last=series.find(p=>p.period!.end===dates.at(-1))
        const delta=last ? yearlyChange(report,last) : undefined
        return <tr key={name}><th scope="row">{metricName(name)}</th>{dates.map(day=>{
          const p=series.find(point=>point.period!.end===day)
          return <td key={day}>{p ? <button className="datum" title={p.value+' '+p.unit} onClick={()=>open(p)}>{financial(p.value,p.unit)}</button> : '—'}</td>
        })}<td className={delta && delta.amount!==0 ? delta.amount>0?'positive':'negative':''}>{delta ? signed(delta.amount,delta.unit) : '—'}</td></tr>
      })}</tbody></table></div>
  </div>
}
