import { useState } from 'react'
import { Calculator } from 'lucide-react'
import type { Metric, Report, ValuationGrid, ValuationInputs } from '../../types'
import { api } from '../../services/api'
import { financial, frequencyData } from '../../utils/financial'
import { date, metricName } from '../../utils/display'
import { assumptionMap, calculationInputs } from './EvidenceInspector'
import { ComparisonChart } from '../charts/ComparisonChart'

const labels:Record<string,string>={pe:'Price / latest fiscal-year earnings',ps:'Price / sales',pb:'Price / book',ev_ebit:'Enterprise value / EBIT',ev_multiple:'Enterprise value / operating metric'}
const valuationMetrics = new Set([...Object.keys(labels),'Enterprise value','EV/EBITDA','Trailing P/E','Trailing P/S','Price / book','P/E','P/S','P/B','PEG','EV/EBIT','Market capitalization','Quote price'])
export function ValuationWorkspace({report,points,open}:{report:Report;points:Metric[];open:(p:Metric)=>void}) {
  const latest=new Map<string,Metric>()
  for(const p of points.filter(p=>valuationMetrics.has(p.metric)).sort((a,b)=>(a.period?.end??'').localeCompare(b.period?.end??''))) latest.set(p.metric,p)
  const scenarios=points.filter(p=>p.kind==='scenario')
  const histories=[...latest.values()].filter(p=>p.unit==='x'&&p.period?.label).flatMap(point=>{
    const frequency=point.period!.label!
    const history=frequencyData(points.filter(p=>p.kind===point.kind&&p.method===point.method),[point.metric],frequency,'x')
    return history.length>1?[{history,point,frequency}]:[]
  })
  return <div className="valuation-workspace">
    <div className="valuation-grid">{[...latest.values()].map(p=><button className="dossier-panel valuation-card" key={p.metric_id} onClick={()=>open(p)}>
      <span>{labels[p.metric]??metricName(p.metric)}<Calculator size={16}/></span><strong>{financial(p.value,p.unit)}</strong>
      {p.metric==='pe' && <div className="valuation-operands">{calculationInputs(report,p).map(input=><div key={input.label}><small>{input.label}</small><b>{financial(input.value,input.unit)}</b></div>)}</div>}
      <small>{p.kind==='observed'?'Market observation':'Calculated from evidence'} · {date(p.period?.end)}</small><span className="card-action">Calculation and evidence</span>
    </button>)}</div>
    {histories.length>0 && <div className="dossier-chart-grid">{histories.map(({history,point,frequency})=><ComparisonChart key={point.metric_id}
      title={(labels[point.metric]??metricName(point.metric))+' history'} points={history} names={[point.metric]} unit="x" frequency={frequency}/>)}</div>}
    {!scenarios.length && <p className="dossier-callout"><strong>Fair value unavailable.</strong> Market quotes and observed multiples give pricing context. An intrinsic estimate requires supported projected cash flows and discount assumptions.</p>}
    {scenarios.map(point=><Scenario key={point.metric_id} point={point} report={report} open={open}/>)}
  </div>
}

function scenarioInputs(point:Metric): ValuationInputs | null {
  const data=assumptionMap(point)
  const basis=data.cash_flow_basis
  if (!/^[A-Z]{3}$/.test(point.unit) || (basis!=='fcff' && basis!=='fcfe')) return null
  try {
    const flows:unknown=JSON.parse(data.cash_flows)
    const discount=Number(data.discount_rate),growth=Number(data.terminal_growth)
    if (!Array.isArray(flows)||!flows.length||!flows.every(n=>typeof n==='number'&&Number.isFinite(n))||
      !Number.isFinite(discount)||!Number.isFinite(growth)) return null
    return {cash_flows:flows,discount,growth,basis,unit:point.unit}
  } catch { return null }
}
function Scenario({point,report,open}:{point:Metric;report:Report;open:(p:Metric)=>void}) {
  const base=scenarioInputs(point)
  const [discount,setDiscount]=useState(base?String(base.discount*100):'')
  const [growth,setGrowth]=useState(base?String(base.growth*100):'')
  const [result,setResult]=useState<ValuationGrid>()
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const band=report.scenario_sensitivity?.find(item=>item.metric_id===point.metric_id)
  const values=result?.cells.flat().filter((cell):cell is number=>cell!=null)??[]
  const low=Math.min(...values),high=Math.max(...values)
  async function calculate(event:React.FormEvent) {
    event.preventDefault()
    if (!base || busy) return
    setBusy(true);setError('')
    try {setResult(await api.valuation({...base,discount:Number(discount)/100,growth:Number(growth)/100}))}
    catch(e) {setError(e instanceof Error?e.message:'Scenario could not be calculated.')}
    finally {setBusy(false)}
  }
  return <div className="dossier-panel valuation-scenario"><div className="dossier-heading"><div>
    <h3>Discounted cash flow · {base?.basis==='fcff'?'enterprise value':base?.basis==='fcfe'?'total equity value':'unclassified basis'}</h3>
    <strong className="scenario-value">{financial(point.value,point.unit)}</strong><p>Stored research scenario</p></div>
    <button className="button ghost" onClick={()=>open(point)}>Inspect inputs</button></div>
    {band && <div className="scenario-band"><span>{financial(band.low,band.unit)}</span><i/><span>{financial(band.high,band.unit)}</span><small>Range from a ±{band.rate_shift_percentage_points} percentage-point discount-rate move</small></div>}
    {base && <form className="scenario-form" onSubmit={calculate}>
      <label>{base.basis==='fcff'?'WACC':'Cost of equity'} (%)<input type="number" required min="0.01" max="100" step="any" value={discount} onChange={e=>setDiscount(e.target.value)}/></label>
      <label>Terminal growth (%)<input type="number" required min="-99.99" max="50" step="any" value={growth} onChange={e=>setGrowth(e.target.value)}/></label>
      <button className="button ghost" disabled={busy}>{busy?'Calculating…':'Test assumptions'}</button>
    </form>}
    {error && <p role="alert" className="notice">{error}</p>}
    {result && <div className="scenario-results"><h4>Scenario sensitivity · {financial(result.value,point.unit)}</h4><p>Projected cash flows from the report are held constant.</p>
      <div className="table-wrap"><table className="heatmap"><caption>Discount rate by terminal growth</caption><thead><tr><th scope="col">Discount rate ↓</th>{result.growth_rates.map(g=><th scope="col" key={g}>{financial(g,'fraction')}</th>)}</tr></thead>
      <tbody>{result.cells.map((row,i)=><tr key={result.rates[i]}><th scope="row">{financial(result.rates[i],'fraction')}</th>{row.map((cell,j)=><td key={j}
        className={i===2&&j===2?'selected':''} style={cell==null?undefined:{backgroundColor:`rgb(43 167 147 / ${0.13+(high>low?(cell-low)/(high-low)*0.40:0)})`}}>{financial(cell,point.unit)}</td>)}</tr>)}</tbody></table></div></div>}
  </div>
}
