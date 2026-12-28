import { useState } from 'react'
import { ChevronRight } from 'lucide-react'
import type { Metric, Report } from '../../types'
import { date, metricName } from '../../utils/display'
import { financial, frequencyData, signed, yearlyChange } from '../../utils/financial'

export function PerformanceLedger({report,points,open}:{report:Report;points:Metric[];open:(point:Metric)=>void}){
  const [selected,select]=useState('')
  const point=points.find(p=>p.metric_id===selected)??points[0]
  if(!point)return null
  const frequency=point.period?.label
  const series=frequency?frequencyData(report.metrics,[point.metric],frequency,point.unit)
    .filter(p=>p.method===point.method&&p.kind===point.kind&&p.period!.end<=point.period!.end).slice(-5):[]
  const values=series.map(p=>Number(p.value))
  const low=Math.min(0,...values),high=Math.max(0,...values)
  const range=high-low||1
  const baseline=-low/range*100
  const change=yearlyChange(report,point)
  return <section className="ledger" aria-label="Financial comparisons">
    <header><h3>Financial snapshot</h3><small>Year over year</small></header>
    {points.map(p=>{
      const delta=yearlyChange(report,p)
      return <button key={p.metric_id} className="ledger-entry" aria-pressed={p===point} onClick={()=>select(p.metric_id)}>
        <span>{metricName(p.metric)}</span><strong>{financial(p.value,p.unit)}</strong>
        <span className={delta&&delta.amount!==0?delta.amount>0?'positive':'negative':''}>{delta?signed(delta.amount,delta.unit):'—'}</span>
      </button>
    })}
    <div className="ledger-detail" aria-live="polite">
      <h4>{metricName(point.metric)} · {point.unit==='fraction'?'%':point.unit}</h4>
      <small>{frequency} · {date(point.period?.end)}</small>
      {series.length>1&&<div className="ledger-bars">
        {series.map(p=><button key={p.metric_id} onClick={()=>open(p)} title={date(p.period?.end)+' · '+financial(p.value,p.unit,false)}>
          <strong>{financial(p.value,p.unit)}</strong>
          <span className="ledger-scale"><i style={{bottom:baseline+'%'}}/><b style={{bottom:(baseline+Math.min(0,Number(p.value))/range*100)+'%',height:Math.abs(Number(p.value))/range*100+'%'}}/></span>
          <small>{frequency==='annual'?p.period!.end.slice(0,4):p.period!.end}</small>
        </button>)}
      </div>}
      {change&&<p>Compared with <button className="desk-inline" onClick={()=>open(change.prior)}>{financial(change.prior.value,change.prior.unit)} on {date(change.prior.period?.end)}</button></p>}
      <button className="desk-inline" onClick={()=>open(point)}>Inspect {metricName(point.metric).toLowerCase()} <ChevronRight size={14}/></button>
    </div>
  </section>
}
