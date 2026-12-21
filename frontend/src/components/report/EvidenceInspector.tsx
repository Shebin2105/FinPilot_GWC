import { useEffect, useRef } from 'react'
import { ExternalLink, X } from 'lucide-react'
import type { Metric, Report } from '../../types'
import { date, metricName, sourceURL, title } from '../../utils/display'
import { financial, refs } from '../../utils/financial'

export type Inspection = { point?: Metric; ids: string[] }
export const assumptionMap = (point: Metric) => Object.fromEntries(point.assumptions.filter(term=>term.includes('=')).map(term=>{
  const split=term.indexOf('=')
  return [term.slice(0,split).trim(),term.slice(split+1).trim()]
}))
const precise = (text:string | undefined) => text && /^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(text) ? text : undefined
type CalculationInput = {label:string;value?:string;unit:string;period?:string;id?:string}
export function calculationInputs(report:Report,point:Metric): CalculationInput[] {
  const params=assumptionMap(point)
  const siblings=report.metrics.filter(p=>p.evidence_id===point.evidence_id || point.input_evidence_ids.includes(p.evidence_id))
  const currencies=[...new Set(siblings.map(p=>p.unit.split('/')[0]).filter(unit=>/^[A-Z]{3}$/.test(unit)))]
  const currency=currencies.length===1?currencies[0]:''
  if (point.metric==='pe') {
    const quote=siblings.find(p=>p.metric==='Quote price')
    const eps=siblings.find(p=>p.metric==='Diluted EPS' && p.period?.label==='annual')
    return [
      {label:'Observed share price',value:quote?.value??precise(params.numerator),unit:quote?.unit??currency,period:quote?.period?.end,id:quote?.evidence_id??point.input_evidence_ids[0]},
      {label:'Diluted fiscal-year EPS',value:eps?.value??precise(params.denominator),unit:eps?.unit??currency,period:eps?.period?.end,id:eps?.evidence_id??point.input_evidence_ids[1]},
    ]
  }
  if (point.kind==='scenario') return [
    {label:params.cash_flow_basis==='fcff'?'Weighted average cost of capital':'Discount rate',value:precise(params.discount_rate),unit:'fraction'},
    {label:'Terminal growth rate',value:precise(params.terminal_growth),unit:'fraction'},
    ...(params.cash_flows?.match(/^\[[\s\d.,+eE-]+\]$/)?params.cash_flows.slice(1,-1).split(',').slice(0,25).map((value,i)=>({label:'Year '+(i+1)+' projected cash flow',value:precise(value.trim()),unit:point.unit})):[]),
  ]
  const operands = Object.entries(point.operands??{}).map(([label,value])=>({ label:title(label),value,unit:currency,period:point.period?.end,id:point.evidence_id }))
  if (operands.length) return operands
  return ['numerator','denominator'].flatMap((key,i)=>{
    const amount=precise(params[key])
    if (!amount) return []
    const id=point.input_evidence_ids[i]
    const operand=point.assumptions.find(term=>term.toLowerCase().startsWith(key+' source:'))?.split(' · ').at(-1)
    const source=siblings.find(p=>p.evidence_id===id && Number(p.value)===Number(amount))
    return [{label:operand??source?.metric??(i?'Comparison input':'Primary input'),value:amount,unit:source?.unit??currency,period:source?.period?.end,id}]
  })
}
export function EvidenceInspector({report,selection,close}:{report:Report;selection:Inspection|null;close:()=>void}) {
  const dialog=useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    const element=dialog.current
    if (selection && !element?.open) element?.showModal()
    if (!selection && element?.open) element.close()
  },[selection])
  const point=selection?.point
  const records=report.evidence.filter(item=>new Set([...(selection?.ids??[]),...(point?refs(point):[])]).has(item.evidence_id))
  const inputs=point?calculationInputs(report,point):[]
  return <dialog ref={dialog} className="evidence-drawer" aria-labelledby="inspector-title" onCancel={close} onClick={event=>{if(event.target===event.currentTarget)close()}}>
    <div className="drawer-content"><header><div><p className="overline">{point?'Calculation inspector':'Evidence inspector'}</p><h2 id="inspector-title">{point?metricName(point.metric):'Supporting sources'}</h2></div><button type="button" className="icon" aria-label="Close evidence inspector" onClick={close}><X size={20}/></button></header>
    {point && <><div className="inspector-result"><strong title={point.value}>{financial(point.value,point.unit)}</strong><p>{date(point.period?.end)} · {point.kind==='scenario'?'Modeled scenario':point.kind==='observed'?'Observed figure':'Calculated figure'}</p></div>
      {(point.method || point.metric==='pe') && <p>{point.metric==='pe'?'Observed share price ÷ diluted fiscal-year earnings per share':point.method}</p>}
      {inputs.length>0 && <dl className="inspector-inputs">{inputs.map(input=>{
        const index=records.findIndex(record=>record.evidence_id===input.id)
        return <div key={input.label}><dt>{input.label}</dt><dd title={input.value}>{financial(input.value,input.unit)}</dd>{input.period && <small>{date(input.period)}</small>}{index>=0&&<a className="input-source" href={'#inspector-source-'+index}>Source</a>}</div>
      })}</dl>}
    </>}
    <h3>Sources</h3>{records.map((item,index)=><div className="source-row" id={'inspector-source-'+index} key={item.evidence_id}>
      <div><strong>{item.observation}</strong><p>{item.source.name} · {item.source.published_at?'Published '+date(item.source.published_at):'Retrieved '+date(item.source.retrieved_at)}</p>
        {item.period && <small>{item.period.label??'Period'} · {date(item.period.end)}</small>}{item.source.reference && <p>{item.source.reference}</p>}</div>
      {sourceURL(item.source.url) && <a aria-label={'Open '+item.source.name} href={sourceURL(item.source.url)} target="_blank" rel="noreferrer"><ExternalLink size={16}/></a>}
    </div>)}
    {records.length===0 && <p className="empty">No source record is attached to this figure.</p>}
    </div></dialog>
}
