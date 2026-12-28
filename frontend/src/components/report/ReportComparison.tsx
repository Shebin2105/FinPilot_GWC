import { useState } from 'react'
import type { Report, Saved } from '../../types'
import { financial } from '../../utils/financial'
import { date, metricName } from '../../utils/display'

const names=['Revenue','Net income','Diluted EPS','Operating cash flow','Free cash flow','Net margin','Total debt','Current ratio','Quote price','pe']
export function ReportComparison({report,saved}:{report:Report;saved:Saved[]}) {
  const [id,setId]=useState('')
  const candidates=saved.filter(item=>item.report && item.report.report_id!==report.report_id)
  const other=candidates.find(item=>item.id===id)?.report
  return <details className="dossier-panel comparison-panel"><summary>Compare with a saved report</summary>
    {candidates.length ? <label>Comparison report<select value={id} onChange={e=>setId(e.target.value)}>
      <option value="">Select report</option>{candidates.map(item=><option value={item.id} key={item.id}>{item.company} · {date(item.timestamp)}</option>)}
    </select></label> : <p>Save another research report to compare snapshots.</p>}
    {other && <div className="table-wrap"><table><caption>Latest available observations in source units</caption><thead><tr><th scope="col">Metric</th>
      <th scope="col">{report.brief.ticker} · {date(report.brief.as_of)}</th><th scope="col">{other.brief.ticker} · {date(other.brief.as_of)}</th></tr></thead>
      <tbody>{names.map(name=>{
        const find=(r:Report)=>(r.metrics??[]).filter(p=>p.metric===name && p.kind!=='scenario' && p.period?.label!=='quarterly')
          .sort((a,b)=>(b.period?.end??'').localeCompare(a.period?.end??''))[0]
        const left=find(report),right=find(other)
        const mismatch=left&&right&&(left.unit!==right.unit||left.period?.label!==right.period?.label||left.period?.end!==right.period?.end||left.method!==right.method||left.kind!==right.kind)
        return left||right?<tr key={name}><th scope="row">{metricName(name)}{mismatch&&<small>Different periods, units or calculation bases. Compare separately.</small>}</th>{[left,right].map((p,i)=><td key={i}>{p?<>{financial(p.value,p.unit)} <small>{date(p.period?.end)}</small></>:'—'}</td>)}</tr>:null
      })}</tbody></table></div>}
  </details>
}
