import { useEffect, useState } from 'react'
import { ArrowLeft, Printer } from 'lucide-react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { api, RequestError } from '../services/api'
import { useWorkspace } from '../context/workspace'
import { ReportView } from '../components/report/ReportView'
import type { Report, Saved } from '../types'
import { date } from '../utils/display'
import { PrintReport } from '../components/report/PrintReport'
import { reportPath } from '../utils/markets'

export default function ReportDetailsPage({printable=false}:{printable?:boolean}) {
  const {id = ''} = useParams()
  const {reports,preferences} = useWorkspace()
  const saved = reports.find(item => item.id === id)
  const snapshot = saved?.report
  const mismatch = snapshot?.research_id && snapshot.research_id !== id
  const [preview, setPreview] = useState<{snapshot:Report; valuation:Report}>()
  const current = snapshot && preview?.snapshot === snapshot ? preview.valuation : undefined
  // Old browser snapshots predate the read-only price projection. Replay once against
  // the same backend, preserving the saved report even when offline or during a rollout.
  useEffect(()=>{
    const v=snapshot?.valuation_v2
    if (!snapshot?.brief?.ticker || mismatch || snapshot.valuation_view !== undefined ||
        (v && (v.version !== 4 || (v.primary && v.quote_ref))) ||
        (!v && (snapshot.valuation_assessment || snapshot.equity_ranges?.length ||
          snapshot.metrics?.some(p=>p.kind==='scenario')))) return
    const controller=new AbortController()
    api.replayValuation(snapshot,controller.signal).then(response=>{
      if (controller.signal.aborted || response.research_id!==id ||
          response.report_id!==snapshot.report_id || response.brief.ticker!==snapshot.brief.ticker ||
          !response.valuation_view) return
      setPreview({snapshot, valuation:{...withReportDefaults(snapshot,id),valuation_view:response.valuation_view}})
    }).catch(()=>{ /* The local report and scenario control remain usable offline. */ })
    return ()=>controller.abort()
  },[snapshot,id,mismatch])
  const original = snapshot?.brief && !mismatch ? withReportDefaults(snapshot,id) : undefined
  const navigation = useLocation().state as {review?:Report; margin?:number; id?:string}|null
  const printReview = printable && navigation?.review?.research_id === id && navigation?.review?.report_id === original?.report_id
    ? navigation?.review : undefined
  const selected = printReview ?? current ?? original
  const report = printable && selected && navigation?.id === id
    ? {...selected,displayMargin:navigation.margin} : selected
  return <>
    <Link to={printable?reportPath(id):'/reports'} className="back">
      <ArrowLeft size={16}/> {printable?'Back to report':'Research reports'}
    </Link>
    {original && snapshot && (snapshot.valuation_v2?.version === 2 || snapshot.valuation_v2?.version === 3) && !printable &&
      <ReplayValuation key={id} snapshot={snapshot} active={!!current}
        change={valuation=>setPreview(valuation ? {snapshot,valuation} : undefined)}/>}
    {report && typeof saved?.reviewNote === 'string' &&
      <p className="notice"><strong>Offline evidence review. </strong>{saved.reviewNote}</p>}
    {!id || mismatch ? <div className="panel">
      <p role="alert">The saved report does not match this link.</p>
      <Link to="/reports">Browse saved reports</Link>
    </div> : !saved ? <LoadReport key={id} id={id}/>
      : !report ? <LegacyReport saved={saved}/>
      : printable ? <PrintReport report={report} question={saved.query}/>
      : <ReportView key={id+String(report.valuation_v2?.version)} report={report} compact={preferences.detail === 'summary'} objective={saved.query}
          saved={reports.filter(item=>item.report?.brief && (!item.report.research_id || item.report.research_id===item.id))}/>}
  </>
}

function ReplayValuation({snapshot, active, change}: {
  snapshot: Report
  active: boolean
  change: (valuation?:Report)=>void
}) {
  const [pending, setPending] = useState<AbortController>()
  const [failed, setFailed] = useState(false)
  useEffect(()=>()=>pending?.abort(),[pending])
  async function recalculate() {
    if (active) {
      change()
      return
    }
    const controller = new AbortController()
    setPending(controller)
    setFailed(false)
    try {
      const value = await api.replayValuation(snapshot, controller.signal)
      if (controller.signal.aborted) return
      const ids = new Set(value.metrics.map(m=>m.metric_id))
      if (value.research_id!==snapshot.research_id || value.report_id!==snapshot.report_id ||
          value.valuation_v2?.version !== 4 || value.valuation_v2.as_of !== snapshot.brief.as_of ||
          value.valuation_v2.references.some(id=>!ids.has(id))) throw new Error('Snapshot mismatch')
      change(value)
    } catch {
      if (!controller.signal.aborted) setFailed(true)
    } finally {
      if (!controller.signal.aborted) setPending(undefined)
    }
  }
  return <aside className="valuation-replay">
    <span role="status">{active
      ? 'Showing V4 using saved data and any eligible dated disclosures. The saved report is unchanged.'
      : 'This older report can be checked against the new valuation rules using its saved evidence.'}</span>
    <button type="button" disabled={!!pending} onClick={recalculate}>
      {pending ? 'Checking evidence…' : active ? 'Restore original view' : 'Recalculate valuation'}
    </button>
    {failed && <span role="alert">Could not validate the snapshot. Check the backend connection. The original report is still available.</span>}
  </aside>
}

function LoadReport({id}:{id:string}) {
  const {save} = useWorkspace()
  const [error,setError] = useState('')
  const [retry,setRetry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    api.report(id,controller.signal).then(report => {
      if (controller.signal.aborted) return
      if (!report?.brief || report.research_id !== id) {
        setError('The response is missing the requested report. Nothing was saved.')
        return
      }
      save(report,report.brief.objectives?.join(' · ') ?? report.brief.company)
    }).catch(exc => {
      if (controller.signal.aborted) return
      const status = exc instanceof RequestError ? exc.status : undefined
      if (status===404) setError('This report is unavailable on the server. The research job may have expired.')
      else if (status===409) setError('This job has no report available. If research is still running, retry after it finishes.')
      else setError('Could not load the report. Check your connection and retry.')
    })
    return () => controller.abort()
  },[id,retry,save])
  if (!error) return <p className="panel skeleton" role="status">Loading report…</p>
  return <div className="panel">
    <p role="alert">{error}</p>
    <Link to="/reports">Browse saved reports</Link>{' '}
    <button className="button ghost" onClick={() => { setError(''); setRetry(v => v+1) }}>Retry</button>
  </div>
}

function LegacyReport({saved}:{saved:Saved}) {
  return <section className="panel legacy">
    <div className="section-head">
      <h1>{saved.company} ({saved.ticker})</h1>
      <button className="button ghost" onClick={() => window.print()}><Printer size={16}/> Save as PDF</button>
    </div>
    <p>Legacy report · {date(saved.timestamp)}</p>
    <h2>Executive summary</h2>
    <p>{typeof saved.executive_summary === 'string' ? saved.executive_summary : 'No compatible summary available.'}</p>
    {typeof saved.verdict === 'string' && <p>{saved.verdict}</p>}
  </section>
}

// Older snapshots can lack citation lists. Keep display fallbacks out of storage.
function withReportDefaults(report:Report,id:string):Report {
  const unavailable = {name:'Source unavailable',retrieved_at:''}
  const history = report.price_history
  const summary = report.executive_summary
  return {
    ...report,
    research_id:report.research_id || id,
    status:report.status ?? 'partial',
    summary:report.summary || (typeof summary==='string' ? summary : ''),
    brief:{...report.brief, objectives:report.brief.objectives??[]},
    metrics:(report.metrics??[]).map(point=>({...point, assumptions:point.assumptions??[], input_evidence_ids:point.input_evidence_ids??[]})),
    execution_status:report.execution_status??'unavailable',
    analysis:(report.analysis??[]).map(row=>({...row, interpretation:row.interpretation??'', references:row.references??[]})),
    claims:(report.claims??[]).map(row=>({...row, evidence_ids:row.evidence_ids??[]})),
    sections:(report.sections??[]).map(row=>({...row, status:row.status??'partial', references:row.references??[]})),
    evidence:(report.evidence??[]).map(row=>({...row, source:row.source??unavailable, assumptions:row.assumptions??[]})),
    comparisons:(report.comparisons??[]).filter(row=>row.references?.length===2),
    chart_series:report.chart_series??[],
    price_history:history && {...history, points:history.points??[], source:history.source??unavailable},
    executive_summary:Array.isArray(summary) ? summary.map(row=>({...row, text:row.text??'', references:row.references??[]})) : [],
    conflicts:(report.conflicts??[]).map(row=>({...row, evidence_ids:row.evidence_ids??[]})),
    limitations:(report.limitations??[]).map(row=>({...row, evidence_ids:row.evidence_ids??[]})),
  }
}
