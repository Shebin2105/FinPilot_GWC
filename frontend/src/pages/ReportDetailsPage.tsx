import { useEffect, useState } from 'react'
import { ArrowLeft, Printer } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../services/api'
import { useWorkspace } from '../context/workspace'
import { ReportView } from '../components/report/ReportView'
import type { Report } from '../types'
import { date } from '../utils/display'
import { PrintReport } from '../components/report/PrintReport'
import { reportPath } from '../utils/markets'

export default function ReportDetailsPage({printable=false}:{printable?:boolean}) {
  const {id = ''} = useParams()
  const {reports,save,preferences} = useWorkspace()
  const saved = reports.find(item => item.id === id)
  const [loaded,setLoaded] = useState<Report>()
  const [error,setError] = useState('')
  const [retry,setRetry] = useState(0)
  useEffect(() => {
    if (saved || !id) return
    const controller = new AbortController()
    setError('')
    api.report(id,controller.signal).then(report => {
      if (controller.signal.aborted) return
      setLoaded(report)
    }).catch(exc => { if (!controller.signal.aborted) setError(exc instanceof Error ? exc.message : 'Could not open report.') })
    return () => controller.abort()
  },[id,saved,retry])
  useEffect(() => {
    if (loaded && loaded.research_id === id && !saved) save(loaded, loaded.brief.objectives.join(' · '))
  },[loaded,id,saved,save])
  const report = saved?.report ?? (loaded?.research_id === id ? loaded : undefined)
  return <><Link to={printable?reportPath(id):'/reports'} className="back"><ArrowLeft size={16}/> {printable?'Back to report':'Research reports'}</Link>
    {report ? printable?<PrintReport report={report}/>:<ReportView report={report} compact={preferences.detail === 'summary'} objective={saved?.query} saved={reports}/> :
      saved ? <section className="panel legacy"><div className="section-head"><h1>{saved.company} ({saved.ticker})</h1><button className="button ghost" onClick={() => window.print()}><Printer size={16}/> Save as PDF</button></div><p>Legacy report · {date(saved.timestamp)}</p><h2>Executive summary</h2><p>{typeof saved.executive_summary === 'string' ? saved.executive_summary : 'No compatible summary available.'}</p><p>{typeof saved.verdict === 'string' ? saved.verdict : ''}</p></section> :
      error ? <div className="panel"><p role="alert">{error}</p><button className="button ghost" onClick={() => setRetry(v => v+1)}>Retry</button></div> :
      <p className="panel skeleton" aria-live="polite">Loading report…</p>}
  </>
}
