import { FileText, LibraryBig, Mic, NotebookPen } from 'lucide-react'

export default function ResearchVaultPage() {
  return <><div className="page-head"><h1>Research Vault</h1><p>Bring company disclosures and your own notes into the research process.</p></div>
    <section className="panel vault"><div className="brand-mark"><LibraryBig size={24}/></div><span className="tag">Under development</span>
      <h2>Your research library</h2><p>FinPilot plans to let you research annual reports, earnings transcripts and personal notes with document-level citations.</p>
      <div className="specialists">{[[FileText,'Annual reports'],[Mic,'Earnings transcripts'],[NotebookPen,'Research notes']].map(([icon,label]) => {
        const Icon = icon as typeof FileText
        return <article key={String(label)}><Icon size={20}/><h3>{String(label)}</h3></article>
      })}</div></section></>
}
