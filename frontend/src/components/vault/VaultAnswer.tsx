import {useEffect,useState} from 'react'
import {ArrowDownRight,ArrowUpRight,BookOpenText,Calculator,ChevronLeft,ChevronRight,CornerDownRight,TriangleAlert} from 'lucide-react'
import {describe,locator,matchesCitation,vault,VaultError} from '../../services/vault'
import type {Answer,Calculation,Citation,Passage,Turn} from '../../services/vault'

type Inspect=(turn:Turn,ref:string)=>void

const label=(name:string)=>name.replaceAll('_',' ').replace(/^./,s=>s.toUpperCase())
const fallbacks: Record<string,string>={
  redaction_required:'Sensitive text detected. Redact private details before using external analysis.',
  evidence_does_not_fit:'The evidence and its qualifications exceeded the model window. Try a narrower question.',
  local_resolution:'The question was resolved locally before model dispatch.',
  session_budget_insufficient:'This question exceeded the available session balance.',
  rate_limit:'The model provider is rate limited.',
  unverified_draft:'The model response could not be verified.',
  malformed_output:'The model response was unreadable.',
  uncertain:'The previous model charge is unresolved.',
  uncertain_extraction:'The text extraction needs review before external analysis.',
}
export function citationRows(answer:Answer,refs:string[]){
  return answer.citations.filter(c=>refs.includes(c.ref))
}
function Refs({turn,refs,inspect}:{turn:Turn;refs:string[];inspect:Inspect}){
  if(!turn.answer)return null
  return <span className="rv-refs">{citationRows(turn.answer,refs).map(c=>
    <button key={c.ref} title={locator(c)} onClick={()=>inspect(turn,c.ref)}
      aria-label={'Open source '+c.number+' '+locator(c)}>{c.number}</button>)}</span>
}

function Method({row,turn,inspect}:{row:Calculation;turn:Turn;inspect:Inspect}){
  return <div className="rv-method">
    <strong>{label(row.metric)} · {row.display}</strong>
    <p>{row.formula}</p>
    {row.inputs.map(({cell,ref},i)=><div key={i}>
      <span>{cell.label} · {cell.period}<small>{[cell.issuer,cell.scope,cell.basis].filter(Boolean).join(' · ')}</small></span>
      <span>{cell.amount} {cell.currency??cell.unit}{cell.unit==='per_share'?'/share':''}
        <Refs turn={turn} refs={[ref]} inspect={inspect}/>
        {cell.scale>1&&<small>As printed {cell.raw} × {cell.scale.toLocaleString('en-US')}</small>}
      </span>
    </div>)}
  </div>
}

// A comparison is only displayed when Python has already verified both endpoints.
// Find their exact reported cells, preserving each display scale and direction.
export function comparisonRows(operations:Calculation[]){
  const rows: {metric:string; first:string; last:string; change:Calculation; start:string; end:string}[]=[]
  for(const change of operations){
    if(!['growth','change'].includes(change.operation)||change.inputs.length!==2)continue
    const [a,b]=change.inputs.map(input=>operations.find(r=>r.operation==='observed'&&
      r.inputs[0]?.ref===input.ref&&r.metric===change.metric&&r.inputs[0].cell.period===input.cell.period&&
      r.inputs[0].cell.label===input.cell.label&&r.inputs[0].cell.amount===input.cell.amount))
    if(!a||!b||!a.inputs[0].cell.scope)continue
    const key=label(change.metric)
    const prior=rows.find(row=>row.metric===key)
    if(prior){
      if(change.operation==='growth')prior.change=change
      continue
    }
    rows.push({metric:key,first:a.display,last:b.display,change,start:a.inputs[0].cell.period,end:b.inputs[0].cell.period})
  }
  if(rows.some(r=>r.start!==rows[0].start||r.end!==rows[0].end))return []
  return rows
}

function Comparison({turn,inspect}:{turn:Turn;inspect:Inspect}){
  const rows=comparisonRows(turn.answer?.calculations??[])
  if(rows.length<2||turn.answer?.status==='conflict'||turn.answer?.gaps.includes('multiple_entities'))return null
  return <div className="rv-table" tabIndex={0} role="region" aria-label="Comparative figures">
    <table><caption>Period comparison</caption>
      <thead><tr><th>Measure</th><th>{rows[0].start}</th><th>{rows[0].end}</th><th>Change</th></tr></thead>
      <tbody>{rows.map(row=><tr key={row.metric}><th scope="row">{row.metric}
        <Refs turn={turn} refs={row.change.inputs.map(x=>x.ref)} inspect={inspect}/></th>
        <td>{row.first}</td><td>{row.last}</td>
        <td>{Number(row.change.value)>0?<ArrowUpRight size={14} aria-hidden/>:Number(row.change.value)<0?<ArrowDownRight size={14} aria-hidden/>:null}{row.change.display}</td>
      </tr>)}</tbody>
    </table>
  </div>
}
const modes={analyst:'Sarvam DeepSeek',local:'Local analysis',passages:'Source excerpts',clarification:'Clarification',insufficient:'Evidence check'}
const labels:Record<string,string>={attribution:'Management commentary',risk:'Exposure',outlook:'Outlook',passage:'From the document'}
export function VaultAnswer({turn,inspect,edit,cancel}:{turn:Turn;inspect:Inspect;edit:(q:string)=>void;cancel:()=>void}){
  const answer=turn.answer
  const methods=answer?.calculations.filter(c=>c.operation!=='observed')??[]
  const reasons=turn.usage?.reason
  return <article className="rv-turn">
    <div className="rv-question"><span>You · {label(turn.depth)}</span><h3>{turn.question}</h3></div>
    {!answer?(turn.stage==='running'?<div className="rv-running">
      <span role="status">Reading the selected evidence…</span><button onClick={cancel}>Cancel</button>
    </div>:<div className="rv-running"><span>{turn.stage==='cancelled'?'Question cancelled.':'Analysis was interrupted.'}
      {turn.processing==='sarvam'?' A request already sent may still incur a charge.':''}</span>
      <button onClick={()=>edit(turn.question)}>Edit question</button></div>):<>
      <div className="rv-byline"><BookOpenText size={16}/> {modes[answer.mode]} <span>·</span> {answer.citations.length} {answer.citations.length===1?'source':'sources'}
        {turn.usage&&<small>{(turn.usage.elapsed_ms/1000).toFixed(1)} s</small>}
      </div>
      {turn.processing==='sarvam'&&answer.mode!=='analyst'&&<p className="rv-advice">
        {fallbacks[reasons??'']??'Model analysis could not be included.'} Showing verified local results.
      </p>}
      {answer.status==='conflict'&&<p className="rv-advice"><TriangleAlert size={16}/> Conflicting disclosures</p>}
      {answer.points.map((point,i)=>{
        const lead=i===0 && point.kind==='finding' && turn.depth!=='quick'
          ? point.text.match(/^([^.!?]{8,100}[.!?])\s+(?=[A-Z])/) : null
        return <div key={i}>
        {lead&&<p className="rv-point lead">{lead[1]}</p>}
        <p className={'rv-point '+point.kind+(i===0&&!lead?' lead':'')}>
          {labels[point.kind]&&<strong>{labels[point.kind]} · </strong>}
          {lead?point.text.slice(lead[0].length):point.text} <Refs turn={turn} refs={point.refs} inspect={inspect}/>
        </p>
        {i===0&&turn.depth==='deep'&&<Comparison turn={turn} inspect={inspect}/>}
      </div>})}
      {methods.length>0&&<details className="rv-methods"><summary><Calculator size={15}/> How calculated · {methods.length}</summary>
        {methods.map(c=><Method key={c.id} row={c} turn={turn} inspect={inspect}/>)}</details>}
      {answer.follow_up&&<button className="rv-follow" onClick={()=>edit(answer.follow_up!)}><CornerDownRight size={16}/>{answer.follow_up}</button>}
    </>}
  </article>
}

export function SourceReader({turn,initial,denied}:{turn:Turn;initial:string;denied:(error:VaultError)=>void}){
  const refs=turn.answer!.citations
  const [index,setIndex]=useState(()=>Math.max(0,refs.findIndex(c=>c.ref===initial)))
  const [attempt,setAttempt]=useState(0)
  const [passage,setPassage]=useState<{ref:string;data:Passage}>()
  const [error,setError]=useState('')
  const current:Citation=refs[index]
  const data=passage?.ref===current.ref?passage.data:null
  useEffect(()=>{
    const controller=new AbortController()
    setError('');setPassage(undefined)
    vault.citation(turn.id,current.ref,controller.signal).then(result=>{
      if(controller.signal.aborted)return
      if(!matchesCitation(current,result))throw new VaultError(409,'stale','This source changed.')
      setPassage({ref:current.ref,data:result})
    }).catch(e=>{
      if(!controller.signal.aborted){
        if(e instanceof VaultError&&[401,403,404,409].includes(e.status))denied(e)
        else setError(describe(e))
      }
    })
    return ()=>controller.abort()
  },[current,turn.id,attempt,denied])
  const notes=Array.from(new Set([...(data?.required.map(r=>r.text)??[]),...current.notes]))
  return <div className="rv-source">
    <div className="rv-row">
      <button className="rv-icon" aria-label="Previous source" disabled={index===0} onClick={()=>setIndex(index-1)}><ChevronLeft size={17}/></button>
      <span role="status">Source {index+1} of {refs.length}</span>
      <button className="rv-icon" aria-label="Next source" disabled={index===refs.length-1} onClick={()=>setIndex(index+1)}><ChevronRight size={17}/></button>
    </div>
    {error?<p role="alert">{error} <button onClick={()=>setAttempt(attempt+1)}>Retry</button></p>:!data?
      <p role="status">Opening the original passage…</p>:<>
      <h3>{data.name}</h3>
      <small>Revision {current.revision.slice(0,8)} · {locator(current)}</small>
      {current.heading.length>0&&<p>{current.heading.join(' / ')}</p>}
      <blockquote>{data.before}<mark>{data.excerpt}</mark>{data.after}</blockquote>
      {notes.length>0&&<><h4>Headers and qualifications</h4>{notes.map((text,i)=><p className="rv-context" key={i}>{text}</p>)}</>}
    </>}
  </div>
}
