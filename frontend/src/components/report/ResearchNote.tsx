import { useState } from 'react'
import { readLocal, useDraft, writeLocal } from '../../context/workspace'

export function ResearchNote({id}:{id:string}){
  const key='finpilot_note_'+id
  const [saved,save]=useState(()=>{
    const value=readLocal<unknown>(key,'')
    return typeof value==='string'?value:''
  })
  const {value:text,update:edit,dirty}=useDraft(key,saved)
  const [message,setMessage]=useState('')
  function persist(value:string){
    if(!writeLocal(key,value)){setMessage('Browser storage unavailable. Copy your notes before leaving.');return}
    save(value)
    edit(value)
    setMessage(value?'Saved in this workspace.':'Notes cleared.')
  }
  return <details id="notes" className="research-note" open={dirty||typeof window!=='undefined'&&window.location.hash==='#notes'}>
    <summary>Research notes{saved?' (saved)':''}</summary>
    <p>Private to this workspace. Excluded from research, citations and report exports.</p>
    <label>Personal notes<textarea rows={5} maxLength={4000} value={text} onChange={e=>{edit(e.target.value);setMessage('')}}/></label>
    <div className="dossier-actions">
      <button className="button primary" disabled={text===saved||!text.trim()} onClick={()=>persist(text.trim())}>Save notes</button>
      {dirty&&<button className="text-button" onClick={()=>{
        if(window.confirm('Discard unsaved note edits?')){edit(saved);setMessage('')}
      }}>Discard edits</button>}
      {saved&&<button className="text-button" onClick={()=>{if(window.confirm('Clear the notes on this report?'))persist('')}}>Clear</button>}
    </div>
    <small role="status">{message|| (text!==saved?'Unsaved changes in this tab':'')}</small>
  </details>
}

