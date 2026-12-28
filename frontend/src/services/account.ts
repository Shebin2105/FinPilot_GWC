import type { Saved } from '../types'

export type Session = {mode:'local'} | {mode:'login'} |
  {mode:'account'; actor:string; owner:boolean; vault:boolean; nonce:string}
type Entry = {version:number; value:unknown}
type Contents = Record<string,Entry>
let session: Session = {mode:'login'}
let records: Contents = {}
let pending = Promise.resolve()
let unsaved = false
const reportsKey='finpilot_stored_reports'
const same=(a:unknown,b:unknown)=>JSON.stringify(a)===JSON.stringify(b)

export const signedIn=()=>session.mode==='account'
export const privateSession=()=>session.mode==='account'?session:null
export const storageScope=()=>privateSession()?.actor??'local'

export async function accountFetch(path:string, options:RequestInit={}) {
  const headers=new Headers(options.headers)
  if(session.mode==='account')headers.set('X-FinPilot-Session',session.nonce)
  const result=await fetch('/api/v1'+path,{...options,headers,cache:'no-store',credentials:'same-origin'})
  if(result.status===401&&signedIn())window.dispatchEvent(new Event('finpilot-expired'))
  return result
}

export async function loadSession(signal:AbortSignal) {
  const response=await accountFetch('/auth/session',{signal})
  if(!response.ok)throw Error('Session unavailable')
  const current:Session=await response.json()
  if(signal.aborted)throw Error('Cancelled')
  session=current
  records={}
  unsaved=false
  if(current.mode==='account'){
    const workspace=await accountFetch('/workspace',{signal})
    if(!workspace.ok)throw Error('Workspace unavailable')
    const data=await workspace.json()
    if(signal.aborted||session!==current)throw Error('Cancelled')
    records=data.entries
  }
  return current
}

function readBrowser<T>(key:string, fallback:T):T {
  try{return JSON.parse(localStorage.getItem(key)??'null')??fallback}catch{return fallback}
}

export function readEntry<T>(key:string,fallback:T):T{
  if(session.mode==='local')return readBrowser(key,fallback)
  if(key===reportsKey){
    return Object.entries(records).filter(([k,e])=>k.startsWith('report:')&&e.value)
      .map(([,e])=>e.value as Saved).sort((a,b)=>Date.parse(b.timestamp)-Date.parse(a.timestamp)) as T
  }
  return (records[key]?.value??fallback) as T
}

async function persist(owner:Session,name:string,value:unknown,legacy=false){
  if(session!==owner||owner.mode!=='account')throw Error('Session closed')
  const version=legacy?0:records[name]?.version??0
  const response=await accountFetch('/workspace',{method:'PUT',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name,value,version,legacy})})
  if(!response.ok)throw Error(response.status===409?'Version conflict':'Workspace update failed')
  const data=await response.json()
  if(session!==owner)throw Error('Session changed')
  records[name]={value:legacy?value:records[name]?.value,version:data.version}
}

function enqueue(key:string,value:unknown){
  if(same(records[key]?.value,value))return
  const entry=records[key]
  records[key]={version:entry?.version??0,value}
  const owner=session
  pending=pending.then(()=>persist(owner,key,value)).catch(()=>{
    if(owner!==session)return
    unsaved=true
    window.dispatchEvent(new Event('finpilot-save-error'))
  })
}

export function writeEntry(key:string,value:unknown){
  if(session.mode==='local'){
    try{localStorage.setItem(key,JSON.stringify(value));return true}catch{return false}
  }
  if(!signedIn())return false
  if(key===reportsKey){
    const items=value as Saved[]
    const names=new Set(items.map(item=>'report:'+item.id))
    for(const name of Object.keys(records))if(name.startsWith('report:')&&!names.has(name))enqueue(name,null)
    for(const item of items)enqueue('report:'+item.id,item)
  }else enqueue(key,value)
  return !unsaved
}

export async function importPrevious(files:File[]){
  const owner=privateSession()
  if(!owner?.owner)throw Error('Owner access required')
  await pending
  const items=readBrowser<Saved[]>(reportsKey,[])
  if(!Array.isArray(items))throw Error('The browser library has an invalid format.')
  for(const file of files){
    if(file.size>16*1024*1024)throw Error('The selected file is too large.')
    items.push(JSON.parse(await file.text()))
  }
  const entries=new Map<string,unknown>()
  let skipped=0
  for(const item of items){
    if(!item?.id||!/^[a-zA-Z0-9._:-]+$/.test(item.id)||item.report&&item.id!==item.report.research_id){
      skipped++;continue
    }
    if(!entries.has('report:'+item.id))entries.set('report:'+item.id,item)
    const note=readBrowser<string>('finpilot_note_'+item.id,'')
    if(note)entries.set('finpilot_note_'+item.id,note)
  }
  for(const key of ['finpilot_market_watchlist','finpilot_v2_preferences','finpilot_report_favorites','finpilot_reading_mode']){
    const data=readBrowser(key,null)
    if(data!==null)entries.set(key,data)
  }
  let imported=0
  for(const [name,value] of entries){
    if(records[name])continue
    await persist(owner,name,value,true)
    imported++
  }
  return {imported,skipped}
}

export async function signOut(){
  await pending
  const response=await accountFetch('/auth/logout',{method:'POST'})
  if(!response.ok)throw Error('Sign out failed')
  session={mode:'login'}
  records={}
  if(typeof BroadcastChannel!=='undefined'){
    const channel=new BroadcastChannel('finpilot-login')
    channel.postMessage('logout')
    channel.close()
  }
  window.location.replace('/')
}
