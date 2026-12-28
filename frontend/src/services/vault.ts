import { accountFetch, privateSession } from './account'

export type Depth = 'quick' | 'standard' | 'deep'
export type Processing = 'local' | 'sarvam'
export type Policy = {
  retrieval: 'hybrid' | 'lexical'
  upload_bytes: number
  selection_limit: number
  writing: boolean
  model: string | null
  writer_reason: string | null
}
export type Revision = {
  id: string; name: string; stage: string; bytes: number; job_id: string
  warnings: string[]; created_at: string; kind?: string
}
export type DocumentRow = Revision & { current_revision: string | null; revision_id: string }
export type DocumentDetail = Pick<DocumentRow,'id'|'name'|'current_revision'> & {revisions: Revision[]}
export type Version = Revision & {document: string; current: boolean; latest: boolean}
export type Citation = {
  generation: string; evidence_id: string
  number: number; ref: string; revision: string; heading: string[]
  printed: string | null; page: number | null; paragraph: number | null; line: number | null
  table: number | null; row: number | null; notes: string[]
}
export type Passage = {
  generation: string; evidence_id: string; ref: string
  name: string; revision: string; excerpt: string; before: string; after: string
  required: {kind: string; text: string}[]
}
export type Fact = {
  label: string; scope: string | null; issuer: string | null; currency: string | null
  unit: string; scale: number; amount: string; raw: string; period: string; basis: string
}
export type Calculation = {
  id: string; operation: string; metric: string; formula: string; display: string
  unit: string; value: string; inputs: {ref: string; cell: Fact}[]
}
export type Point = {
  text: string; kind: 'finding'|'risk'|'implication'|'outlook'|'attribution'|'passage'|'limit'|'question'
  refs: string[]; calculations: string[]
}
export type Answer = {
  status: 'answered'|'partial'|'conflict'|'insufficient'|'needs_clarification'
  mode: 'analyst'|'local'|'passages'|'clarification'|'insufficient'
  citations: Citation[]; points: Point[]; calculations: Calculation[]
  follow_up: string | null; warnings: string[]; gaps: string[]
}
export type Turn = {
  id: string; thread: string; depth: Depth; processing: Processing; created_at: string
  stage: 'running'|'complete'|'failed'|'cancelled'
  error_code: string | null; question: string; answer?: Answer
  usage?: {writer_called: boolean; reason: string | null; retrieval: string; elapsed_ms: number}
}
export type Thread = {
  id: string; title: string; revision_ids: string[]; created_at: string; stage: Turn['stage']
}
type Page<T> = {items: T[]; next: number | null}
export type History = Page<Turn> & {thread: string; revision_ids: string[]; documents: Record<string,string>}
export type Ask = {
  question: string; thread_id?: string; revision_ids: string[]; depth: Depth
  processing: Processing; confirmed_model?: string
}
export class VaultError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message) }
}
export function describe(error: unknown) {
  if (error instanceof VaultError) {
    if (error.code === 'stale') return 'This version changed. Select the document again to start a new conversation.'
    if (error.status === 404) return 'This conversation or document is no longer accessible.'
    if (error.status === 403) return 'Your access changed. Sign in again to refresh permissions.'
    return error.message
  }
  return 'Could not reach the Vault. Check your connection and retry.'
}

async function call<T>(path: string, options: RequestInit = {}): Promise<T> {
  const owner = privateSession()
  if (!owner?.vault) throw new VaultError(403,'disabled','Vault access is disabled.')
  const timeout = new AbortController()
  const stop = () => timeout.abort()
  options.signal?.throwIfAborted()
  options.signal?.addEventListener('abort',stop,{once:true})
  const timer = window.setTimeout(stop, 60000)
  try {
    const response = await accountFetch('/vault'+path,{...options,signal:timeout.signal})
    const data = await response.json()
    if (privateSession() !== owner || options.signal?.aborted) throw new DOMException('Cancelled','AbortError')
    if (!response.ok) throw new VaultError(response.status,data.error?.code ?? 'error',
      data.error?.message ?? 'The Vault could not complete this request.')
    return data as T
  } finally {
    clearTimeout(timer)
    options.signal?.removeEventListener('abort',stop)
  }
}
const id = encodeURIComponent
const before = (n?: number) => n ? '?before='+n : ''
export const vault = {
  policy: (signal?: AbortSignal) => call<Policy>('/capabilities',{signal}),
  documents: (after?: string, signal?: AbortSignal) =>
    call<{documents: DocumentRow[]; next: string | null}>('/documents'+(after?'?after='+id(after):''),{signal}),
  detail: (doc: string, signal?: AbortSignal) => call<DocumentDetail>('/documents/'+id(doc),{signal}),
  async upload(file: File, key: string, doc?: string) {
    const data = new FormData()
    data.append('file',file)
    return call<{duplicate: boolean; revision_id: string; stage: string}>(
      doc ? '/documents/'+id(doc)+'/revisions' : '/documents',
      {method:'POST',headers:{'Idempotency-Key':key},body:data})
  },
  remove: (doc: string) => call<{stage:'deleted'|'deleting'}>('/documents/'+id(doc),{method:'DELETE'}),
  job: (job: string, action: 'cancel'|'retry'|'reindex') => call('/jobs/'+id(job)+'/'+action,{method:'POST'}),
  ask: (body: Ask, key: string) => call<{id: string; thread: string; stage: Turn['stage']}>('/questions',{
    method:'POST',headers:{'Idempotency-Key':key,'Content-Type':'application/json'},body:JSON.stringify(body)
  }),
  turn: (run: string, signal?: AbortSignal) => call<Turn>('/questions/'+id(run),{signal}),
  cancel: (run: string) => call<Turn>('/questions/'+id(run)+'/cancel',{method:'POST'}),
  citation: (run: string, ref: string, signal: AbortSignal) =>
    call<Passage>('/questions/'+id(run)+'/citations/'+id(ref),{signal}),
  threads: (cursor?: number, signal?: AbortSignal) => call<Page<Thread>>('/threads'+before(cursor),{signal}),
  history: (thread: string, cursor?: number, signal?: AbortSignal) =>
    call<History>('/threads/'+id(thread)+before(cursor),{signal}),
  clear: (thread: string) => call('/threads/'+id(thread),{method:'DELETE'}),
}

export function matchesCitation(c:Citation,p:Passage){
  return !!c.evidence_id && !!c.generation && p.ref===c.ref && p.revision===c.revision &&
    p.generation===c.generation && p.evidence_id===c.evidence_id
}
export const ready = (stage: string) => stage === 'ready' || stage === 'partial'
export const problem = (stage: string) => ['failed','rejected','needs_ocr','cancelled'].includes(stage)
export const working = (stage: string) => !ready(stage) && !problem(stage)
export function versions(rows: DocumentRow[], details: Record<string,DocumentDetail>): Version[] {
  return rows.flatMap(row => {
    const detail = details[row.id]
    const list = detail?.revisions[0]?.id === row.revision_id ? detail.revisions :
      [{...row,id:row.revision_id},...(detail?.revisions ?? [])]
    return list.map(v => ({
      ...(v.id===row.revision_id?{...v,stage:row.stage,warnings:row.warnings}:v),
      document:row.id,current:v.id===row.current_revision,latest:v.id===row.revision_id
    }))
  })
}
export function starterQuestions(selected: Version[]) {
  if (!selected.length) return []
  const prompts=['Summarize the key findings.','What risks and mitigating factors are documented?']
  if (selected.length>1) {
    const revised=new Set(selected.map(v=>v.document)).size===1 && selected.some(v=>v.current) && selected.length===2
    prompts.unshift(revised?'What changed in the revised filing?':'Where do these documents disagree?')
  } else prompts.push("What evidence supports management's explanation?")
  return prompts
}
export function locator(c:Citation) {
  return [c.page && 'Page '+c.page,c.printed && 'Printed '+c.printed,c.line && 'Line '+c.line,
    c.paragraph && 'Paragraph '+c.paragraph,c.table && 'Table '+c.table,c.row && 'Row '+c.row].filter(Boolean).join(' · ')
}
