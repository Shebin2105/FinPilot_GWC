// Disposable PostgreSQL fixture. The package folder must be explicitly supplied.
import {createRequire} from 'node:module'
import {resolve} from 'node:path'
import {readFileSync, readdirSync} from 'node:fs'
import {createInterface} from 'node:readline'
const require=createRequire(resolve(process.env.FINPILOT_PG_TEST,'package.json'))
const {PGlite}=require('@electric-sql/pglite')
const {vector}=require('@electric-sql/pglite-pgvector')
const db=new PGlite({extensions:{vector}})
await db.exec(`create role anon; create role authenticated; create role service_role;
  create schema storage; create table storage.buckets(id text primary key,name text,public boolean);
  create schema extensions;`)
const migrations=new URL('../../migrations/',import.meta.url)
const paths=readdirSync(migrations).filter(n=>n.endsWith('.sql')).sort()
const upgrade=process.argv.includes('--upgrade-check')
for(const name of paths){
  if(upgrade && name.startsWith('005_'))break
  await db.exec(readFileSync(new URL(name,migrations),'utf8'))
}
if(upgrade){
  const {default:assert}=await import('node:assert/strict')
  const actor='00000000-0000-4000-8000-000000000007'
  const rpc=async (conn,op,payload)=>(await conn.query(
    'select public.finpilot_private($1,$2,$3) as value',[actor,op,JSON.stringify(payload)])).rows[0].value
  await rpc(db,'register',{owner:true})
  const report={name:'report:synthetic',value:{analyst:'fixture'},version:0,legacy:false}
  await rpc(db,'write',report)
  const file=await rpc(db,'reserve',{name:'sample.txt',kind:'txt',size:32,quota:256,key:'upload',
    digest:'7'.repeat(64),fingerprint:'b'.repeat(64)})
  await rpc(db,'uploaded',{job:file.id})
  await rpc(db,'cancel',{job:file.id})
  await db.query("insert into finpilot.generations(actor,revision,policy,expected,block_count) values($1,$2,'{}',1,1)",[actor,file.revision_id])
  const snapshot=await db.dumpDataDir('none')
  await db.close()
  // A fresh database instance for each leg. Never execute down SQL on the user's server.
  for(const install of [true,false]){
    const copy=new PGlite({extensions:{vector},loadDataDir:snapshot})
    try{
      if(install)await copy.exec(readFileSync(new URL('005_vault_lifecycle.sql',migrations),'utf8'))
      const result=await copy.query(`select count(*)::int as n,
        to_regprocedure('public.finpilot_maintenance(uuid,text,jsonb)') is not null as upgraded
        from finpilot.generations`)
      assert.deepEqual(result.rows[0],{n:install?0:1,upgraded:install})
      await copy.exec('set role service_role')
      assert.deepEqual((await rpc(copy,'workspace',{})).entries[report.name].value,report.value)
      assert.equal((await rpc(copy,'list',{})).documents[0].revision_id,file.revision_id)
      assert.equal((await rpc(copy,'job',{job:file.id})).stage,'cancelled')
    }finally{await copy.close()}
  }
  console.log('Verified V6 snapshot, V7 upgrade and V6 restore with the original report and revision.')
  process.exit(0)
}
for (const role of ['anon','authenticated']) {
  const result=await db.query(`select has_schema_privilege($1, 'finpilot', 'usage') as access,
    exists(select 1 from pg_proc p where p.proname like 'finpilot_%'
      and has_function_privilege($1,p.oid,'execute')) as rpc,
    exists(select 1 from pg_tables where schemaname='finpilot' and not rowsecurity) as unprotected`, [role])
  if(Object.values(result.rows[0]).some(Boolean))throw new Error('Unsafe migration grants')
}
await db.exec('set role service_role')
console.log('ready')
for await (const line of createInterface({input:process.stdin})){
  const {actor,op,payload}=JSON.parse(line)
  try {
    if(op==='fixture_state'){
      await db.exec('reset role')
      try{
        if(typeof payload.enabled==='boolean'){
          await db.query('update finpilot.accounts set enabled=$2 where actor=$1',[actor,payload.enabled])
        }
        if(payload.abandon){
          await db.query("update finpilot.turns set created_at=now()-interval '11 minutes' where actor=$1 and id=$2",[actor,payload.abandon])
        }
        const stats=await db.query(`select
          (select count(*)::int from finpilot.generations where actor=$1 and revision=$2 and not published) as staged,
          (select count(*)::int from finpilot.chunks where actor=$1 and revision=$2) as chunks,
          (select count(*)::int from finpilot.blocks where actor=$1 and revision=$2) as blocks,
          (select count(*)::int from finpilot.revisions where actor=$1 and id=$2) as revisions,
          (select count(*)::int from finpilot.search_context where actor=$1 and selection ? $2::uuid::text) as contexts,
          (select count(*)::int from finpilot.turns t join finpilot.threads h on h.actor=t.actor and h.id=t.thread
             where h.actor=$1 and h.pins ? $2::uuid::text and (t.question<>'' or t.answer is not null)) as visible
          `, [actor,payload.revision])
        console.log(JSON.stringify(stats.rows[0]))
      }finally{await db.exec('set role service_role')}
      continue
    }
    if(op==='advance_fixture_clock'){
      await db.exec('reset role')
      try {
        await db.query("update finpilot.jobs set expires=now()-interval '1 minute',updated_at=now()-interval '6 minutes' where actor=$1 and id=$2",
          [actor,payload.job])
      } finally {await db.exec('set role service_role')}
      console.log('{}')
      continue
    }
    const name=op.startsWith('maintenance_')?'finpilot_maintenance':op.startsWith('dialog_')?'finpilot_dialog':op.startsWith('search_')?'finpilot_search':op.startsWith('index_')?'finpilot_index':'finpilot_private'
    const result=await db.query('select public.'+name+'($1,$2,$3) as value',[actor,op,JSON.stringify(payload)])
    console.log(JSON.stringify(result.rows[0].value))
  } catch(error){console.log(JSON.stringify({failure:error.message,where:error.where}))}
}
await db.close()
