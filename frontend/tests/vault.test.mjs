import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

const vite = await createServer({server:{middlewareMode:true,hmr:false},appType:'custom'})
after(()=>vite.close())
const {versions,starterQuestions,locator,matchesCitation}=await vite.ssrLoadModule('/src/services/vault.ts')
const {VaultAnswer,comparisonRows,citationRows}=await vite.ssrLoadModule('/src/components/vault/VaultAnswer.tsx')
const {statusNote}=await vite.ssrLoadModule('/src/components/vault/DocumentShelf.tsx')

test('a pending revision keeps the earlier published one distinguishable',()=>{
  const latest={id:'d',current_revision:'old',revision_id:'new',stage:'extracting',warnings:[]}
  const detail={d:{revisions:[{id:'old',stage:'ready'}]}}
  const pair=versions([latest],detail)
  assert.deepEqual(pair.map(v=>[v.id,v.latest,v.current]),[['new',true,false],['old',false,true]])
  assert.deepEqual(starterQuestions([]),[])
  assert.match(starterQuestions(pair)[0],/revised/)
  assert.doesNotMatch(starterQuestions([pair[1]]).join(' '),/revised|disagree/)
  assert.match(starterQuestions([pair[1],{...pair[1],document:'other'}])[0],/disagree/)
  assert.match(statusNote({stage:'needs_ocr'}),/searchable/)
  assert.match(statusNote({stage:'partial',warnings:['page_error:5']}),/unreadable/)
})

test('cites in server order, without nonexistent sources or duplicate references',()=>{
  const citations=[{ref:'E2',number:1},{ref:'E1',number:2}]
  assert.deepEqual(citationRows({citations},['E1','E7','E2','E1']),citations)
  assert.equal(locator({page:3,printed:'iv',table:4,row:2}),'Page 3 · Printed iv · Table 4 · Row 2')
  assert.equal(locator({paragraph:11}),'Paragraph 11')
  assert.equal(locator({line:9}),'Line 9')
})

test('source identity stays bound to the question, evidence, revision and published generation',()=>{
  const c={ref:'E1',evidence_id:'passage1',generation:'revision-index-1',revision:'year1'}
  assert.equal(matchesCitation(c,{...c,excerpt:'Original'}),true)
  for(const key of Object.keys(c)){
    assert.equal(matchesCitation(c,{...c,[key]:'changed'}),false,key)
    assert.equal(matchesCitation(c,{...c,[key]:undefined}),false,key)
  }
  assert.equal(matchesCitation({ref:'E1'},{ref:'E1'}),false)
})

test('reader uses plain text, keeps source numbers and does not turn private URLs into embeds',()=>{
  const text='<img src="https://invalid.example/a" onerror="alert(1)"> **claim** [click](javascript:bad)'
  const turn={id:'demo',question:text,depth:'standard',processing:'sarvam',stage:'complete',usage:{elapsed_ms:10,reason:'rate_limit'},
    answer:{status:'partial',mode:'passages',points:[{text,kind:'passage',refs:['E1']}],
      citations:[{ref:'E1',number:1,line:1}],calculations:[]}}
  const html=renderToStaticMarkup(createElement(VaultAnswer,{turn,inspect(){},edit(){},cancel(){}}))
  assert.doesNotMatch(html,/<img|<a |<script/)
  assert.match(html,/&lt;img/)
  assert.match(html,/Open source 1 Line 1/)
  assert.match(html,/rate limited/)
  assert.doesNotMatch(html,/How calculated/)
})

test('the comparison table needs both bound cells and never computes its own growth',()=>{
  const inputs=['FY2024','FY2025'].map((period,i)=>({ref:'E'+i,cell:{period,amount:String(20+i),scope:'consolidated'}}))
  const levels=inputs.map(input=>({operation:'observed',metric:'revenue',display:input.cell.amount,inputs:[input]}))
  const change={metric:'revenue',operation:'growth',display:'5.00%',inputs}
  assert.deepEqual(comparisonRows([change,levels[0]]),[])
  const [row]=comparisonRows([...levels,{...change,operation:'change',display:'1.00'},change])
  assert.deepEqual([row.start,row.end,row.first,row.last,row.change.display],['FY2024','FY2025','20','21','5.00%'])
  assert.deepEqual(comparisonRows([change,...levels.map(v=>({...v,metric:'net_income'}))]),[])
})
