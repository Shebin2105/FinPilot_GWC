import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

const vite = await createServer({server:{middlewareMode:true,hmr:false},appType:'custom'})
after(()=>vite.close())
test('listing clarification renders only offered tickers and preserves explicit selection',async()=>{
  const {ListingChoices}=await vite.ssrLoadModule('/src/pages/NewAnalysisPage.tsx')
  const job={query:'Show Jio revenue',listing_options:[
    {ticker:'JIOFIN.NS',company:'Example issuer',currency:'INR'},
    {ticker:'JIOFIN.BO',company:'Example issuer',currency:'INR'},
  ]}
  const render=(value,field='ticker_selection')=>renderToStaticMarkup(createElement(ListingChoices,{
    job,field,value,question:'Select a listing',disabled:false,choose(){}
  }))
  const initial=render('')
  assert.equal(initial.match(/type="radio"/g).length,2)
  assert.doesNotMatch(initial,/checked|type="search"|Enter exact ticker/)
  assert.match(initial,/NSE · India · INR/)
  assert.match(initial,/BSE · India · INR/)
  assert.match(render('JIOFIN.BO'),/checked="" value="JIOFIN.BO"/)
  assert.match(render('','ticker'),/type="search"/)
  assert.match(render('','ticker'),/Enter exact ticker/)
})
const { financial, yearlyChange } = await vite.ssrLoadModule('/src/utils/financial.ts')
const { sourceURL } = await vite.ssrLoadModule('/src/utils/display.ts')
const { default: Progress } = await vite.ssrLoadModule('/src/components/agents/AgentProgress.tsx')
const { PrintReport } = await vite.ssrLoadModule('/src/components/report/PrintReport.tsx')
const { mergeSnapshots } = await vite.ssrLoadModule('/src/context/workspace.tsx')

test('local snapshots preserve existing reports and respect previous imports and deletions',()=>{
  const snapshot = id => ({id,report:{research_id:id,brief:{ticker:'EXM'}}})
  const original = {...snapshot('old'),query:'Keep my original question'}
  const incoming = snapshot('new')
  const files = [snapshot('old'),incoming,incoming,snapshot('deleted'),
    {...snapshot('wrong'),id:'other'},null]
  const library = mergeSnapshots([original],files,['deleted'])
  assert.deepEqual(library,[incoming,original])
  assert.equal(mergeSnapshots(library,files,['deleted']),library)
  assert.deepEqual(mergeSnapshots([original],files,['new','deleted']),[original])
})

test('missing values, currencies and ratio units',()=>{
  assert.equal(financial(null,'USD'),'—')
  assert.equal(financial('','INR'),'—')
  assert.equal(financial(0,'USD'),'$0.00')
  assert.equal(financial(1250000000000,'INR'),'₹1.25 lakh crore')
  assert.equal(financial(0.13,'fraction'),'13.00%')
  assert.equal(financial(0.13,'%'),'0.13%')
  assert.equal(sourceURL('javascript:alert(1)'),undefined)
})

test('year-over-year deltas require matching units and fiscal frequency',()=>{
  const point={metric:'Revenue',unit:'USD',kind:'observed',period:{end:'2025-03-31',label:'annual'},value:'110'}
  const prior={...point,period:{end:'2024-03-31',label:'annual'},value:'100'}
  const report={metrics:[prior],comparisons:[]}
  assert.equal(yearlyChange(report,point).amount,10)
  assert.equal(yearlyChange(report,{...point,unit:'INR'}),undefined)
  assert.equal(yearlyChange(report,{...point,period:{...point.period,label:'quarterly'}}),undefined)
  assert.equal(yearlyChange(report,{...point,value:null}),undefined)
})

test('a failed follow-up can retain reviewed research',()=>{
  const stamp='2025-01-01T00:00:00Z'
  const job={created_at:stamp,finished_at:stamp,status:'partial',specialist_statuses:{technical:'partial'},
    events:[{stage:'technical',event:'failed',at:stamp}],report_available:true}
  const html=renderToStaticMarkup(createElement(Progress,{job}))
  assert.match(html,/Earlier evidence retained/)
  assert.match(html,/status-skipped/)
})

test('partial paper report tolerates missing financial data and escapes text',()=>{
  const report={brief:{company:'<script>example</script>',ticker:'EXM',objectives:[]},status:'partial',summary:'Limited evidence',
    metrics:[],claims:[],evidence:[],sections:[],executive_summary:[],limitations:[],analysis:[],conflicts:[]}
  const html=renderToStaticMarkup(createElement(PrintReport,{report}))
  assert.match(html,/Limited evidence/)
  assert.doesNotMatch(html,/Research status|Original request unavailable|Partial/)
  assert.doesNotMatch(html,/<script>|NaN|undefined/)
})

const { PerformanceLedger } = await vite.ssrLoadModule('/src/components/report/PerformanceLedger.tsx')

test('snapshot keeps comparable fiscal periods and handles losses across zero',()=>{
  const point=(year,value,unit='USD')=>({metric_id:String(year),metric:'Net income',unit,value,kind:'observed',period:{end:year+'-03-31',label:'annual'}})
  const latest=point(2025,30)
  const report={metrics:[point(2021,999,'INR'),point(2022,null),point(2024,-10),latest],comparisons:[]}
  const html=renderToStaticMarkup(createElement(PerformanceLedger,{report,points:[latest],open(){}}))
  assert.match(html,/bottom:25%;height:75%/)
  assert.match(html,/bottom:0%;height:25%/)
  assert.doesNotMatch(html,/999|2022|NaN|Infinity/)
})

test('parallel lanes preserve distinct attempts and targeted supervisor events',()=>{
  const at=s=>new Date(s*1000).toISOString()
  const event=(stage,event,s,task_id)=>({stage,event,at:at(s),task_id})
  const job={created_at:at(0),finished_at:at(20),status:'partial',report_available:true,events:[
    event('technical','specialist_started',2,'technical:1'), event('risk','specialist_started',3,'risk:1'),
    event('technical','complete',6,'technical:1'), event('risk','partial',7,'risk:1'),
    event('supervisor','reviewed',8),event('supervisor','targeted_research',9,'risk:2'),
    event('risk','specialist_started',10,'risk:2'),event('risk','partial',15,'risk:2')
  ]}
  const html=renderToStaticMarkup(createElement(Progress,{job}))
  assert.match(html,/left:10%;width:20%/)
  assert.match(html,/left:15%;width:20%/)
  assert.match(html,/left:50%;width:25%/)
  assert.match(html,/1 targeted follow-up/)
  assert.match(html,/Supervisor reviews .*1/)
})


const { ResearchRequest, Synthesis } = await vite.ssrLoadModule('/src/components/report/Publication.tsx')
test('saved question is separated from generated settings and dated history',()=>{
  const report={brief:{objectives:['Growth'],investment_horizon:'3 years'},metrics:[],price_history:{points:[{day:'2025-04-01'},{day:'2025-05-01'}]}}
  const render=query=>renderToStaticMarkup(createElement(ResearchRequest,{report,query}))
  const html=render('Is growth sustainable? Research priorities: Fundamentals, Risks. Research horizon: 3 years.')
  assert.match(html,/<h2>Is growth sustainable\?<\/h2>/)
  for(const s of ['3 years','Fundamentals','Risks','2 sessions','1 Apr 2025'])assert.ok(html.includes(s))
  assert.doesNotMatch(render('Growth'),/Research question/)
  assert.match(render('Research horizon: compare several years'),/compare several years/)
})

test('synthesis keeps independent risk evidence and never infers the connection count from prose',()=>{
  const insight={kind:'risk_context',references:['f','r']}
  const report={metrics:[],sections:[],brief:{},executive_summary:[],analysis:[{scope:'synthesis',interpretation:'Fixture link',references:['t']}],
    insights:[insight,insight],limitations:[],conflicts:[]}
  const render=()=>renderToStaticMarkup(createElement(Synthesis,{report,cite:ids=>'['+ids.join(',')+']'}))
  assert.match(render(),/Fixture link/)
  assert.equal(render().split('[f,r]').length,2)
  report.analysis=[]
  assert.doesNotMatch(render(),/no separate cross-specialist/)
  report.insights=[]
  assert.match(render(),/no separate cross-specialist/)
})



const { MarketNews } = await vite.ssrLoadModule('/src/components/home/MarketNews.tsx')
const { WorkflowMap } = await vite.ssrLoadModule('/src/components/home/WorkflowMap.tsx')
const { api } = await vite.ssrLoadModule('/src/services/api.ts')

test('company news uses valid dates, safe publisher links and the newest duplicate',()=>{
  const story=(headline,url,day)=>({headline,direct:false,source:{name:'Example',url,published_at:day}})
  const articles=[
    story('Older duplicate','https://example.org/one?utm_source=test','2025-01-03'),
    story('Unsafe link','javascript:example()','2025-01-02'),
    story('Current story','https://example.org/one','2025-01-04'),
    story('Impossible date','https://example.org/invalid','2025-02-30'),
  ]
  const html=renderToStaticMarkup(createElement(MarketNews,{articles,title:'Company coverage'}))
  assert.doesNotMatch(html,/Older duplicate|javascript:|Impossible date/)
  assert.match(html,/Current story.*Unsafe link/)
  assert.match(html,/Article link unavailable/)
  assert.match(html,/noopener noreferrer/)
})

test('job map has no educational playback and reflects a single targeted retry',()=>{
  const job={events:[{stage:'supervisor',event:'targeted_research',task_id:'risk:2',at:'2025-01-01T00:00:00Z'}],
    status:'partial',specialist_statuses:{risk:'partial'},report_available:true}
  const html=renderToStaticMarkup(createElement(WorkflowMap,{job}))
  assert.match(html,/data-mode="job"/)
  assert.match(html,/Targeted follow-up · risk/i)
  assert.doesNotMatch(html,/Demonstration playback|Step forward|Risk only/)
  const demo=renderToStaticMarkup(createElement(WorkflowMap))
  assert.match(demo,/Demonstration playback/)
  for(const role of ['fundamental','technical','risk','news','valuation'])assert.ok(demo.includes('data-stage="'+role+'"'))
})

test('concurrent reads share a request and empty market results can be retried',async t=>{
  const originalWindow=globalThis.window
  t.after(()=>{if(originalWindow===undefined)delete globalThis.window;else globalThis.window=originalWindow})
  globalThis.window={setTimeout,clearTimeout}
  let calls=0
  t.mock.method(globalThis,'fetch',async()=>new Response(JSON.stringify(++calls===1?[]:[{ticker:'EXM'}])))
  const read=()=>api.overview(['EXM'])
  assert.deepEqual(await Promise.all([read(),read()]),[[],[]])
  assert.equal(calls,1)
  assert.equal((await read())[0].ticker,'EXM')
  await read()
  assert.equal(calls,2)
})

const { ValuationWorkspace, PriceWorkspace } = await vite.ssrLoadModule('/src/components/report/ValuationWorkspace.tsx')

test('archived pricing distinguishes quote time, evidence, P/E bases and absent numbers',()=>{
  const metrics=['Quote price','Forward P/E','Trailing P/E','P/E','Enterprise value'].map((metric,i)=>({
    metric,metric_id:'m'+i,evidence_id:'e',kind:'observed',unit:i===0?'USD':'x',value:i===4?null:'20',
    period:{label:'quote date',end:'2025-06-02'},as_of:'2025-06-02T16:23:00Z',
  }))
  const report={brief:{as_of:'2025-06-03'},evidence:[{evidence_id:'e',source:{name:'Fixture'}}]}
  const render=()=>renderToStaticMarkup(createElement(ValuationWorkspace,{points:metrics,report,open:()=>{}}))
  const html=render()
  for(const label of ['Forward P/E','Trailing P/E','window is unspecified','Saved snapshot','Exchange time unavailable','Unavailable','Fixture'])
    assert.ok(html.includes(label),label)
  assert.equal(html.match(/aria-haspopup="dialog"/g).length,5)
  metrics[0].as_of='2025-06-02'
  assert.match(render(),/Time unavailable/)
  assert.doesNotMatch(render(),/00:00 UTC/)
})

test('synthesis labels objectives, separates execution status and cites findings without projecting a horizon',()=>{
  const report={brief:{company:'Example Ltd',objectives:['Assess liquidity'],investment_horizon:'6 months'},
    metrics:[],sections:[{specialist:'risk',references:['c'],status:'partial'},{specialist:'news',references:[],status:'failed'}],
    executive_summary:[],claims:[{claim_id:'c',statement:'The company reported a cash balance.',kind:'observation'}],
    analysis:[],limitations:[],conflicts:[{description:'Sources disagree',evidence_ids:['e']}]}
  const render=query=>renderToStaticMarkup(createElement(Synthesis,{report,query,cite:refs=>'['+refs.join(',')+']'}))
  const html=render()
  for(const label of ['Example Ltd','Research objectives','Assess liquidity','[c]','Sources disagree','[e]','extend over 6 months'])
    assert.ok(html.includes(label),label)
  assert.doesNotMatch(html,/Research question/)
  assert.match(render('Could liquidity improve?'),/Could liquidity improve/)
})

test('synthesis groups identical gaps but retains dated fields and independent evidence',()=>{
  const report={brief:{objectives:[]},sections:[],metrics:[],executive_summary:[],analysis:[],conflicts:[],
    limitations:['revenue','net_income','debt'].map((field,i)=>({specialist:'fundamental',
      reason:'Value unavailable',item:'2024-12-31 '+field,evidence_ids:[i===2?'b':'a']}))}
  const html=renderToStaticMarkup(createElement(Synthesis,{report,cite:ids=>'['+ids.join(',')+']'}))
  assert.equal(html.match(/Value unavailable/g).length,2)
  for(const text of ['2024-12-31 net income','2024-12-31 debt','[a]','[b]'])assert.ok(html.includes(text))
})

const {referenceIndex} = await vite.ssrLoadModule('/src/utils/financial.ts')
test('citation order is stable across aliases, calculation inputs and unrelated claims',()=>{
  const report={
    evidence:['annual','quote','calculation','story'].map(evidence_id=>({evidence_id})),
    evidence_aliases:{legacy:'annual'},
    metrics:[{metric_id:'multiple',evidence_id:'calculation',input_evidence_ids:['quote','legacy','annual']}],
    claims:[{claim_id:'news',evidence_ids:['story']},{claim_id:'estimate',evidence_ids:['legacy']}],
  }
  const {numbers,resolve}=referenceIndex(report)
  assert.deepEqual(resolve(['multiple','estimate']),['annual','quote','calculation'])
  assert.deepEqual(resolve(['news','legacy','unknown']),['annual','story'])
  assert.deepEqual(resolve(['quote','quote']),['quote'])
  assert.equal(numbers.get('story'),4)
  assert.deepEqual(resolve(['unsupported']),[])
})

test('conflicting observations, blanks, scenarios and mixed currencies never create a YoY change',()=>{
  const previous={metric:'Revenue',unit:'USD',kind:'observed',value:'50',metric_id:'x',period:{end:'2024-12-31',label:'annual'}}
  const latest={...previous,metric_id:'y',value:'60',period:{end:'2025-12-31',label:'annual'}}
  const change=(items,point=latest)=>yearlyChange({metrics:items,comparisons:[]},point)
  assert.equal(change([previous,latest]).amount,20)
  assert.equal(change([previous,latest,{...latest,value:'62'}]),undefined)
  assert.equal(change([previous,latest,{...previous,value:'55'}]),undefined)
  assert.equal(change([{...previous,unit:'INR'},latest]),undefined)
  assert.equal(change([previous],{...latest,value:' '}),undefined)
  assert.equal(change([{...previous,kind:'scenario'}],{...latest,kind:'scenario'}),undefined)
})

test('unrequested technical analysis and same-metric changes do not produce empty headings',()=>{
  const report={brief:{company:'Example',ticker:'EX',investment_horizon:'3 years',objectives:['Assess debt']},
    sections:[],analysis:[],claims:[],metrics:[],executive_summary:[],limitations:[],conflicts:[],
    insights:[{kind:'observed_change',references:['a','b']}]}
  const html=renderToStaticMarkup(createElement(Synthesis,{report,cite:()=>null}))
  assert.doesNotMatch(html,/<h[234][^>]*>Cross-specialist evidence/i)
  assert.match(html,/no separate cross-specialist/i)
  assert.doesNotMatch(html,/href="#technical"/)
})

test('requested priorities and coverage survive saved question extraction',()=>{
  const report={brief:{company:'Example',objectives:['Assess earnings'],as_of:'2025-06-30'},
    sections:[],metrics:[],price_history:null}
  const html=renderToStaticMarkup(createElement(ResearchRequest,{report,
    query:'How did earnings change? Research priorities: Fundamentals, Valuation. Research horizon: 12 months.'}))
  for(const text of ['How did earnings change?','Fundamentals','Valuation','12 months','30 Jun 2025'])assert.ok(html.includes(text))
  assert.doesNotMatch(html,/No dated price history|Research priorities:/)
})

const {readFileSync} = await import('node:fs')
const {Briefing}=await vite.ssrLoadModule('/src/components/report/Briefing.tsx')
const {Citation}=await vite.ssrLoadModule('/src/components/report/Citations.tsx')
const savedSample=JSON.parse(readFileSync(new URL('./fixtures/finpilot-sample.json', import.meta.url),'utf8'))
const savedApple=JSON.parse(readFileSync(new URL('./fixtures/aapl-partial.json', import.meta.url),'utf8'))
const {EvidenceInspector}=await vite.ssrLoadModule('/src/components/report/EvidenceInspector.tsx')

test('objective audit stays in saved data while print retains its evidence register',()=>{
  const objective=(status,essential=true)=>({
    requirement:{owner:'fundamental',essential,frequency:'quarterly',basis:'Consolidated figures',objective:'Interim earnings'},
    status,reason:'Check supporting disclosures',evidence_ids:[savedSample.evidence[0].evidence_id],
  })
  const render=objectives=>{
    const report={...savedSample,coverage:{...savedSample.coverage,objectives}}
    return renderToStaticMarkup(createElement(Briefing,{report,cite:ids=>ids.join(','),paper:false}))
  }
  const objectives=[objective('supported'),objective('disputed'),objective('supported',false),
    objective('inapplicable'),objective('partial'),objective('unavailable')]
  const html=render(objectives)
  assert.equal(html,render(undefined))
  const report={...savedSample,coverage:{...savedSample.coverage,objectives}}
  const original=JSON.stringify(report)
  const print=renderToStaticMarkup(createElement(PrintReport,{report}))
  assert.doesNotMatch(print,/essential objectives supported|Check supporting disclosures|brief-objectives/)
  assert.match(print,/id="paper-source-1"/)
  assert.equal(JSON.stringify(report),original)
})

test('filing details separate publication date from retrieval and show the original unrounded amount',()=>{
  const evidence=[{evidence_id:'india',observation:'Synthetic quarterly statement',
    source:{name:'NSE India',listing:'TEST.NS',form:'Ind AS XBRL',reporting_basis:'consolidated',
      issuer_id:'TEST',accession:'test-filing',published_on:'2025-07-18',retrieved_at:'2025-08-01T12:00:00Z'},
    observations:[{metric:'Revenue',value:'110000000.05',unit:'INR',original_label:'RevenueFromOperations',
      original_value:'110000000.05',original_unit:'INR'}]}]
  const report={...savedSample,evidence,conflicts:[],claims:[],metrics:[]}
  const html=renderToStaticMarkup(createElement(EvidenceInspector,{report,selection:{ids:['india']},close(){}}))
  for(const text of ['TEST.NS · Ind AS XBRL · consolidated','Published 18 Jul 2025','18 Jul 2025 · Time unknown',
    'Retrieved 1 Aug 2025','test-filing','As filed · RevenueFromOperations · 110000000.05 INR']){
    assert.ok(html.includes(text),text)
  }
  const print=renderToStaticMarkup(createElement(PrintReport,{report}))
  assert.match(print,/Published 18 Jul 2025 \(time unknown\)/)
  assert.doesNotMatch(print,/test-filing/)
})

test('one compact citation opens all supporting sources and excludes unknown references',()=>{
  const report={evidence:['a','b','c'].map(evidence_id=>({evidence_id})),claims:[],
    metrics:[{metric_id:'pe',evidence_id:'c',input_evidence_ids:['a','b']}]}
  const render=references=>renderToStaticMarkup(createElement(Citation,{report,sources:referenceIndex(report),references,inspect(){}}))
  assert.equal(render(['missing']),'')
  const html=render(['pe','a'])
  assert.equal(html.match(/<button/g).length,1)
  assert.match(html,/Inspect sources 1, 2, 3/)
  assert.match(html,/aria-haspopup="dialog"/)
})

test('annual comparisons exclude unrelated quarters and retain exact input references',()=>{
  const point=(metric,value,unit,year,label='annual')=>({metric_id:metric+year+label,metric,value,unit,kind:'observed',period:{label,end:year+'-12-31'}})
  const report={...savedSample,metrics:[point('Revenue','100','USD',2024),point('Revenue','112','USD',2025),
    point('Revenue','5454','USD',2025,'quarterly'),point('Net margin','0.23','fraction',2024),point('Net margin','0.245','fraction',2025)],
    comparisons:[],executive_summary:[],analysis:[],sections:[],coverage:undefined}
  const html=renderToStaticMarkup(createElement(Briefing,{report,cite:ids=>ids.join(','),paper:true}))
  for(const text of ['12.00%','1.50 pp','Revenue2024annual','Net margin2025annual'])assert.ok(html.includes(text),text)
  assert.doesNotMatch(html,/5454|quarterly/)
})

test('failed news remains in the audit without leaking into the briefing',()=>{
  const html=renderToStaticMarkup(createElement(Briefing,{report:savedApple,cite:()=>null,open(){}}))
  assert.ok(savedApple.sections.some(row=>row.specialist==='news' && row.status==='failed'))
  assert.doesNotMatch(html,/Failed|news review failed|Research coverage/i)
  assert.match(html,/Executive overview/)
  assert.doesNotMatch(html,/validated_fallback|structured_summary|NaN|undefined/)
})

test('saved complete and partial publications keep citations addressable and snapshots unchanged',()=>{
  for(const report of [savedSample,savedApple]){
    const original=JSON.stringify(report)
    const html=renderToStaticMarkup(createElement(PrintReport,{report,question:'Review liquidity'}))
    const links=Array.from(html.matchAll(/href="#(paper-source-\d+)"/g),item=>item[1])
    assert.ok(links.length>0)
    for(const id of new Set(links))assert.ok(html.includes('id="'+id+'"'),id)
    assert.match(html,/Review liquidity/)
    assert.doesNotMatch(html,/NaN|undefined|finpilot_note_|Select a figure to inspect/)
    assert.equal(JSON.stringify(report),original)
  }
})

const {CalculationIndex}=await vite.ssrLoadModule('/src/components/report/ReportView.tsx')
const {SpecialistText,historyLabel}=await vite.ssrLoadModule('/src/components/report/Publication.tsx')

test('calculation index includes unsectioned calculator results and excludes observed metrics',()=>{
  const report={metrics:['interest_coverage','cagr','Revenue'].map((metric,i)=>({
    metric,metric_id:String(i),kind:i<2?'calculated':'observed',value:i===0?'3':'0.15',unit:i===0?'x':'fraction',
    period:{start:'2023-09-30',end:'2025-09-30'}}))}
  const html=renderToStaticMarkup(createElement(CalculationIndex,{report,open(){}}))
  assert.equal(html.match(/aria-haspopup="dialog"/g).length,2)
  for(const text of ['Interest coverage','3.0×','Compound annual growth rate','15.00%','30 Sep 2025'])assert.ok(html.includes(text))
  assert.doesNotMatch(html,/Revenue/)
})

test('printed news attaches the saved qualification to its reported event once',()=>{
  const html=renderToStaticMarkup(createElement(SpecialistText,{report:savedSample,role:'news',paper:true,cite:()=>null}))
  assert.equal(html.match(/The announcement gives no sales guidance/g)?.length,1)
})

test('a dated trading window can exist without technical research',()=>{
  const report={...savedSample,sections:[],brief:{...savedSample.brief,as_of:'2025-01-03'},
    price_history:{source:{name:'Test'},points:['2025-01-02','2025-01-03','2025-01-03','2025-01-04','invalid'].map(day=>({day}))}}
  assert.match(historyLabel(report),/2 sessions/)
})

test('valuation assessment preserves the benchmark and withholds a verdict for broken references',()=>{
  const metrics=['Quote price','Trailing P/E','Peer median · Trailing P/E'].map((metric,i)=>({
    metric,metric_id:'m'+i,evidence_id:'e',kind:i===2?'derived':'observed',unit:i===0?'USD':'x',
    value:['50','10','12.5'][i],period:{label:'quote date',end:'2025-06-02'},
    operands:i===2?{AAA:10,BBB:12.5,CCC:14}:undefined,
  }))
  const report={metrics,brief:{currency:'USD',as_of:'2025-06-02'},evidence:[{evidence_id:'e',source:{name:'Fixture'}}],
    valuation_assessment:{verdict:'Relatively cheap',explanation:'Below the peer median.',references:['m0','m1','m2'],
      comparisons:[{current:'m1',benchmark:'m2',premium:'-0.20',implied_price:'62.5'}],notes:[]}}
  const render=()=>renderToStaticMarkup(createElement(ValuationWorkspace,{points:metrics,report,open:()=>{}}))
  const html=render()
  for(const value of ['Relatively cheap','Peer median','Discount','20.00%','$62.50'])assert.ok(html.includes(value),value)
  report.metrics=metrics.slice(0,2)
  assert.doesNotMatch(render(),/Relatively cheap/)
  assert.match(render(),/Comparison inputs are missing/)
})

const { safety } = await vite.ssrLoadModule('/src/components/report/ValuationWorkspace.tsx')
test('V2 price status follows precedence, equality and margin arithmetic',()=>{
  const a=safety(1000,900,1200,20)
  assert.equal(a.attractive,800)
  assert.equal(a.current,.1)
  assert.equal(a.decline,100/900)
  assert.equal(a.upside,100/900)
  assert.equal(a.status,'Within 10% of fair value')
  const b=safety(1000,900,1200,30)
  assert.equal(b.attractive,700)
  assert.equal(b.decline,200/900)
  assert.equal(safety(1000,1201,1200,20).status,'Above the optimistic estimate')
  assert.equal(safety(1000,1200,1200,20).status,'More than 10% above fair value')
  assert.equal(safety(1000,1100,0,20).status,'Within 10% of fair value')
  assert.equal(safety(1000,800,0,20).status,'Meets your margin')
  assert.equal(safety(1000,801,0,20).status,'Below fair value')
  for(const n of [0,-1,NaN,Infinity]) {
    assert.equal(safety(1000,n,1100,20),null)
    assert.equal(safety(n,1000,1100,20),null)
  }
  for(const n of [51,-1,2.1])assert.equal(safety(1000,900,1100,n),null)
})

test('V2 hides invalid thresholds, keeps unpriced analysis and never invents a quote',()=>{
  const quote={metric:'Quote price',metric_id:'q',evidence_id:'e',kind:'observed',unit:'INR',
    value:'900',period:{label:'quote date',end:'2026-12-01'}}
  const base={price:'1000',multiple:'10',forecast:[]}
  const v={version:2,currency:'INR',category:'Cyclical',as_of:'2026-12-01',primary_method:'Normalized P/E',
    primary:{method:'Normalized P/E',base,bull:base,starting_value:'100',sensitivity:[]},
    fair:'1000',attractive:'800',expensive:'1000',quote_ref:'q',references:['q'],assumptions:[],exclusions:[]}
  const report={report_id:'T',brief:{currency:'INR'},metrics:[quote],valuation_v2:v}
  const render=()=>renderToStaticMarkup(createElement(ValuationWorkspace,{points:[],report,open:()=>{}}))
  const html=render()
  assert.match(html,/type="range"/)
  assert.match(html,/11.11%/)
  assert.doesNotMatch(html,/Expensive above/)
  v.quote_reason='Currency mismatch'
  assert.doesNotMatch(render(),/type="range"/)
  assert.match(render(),/Currency mismatch/)
  report.metrics=[]
  assert.match(render(),/Insufficient data to reconcile/)
})

const {readerReport, disputes, monitoringList, pricingBoundary} = await vite.ssrLoadModule('/src/components/report/reader.ts')

test('reader projection preserves quoted amounts, disputes and audit while dropping empty chapters',()=>{
  const row = (id,value) => ({
    metric_id:id,evidence_id:id,metric:'Revenue',value,unit:'USD',kind:'observed',
    period:{end:'2025-03-31',label:'annual'}
  })
  const original = {
    ...savedSample,brief:{...savedSample.brief,as_of:'2025-12-31'},
    metrics:[row('a','0'),row('b','800'),row('c','999')],
    conflicts:[{description:'Revenue differs across sources',evidence_ids:['a','b']}],
    sections:[{specialist:'news',status:'failed',references:[]},{specialist:'fundamental',status:'partial',references:['a']}],
    analysis:[], publication:{
      version:4,thesis:'Revenue changed. The news review failed.',thesisReferences:['a'],
      sections:[], findings:[], risks:[], conditions:[], assumptions:[], limitations:[],
      monitors:['Review sales growth.'],coverage:[],caveat:''
    },
  }
  const snapshot=JSON.stringify(original)
  const report=readerReport(original)
  assert.equal(report.publication.thesis,'Revenue changed.')
  assert.deepEqual(report.sections.map(s=>s.specialist),['fundamental'])
  assert.deepEqual(disputes(report)[0].comparisons[0].points.map(p=>p.value),['0','800'])
  assert.equal(monitoringList(report)[0].point.metric_id,'c')
  assert.equal(JSON.stringify(original),snapshot)
})

test('reader distinguishes noncomparable prices from an unpriced earnings model',()=>{
  assert.match(pricingBoundary({primary:{},quote_reason:'currency_mismatch'}),/Currency mismatch/)
  assert.match(pricingBoundary({primary:null,primary_method:'Normalized P/E'}),/diluted earnings/)
  assert.equal(pricingBoundary({primary:{},quote_reason:null}),'')
})

test('time series and past returns never set the requested research horizon',async()=>{
  const {request}=await vite.ssrLoadModule('/src/components/report/Publication.tsx')
  const report={brief:{objectives:[]}}
  assert.equal(request(report,'Provide a factual three-year research review of Example').horizon,'3 years')
  assert.equal(request(report,'Show historical three-year returns').horizon,undefined)
  assert.equal(request(report,'Compare 6 month investment outlook and 12 month investment outlook').horizon,undefined)
  assert.equal(request(report,'Review historical three-year research review').horizon,undefined)
})

function comparisonReport() {
  const end='2026-06-30'
  const quote={metric_id:'q',evidence_id:'e',metric:'Quote price',value:'100',unit:'USD',kind:'observed',
    period:{label:'quote date',end},price_basis:'snapshot'}
  const metrics=[quote,{...quote,metric_id:'eps',metric:'Trailing EPS',value:'5',unit:'USD/share'},
    {metric_id:'peer',evidence_id:'p',metric:'Peer median · Trailing P/E',value:'15',kind:'derived',
      period:{label:'benchmark',end},unit:'x',operands:{A:'10',B:'15',C:'20'}}]
  const original={version:4,currency:'USD',as_of:end,category:'Unclassified',fair:null,primary:null,
    attractive:null,expensive:null,quote_ref:null,references:[],assumptions:[],exclusions:[]}
  const view={...original,quote_ref:'q',references:['q','peer','eps'],
    comparison:{input_ref:'eps',benchmark_ref:'peer',median_price:'75',upper_price:'87.5'}}
  return {report_id:'test',brief:{currency:'USD',ticker:'TEST',as_of:end},valuation_v2:original,valuation_view:view,
    evidence:['e','p'].map(evidence_id=>({evidence_id,source:{name:'Example',listing:'TEST'}})),
    metrics,sections:[],claims:[],limitations:[],analysis:[],executive_summary:[],summary:'test',displayMargin:30}
}

function renderComparison(snapshot,print=false) {
  const report=readerReport(snapshot)
  return renderToStaticMarkup(createElement(PriceWorkspace,{report,value:report.valuation_v2,print}))
}

test('incomplete V4 displays the matched median and upper quartile without fabricating primary prices',()=>{
  const report=comparisonReport()
  const html=renderComparison(report)
  for (const text of ['$60.00','$75.00','$87.50','$100.00','Discount to reference','Price at 75th percentile'])
    assert.ok(html.includes(text),text)
  assert.doesNotMatch(html,/Attractive price|Expensive above|Fair value · base/)
  const printed=renderComparison(report,true)
  assert.match(printed,/\$52\.50/)
  assert.doesNotMatch(printed,/type="range"/)
  assert.equal(report.valuation_v2.fair,null)
  assert.equal(report.valuation_v2.quote_ref,null)
})

test('broken comparison inputs fall back to an explicitly labelled quote range',()=>{
  const report=comparisonReport()
  report.valuation_view.comparison.upper_price='999'
  const html=renderComparison(report)
  for (const text of ['Scenario width','$80.00','$100.00','$120.00','Fair value remains undetermined'])
    assert.ok(html.includes(text),text)
  assert.doesNotMatch(html,/\$999|Price at 75th percentile|Attractive price/)
})

test('a confirmed close supports a dated scenario without a fair value or live quote',()=>{
  const report=comparisonReport()
  report.valuation_view={...report.valuation_view,quote_ref:null,closing_ref:'q',comparison:null}
  const close=report.metrics[0]
  close.price_basis='session_close'
  close.metric='Unadjusted closing price'
  close.period.label='daily'
  const html=renderComparison(report)
  assert.match(html,/Last confirmed close/)
  assert.match(html,/\$120.00/)
  assert.doesNotMatch(html,/Market quote|Expensive above/)
  close.price_basis=null
  assert.doesNotMatch(renderComparison(report),/value-prices/)
})

test('wrong issuer, stale quote and missing inputs never seed hypothetical prices',()=>{
  for(const mutate of [r=>r.evidence[0].source.listing='OTHER',r=>r.metrics[0].period.end='2025-06-30',
      r=>r.valuation_view.currency='INR',r=>r.metrics=[]]) {
    const report=comparisonReport()
    mutate(report)
    assert.match(renderComparison(report),/Assumed price per share/)
    assert.doesNotMatch(renderComparison(report),/value-prices|type="range"/)
    assert.doesNotMatch(renderComparison(report,true),/Assumed price|value-prices/)
  }
})

test('a company without a valuation section can still open an empty price scenario',()=>{
  const report=comparisonReport()
  report.valuation_view=report.valuation_v2
  report.valuation_v2=null
  report.metrics=[]
  report.evidence=[]
  const html=renderComparison(report)
  assert.match(html,/Assumed price per share/)
  assert.doesNotMatch(html,/value-prices|type="range"/)
})

test('V3 keeps a dated published opinion separate from model prices and suppresses untrusted links',()=>{
  const p={metric_id:'pub',metric:'Published fair value',kind:'observed',value:'125.75',
    evidence_id:'source',period:{end:'2026-12-01',label:'publication'},unit:'USD/share'}
  const source={name:'Morningstar',url:'https://www.morningstar.com/stocks/example',
    published_at:'2026-12-01T12:00:00Z',retrieved_at:'2026-12-01T14:00:00Z'}
  const v={version:3,currency:'USD',category:'Cash generating',as_of:'2026-12-05',
    primary_method:'FCFE DCF',primary:null,fair:null,attractive:null,expensive:null,published_ref:'pub',
    references:['pub'],assumptions:[],exclusions:['Need three annual periods of Net borrowing']}
  const report={report_id:'S',brief:{currency:'USD'},metrics:[p],valuation_v2:v,
    evidence:[{evidence_id:'source',source}]}
  const render=()=>renderToStaticMarkup(createElement(ValuationWorkspace,{points:[p],report,open:()=>{}}))
  const html=render()
  assert.match(html,/125.75/)
  assert.match(html,/Published fair value · external opinion/)
  assert.match(html,/Need three annual periods of Net borrowing/)
  assert.doesNotMatch(html,/type="range"|Expensive above|Attractive price/)
  source.url='https://www.morningstar.com.example.net/stocks/news'
  assert.doesNotMatch(render(),/125.75/)
  source.url='https://www.morningstar.com/stocks/example'
  v.as_of='2027-06-01'
  assert.doesNotMatch(render(),/125.75/)
})

test('V3 shows the three model prices with a 20% margin and binds slider and number controls',()=>{
  const quote={metric:'Quote price',metric_id:'q',evidence_id:'e',kind:'observed',unit:'USD',
    value:'70',period:{label:'quote date',end:'2026-12-01'}}
  const base={price:'100',multiple:'10',forecast:[]}
  const v={version:3,currency:'USD',category:'Cyclical',as_of:'2026-12-01',primary_method:'Normalized P/E',
    primary:{method:'Normalized P/E',base,bull:{...base,price:'130'},starting_value:'10',sensitivity:[]},
    fair:'100',attractive:'80',expensive:'130',quote_ref:'q',references:['q'],assumptions:[],exclusions:[]}
  const report={report_id:'T',brief:{currency:'USD'},metrics:[quote],valuation_v2:v}
  const html=renderToStaticMarkup(createElement(ValuationWorkspace,{points:[],report,open:()=>{}}))
  for(const price of ['$80.00','$100.00','$130.00']) assert.ok(html.includes(price))
  assert.match(html,/Meets your margin/)
  assert.match(html,/type="range"[^>]*step="1"[^>]*value="20"/)
  assert.match(html,/type="number"[^>]*value="20"/)
})

test('V4 disagreement keeps the primary prices indicative and prints the selected safety margin',()=>{
  const quote={metric:'Quote price',metric_id:'q',evidence_id:'e',kind:'observed',unit:'USD',
    value:'70',period:{label:'quote date',end:'2026-12-01'}}
  const base={price:'100',multiple:'10',forecast:[],years:[]}
  const primary={method:'FCFE DCF',base,bull:{...base,price:'130'},starting_value:'10',sensitivity:[]}
  const value={version:4,currency:'USD',category:'Cash generating',as_of:'2026-12-01',primary_method:primary.method,
    primary,check:{...primary,method:'Normalized P/E',base:{...base,price:'160'}},disagreement:true,
    implied:'0.07',confidence_notes:['Insufficient peer history'],margin_prices:Array.from({length:51},(_,i)=>String(100-i)),
    fair:'100',attractive:'80',expensive:'130',quote_ref:'q',references:['q'],assumptions:[],exclusions:[]}
  const report={report_id:'T',brief:{currency:'USD'},metrics:[quote],valuation_v2:value,displayMargin:33,evidence:[{evidence_id:'e',source:{name:'Example'}}]}
  const render=print=>renderToStaticMarkup(createElement(PriceWorkspace,{report,value,print}))
  const screen=render(false)
  assert.match(screen,/Inconclusive/)
  assert.match(screen,/Market-implied starting growth/)
  assert.doesNotMatch(screen,/Meets your margin/)
  for(const price of ['$80.00','$100.00','$130.00','$160.00']) assert.ok(screen.includes(price))
  const paper=render(true)
  assert.ok(paper.includes('$67.00'))
  assert.match(paper,/Insufficient peer history/)
  assert.doesNotMatch(paper,/type="range"/)
})

test('investment assessment preserves the question and references in print and screen',async()=>{
  const { InvestmentAnswer, checkedAssessment } = await vite.ssrLoadModule('/src/components/report/InvestmentAnswer.tsx')
  const lead = {
    key:'sales',label:'Revenue',fact:'Sales grew.',meaning:'Check profitability.',watch:'Compare profit.',
    references:['annual'],basis:'comparison',direction:'support',period:'FY2025',
  }
  const answer={
    version:1,plan:{context:{investment:true,question:'Should I consider this <stock>?',profile:{goal:'income'}}},
    lead,confidence:'limited',conclusion:'Mixed evidence',direct_answer:'Review payout coverage.',
    supporting:[],counterpoints:[],context:[],fit:[],monitoring:[lead],uncertainties:['Interim earnings are disputed.'],
  }
  const report={investment_assessment:answer,metrics:[{metric_id:'annual'}],claims:[]}
  assert.equal(checkedAssessment(report),answer)
  const render=print=>renderToStaticMarkup(createElement(InvestmentAnswer,{answer,print,cite:ids=>ids.join(',')}))
  for(const html of [render(false),render(true)]) {
    assert.match(html,/Your investment assessment/)
    assert.match(html,/&lt;stock&gt;/)
    assert.match(html,/annual/)
    assert.match(html,/Review payout coverage/)
    assert.match(html,/Interim earnings are disputed/)
  }
  assert.doesNotMatch(render(false),/Mixed evidence|Limited confidence|Decisive evidence/)
  assert.match(render(false),/aria-expanded="false"/)
  assert.doesNotMatch(render(true),/Inspect answer evidence/)
  assert.equal(checkedAssessment({...report,metrics:[]}),null)
  assert.equal(checkedAssessment({...report,investment_assessment:null}),null)
  assert.equal(checkedAssessment({...report,investment_assessment:{...answer,version:99}}),null)
})

test('hybrid answers keep the cited opening before the interpretation, case, risks and both outlooks',async()=>{
  const {InvestmentAnswer,checkedAssessment} = await vite.ssrLoadModule('/src/components/report/InvestmentAnswer.tsx')
  const refs = ['a','b']
  const section = (title,text,ref) => ({title,text,references:[ref],series:[]})
  const answer = {
    version:3,plan:{context:{investment:true,question:'Should I consider this company?',profile:{horizon:'12 months'}}},
    direct_answer:'The case depends on cash generation.\n\nYear ended 30 Sep 2025 vs a year earlier: cash generation fell.',
    direct_references:refs,opening_sources:[{title:'Sales',references:['a']},{title:'Cash backing',references:['b']}],
    sections:[
      section('What this means for you','The horizon makes cash timing relevant.','a'),
      section('The investment case','Sales support further research.','a'),
      section('Risks and counterarguments','Growth absorbed cash.','b'),
      section('What to watch over the next 12 months','Check recovery in collections.','b'),
      section('What to watch over the next 12 months','Check price pressure.','a'),
    ],
    lead:null,conclusion:'Mixed evidence',confidence:'moderate',fit:[],uncertainties:[],
    supporting:[],counterpoints:[],context:[],monitoring:[],
  }
  const report={metrics:refs.map(metric_id=>({metric_id})),claims:[],investment_assessment:answer}
  assert.equal(checkedAssessment(report),answer)
  for (const print of [false,true]) {
    const html=renderToStaticMarkup(createElement(InvestmentAnswer,{answer,report,print,cite:ids=>ids.join('|')}))
    assert.match(html,/The case depends on cash generation\. a/)
    assert.match(html,/Cash generation fell\. b/)
    assert.equal(html.match(/<h3>What to watch over the next 12 months<\/h3>/g)?.length,1)
    let position=html.indexOf('Cash generation fell.')
    for (const item of answer.sections) {
      const start=html.indexOf(item.text)
      assert.ok(start>position)
      assert.equal(html.lastIndexOf(item.text),start)
      position=start
    }
    assert.doesNotMatch(html,/Mixed evidence|moderate/)
    if(print)assert.doesNotMatch(html,/<button/)
  }
  for (const opening_sources of [[answer.opening_sources[0]], [{title:'Bad',references:['fake']},answer.opening_sources[1]]]){
    assert.equal(checkedAssessment({...report,investment_assessment:{...answer,opening_sources}}),null)
  }
})

test('answer charts preserve periods, citation pairs and comparable changes on screen and paper',async()=>{
  const {InvestmentAnswer,checkedAssessment} = await vite.ssrLoadModule('/src/components/report/InvestmentAnswer.tsx')
  const metrics = ['2024','2025'].map((year,i)=>({
    metric_id:'m'+i,evidence_id:'e'+i,period:{label:'annual',end:year+'-12-31'},
    metric:'Revenue',unit:'USD',kind:'observed',value:i?'125000000':'100000000',
  }))
  const references=['m0','m1']
  const series={references,comparison:'m0',change:'+25.00%'}
  const section={title:'Full year · FY24 – FY25',text:'The company sold more.',references,series:[series]}
  const answer={
    version:2,plan:{context:{investment:false,question:'How did sales change?',profile:{}}},
    direct_answer:'Sales grew by a quarter.',direct_references:references,sections:[
      {title:'Why it matters',text:'Revenue growth alone may exaggerate the gain in operating cash flow.',
        series:[],references:['m1','cash']},section],
    lead:null,conclusion:'Research finding',confidence:'moderate',fit:[],uncertainties:[],
    supporting:[],counterpoints:[],context:[],monitoring:[],
  }
  const report={metrics,claims:[{claim_id:'cash'}],investment_assessment:answer}
  assert.equal(checkedAssessment(report),answer)
  assert.equal(checkedAssessment({...report,claims:[]}),null)
  for (const print of [false,true]){
    const html=renderToStaticMarkup(createElement(InvestmentAnswer,{answer,report,print,cite:ids=>ids.join('|')}))
    assert.match(html,/Sales grew by a quarter/)
    assert.equal(html.match(/<h3>Why it matters<\/h3>/g)?.length,1)
    assert.equal(html.match(/Revenue growth alone/g)?.length,1)
    assert.ok(html.indexOf('Why it matters') < html.indexOf('Performance over time'))
    assert.match(html,/operating cash flow\. m1\|cash/)
    assert.match(html,/m0\|m1/)
    assert.match(html,/\+25\.00%/)
    assert.match(html,/role="img"/)
    assert.match(html,/31 Dec 2024/)
    assert.match(html,/31 Dec 2025/)
    assert.doesNotMatch(html,/confidence|Research finding/)
    if(print)assert.doesNotMatch(html,/<button/)
    else assert.match(html,/aria-pressed="true"/)
  }
  for(const edit of [{unit:'INR'},{period:{label:'quarterly',end:'2025-12-31'}},
    {period:{label:'annual',end:'2023-12-31'}},{value:'NaN'},{method:'new basis'},{kind:'scenario'}]){
    assert.equal(checkedAssessment({...report,metrics:[metrics[0],{...metrics[1],...edit}]}),null)
  }
  for(const edit of [{references:['m0','missing']},{comparison:'m1'},{references:[]},{references:null}]){
    const altered={...answer,sections:[{...section,series:[{...series,...edit}]}]}
    assert.equal(checkedAssessment({...report,investment_assessment:altered}),null)
  }
})

test('account switches fence pending report saves, clear stale records and exclude another account’s import',async()=>{
  const service=await vite.ssrLoadModule('/src/services/account.ts')
  const original=globalThis.fetch
  let actor='owner'
  const changes=[]
  let started,release
  const writing=new Promise(resolve=>{started=resolve})
  const hold=new Promise(resolve=>{release=resolve})
  const session=()=>service.loadSession(new AbortController().signal)
  try{
    globalThis.fetch=async(path,init)=>{
      assert.equal(init.credentials,'same-origin')
      assert.equal(init.cache,'no-store')
      if(path.endsWith('/session'))return Response.json({mode:'account',actor,owner:actor==='owner',nonce:actor+'-nonce'})
      assert.equal(init.headers.get('X-FinPilot-Session'),actor+'-nonce')
      if(init.method==='PUT'){
        changes.push({actor,...JSON.parse(init.body)})
        if(actor==='owner'){started();await hold}
        return Response.json({version:1})
      }
      return Response.json({entries:actor==='owner'?{'report:a':{version:1,value:{id:'a'}}}:{}})
    }
    await session()
    assert.deepEqual(service.readEntry('finpilot_stored_reports',[]),[{id:'a'}])
    service.writeEntry('finpilot_market_watchlist',['DEMO'])
    service.writeEntry('finpilot_note_a','Synthetic owner note')
    await writing
    actor='reader'
    await session()
    assert.deepEqual(service.readEntry('finpilot_stored_reports',[]),[])
    await assert.rejects(service.importPrevious([]),/Owner access required/)
    release()
    service.writeEntry('finpilot_market_watchlist',['OTHER'])
    await new Promise(resolve=>setImmediate(resolve))
    assert.deepEqual(changes.map(c=>[c.actor,c.value,c.version]),[['owner',['DEMO'],0],['reader',['OTHER'],0]])
    assert.deepEqual(service.readEntry('finpilot_market_watchlist',[]),['OTHER'])
    assert.equal(service.readEntry('finpilot_note_a',''),'')
  }finally{
    release()
    globalThis.fetch=original
  }
})
