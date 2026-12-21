import { useId, useState } from 'react'
import { Bar, Brush, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ChartPoint, PriceHistory } from '../../types'
import { financial } from '../../utils/financial'
import { sourceURL } from '../../utils/display'

type CandleProps = { x:number;y:number;width:number;height:number;payload:ChartPoint }
function candle(properties:unknown) {
  const {x,y,width,height,payload} = properties as CandleProps
  if (payload.open == null || payload.high == null || payload.low == null || !Number.isFinite(height)) return <g/>
  const pixel=(value:number)=>payload.high === payload.low ? y : y + height*(payload.high!-value)/(payload.high!-payload.low!)
  const a=pixel(payload.open), b=pixel(payload.close)
  const color=payload.close>=payload.open ? '#32d6a2' : '#ff8293'
  return <g stroke={color} fill={color}><line x1={x+width/2} x2={x+width/2} y1={y} y2={y+height}/>
    <rect x={x+1} y={Math.min(a,b)} width={Math.max(1,width-2)} height={Math.max(1,Math.abs(a-b))} rx={1}/></g>
}

const ticks={fontSize:10,fill:'var(--muted)'}
const tooltip={background:'var(--surface)',border:'1px solid var(--line)',borderRadius:8}
const ranges = [[30,'1M'],[90,'3M'],[180,'6M'],[0,'All']] as const
export function TradingChart({history, expanded=true}:{history:PriceHistory;expanded?:boolean}) {
  const syncId=useId()
  const [range,setRange]=useState(0)
  const [mode,setMode]=useState<'candles'|'close'>('candles')
  const [overlays,setOverlays]=useState(false)
  const series=history.points
  const last=series.at(-1)
  const first=series[0]
  if (!last || !first) return <p className="empty">Completed sessions are unavailable.</p>
  const lower=Date.parse(last.day)-range*86400000
  const data=series.filter(p=>!range || Date.parse(p.day)>=lower).map(p=>({...p,band:p.low!=null && p.high!=null?[p.low,p.high]:null}))
  const unit=history.ticker.startsWith('^')?'':history.currency
  const candles=data.filter(p=>p.band && p.open!=null).length>=2
  const useCandles=mode==='candles'&&candles
  const hasVolume=data.some(p=>p.volume!=null)
  return <figure className="dossier-panel trading-figure">
    <div className="chart-toolbar"><div><h3>{history.ticker} price action</h3><small>{unit||'Index points'} · {history.source.name} · unadjusted sessions</small></div>
      <div className="segmented" role="group" aria-label="Chart period">{ranges.filter(([days])=>!days || Date.parse(last.day)-Date.parse(first.day)>=days*86400000).map(([days,label])=>
        <button key={days} aria-pressed={days===range} onClick={()=>setRange(days)}>{label}</button>)}</div></div>
    <div className="chart-options">{candles && <div className="segmented" role="group" aria-label="Price series type">
      <button aria-pressed={useCandles} onClick={()=>setMode('candles')}>Candles</button><button aria-pressed={!useCandles} onClick={()=>setMode('close')}>Close</button>
    </div>}
    {data.some(p=>p.sma!=null) && <label><input type="checkbox" checked={overlays} onChange={e=>setOverlays(e.target.checked)}/> Moving averages & bands</label>}</div>
    <div className="price-chart"><ResponsiveContainer width="100%" height="100%"><ComposedChart data={data} syncId={syncId} margin={{top:12,right:14,bottom:0,left:0}}>
      <CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 5"/>
      <XAxis dataKey="day" tick={ticks} minTickGap={28} tickLine={false} axisLine={false}/>
      <YAxis domain={['auto','auto']} tick={ticks} width={64} tickFormatter={n=>financial(n,unit)}/>
      <Tooltip cursor={{stroke:'#7891ab',strokeDasharray:'3 4'}} contentStyle={tooltip} formatter={(raw:number|number[],name)=>[
        Array.isArray(raw) ? raw.map(n=>financial(n,unit,false)).join(' – ') : financial(raw,unit,false),name
      ]}/>
      {useCandles ? <Bar dataKey="band" name="Session low / high" shape={candle} isAnimationActive={false} maxBarSize={12}/> :
        <Line dataKey="close" name="Close" stroke="#72a8ff" strokeWidth={2} dot={data.length<4} isAnimationActive={false}/>}
      {useCandles && <>
        <Line dataKey="open" name="Open" stroke="#7891ab" strokeOpacity={0} dot={false} activeDot={false} isAnimationActive={false}/>
        <Line dataKey="close" name="Close" stroke="#72a8ff" strokeOpacity={0} dot={false} isAnimationActive={false}/>
      </>}
      {overlays && [['sma','20-session SMA','#ffd08a'],['ema','20-session EMA','#32d6a2'],['upper','Upper Bollinger band','#7b9dc6'],['lower','Lower Bollinger band','#7b9dc6']].map(([key,name,color])=>
        <Line key={key} dataKey={key} name={name} stroke={color} strokeDasharray={key==='upper'||key==='lower'?'3 4':undefined} dot={false} isAnimationActive={false}/>)}
      {data.length>10 && <Brush dataKey="day" height={20} stroke="#7398bf" fill="var(--surface)" travellerWidth={10}/>}
    </ComposedChart></ResponsiveContainer></div>
    {expanded && hasVolume && <IndicatorPanel title="Trading volume" data={data} id={syncId} kind="volume"/>}
    {expanded && data.some(p=>p.rsi!=null) && <IndicatorPanel title="RSI · 14 sessions" data={data} id={syncId} kind="rsi"/>}
    {expanded && data.some(p=>p.signal!=null) && <IndicatorPanel title="MACD · 12 / 26 / 9 sessions" data={data} id={syncId} kind="macd" currency={history.currency}/>}
    {expanded && data.some(p=>p.return_percent!=null) && <IndicatorPanel title={'Price change since '+first.day} data={data} id={syncId} kind="returns"/>}
    <figcaption>{data[0].day} to {last.day} · Completed sessions only. {sourceURL(history.source.url)&&<a href={sourceURL(history.source.url)} target="_blank" rel="noreferrer">{history.source.name} price history</a>}</figcaption>
  </figure>
}
function IndicatorPanel({title,data,id,kind,currency}:{title:string;data:ChartPoint[];id:string;kind:'volume'|'rsi'|'macd'|'returns';currency?:string}) {
  const unit=kind==='volume'?'shares':kind==='macd'?currency:kind==='returns'?'%':''
  return <div className="indicator"><h4>{title}{kind==='volume'?' · shares':''}</h4><div><ResponsiveContainer width="100%" height="100%"><ComposedChart data={data} syncId={id} margin={{right:14,left:0}}>
    <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="3 5"/>
    <XAxis dataKey="day" hide/><YAxis width={64} tick={ticks} domain={kind==='rsi'?[0,100]:kind==='volume'?[0,'auto']:['auto','auto']} tickFormatter={n=>financial(n,kind==='volume'?'':unit)}/>
    <Tooltip contentStyle={tooltip} formatter={(n:number)=>financial(n,unit)}/>
    {kind==='volume' && <Bar dataKey="volume" name="Volume" isAnimationActive={false}>{data.map(p=><Cell key={p.day} fill={p.open!=null && p.close<p.open?'#d27689':'#39b69f'}/>)}</Bar>}
    {kind==='rsi' && <><ReferenceLine y={30} stroke="#597396" strokeDasharray="3 3"/><ReferenceLine y={70} stroke="#597396" strokeDasharray="3 3"/><Line dataKey="rsi" name="RSI" stroke="#72a8ff" dot={false} isAnimationActive={false}/></>}
    {kind==='returns' && <><ReferenceLine y={0} stroke="#597396" strokeDasharray="3 3"/><Line dataKey="return_percent" name="Unadjusted close change" stroke="#32d6a2" dot={false} isAnimationActive={false}/></>}
    {kind==='macd' && <><Bar dataKey="histogram" name="Histogram" isAnimationActive={false}>{data.map(p=><Cell key={p.day} fill={(p.histogram??0)<0?'#d27689':'#39b69f'}/>)}</Bar>
      <Line dataKey="macd" name="MACD" stroke="#72a8ff" dot={false} isAnimationActive={false}/><Line dataKey="signal" name="Signal" stroke="#ffb36e" dot={false} isAnimationActive={false}/></>}
  </ComposedChart></ResponsiveContainer></div></div>
}
