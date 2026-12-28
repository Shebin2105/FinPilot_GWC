import { useId, useRef, useState } from 'react'
import type { Report } from '../../types'
import { date } from '../../utils/display'
import type { referenceIndex } from '../../utils/financial'
import './citations.css'

type SourceMap = ReturnType<typeof referenceIndex>
type Props = {
  report: Report
  sources: SourceMap
  references: string[]
  inspect: (ids: string[]) => void
  section?: string
}

// A preview is deliberately text-only. The dialog supplies the interactive
// records, safe links and full precision, including underlying inputs.
export function Citation({report, sources, references, inspect, section}: Props) {
  const tooltip = useId()
  const trigger = useRef<HTMLButtonElement>(null)
  const [position, setPosition] = useState<{left:number;top:number;above:boolean}>()
  const ids = sources.resolve(references)
  if (!ids.length) return null
  const numbers = ids.map(id => sources.numbers.get(id)!)
  const count = numbers.length
  const description = count === 1 ? 'source ' + numbers[0] : 'sources ' + numbers.join(', ')
  function reveal() {
    const button = trigger.current
    if (!button) return
    const box = button.getBoundingClientRect()
    const width = Math.min(314, window.innerWidth - 32)
    const left = Math.min(window.innerWidth-width-16, Math.max(16,box.left+box.width/2-width/2))
    const above = box.top > 235 || box.top > window.innerHeight/2
    setPosition({left:left-box.left, top:above ? 0 : box.height, above})
  }
  const close = () => setPosition(undefined)
  return <span className={section ? 'source-bundle section-citations' : 'source-bundle'}
    onMouseEnter={reveal} onMouseLeave={close}
    onKeyDown={e=>{if(e.key==='Escape')close()}}>
    <button type="button" ref={trigger} className="citation" aria-haspopup="dialog"
      aria-label={'Inspect '+ (section ? section+' ' : '') + description}
      aria-describedby={position?tooltip:undefined}
      onFocus={reveal} onBlur={close} onClick={()=>{close();inspect(ids)}}>
      {section ? <>{count} {count===1?'source':'sources'} <span aria-hidden>↗</span></> :
        <sup>{numbers.slice(0,3).join(',')}{count>3?' +'+(count-3):''}</sup>}
    </button>
    {position&&<span role="tooltip" className="source-peek" id={tooltip}
      data-above={position.above} style={{left:position.left,top:position.top}}>
      {numbers.slice(0,3).map(number=>{
        const {source,period}=report.evidence[number-1]
        const when = source.published_at ? 'Published '+date(source.published_at) :
          period?.end ? 'Period ended '+date(period.end) : 'Retrieved '+date(source.retrieved_at)
        return <span key={number}><b>{number} · {source.name}</b><small>{when}</small></span>
      })}
      {count>3 && <small>+{count-3} more in the inspector</small>}
    </span>}
  </span>
}
