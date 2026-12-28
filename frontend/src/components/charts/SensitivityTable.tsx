import type { ValuationGrid } from '../../types'
import { financial } from '../../utils/financial'

export function SensitivityTable({result,unit}:{result:ValuationGrid;unit:string}){
  const values=result.cells.flat().filter((cell):cell is number=>cell!=null)
  const low=Math.min(...values),high=Math.max(...values)
  return <div className="table-wrap"><table className="heatmap"><caption>Discount rate by terminal growth</caption><thead><tr><th scope="col">Discount rate ↓</th>{result.growth_rates.map(g=><th scope="col" key={g}>{financial(g,'fraction')}</th>)}</tr></thead>
      <tbody>{result.cells.map((row,i)=><tr key={result.rates[i]}><th scope="row">{financial(result.rates[i],'fraction')}</th>{row.map((cell,j)=><td key={j}
        className={i===2&&j===2?'selected':''} style={cell==null?undefined:{backgroundColor:`rgb(43 167 147 / ${0.13+(high>low?(cell-low)/(high-low)*0.40:0)})`}}>{financial(cell,unit)}</td>)}</tr>)}</tbody></table></div>
}
