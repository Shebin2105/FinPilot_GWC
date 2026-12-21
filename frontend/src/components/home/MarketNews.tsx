import {ArrowUpRight} from 'lucide-react'
import type {MarketArticle} from '../../types'
import {date,sourceURL} from '../../utils/display'
export function MarketNews({articles,title}:{articles:MarketArticle[];title:string}){
  return <section className="market-editorial"><h3>{title}</h3><div className="market-news">{articles.map(article=><article className="dossier-panel news-card" key={String(article.source.url)+article.headline}>
    <p className="news-meta">{article.direct?'Company coverage':'Related coverage'} · {article.source.name} · {date(article.source.published_at)}</p>
    <h4>{sourceURL(article.source.url)?<a href={sourceURL(article.source.url)} target="_blank" rel="noreferrer">{article.headline} <ArrowUpRight size={13}/></a>:article.headline}</h4>
  </article>)}</div></section>
}
