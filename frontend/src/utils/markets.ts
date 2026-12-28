import type { MarketQuote, MarketRegion } from '../types'
import { financial } from './financial'
const global=['^GSPC','^NSEI','^IXIC','^BSESN','AAPL','NVDA','RELIANCE.NS','INFY.NS']
const india=['^NSEI','^BSESN','^NSEBANK','RELIANCE.NS','TCS.NS','INFY.NS','HDFCBANK.NS','ICICIBANK.NS','SBIN.NS','BHARTIARTL.NS','TMCV.NS','TMPV.NS']
const us=['^GSPC','^IXIC','^DJI','AAPL','MSFT','NVDA','AMZN','GOOGL']
export const listings={global,india,us}
export const regionNames:Record<MarketRegion,string>={global:'Global',india:'India',us:'United States'}
const names:Record<string,string>={'^GSPC':'S&P 500','^IXIC':'Nasdaq Composite','^DJI':'Dow Jones','^NSEI':'NIFTY 50','^BSESN':'SENSEX','^NSEBANK':'NIFTY Bank',
  'RELIANCE.NS':'Reliance Industries','TCS.NS':'Tata Consultancy Services','INFY.NS':'Infosys','HDFCBANK.NS':'HDFC Bank','ICICIBANK.NS':'ICICI Bank','SBIN.NS':'State Bank of India','BHARTIARTL.NS':'Bharti Airtel','TMCV.NS':'Tata Motors','TMPV.NS':'Tata Motors Passenger Vehicles',AAPL:'Apple',MSFT:'Microsoft',NVDA:'NVIDIA',AMZN:'Amazon',GOOGL:'Alphabet'}
export const instrumentName=(ticker:string,company?:string)=>(ticker.startsWith('^')?names[ticker]:company)||names[ticker]||ticker
export const companyPath=(ticker:string)=>'/markets/'+encodeURIComponent(ticker)
export const reportPath=(id:string)=>'/reports/'+encodeURIComponent(id)
export const quoteValue=(q:MarketQuote)=>q.ticker.startsWith('^')&&q.price!=null?financial(q.price,'',false)+' pts':financial(q.price,q.currency,false)
export const quoteFreshness=(q:MarketQuote)=>q.price==null?'Quote unavailable':q.timing==='historical'?'Completed session':
  q.timing==='delayed'?'Delayed'+(q.delay_minutes?' · '+q.delay_minutes+' min':''):
  q.timing==='live'&&q.market_state==='REGULAR'&&Date.now()>=Date.parse(q.as_of??'')&&Date.now()-Date.parse(q.as_of??'')<=60000?'Live':'Last available quote'
export function quoteTime(q:MarketQuote) {
  if(!q.as_of)return ''
  if(q.timing==='historical'&&/T00:00:00(?:Z|\+00:00)$/.test(q.as_of))return q.as_of.slice(0,10)+' · session date'
  const zone=q.exchange_timezone??'UTC'
  try {return new Intl.DateTimeFormat(undefined,{dateStyle:'medium',timeStyle:'short',timeZone:zone}).format(new Date(q.as_of))+' · '+zone}
  catch {return q.as_of}
}
export const sessionName=(state?:string)=>({REGULAR:'Regular session',CLOSED:'Closed',PRE:'Pre-market',PREPRE:'Pre-market',POST:'After hours',POSTPOST:'After hours'})[state??'']??'Session unconfirmed'
