import {useEffect,useState} from 'react'
import {RequestError} from '../services/api'
export function useMarketRead<T>(key:string,get:(key:string)=>Promise<T>,delay=0,refresh=0){
  const [state,setState]=useState<{key:string;data?:T;error?:string}>({key:''})
  const [attempt,refreshNow]=useState(0)
  function retry(){
    setState({key})
    refreshNow(value=>value+1)
  }
  useEffect(()=>{
    if(!key)return
    let active=true
    const read=()=>get(key).then(data=>{if(active)setState({key,data})}).catch(error=>{
      if(active)setState(old=>({key,data:old.key===key?old.data:undefined,error:error instanceof RequestError&&error.status===429?'Provider rate limit reached. Try again later.':'Market service unavailable.'}))
    })
    const timer=window.setTimeout(read,delay)
    const poll=refresh?window.setInterval(()=>{if(!document.hidden)void read()},refresh):0
    return ()=>{active=false;clearTimeout(timer);clearInterval(poll)}
  },[key,get,delay,refresh,attempt])
  return {...(state.key===key?state:{key}),retry}
}
