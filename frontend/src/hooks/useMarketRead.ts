import {useEffect,useState} from 'react'
export function useMarketRead<T>(key:string,get:(key:string)=>Promise<T>,delay=0,refresh=0){
  const [state,setState]=useState<{key:string;data?:T;error?:boolean}>({key:''})
  useEffect(()=>{
    if(!key)return
    let active=true
    const read=()=>get(key).then(data=>{if(active)setState({key,data})}).catch(()=>{
      if(active)setState(old=>({key,data:old.key===key?old.data:undefined,error:true}))
    })
    const timer=window.setTimeout(read,delay)
    const poll=refresh?window.setInterval(()=>{if(!document.hidden)void read()},refresh):0
    return ()=>{active=false;clearTimeout(timer);clearInterval(poll)}
  },[key,get,delay,refresh])
  return state.key===key?state:{key}
}
