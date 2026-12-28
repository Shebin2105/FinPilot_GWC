import { useEffect, useState } from 'react'
import { api, RequestError } from '../services/api'
import type { Job } from '../types'

export function useJob(id: string) {
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [revision, refresh] = useState(0)
  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    let timer: number
    let failures = 0
    async function poll() {
      try {
        const data = await api.job(id, controller.signal)
        if (controller.signal.aborted) return
        setJob(data)
        setError('')
        failures = 0
        if (['running', 'queued'].includes(data.status)) timer = window.setTimeout(poll, 1400)
      } catch (exc) {
        if (controller.signal.aborted) return
        if (exc instanceof RequestError && exc.status === 404) {
          setError(exc.message)
          setJob(undefined)
          return
        }
        if(failures>=5){
          setError('Connection lost. Reconnect to check this job.')
          return
        }
        setError('Connection interrupted. Reconnecting to this job…')
        timer = window.setTimeout(poll, Math.min(15000, 2000 * ++failures))
      }
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [id, revision])
  return { job: job?.id === id ? job : undefined, error: id ? error : '', refresh: () => refresh(n => n + 1), setJob }
}
