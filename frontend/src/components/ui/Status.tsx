import { title } from '../../utils/display'

export function Status({status}: {status: string}) {
  return <span className={'status status-' + status}><i />{title(status)}</span>
}
