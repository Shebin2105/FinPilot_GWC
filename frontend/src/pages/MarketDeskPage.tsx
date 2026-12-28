import { Plus } from 'lucide-react'
import { Link } from 'react-router-dom'
import { CompanySearch } from '../components/home/CompanySearch'
import { MarketDashboard, useMarketDesk } from '../components/home/MarketDashboard'

export default function MarketDeskPage() {
  const desk = useMarketDesk()
  const today = new Intl.DateTimeFormat('en-GB', { dateStyle: 'full' }).format(new Date())
  return <div className="desk-home market-desk-page">
    <header className="hero desk-masthead">
      <div>
        <p className="desk-label">{today}</p>
        <h1>Market <em>desk</em></h1>
      </div>
      <div className="quick-start">
        <CompanySearch key={desk.region} region={desk.region} desk={desk.query}/>
        <Link to="/analysis?new=1" className="button primary"><Plus size={17}/> New research</Link>
      </div>
    </header>
    <MarketDashboard desk={desk}/>
  </div>
}
