import { Route, Routes } from 'react-router-dom'
import { lazy, Suspense } from 'react'
import { Link } from 'react-router-dom'
import { Shell } from './components/layout/Shell'
import HomePage from './pages/HomePage'
import NewAnalysisPage from './pages/NewAnalysisPage'
import ReportsPage from './pages/ReportsPage'
import ResearchVaultPage from './pages/ResearchVaultPage'
import ProfilePage from './pages/ProfilePage'

const ReportDetailsPage = lazy(() => import('./pages/ReportDetailsPage'))
const CompanyPage = lazy(() => import('./pages/CompanyPage'))
const WatchlistPage = lazy(() => import('./pages/WatchlistPage'))

export default function App() {
  return <Routes><Route element={<Shell />}>
    <Route index element={<HomePage />} />
    <Route path="analysis" element={<NewAnalysisPage />} />
    <Route path="reports" element={<ReportsPage />} />
    <Route path="reports/:id" element={<Suspense fallback={<p className="panel skeleton">Opening report…</p>}><ReportDetailsPage /></Suspense>} />
    <Route path="reports/:id/print" element={<Suspense fallback={<p className="panel skeleton">Opening print view…</p>}><ReportDetailsPage printable /></Suspense>} />
    <Route path="markets/:ticker" element={<Suspense fallback={<p className="panel skeleton">Opening market workspace…</p>}><CompanyPage /></Suspense>} />
    <Route path="watchlist" element={<Suspense fallback={<p className="panel skeleton">Opening watchlist…</p>}><WatchlistPage /></Suspense>} />
    <Route path="vault" element={<ResearchVaultPage />} />
    <Route path="settings" element={<ProfilePage />} />
    <Route path="*" element={<div className="empty"><h1>Page unavailable</h1><Link to="/">Return home</Link></div>} />
  </Route></Routes>
}
