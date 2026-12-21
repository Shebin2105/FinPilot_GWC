import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { WorkspaceProvider } from './context/workspace'
import App from './App'
import './styles/index.css'
import './styles/workspace.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode><BrowserRouter><WorkspaceProvider><App /></WorkspaceProvider></BrowserRouter></StrictMode>,
)
