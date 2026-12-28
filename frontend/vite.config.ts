import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const proxy = { '/api': 'http://127.0.0.1:8000' }

export default defineConfig({ plugins: [react()], server: { proxy, fs: { deny:['.env','.env.*','*.{crt,pem}','**/.git/**','**/local-reports/**'] } }, preview: { proxy } })
