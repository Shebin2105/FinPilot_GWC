import { readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs'
import { dirname, join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = dirname(dirname(fileURLToPath(import.meta.url)))
const exceptionsFile = join(root, 'line-count-exceptions.json')
const exceptions = existsSync(exceptionsFile) ? JSON.parse(readFileSync(exceptionsFile, 'utf8')) : {}
const mandatory = new Set(Object.entries({
  'components/home':['MarketDashboard', 'ListingTools', 'CompanySearch', 'MarketNews', 'ResearchHero', 'WorkflowMap'],
  'components/report':['ReportView', 'FinancialPerformance', 'EditorialNews', 'PrintReport', 'EvidenceInspector', 'ValuationWorkspace'],
  'components/charts':['TradingChart', 'ComparisonChart'],
  pages:['CompanyPage', 'NewAnalysisPage', 'ReportsPage']
}).flatMap(([folder,names])=>names.map(name=>'src/'+folder+'/'+name+'.tsx')))

function* sources(folder) {
  for (const item of readdirSync(folder, { withFileTypes: true })) {
    const path = join(folder, item.name)
    if (item.isDirectory()) {
      if (!['node_modules', 'dist', 'build', 'generated'].includes(item.name)) yield* sources(path)
    } else if (/\.(tsx?|css)$/.test(item.name) && !/(\.generated\.|^vite-env\.d\.ts$)/.test(item.name)) {
      yield path
    }
  }
}

// Keep quoted strings, escaped delimiters, CSS URLs and regular expressions intact.
// Match comments without consuming the line breaks needed by the line counter.
function strip(source, css) {
  const chars = source.split('')
  const templates = []
  let quote = ''
  function blank(a,b) {
    for(let i=a;i<b;i++) if(chars[i]!=='\n') chars[i]=' '
  }
  for(let i=0;i<chars.length;i++) {
    const c=chars[i], next=chars[i+1]
    if(quote) {
      if(c==='\\') i++
      else if(quote==='`' && c==='$' && next==='{') {
        templates.push(1)
        quote=''
        i++
      } else if(c===quote || (c==='\n' && quote!=='`')) quote=''
      continue
    }
    if(c==='"' || c==="'" || (!css && c==='`')) {
      if(c!=="'" || !/\w/.test(chars[i-1]??'')) quote=c
      continue
    }
    if(templates.length && c==='{') templates[templates.length-1]++
    if(templates.length && c==='}' && --templates[templates.length-1]===0) {
      templates.pop()
      quote='`'
    }
    if(c!=='/') continue
    if(next==='*') {
      const end=source.indexOf('*/',i+2)
      const stop=end===-1 ? chars.length : end+2
      blank(i,stop)
      if(!css) {
        let start=i-1, end=stop
        while(/\s/.test(chars[start])) start--
        while(/\s/.test(chars[end])) end++
        if(chars[start]==='{' && chars[end]==='}') chars[start]=chars[end]=' '
      }
      i=stop-1
    } else if(!css && next==='/') {
      const end=source.indexOf('\n',i)
      const stop=end===-1 ? chars.length : end
      blank(i,stop)
      i=stop-1
    } else if(!css && /(?:^|[=(:,![?&|]|return|=>)\s*$/.test(source.slice(Math.max(0,i-32),i))) {
      const match=/^\/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n])+\/[gimsuy]*/.exec(source.slice(i))
      if(match) i+=match[0].length-1
    }
  }
  return chars.join('')
}

function repeated(lines) {
  // Longest exact consecutive repeated block, with non-overlapping occurrences.
  const seen = new Map()
  let max = 0
  lines.forEach((line, i) => {
    const indices = seen.get(line) ?? []
    for (const j of indices) {
      if (i - j <= max || lines.length - i <= max) continue
      let n = 1
      while (j + n < i && i + n < lines.length && lines[j+n] === lines[i+n]) n++
      max = Math.max(max, n)
    }
    indices.push(i)
    seen.set(line, indices)
  })
  return max
}

function measure(path) {
  const name = relative(root, path).split(sep).join('/')
  const raw = readFileSync(path, 'utf8').replace(/\r\n?/g, '\n').replace(/\n$/, '')
  const code = strip(raw, name.endsWith('.css'))
  const lines = code.split('\n').map(line => line.trim()).filter(Boolean)
  // Delimiters have a separate ratio, so they do not count as duplicate statements.
  const statements = lines.filter(line => !/^[{}()[\];,]+$/.test(line))
  const useful = lines.length
  const braces = useful - statements.length
  const duplicates = statements.length - new Set(statements).size
  const braceRatio = braces / (useful || 1)
  const duplicateRatio = duplicates / (statements.length || 1)
  const required = mandatory.has(name)
  const reason = exceptions[name]?.trim()
  const status = useful >= 200 ? 'PASS' : !required && reason ? 'EXCEPTION' : 'FAIL'
  return {
    path:name, total:raw ? raw.split('\n').length : 0, useful, braces, braceRatio, duplicateRatio,
    longestRepeatedBlock:repeated(lines), exports:(code.match(/^\s*export\b/gm) ?? []).length,
    required, status, reason:status === 'EXCEPTION' ? reason : undefined,
    review:braceRatio > .25 || duplicateRatio > .10
  }
}

const rows = [...sources(join(root,'src'))].sort().map(measure)
const percent = n => (n * 100).toFixed(1) + '%'
console.table(rows.map(row=>({
  file:row.path, lines:row.total, useful:row.useful, braces:row.braces,
  ratio:percent(row.braceRatio), duplicates:percent(row.duplicateRatio),
  repeat:row.longestRepeatedBlock, exports:row.exports, gate:row.status, review:row.review
})))
if (!process.argv.includes('--check')) {
  writeFileSync(join(root,'line-count-report.json'), JSON.stringify(rows, null, 2) + '\n')
}
const targets = process.argv.slice(2).filter(arg=>!arg.startsWith('--'))
const checked = targets.length ? rows.filter(r=>targets.includes(r.path)) : rows
if (checked.some(r=>r.status==='FAIL' || r.review) || (targets.length && targets.length!==checked.length) ||
    rows.filter(r=>r.required).length!==mandatory.size) process.exitCode = 1

