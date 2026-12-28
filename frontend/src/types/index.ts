export type Status = 'queued' | 'running' | 'needs_clarification' | 'complete' | 'partial' | 'failed' | 'unsupported'
export interface Event { stage: string; event: string; at: string; task_id?: string; iteration?: number; code?: string }
export interface Job { id: string; status: Status; created_at: string; query: string; questions: Record<string,string>; answers: Record<string,string>; events: Event[]; errors: Issue[]; report_available: boolean; specialist_statuses?: Record<string,Status> }
export interface Job { requested_ticker?: string | null; finished_at?: string; brief?: Report['brief'] & {investment_horizon?: string}; usage?: {llm_calls:number;tool_calls:number;measured_tokens:number}; evidence_count?:number;claim_count?:number }
export interface Issue { stage: string; code: string; message: string }
export interface Period { start?: string; end: string; label?: string }
export interface Source {
  name: string; url?: string; reference?: string; retrieved_at: string; published_at?: string; related_urls?: Record<string,string>
  published_on?: string | null; listing?: string | null; issuer_id?: string | null; accession?: string | null
  form?: string | null; fiscal_year?: string | null; fiscal_quarter?: string | null; reporting_basis?: string | null
}
export interface ObjectiveResult {
  requirement: {
    owner: string; objective: string; ticker: string; cutoff: string
    frequency: 'annual' | 'quarterly' | 'daily' | 'event' | 'snapshot' | 'scenario'
    metrics: string[]; essential: boolean; minimum_periods: number; basis: string; source_types: string[]
  }
  status: 'supported' | 'partial' | 'unavailable' | 'disputed' | 'inapplicable'
  reason: string
  evidence_ids: string[]
}
export interface OriginalValue {
  original_label?: string | null; original_unit?: string | null; original_value?: string | null
}
export interface NewsEvent {
  category: string
  authority: 'disclosure' | 'article' | 'summary' | 'headline' | 'commentary' | 'speculation'
  event_date?: string | null
  excerpt?: string | null
  publisher_host: string
}
export interface EquityRange {
  method: 'DCF' | 'DDM'
  currency: string
  low: string
  fair: string
  high: string
  rates: [string,string,string]
  growth: string
  terminal_growth: string
  years: number
  starting_cash_per_share: string
  references: string[]
  evidence_ids: string[]
  assumptions: string[]
}
export interface Evidence { event?: NewsEvent | null; evidence_id: string; observation: string; source: Source; period?: Period; assumptions: string[] }
export interface Metric extends OriginalValue { metric_id: string; evidence_id: string; metric: string; value: string; unit: string; kind: string; period?: Period; assumptions: string[]; input_evidence_ids: string[]; method?: string; as_of?: string; operands?: Record<string,string>; price_basis?: string }
export interface Claim { claim_id: string; statement: string; evidence_ids: string[]; kind: string; implication?: string; uncertainty?: string; severity?: string; risk_category?: string; likelihood?: string; monitoring_indicator?: string; mitigation?: string; assumptions?: string[] }
export interface Section { specialist: string; objective: string; status: Status; references: string[] }
export interface ValuationAssessment {
  verdict: string
  explanation: string
  references: string[]
  comparisons: { current: string; benchmark: string; premium: string; implied_price?: string | null }[]
  notes: string[]
  historical_growth?: string | null
  growth_peg?: string | null
  lynch_price?: string | null
}

export interface DerivedInsight {
 id: string
 topic: string
 title: string
 text: string
 references: string[]
 priority: number
 value?: string | number | null
 unit?: string | null
 caveats: string[]
 basis: 'calculated' | 'observed'
}
export interface Publication {
 version?: 1 | 2 | 3 | 4
 thesisReferences: string[]
 thesis: string
 findings: DerivedInsight[]
 risks: DerivedInsight[]
 monitors: string[]
 conditions: string[]
 limitations: string[]
 assumptions: string[]
 coverage: { label:string; status:'supported'|'partial'|'unavailable'; reason:string; area:string }[]
 caveat: string
 sections: DerivedInsight[]
}
export type PriceMethod = 'FCFE DCF' | 'Dividend discount' | 'Residual income' | 'Justified P/B' | 'Normalized P/E'
export interface PriceCase {
  years?: {year:number; opening:string; closing:string; growth:string; roe:string|null; flow:string; factor:string; present:string}[]
  terminal_value?: string|null
  discounted_terminal?: string|null
  price: string
  rate: string | null
  growth: string | null
  terminal: string | null
  multiple: string | null
  roe: string | null
  terminal_share: string | null
  forecast: string[]
}
export interface PriceEstimate {
  method: PriceMethod
  formula: string
  starting_value: string
  starting_basis: string
  bear: PriceCase | null
  base: PriceCase
  bull: PriceCase | null
  sensitivity: {rate:string; terminal:string; price:string|null}[]
}
export interface EquityValuation {
  version: 2 | 3 | 4
  closing_ref?: string | null
  comparison?: {
    input_ref: string
    benchmark_ref: string
    median_price: string
    upper_price: string | null
  } | null
  margin_prices?: string[]
  implied?: string|null
  initial_roe?: string|null
  peer_roe?: string|null
  confidence_notes?: string[]
  cash_bridge?: {
    end:string; interim:boolean; operating:string|null; capex:string|null; borrowing:string
    diluted:string; free_cash:string; per_share:string; flags:string[]
  }[]
  published_ref?: string | null
  as_of: string
  currency: string | null
  category: string
  reason: string
  primary_method: PriceMethod | null
  check_method: PriceMethod | null
  primary: PriceEstimate | null
  check: PriceEstimate | null
  policy: {
    effective:string
    rf:string
    erp:string
    terminal:string
    ceiling:string
    growth_cap:string
    rate_shift:string
    growth_shift:string
    terminal_shift:string
    source:string
    premium_source:string
    explanation:string
  } | null
  quote_ref: string | null
  quote_reason: string | null
  references: string[]
  exclusions: string[]
  assumptions: string[]
  fair: string | null
  attractive: string | null
  expensive: string | null
  disagreement: boolean
}
export interface AnswerSignal {
  key: string
  topic: string
  label: string
  fact: string
  meaning: string
  watch: string
  direction: 'support' | 'concern' | 'context'
  references: string[]
  period?: string | null
  basis: 'comparison' | 'observation' | 'model' | 'interpretation' | 'calculation' | 'calculated_change'
}

export interface AnswerSeries {
  references: string[]
  comparison: string
  change: string
}

export interface AnswerSection {
  title: string
  text: string
  references: string[]
  series: AnswerSeries[]
}

export interface InvestmentAssessment {
  version: 1 | 2 | 3
  opening_sources?: {title: string; references: string[]}[]
  direct_references?: string[]
  sections?: AnswerSection[]
  plan: {
    mode: 'deterministic' | 'model'
    context: {
      question: string
      investment: boolean
      restricted: boolean
      profile: Partial<Record<'amount'|'goal'|'horizon'|'position'|'risk', string | null>>
    }
  }
  conclusion: string
  confidence: 'limited' | 'moderate'
  direct_answer: string
  lead: AnswerSignal | null
  supporting: AnswerSignal[]
  counterpoints: AnswerSignal[]
  context: AnswerSignal[]
  monitoring: AnswerSignal[]
  fit: {dimension:string; detail:string; references:string[]}[]
  uncertainties: string[]
}

export interface Report {
  investment_assessment?: InvestmentAssessment | null
 displayMargin?: number
 valuation_v2?: EquityValuation | null
 valuation_view?: EquityValuation | null
 publication?: Publication | null
 valuation_assessment?: ValuationAssessment | null
 equity_ranges?: EquityRange[]
 earnings_variation?: {currency: string; standard_deviation: string; references: string[]} | null
 evidence_aliases?: Record<string,string>
 generation_mode?: string
 insights?: {kind:string; references:string[]}[];
 outlook?:string; report_id: string; research_id: string; generated_at: string; summary: string; status: Status; execution_status: string;
 brief: { company: string; ticker: string; exchange?: string; currency?: string; as_of: string; objectives: string[]; investment_horizon?:string };
 executive_summary: { topic: string; text: string; references: string[] }[];
 sections: Section[]; metrics: Metric[]; claims: Claim[]; evidence: Evidence[]; chart_series: string[][];
 analysis: { scope: string; interpretation: string; uncertainty: string; references: string[] }[];
 comparisons: { references: [string,string]; percent_change?: string; difference: string }[];
 coverage?: { objectives?: ObjectiveResult[]; risk_categories?: Record<string,string>; validation: string; requested_areas?: string[]; covered_areas?: string[]; incomplete_areas?: string[]; failed_areas?: string[]; missing_metrics?: string[]; unresolved_conflicts?: number };
 conflicts: { description: string; evidence_ids: string[] }[];
 limitations: { specialist?: string; item: string; reason: string; evidence_ids: string[]; rejected_claim?: boolean }[];
 assumptions: string[];
 scenario_sensitivity?: { metric_id: string; low: string; high: string; unit: string; rate_shift_percentage_points: number }[];
 price_history?: PriceHistory | null;
}
export interface ChartPoint { day: string; close: number; open?: number | null; high?: number | null; low?: number | null; volume?: number | null; sma?: number | null; ema?: number | null; upper?: number | null; lower?: number | null; rsi?: number | null; macd?: number | null; signal?: number | null; histogram?: number | null; drawdown?: number; return_percent?:number }
export interface PriceHistory { ticker: string; currency: string; source: Source; evidence_id?: string; points: ChartPoint[] }
export interface MarketQuote { ticker: string; company?: string; price?: number; currency?: string; change_percent?: number; as_of?: string; timing: string; delay_minutes?: number; source?: Source; sparkline: number[] }
export interface MarketQuote {exchange?:string; exchange_timezone?:string; market_state?:string; sector?:string; industry?:string; market_cap?:number; multiples?:Record<string,number>}
export type MarketRegion = 'global'|'india'|'us'
export interface MarketStatement {source:Source; observations:{metric:string;value:string;unit:string;period?:Period}[]}
export interface MarketArticle { headline:string; source:Source; direct:boolean }
export interface SearchMatch { ticker:string; company?:string; exchange?:string }
export interface Job {
  listing_options?: Array<{ticker:string; company?:string|null; exchange?:string|null; currency?:string|null}>
  listing_hint?:string|null
}
export interface ValuationInputs { cash_flows:number[]; discount:number; growth:number; unit:string; basis:'fcff'|'fcfe' }
export interface ValuationGrid { value:number; rates:number[]; growth_rates:number[]; cells:(number|null)[][] }
export interface Saved { id: string; timestamp: string; ticker: string; company: string; query: string; report?: Report; reviewNote?: string; executive_summary?: string; verdict?: string }
export interface Preferences { name: string; interests: string; horizon: string; currency: string; theme: 'dark' | 'contrast' | 'light'; detail: 'full' | 'summary'; market?:MarketRegion }
