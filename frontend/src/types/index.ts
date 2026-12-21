export type Status = 'queued' | 'running' | 'needs_clarification' | 'complete' | 'partial' | 'failed' | 'unsupported'
export interface Event { stage: string; event: string; at: string; task_id?: string; iteration?: number; code?: string }
export interface Job { id: string; status: Status; created_at: string; query: string; questions: Record<string,string>; answers: Record<string,string>; events: Event[]; errors: Issue[]; report_available: boolean; specialist_statuses?: Record<string,Status> }
export interface Job { finished_at?: string; brief?: Report['brief'] & {investment_horizon?: string}; usage?: {llm_calls:number;tool_calls:number;measured_tokens:number}; evidence_count?:number;claim_count?:number }
export interface Issue { stage: string; code: string; message: string }
export interface Period { start?: string; end: string; label?: string }
export interface Source { name: string; url?: string; reference?: string; retrieved_at: string; published_at?: string; related_urls?: Record<string,string> }
export interface Evidence { evidence_id: string; observation: string; source: Source; period?: Period; assumptions: string[] }
export interface Metric { metric_id: string; evidence_id: string; metric: string; value: string; unit: string; kind: string; period?: Period; assumptions: string[]; input_evidence_ids: string[]; method?: string; as_of?: string; operands?: Record<string,string>; price_basis?: string }
export interface Claim { claim_id: string; statement: string; evidence_ids: string[]; kind: string; implication?: string; uncertainty?: string; severity?: string; risk_category?: string }
export interface Section { specialist: string; objective: string; status: Status; references: string[] }
export interface Report {
 report_id: string; research_id: string; generated_at: string; summary: string; status: Status; execution_status: string;
 brief: { company: string; ticker: string; exchange?: string; currency?: string; as_of: string; objectives: string[]; investment_horizon?:string };
 executive_summary: { topic: string; text: string; references: string[] }[];
 sections: Section[]; metrics: Metric[]; claims: Claim[]; evidence: Evidence[]; chart_series: string[][];
 analysis: { scope: string; interpretation: string; uncertainty: string; references: string[] }[];
 comparisons: { references: [string,string]; percent_change?: string; difference: string }[];
 coverage?: { risk_categories?: Record<string,string>; validation: string; requested_areas?: string[]; covered_areas?: string[] };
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
export interface ValuationInputs { cash_flows:number[]; discount:number; growth:number; unit:string; basis:'fcff'|'fcfe' }
export interface ValuationGrid { value:number; rates:number[]; growth_rates:number[]; cells:(number|null)[][] }
export interface Saved { id: string; timestamp: string; ticker: string; company: string; query: string; report?: Report; executive_summary?: string; verdict?: string }
export interface Preferences { name: string; interests: string; horizon: string; currency: string; theme: 'dark' | 'contrast' | 'light'; detail: 'full' | 'summary'; market?:MarketRegion }
