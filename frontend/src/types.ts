export interface ModelProfile {
  id: string
  name: string
  provider: string
  country: string
  is_chinese: boolean
  tags: string[]
  aliases?: string[]
  release_date?: string | null
  release_source?: string | null
}

export interface BenchmarkSource {
  id: string
  name: string
  category: string
  kind: 'web' | 'api' | 'video' | string
  description?: string
  url?: string
  enabled?: boolean
}

export type PeerRelation = 'ahead' | 'behind' | 'close' | 'split' | 'single'

export interface PeerRank {
  model: string
  rank: number
  relation: PeerRelation
}

export interface ReportSource {
  source_id: string
  name: string
  category: string
  kind: string
  status: 'pending' | 'success' | 'partial' | 'failed' | 'skipped' | string
  method?: string | null
  rank?: number | null
  total?: number | null
  chinese_rank?: number | null
  chinese_total?: number | null
  score?: number | null
  evidence_url?: string | null
  excerpt?: string | null
  error?: string | null
  notes?: string | string[] | null
  observations?: string | string[] | null
  peers?: PeerRank[] | null
}

export interface ReportSummary {
  fallback?: boolean | null
  generated_by?: string | null
  overview: string
  consensus: string | string[]
  dissensus: string | string[]
  ranking_position: string
  confidence: string
  caveats: string | string[]
  recommendations: string | string[]
  source_ids: string[]
}

export interface Report {
  id: string
  model: ModelProfile
  status: 'queued' | 'running' | 'completed' | 'failed' | string
  progress: number
  stage?: string | null
  mode: 'real' | 'demo' | string
  created_at: string
  completed_at?: string | null
  summary?: ReportSummary | null
  sources: ReportSource[]
  warnings?: string[]
  error?: string | null
}

export interface CreateReportPayload {
  model_id: string
  llm_enabled: boolean
}

export interface CreateReportResponse {
  id: string
  status: string
}
