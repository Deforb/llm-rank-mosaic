import type {
  BenchmarkSource,
  CreateReportPayload,
  CreateReportResponse,
  ModelProfile,
  Report,
} from './types'

const API_BASE = (import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...init?.headers },
    ...init,
  })

  if (!response.ok) {
    const detail = await response
      .json()
      .then((body: { detail?: string; message?: string }) => body.detail || body.message)
      .catch(() => '')
    throw new Error(detail || `请求失败（HTTP ${response.status}）`)
  }

  return (await response.json()) as T
}

export async function getModels(): Promise<ModelProfile[]> {
  const response = await request<{ models: ModelProfile[] }>('/models')
  return response.models.filter(({ provider, release_date }) =>
    release_date && provider.trim() && provider.trim() !== '未知厂商',
  )
}

export async function getSources(): Promise<BenchmarkSource[]> {
  const response = await request<{ sources?: BenchmarkSource[] } | BenchmarkSource[]>('/sources')
  return Array.isArray(response) ? response : (response.sources ?? [])
}

export async function getReports(): Promise<Report[]> {
  const response = await request<{ reports?: Report[] } | Report[]>('/reports')
  return Array.isArray(response) ? response : (response.reports ?? [])
}

export async function getReport(id: string): Promise<Report> {
  return request<Report>(`/reports/${encodeURIComponent(id)}`)
}

export async function createReport(payload: CreateReportPayload): Promise<CreateReportResponse> {
  return request<CreateReportResponse>('/reports', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}
