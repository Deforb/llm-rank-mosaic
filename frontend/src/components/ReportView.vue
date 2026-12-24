<script setup lang="ts">
import { computed } from 'vue'
import type { Report, ReportSource } from '../types'
import PeerComparison from './PeerComparison.vue'

const props = defineProps<{
  report: Report
  regenerating?: boolean
  canRegenerate: boolean
}>()

const emit = defineEmits<{
  regenerate: []
}>()

const summary = computed(() => props.report.summary)
const hasSummary = computed(() => Boolean(summary.value?.overview))
const consensus = computed(() => normalizeList(summary.value?.consensus))
const differences = computed(() => normalizeList(summary.value?.dissensus))
const caveats = computed(() => normalizeList(summary.value?.caveats))
const recommendations = computed(() => normalizeList(summary.value?.recommendations))
const fallback = computed(() => summary.value?.fallback ?? caveats.value.some(
  (item) => /^LLM 总结(不可用|调用异常)/.test(item),
))
const legacyFailure = computed(() => fallback.value && summary.value?.overview.startsWith('已收集'))
const overview = computed(() => {
  const text = summary.value?.overview.trim() || ''
  const end = text.indexOf('。')
  if (fallback.value || end < 1 || end > 90 || end === text.length - 1) {
    return { lead: '', detail: text }
  }
  return { lead: text.slice(0, end), detail: text.slice(end + 1).trim() }
})
const confidence = computed(() => {
  const labels: Record<string, string> = { high: '高', medium: '中', low: '低' }
  const value = summary.value?.confidence || '待评估'
  return labels[value] || value
})
const rankedSources = computed(() => props.report.sources.filter(
  (source) => source.kind !== 'video' && source.status === 'success' && source.rank != null
    && source.rank != null && source.rank > 0 && (source.total == null || source.rank <= source.total),
))
const relativePosition = computed(() => {
  const ranked = rankedSources.value
  if (ranked.length < 2 || ranked.some((source) => !source.total)) {
    return summary.value?.ranking_position
  }
  const topQuarter = ranked.filter((source) => Number(source.rank) * 4 <= Number(source.total))
  const domestic = ranked.flatMap((source) => source.chinese_rank ? [source.chinese_rank] : [])
  const scopes = [`${ranked.length} 个公开榜中，${topQuarter.length} 个排在前 25%`]
  if (domestic.length === ranked.length) {
    const best = Math.min(...domestic)
    const last = Math.max(...domestic)
    scopes.push(`已识别国产参评项中排第 ${best === last ? best : `${best} 至 ${last}`} 名`)
  }
  return scopes.join('，')
})

function normalizeList(value: string | string[] | null | undefined): string[] {
  if (!value) return []
  if (Array.isArray(value)) return value.filter(Boolean)
  return value
    .split(/\n+/)
    .map((item) => item.trim())
    .filter(Boolean)
}

function formatDate(value: string | null | undefined): string {
  if (!value) return '刚刚生成'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return new Intl.DateTimeFormat('zh-CN', {
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date)
}

function sourceNotes(source: ReportSource): string {
  const notes = normalizeList(source.notes)
  const observations = normalizeList(source.observations)
  return [...new Set([...notes, ...observations])].join(' · ')
}

function rankLabel(rank: number | null | undefined, total: number | null | undefined): string {
  if (rank === null || rank === undefined) return '—'
  if (rank < 1 || (total != null && rank > total)) return '待核实'
  return total ? `#${rank} / ${total}` : `#${rank}`
}

function chineseRankLabel(
  rank: number | null | undefined,
  total: number | null | undefined,
): string {
  if (rank !== null && rank !== undefined) {
    return total ? `#${rank} / ${total}` : `#${rank}`
  }
  return '—'
}
</script>

<template>
  <section class="report-view">
    <header class="report-heading">
      <div>
        <div class="eyebrow-row">
          <span class="eyebrow">性能报告 / PERFORMANCE REPORT</span>
          <span v-if="report.mode === 'demo'" class="mode-badge is-demo">
            <span></span> 演示模式
          </span>
        </div>
        <h1>{{ report.model.name }} <i>到底什么水平？</i></h1>
        <p class="report-subtitle">
          <span>{{ report.model.provider }}</span>
          <b>·</b>
          <span>{{ report.model.country }}</span>
          <b>·</b>
          <span>{{ formatDate(report.completed_at || report.created_at) }} 生成</span>
        </p>
      </div>
      <button
        type="button"
        class="ghost-button"
        :disabled="regenerating || !canRegenerate"
        :title="canRegenerate ? undefined : '该模型当前不可选，历史报告仍可查看'"
        @click="emit('regenerate')"
      >
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <path d="M15.5 6.5V3.75h-2.75M4.5 13.5v2.75h2.75M15.2 4.8A6.5 6.5 0 0 0 4.9 6.7M4.8 15.2A6.5 6.5 0 0 0 15.1 13.3" />
        </svg>
        {{ !canRegenerate ? '模型暂不可用' : regenerating ? '正在重新生成…' : '重新生成' }}
      </button>
    </header>

    <template v-if="hasSummary">
      <article class="insight-hero">
        <header>
          <span>01 / {{ fallback ? 'LLM 总结未生成' : '编程能力总结' }}</span>
          <span v-if="!fallback">可信度 {{ confidence }}</span>
        </header>
        <template v-if="legacyFailure">
          <h2>这份历史报告缺少性能分析</h2>
          <p>上次调用未成功，旧版排名口径也可能有误。点击「重新生成」可重新评测这个版本。</p>
        </template>
        <template v-else>
          <h2 v-if="overview.lead">{{ overview.lead }}</h2>
          <p>{{ overview.detail }}</p>
          <div v-if="!fallback && relativePosition" class="relative-position">
            <strong>相对位置</strong>{{ relativePosition }}
          </div>
        </template>
        <small v-if="fallback">{{ caveats[0] }}</small>
        <small v-else-if="summary?.generated_by">分析模型 · {{ summary.generated_by }}</small>
      </article>

      <PeerComparison :key="report.id" :sources="rankedSources" :target="report.model.name" />

      <div v-if="consensus.length || differences.length" class="analysis-grid">
        <article v-if="consensus.length" class="analysis-card is-positive">
          <header>
            <span class="icon-disc">
              <svg viewBox="0 0 20 20" aria-hidden="true">
                <path d="m4 10.5 4 4 8-9" />
              </svg>
            </span>
            <div>
              <span>CONSENSUS</span>
              <h2>多项评测共同支持的表现</h2>
            </div>
          </header>
          <ul>
            <li v-for="item in consensus" :key="item">{{ item }}</li>
          </ul>
        </article>

        <article v-if="differences.length" class="analysis-card is-neutral">
          <header>
            <span class="icon-disc">
              <svg viewBox="0 0 20 20" aria-hidden="true">
                <path d="M5 5h4.5v4.5H5zM10.5 10.5H15V15h-4.5zM14 4l2 2-2 2M6 17l-2-2 2-2" />
              </svg>
            </span>
            <div>
              <span>DISSENSUS</span>
              <h2>哪些任务表现有差异？</h2>
            </div>
          </header>
          <ul>
            <li v-for="item in differences" :key="item">{{ item }}</li>
          </ul>
        </article>
      </div>

      <article class="evidence-section">
        <header class="section-heading">
          <div>
            <span class="section-number">02 / 原始证据</span>
            <h2>各榜单表现明细</h2>
          </div>
          <p v-if="!legacyFailure">{{ rankedSources.length }} 个公开榜有排名 · 分母为参评项数，同一模型可能有多种配置</p>
        </header>
        <details v-if="report.warnings?.length" class="warning-banner">
          <summary>查看数据缺失与采集说明（{{ report.warnings.length }}）</summary>
          <p v-for="warning in report.warnings" :key="warning">{{ warning }}</p>
        </details>

        <div class="source-table-wrap">
          <table class="source-table">
            <thead>
              <tr>
                <th>数据来源</th>
                <th>获取方式</th>
                <th>总排名</th>
                <th>国模排名</th>
                <th>观察 / 备注</th>
                <th><span class="sr-only">证据</span></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="source in report.sources" :key="source.source_id" :class="`status-${source.status}`">
                <td data-label="数据来源">
                  <div class="source-name">
                    <span class="status-dot"></span>
                    <div>
                      <strong>{{ source.name }}</strong>
                      <small>{{ source.category }}</small>
                    </div>
                  </div>
                </td>
                <td data-label="获取方式">
                  <span class="method-chip" :class="`method-${source.kind}`">{{ source.method || source.kind }}</span>
                </td>
                <td data-label="总排名">
                  <strong class="rank-value">{{ rankLabel(source.rank, source.total) }}</strong>
                  <small v-if="source.score !== null && source.score !== undefined" class="score-note">评分 {{ source.score }}</small>
                </td>
                <td data-label="国模排名">
                  <span
                    v-if="source.chinese_rank || source.chinese_total"
                    class="cn-rank"
                    :class="{ 'is-outside': !source.chinese_rank }"
                    :title="
                      source.chinese_rank
                        ? '该模型在已识别国产参评项中的排名'
                        : '该模型不计入国产模型排名'
                    "
                  >
                    {{ chineseRankLabel(source.chinese_rank, source.chinese_total) }}
                  </span>
                  <span v-else class="muted">—</span>
                </td>
                <td data-label="观察 / 备注" class="notes-cell">
                  <span v-if="source.status === 'failed'" class="error-copy">{{ source.error || '未能获取该来源数据' }}</span>
                  <span v-else>{{ sourceNotes(source) || source.excerpt || '—' }}</span>
                </td>
                <td class="evidence-cell">
                  <a
                    v-if="source.evidence_url"
                    :href="source.evidence_url"
                    target="_blank"
                    rel="noreferrer"
                    class="evidence-link"
                    :aria-label="`查看 ${source.name} 原始来源`"
                  >
                    <svg viewBox="0 0 20 20" aria-hidden="true">
                      <path d="M7 5h8v8M15 5l-9 9M11 15H5V9" />
                    </svg>
                  </a>
                  <span v-else class="muted">—</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </article>

      <div class="bottom-grid">
        <article v-if="recommendations.length" class="takeaway-card">
          <span class="section-number">03 / 使用建议</span>
          <h2>该怎么用这条结论</h2>
          <ol>
            <li v-for="(item, index) in recommendations" :key="item">
              <span>{{ String(index + 1).padStart(2, '0') }}</span>
              <p>{{ item }}</p>
            </li>
          </ol>
        </article>

        <aside v-if="caveats.length || summary?.source_ids?.length" class="caveat-card">
          <span class="section-number">04 / 边界说明</span>
          <h2>别忽略这些前提</h2>
          <ul>
            <li v-for="item in caveats" :key="item">
              <span></span>
              <p>{{ item }}</p>
            </li>
          </ul>
          <div v-if="summary?.source_ids?.length" class="cited-sources">
            <span>本结论引用</span>
            <code v-for="sourceId in summary.source_ids" :key="sourceId">{{ sourceId }}</code>
          </div>
        </aside>
      </div>
    </template>

    <template v-else>
      <article class="report-no-summary">
        <span class="section-number">原始数据已就绪</span>
        <h2>尚未开启 LLM 总结</h2>
        <p>下表保留了本次抓取得到的排名与原始备注。开启 LLM 后可以生成综合结论与使用建议。</p>
      </article>
      <PeerComparison :key="report.id" :sources="rankedSources" :target="report.model.name" />
      <details v-if="report.warnings?.length" class="warning-banner">
        <summary>查看数据缺失与采集说明（{{ report.warnings.length }}）</summary>
        <p v-for="warning in report.warnings" :key="warning">{{ warning }}</p>
      </details>
      <article class="evidence-section">
        <div class="source-table-wrap">
          <table class="source-table">
            <thead>
              <tr>
                <th>数据来源</th>
                <th>获取方式</th>
                <th>总排名</th>
                <th>国模排名</th>
                <th>观察 / 备注</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="source in report.sources" :key="source.source_id" :class="`status-${source.status}`">
                <td data-label="数据来源">
                  <a v-if="source.evidence_url" :href="source.evidence_url" target="_blank" rel="noreferrer">{{ source.name }} ↗</a>
                  <strong v-else>{{ source.name }}</strong><small>{{ source.category }}</small></td>
                <td data-label="获取方式"><span class="method-chip">{{ source.method || source.kind }}</span></td>
                <td data-label="总排名">{{ rankLabel(source.rank, source.total) }}</td>
                <td data-label="国模排名">
                  {{
                    source.chinese_rank || source.chinese_total
                      ? chineseRankLabel(source.chinese_rank, source.chinese_total)
                      : '—'
                  }}
                </td>
                <td data-label="观察 / 备注">{{ sourceNotes(source) || source.error || '—' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </article>
    </template>
  </section>
</template>
