<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { createReport, getModels, getReport, getReports, getSources } from './api'
import ModelPicker from './components/ModelPicker.vue'
import ReportProgress from './components/ReportProgress.vue'
import ReportView from './components/ReportView.vue'
import type { BenchmarkSource, ModelProfile, Report } from './types'

const models = ref<ModelProfile[]>([])
const sources = ref<BenchmarkSource[]>([])
const reports = ref<Report[]>([])
const selectedModelId = ref('')
const activeReport = ref<Report | null>(null)
const llmEnabled = ref(true)
const loading = ref(true)
const loadError = ref('')
const submitting = ref(false)
const submitError = ref('')
const historyOpen = ref(false)
const historyCloseButton = ref<HTMLButtonElement | null>(null)
const historyTrigger = ref<HTMLButtonElement | null>(null)
let pollTimer: number | undefined
let catalogTimer: number | undefined
let mounted = false

function scheduleCatalogRefresh(): void {
  if (!mounted) return
  window.clearTimeout(catalogTimer)
  catalogTimer = window.setTimeout(async () => {
    try {
      models.value = await getModels()
      if (!selectedModel.value) selectedModelId.value = models.value[0]?.id ?? ''
    } catch {
      // 网络中断时保留当前选择，下一轮继续刷新。
    } finally {
      scheduleCatalogRefresh()
    }
  }, models.value.length ? 300_000 : 5000)
}

const selectedModel = computed(() => models.value.find((model) => model.id === selectedModelId.value))
const isGenerating = computed(
  () => Boolean(activeReport.value && ['queued', 'running'].includes(activeReport.value.status)),
)
const canGenerate = computed(
  () => Boolean(selectedModel.value) && !submitting.value && !isGenerating.value,
)
const historyReports = computed(() => reports.value.slice(0, 8))
const showcasedSources = computed(() => sources.value)
const activeModelMeta = computed(() => {
  if (!selectedModel.value) return '先选择一款模型'
  return selectedModel.value.is_chinese ? '国模视角已启用' : '海外模型视角'
})

async function loadInitialData(): Promise<void> {
  loading.value = true
  loadError.value = ''
  try {
    const [modelResult, sourceResult, reportResult] = await Promise.allSettled([
      getModels(),
      getSources(),
      getReports(),
    ])
    if (modelResult.status === 'fulfilled') {
      models.value = modelResult.value
      scheduleCatalogRefresh()
      if (models.value.length && !selectedModelId.value) {
        selectedModelId.value = models.value[0]?.id ?? ''
      }
    } else {
      throw modelResult.reason
    }
    if (sourceResult.status === 'fulfilled') sources.value = sourceResult.value
    if (reportResult.status === 'fulfilled') reports.value = reportResult.value
    const reportId = new URLSearchParams(window.location.search).get('report')
    if (reportId && /^[a-f0-9]{32}$/.test(reportId)) {
      const report = reports.value.find((item) => item.id === reportId) ?? await getReport(reportId)
      if (models.value.some(model => model.id === report.model.id)) {
        selectedModelId.value = report.model.id
      }
      llmEnabled.value = Boolean(report.summary)
      await openReport(report)
    }
  } catch (error) {
    loadError.value = error instanceof Error ? error.message : '无法连接后端服务'
  } finally {
    loading.value = false
  }
}

function clearPoll(): void {
  if (pollTimer !== undefined) {
    window.clearTimeout(pollTimer)
    pollTimer = undefined
  }
}

async function pollReport(id: string): Promise<void> {
  clearPoll()
  try {
    const report = await getReport(id)
    activeReport.value = report
    if (['queued', 'running'].includes(report.status)) {
      pollTimer = window.setTimeout(() => void pollReport(id), 1100)
      return
    }
    reports.value = [report, ...reports.value.filter((item) => item.id !== report.id)]
  } catch (error) {
    submitError.value = error instanceof Error ? error.message : '获取报告进度失败'
  }
}

async function startReport(
  modelId: string,
  model: ModelProfile,
  useLlm: boolean,
): Promise<void> {
  clearPoll()
  submitError.value = ''
  submitting.value = true
  try {
    const result = await createReport({
      model_id: modelId,
      llm_enabled: useLlm,
    })
    const placeholder: Report = {
      id: result.id,
      model,
      status: result.status || 'queued',
      progress: 2,
      stage: '任务已创建，正在准备抓取…',
      mode: 'real',
      created_at: new Date().toISOString(),
      sources: [],
    }
    activeReport.value = placeholder
    await pollReport(result.id)
  } catch (error) {
    submitError.value = error instanceof Error ? error.message : '创建报告失败，请稍后重试'
  } finally {
    submitting.value = false
  }
}

async function submitReport(): Promise<void> {
  if (!selectedModel.value) {
    submitError.value = '请先选择一个模型'
    return
  }
  await startReport(
    selectedModel.value.id,
    selectedModel.value,
    llmEnabled.value,
  )
}

async function openReport(report: Report): Promise<void> {
  clearPoll()
  submitError.value = ''
  activeReport.value = report
  historyOpen.value = false
  if (['queued', 'running'].includes(report.status)) {
    await pollReport(report.id)
  }
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

function showHome(): void {
  activeReport.value = null
  submitError.value = ''
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

async function regenerate(report: Report): Promise<void> {
  if (submitting.value || isGenerating.value) return
  if (!models.value.some(model => model.id === report.model.id)) return
  selectedModelId.value = report.model.id
  llmEnabled.value = Boolean(report.summary)
  await startReport(
    report.model.id,
    report.model,
    llmEnabled.value,
  )
}

async function openHistory(): Promise<void> {
  historyOpen.value = true
  await nextTick()
  historyCloseButton.value?.focus()
}

function closeHistory(restoreFocus = true): void {
  historyOpen.value = false
  if (restoreFocus) {
    void nextTick(() => historyTrigger.value?.focus())
  }
}

function handleGlobalKeydown(event: KeyboardEvent): void {
  if (event.key !== 'Escape' || !historyOpen.value) return
  closeHistory()
}

function scrollToControls(): void {
  document.querySelector<HTMLElement>('.control-panel')?.scrollIntoView({ behavior: 'smooth' })
}

function modelInitials(name: string): string {
  return name.replace(/[^A-Za-z0-9\u4e00-\u9fff]/g, '').slice(0, 2).toUpperCase() || 'AI'
}

watch(historyOpen, (isOpen) => {
  document.body.style.overflow = isOpen ? 'hidden' : ''
})

watch(() => activeReport.value?.id, (id) => {
  const url = new URL(window.location.href)
  if (id) url.searchParams.set('report', id)
  else url.searchParams.delete('report')
  window.history.replaceState(null, '', url)
})

onMounted(() => {
  mounted = true
  void loadInitialData()
  document.addEventListener('keydown', handleGlobalKeydown)
})
onBeforeUnmount(() => {
  mounted = false
  window.clearTimeout(catalogTimer)
  clearPoll()
  document.removeEventListener('keydown', handleGlobalKeydown)
  document.body.style.overflow = ''
})
</script>

<template>
  <div class="app-shell">
    <div class="ambient ambient-one"></div>
    <div class="ambient ambient-two"></div>

    <header class="site-header">
      <a href="#" class="brand" aria-label="RankMosaic 首页" @click.prevent="showHome">
        <span class="brand-mark">
          <span></span>
        </span>
        <span class="brand-name">Rank<span>Mosaic</span></span>
        <sup>BETA</sup>
      </a>

      <nav class="top-nav" aria-label="主导航">
        <a href="#workspace" class="is-active" aria-current="page">性能报告</a>
        <a href="#source-coverage">覆盖榜单</a>
      </nav>

      <div class="header-actions">
        <button ref="historyTrigger" type="button" class="history-trigger" @click="openHistory">
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M4 5h12M4 10h12M4 15h8" />
          </svg>
          <span>历史报告</span>
          <b>{{ reports.length }}</b>
        </button>
      </div>
    </header>

    <div v-if="historyOpen" class="history-drawer-backdrop" @click="closeHistory()">
      <aside
        class="history-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="history-drawer-title"
        @click.stop
      >
        <header>
          <div>
            <span class="eyebrow">ARCHIVE</span>
            <h2 id="history-drawer-title">历史性能报告</h2>
          </div>
          <button
            ref="historyCloseButton"
            type="button"
            aria-label="关闭历史报告"
            @click="closeHistory()"
          >
            <svg viewBox="0 0 20 20" aria-hidden="true">
              <path d="m5 5 10 10M15 5 5 15" />
            </svg>
          </button>
        </header>
        <div v-if="historyReports.length" class="history-list">
          <button
            v-for="report in historyReports"
            :key="report.id"
            type="button"
            class="history-item"
            :class="{ active: activeReport?.id === report.id }"
            @click="openReport(report)"
          >
            <span class="history-monogram">{{ modelInitials(report.model.name) }}</span>
            <span class="history-copy">
              <strong>{{ report.model.name }}</strong>
              <small>{{ new Date(report.created_at).toLocaleString('zh-CN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) }}</small>
            </span>
            <span class="status-badge" :class="`is-${report.status}`">
              {{ report.status === 'completed' ? '已完成' : report.status === 'failed' ? '失败' : '生成中' }}
            </span>
          </button>
        </div>
        <div v-else class="drawer-empty">
          <span>◌</span>
          <strong>还没有历史报告</strong>
          <p>生成第一份模型报告后，它会保存在这里。</p>
        </div>
      </aside>
    </div>

    <main id="workspace" class="workspace">
      <aside class="control-panel">
        <div class="panel-intro">
          <span class="eyebrow">MODEL INTELLIGENCE</span>
          <h2>拆开榜单，<br /><em>读懂模型。</em></h2>
          <p>聚合公开评测与社区实测，给出一份带原始证据的性能画像。</p>
        </div>

        <div class="form-step">
          <div class="step-heading">
            <span>01</span>
            <label>选择模型</label>
            <small>{{ activeModelMeta }}</small>
          </div>
          <div v-if="loading" class="skeleton-input"></div>
          <p v-else-if="!models.length && !loadError" role="status">暂无榜单模型，等待同步结果…</p>
          <ModelPicker
            v-else
            v-model="selectedModelId"
            :models="models"
            :disabled="isGenerating"
          />
          <div v-if="selectedModel" class="model-tags">
            <span v-for="tag in selectedModel.tags" :key="tag">{{ tag }}</span>
            <span v-if="selectedModel.is_chinese" class="is-cn">国产模型</span>
          </div>
        </div>

        <div class="form-step llm-step">
          <div class="step-heading">
            <span>02</span>
            <label>结论生成</label>
          </div>
          <div class="toggle-row">
            <div>
              <strong>使用 LLM 分析</strong>
              <p>结合榜单和社区实测，总结强项、短板和适用场景。</p>
            </div>
            <button
              type="button"
              class="switch"
              :class="{ active: llmEnabled }"
              role="switch"
              :aria-checked="llmEnabled"
              :disabled="isGenerating"
              @click="llmEnabled = !llmEnabled"
            >
              <span></span>
            </button>
          </div>
        </div>

          <div v-if="submitError" class="submit-error" role="alert">
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M10 6v5M10 14v.1" />
            <circle cx="10" cy="10" r="7.25" />
          </svg>
          {{ submitError }}
        </div>

        <button type="button" class="generate-button" :disabled="!canGenerate" @click="submitReport">
          <span v-if="submitting || isGenerating" class="button-spinner"></span>
          <svg v-else viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 3v18M3 12h18M5.6 5.6l12.8 12.8M18.4 5.6 5.6 18.4" />
          </svg>
          <span>{{ submitting || isGenerating ? '正在生成报告' : '生成性能报告' }}</span>
        </button>
        <p class="privacy-note">
          报告及证据链接保存在本地 SQLite。
        </p>
      </aside>

      <section class="content-stage">
        <div v-if="loadError" class="error-state" role="alert">
          <div class="error-illustration">
            <span>!</span>
          </div>
          <span class="eyebrow">CONNECTION REQUIRED</span>
          <h1>暂时无法读取模型目录</h1>
          <p>{{ loadError }}。请确认 FastAPI 后端已运行在 <code>http://127.0.0.1:8000</code>。</p>
          <button type="button" @click="loadInitialData">重新连接</button>
        </div>

        <div v-else-if="loading" class="initial-loading" role="status" aria-live="polite">
          <div class="loader-mark"><span></span></div>
          <strong>正在载入模型与数据源…</strong>
          <p>检查榜单目录和本地报告历史</p>
        </div>

        <ReportProgress v-else-if="activeReport && isGenerating" :report="activeReport" />

        <div v-else-if="activeReport?.status === 'failed'" class="error-state" role="alert">
          <div class="error-illustration"><span>!</span></div>
          <span class="eyebrow">REPORT FAILED</span>
          <h1>{{ activeReport.model.name }} 报告生成失败</h1>
          <p>{{ activeReport.error || '抓取过程中断，请检查数据源网络或稍后重试。' }}</p>
          <button type="button" @click="showHome">调整配置后重试</button>
        </div>

        <ReportView
          v-else-if="activeReport?.status === 'completed'"
          :report="activeReport"
          :can-regenerate="models.some(model => model.id === activeReport?.model.id)"
          :regenerating="submitting"
          @regenerate="regenerate(activeReport)"
        />

        <div v-else class="welcome-state">
          <div class="welcome-copy">
            <span class="eyebrow">BENCHMARK INTELLIGENCE, UNPACKED.</span>
            <h1>不只看一个分数，<br />看清模型<span>真实成色。</span></h1>
            <p>
              汇总 FrontierCode、Terminal-Bench、LiveBench、Arena 等公开榜单，
              自动匹配定时收集的社区评测结论，让每条结论有迹可循。
            </p>
            <div class="welcome-actions">
              <a href="#control-anchor" @click.prevent="scrollToControls">
                开始生成报告
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M4 10h11M11 6l4 4-4 4" />
                </svg>
              </a>
              <span><i></i> {{ sources.length }} 个数据源</span>
            </div>
          </div>

          <div class="signal-visual" aria-hidden="true">
            <div class="signal-topline">
              <span>MODEL SIGNAL / 01</span>
              <span>2026</span>
            </div>
            <div class="signal-ring ring-a"></div>
            <div class="signal-ring ring-b"></div>
            <div class="signal-ring ring-c"></div>
            <div class="signal-axis axis-x"></div>
            <div class="signal-axis axis-y"></div>
            <div class="signal-core">
              <span>LIVE</span>
              <strong>{{ sources.length }}</strong>
              <small>SOURCES</small>
            </div>
            <span class="signal-node node-a"></span>
            <span class="signal-node node-b"></span>
            <span class="signal-node node-c"></span>
            <span class="signal-node node-d"></span>
            <div class="signal-label label-a"><b>CODING</b><small>87.4</small></div>
            <div class="signal-label label-b"><b>AGENTIC</b><small>TOP 12</small></div>
            <div class="signal-label label-c"><b>VALUE</b><small>+24%</small></div>
          </div>

          <div id="control-anchor" class="workflow-preview">
            <article>
              <span>01 / COLLECT</span>
              <div class="preview-icon">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M4 7.5h16v11H4zM7 4.5h10M8 12h8M8 15.5h5" />
                </svg>
              </div>
              <h3>多源采集</h3>
              <p>网页、JSON API 与评测文章统一进入证据池，保留命中方式和失败原因。</p>
            </article>
            <article>
              <span>02 / VERIFY</span>
              <div class="preview-icon">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M12 3.5 19 6v5.5c0 4.5-2.7 7.5-7 9-4.3-1.5-7-4.5-7-9V6l7-2.5Z" />
                  <path d="m8.5 12 2.3 2.3 4.7-5" />
                </svg>
              </div>
              <h3>交叉核验</h3>
              <p>对齐模型别名、版本与口径，识别“全模型排名”和“国模排名”。</p>
            </article>
            <article>
              <span>03 / SYNTHESIZE</span>
              <div class="preview-icon">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.8 2.8M15.6 15.6l2.8 2.8M18.4 5.6l-2.8 2.8M8.4 15.6l-2.8 2.8" />
                  <circle cx="12" cy="12" r="3.2" />
                </svg>
              </div>
              <h3>结论归纳</h3>
              <p>由 LLM 在证据范围内总结共识、分歧、适用场景和可信度。</p>
            </article>
          </div>
        </div>
      </section>
    </main>

    <section id="source-coverage" class="source-coverage">
      <div class="coverage-heading">
        <div>
          <span class="eyebrow">EVIDENCE NETWORK</span>
          <h2>公开榜单与社区评测，<br />放进同一张坐标系。</h2>
        </div>
        <p>生成报告时实时获取榜单，并匹配后台定时收集的圣徒城 GitHub 归档结论。</p>
      </div>
      <div class="source-marquee">
        <div class="source-marquee-track">
          <span
            v-for="(source, index) in [...showcasedSources, ...showcasedSources]"
            :key="`${source.id}-${index}`"
            class="source-pill"
          >
            <i></i>
            <strong>{{ source.name }}</strong>
            <small>{{ source.kind === 'video' ? '视频' : source.kind === 'api' ? 'API' : '网页' }}</small>
          </span>
        </div>
      </div>
    </section>

    <footer class="site-footer">
      <div class="brand">
        <span class="brand-mark"><span></span></span>
        <span class="brand-name">Rank<span>Mosaic</span></span>
      </div>
      <p>所有排名均指向原始证据。模型能力会随版本、推理强度与评测口径变化，请结合使用场景判断。</p>
      <span>Vue 3 · FastAPI · SQLite</span>
    </footer>
  </div>
</template>
