<script setup lang="ts">
import { computed } from 'vue'
import type { Report } from '../types'

const props = defineProps<{
  report: Report
}>()

const progress = computed(() => Math.min(100, Math.max(0, props.report.progress ?? 0)))
const stage = computed(() => props.report.stage || '正在汇总榜单与社区评测…')
</script>

<template>
  <section class="progress-view" role="status" aria-live="polite" :aria-label="`${report.model.name} 报告生成进度 ${progress}%`">
    <div class="progress-orbit" aria-hidden="true">
      <span class="orbit orbit-one"></span>
      <span class="orbit orbit-two"></span>
      <div class="orbit-core">
        <strong>{{ progress }}</strong>
        <small>%</small>
      </div>
    </div>
    <span class="eyebrow">生成中 / BUILDING REPORT</span>
    <h1>正在拆解 {{ report.model.name }}</h1>
    <p class="progress-stage">{{ stage }}</p>
    <div class="progress-track" role="progressbar" :aria-valuenow="progress" aria-valuemin="0" aria-valuemax="100">
      <span :style="{ width: `${progress}%` }"></span>
    </div>
    <div class="progress-steps">
      <div :class="{ active: progress >= 5, done: progress > 25 }">
        <i>01</i><span>匹配模型与来源</span>
      </div>
      <div :class="{ active: progress >= 25, done: progress > 68 }">
        <i>02</i><span>抓取榜单与匹配社区评测</span>
      </div>
      <div :class="{ active: progress >= 68, done: progress >= 100 }">
        <i>03</i><span>生成综合结论</span>
      </div>
    </div>
    <div v-if="report.sources?.length" class="progress-sources">
      <span
        v-for="source in report.sources"
        :key="source.source_id"
        :class="`is-${source.status}`"
      >
        <i></i>{{ source.name }}
      </span>
    </div>
    <p class="progress-hint">
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <circle cx="10" cy="10" r="7" />
        <path d="M10 9v4M10 6.5v.1" />
      </svg>
      正在实时获取公开榜单，并匹配后台定时收集的文章结论。
    </p>
  </section>
</template>
