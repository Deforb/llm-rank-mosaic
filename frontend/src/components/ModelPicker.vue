<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import type { ModelProfile } from '../types'

const props = defineProps<{
  models: ModelProfile[]
  modelValue: string
  disabled?: boolean
}>()

const emit = defineEmits<{
  'update:modelValue': [value: string]
}>()

const root = ref<HTMLElement | null>(null)
const trigger = ref<HTMLButtonElement | null>(null)
const query = ref('')
const open = ref(false)

function isNew(released?: string | null): boolean {
  if (!released || released.length !== 10) return false
  const today = new Date()
  const midnight = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate())
  const age = (midnight - Date.parse(released)) / 86_400_000
  return age >= 0 && age < 7
}

const selectedModel = computed(() => props.models.find((model) => model.id === props.modelValue))
const filteredModels = computed(() => {
  const keyword = query.value.trim().toLowerCase()
  if (!keyword) return props.models
  return props.models.filter((model) => {
    const haystack = [
      model.name,
      model.provider,
      model.country,
      ...model.tags,
      ...(model.aliases ?? []),
    ]
      .join(' ')
      .toLowerCase()
    return haystack.includes(keyword)
  })
})

function choose(model: ModelProfile): void {
  emit('update:modelValue', model.id)
  query.value = ''
  open.value = false
}

function handleDocumentClick(event: MouseEvent): void {
  if (!root.value?.contains(event.target as Node)) {
    open.value = false
    query.value = ''
  }
}

function closeAndFocus(): void {
  open.value = false
  query.value = ''
  trigger.value?.focus()
}

function handleKeydown(event: KeyboardEvent): void {
  if (event.key === 'Escape' && open.value) {
    event.preventDefault()
    closeAndFocus()
  }
}

watch(
  () => props.modelValue,
  () => {
    if (!open.value) query.value = ''
  },
)

onMounted(() => document.addEventListener('click', handleDocumentClick))
onBeforeUnmount(() => document.removeEventListener('click', handleDocumentClick))
</script>

<template>
  <div ref="root" class="model-picker" :class="{ 'is-open': open }">
    <button
      ref="trigger"
      type="button"
      class="picker-trigger"
      :disabled="disabled"
      :aria-expanded="open"
      aria-haspopup="listbox"
      @click="open = !open"
    >
      <span v-if="selectedModel" class="picker-selection">
        <span class="model-monogram">{{ selectedModel.name.slice(0, 2) }}</span>
        <span class="picker-copy">
          <strong>{{ selectedModel.name }}</strong>
          <small :title="selectedModel.release_source ?? undefined">
            {{ selectedModel.provider }} · {{ selectedModel.country }} · {{ selectedModel.release_date }}
          </small>
        </span>
      </span>
      <span v-else class="picker-placeholder">搜索并选择模型</span>
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <path d="m5.5 7.5 4.5 4.5 4.5-4.5" />
      </svg>
    </button>

    <div v-if="open" class="picker-popover">
      <label class="picker-search">
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <circle cx="8.5" cy="8.5" r="5.25" />
          <path d="m12.5 12.5 4 4" />
        </svg>
        <input
          v-model="query"
          type="search"
          placeholder="搜索模型、厂商或标签…"
          autocomplete="off"
          autofocus
          @keydown="handleKeydown"
        />
        <kbd>ESC</kbd>
      </label>

      <div class="picker-list" role="listbox">
        <button
          v-for="model in filteredModels"
          :key="model.id"
          type="button"
          class="picker-option"
          :class="{ 'is-selected': model.id === modelValue }"
          role="option"
          :aria-selected="model.id === modelValue"
          @click="choose(model)"
        >
          <span class="model-monogram">{{ model.name.slice(0, 2) }}</span>
          <span class="option-copy">
            <span>
              <strong>{{ model.name }}</strong>
              <small>{{ model.provider }}</small>
            </span>
            <span class="option-meta">
              <em>{{ model.country }}</em>
              <i v-for="tag in model.tags.slice(0, 2)" :key="tag">{{ tag }}</i>
              <i v-if="isNew(model.release_date)" class="release-new">NEW</i>
              <small :title="model.release_source ?? undefined">{{ model.release_date }}</small>
            </span>
          </span>
          <svg v-if="model.id === modelValue" class="check" viewBox="0 0 20 20" aria-hidden="true">
            <path d="m4.5 10.5 3.5 3.5 7.5-8" />
          </svg>
        </button>
        <div v-if="!filteredModels.length" class="picker-empty">
          <span>没有匹配的模型</span>
          <small>试试其他模型名称或厂商。</small>
        </div>
      </div>
      <span class="sr-only" aria-live="polite">
        找到 {{ filteredModels.length }} 个模型
      </span>
    </div>
  </div>
</template>
