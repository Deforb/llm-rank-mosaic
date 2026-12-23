<script setup lang="ts">
import { computed, ref } from 'vue'
import type { PeerRelation, ReportSource } from '../types'

const props = defineProps<{ sources: ReportSource[]; target: string }>()
const labels: Record<PeerRelation, string> = {
  close: '水平接近',
  ahead: '多数榜领先于',
  behind: '多数榜落后于',
  split: '各有胜负',
  single: '仅同榜一次',
}

interface Match {
  source: ReportSource
  targetRank: number
  peerRank: number
}

interface Peer {
  name: string
  relation: PeerRelation
  matches: Match[]
  distance: number
}

const selected = ref('')
const expanded = ref(false)
const groups = computed(() => {
  const peers = new Map<string, Peer>()
  for (const source of props.sources) {
    if (!source.rank) continue
    for (const row of source.peers ?? []) {
      const peer: Peer = peers.get(row.model) ?? {
        name: row.model, relation: row.relation, matches: [], distance: 0,
      }
      peer.matches.push({ source, targetRank: source.rank, peerRank: row.rank })
      peer.distance += Math.abs(source.rank - row.rank) / (source.total || 1)
      peers.set(row.model, peer)
    }
  }
  const sorted = [...peers.values()].sort((left, right) =>
    right.matches.length - left.matches.length || left.distance - right.distance,
  )
  return (Object.keys(labels) as PeerRelation[]).map((relation) => ({
    relation,
    label: labels[relation],
    peers: sorted.filter((peer) => peer.relation === relation),
  })).filter((group) => group.peers.length)
})
const current = computed(() =>
  groups.value.flatMap((group) => group.peers).find((peer) => peer.name === selected.value)
  ?? groups.value[0]?.peers[0],
)
function visiblePeers(peers: Peer[]): Peer[] {
  if (expanded.value || peers.length <= 3) return peers
  const active = peers.find((peer) => peer.name === selected.value)
  const first = peers.slice(0, 3)
  if (active && !first.includes(active)) first[2] = active
  return first
}

function selectPeer(peer: Peer): void {
  selected.value = peer.name
  expanded.value = false
}

const record = computed(() => {
  const matches = current.value?.matches ?? []
  const ahead = matches.filter((item) => item.targetRank < item.peerRank).length
  const behind = matches.filter((item) => item.targetRank > item.peerRank).length
  const ties = matches.length - ahead - behind
  return `${ahead} 胜 ${behind} 负${ties ? ` ${ties} 平` : ''}`
})
</script>

<template>
  <section v-if="current" class="peers" aria-label="模型横向对比">
    <header>
      <h2>和其他模型相比</h2>
      <button v-if="groups.some(group => group.peers.length > 3)" type="button"
        :aria-expanded="expanded" @click="expanded = !expanded">
        {{ expanded ? '收起列表' : '展开全部对手' }}
      </button>
    </header>
    <div v-for="group in groups" :key="group.relation" class="peer-group" :class="group.relation">
      <strong>{{ group.label }}</strong>
      <div>
        <button v-for="peer in visiblePeers(group.peers)" :key="peer.name"
          type="button" :aria-pressed="current.name === peer.name" @click="selectPeer(peer)">
          {{ peer.name }}
        </button>
        <button v-if="!expanded && group.peers.length > 3" type="button" class="more"
          :aria-label="`展开${group.label}的其他模型`" @click="expanded = true">
          +{{ group.peers.length - 3 }}
        </button>
      </div>
    </div>

    <div class="head-to-head" aria-live="polite">
      <div class="pair">
        <strong>{{ target }} <span>对比</span> {{ current.name }}</strong>
        <b>{{ record }}</b>
      </div>
      <div class="matches">
        <a v-for="match in current.matches" :key="match.source.source_id"
          :href="match.source.evidence_url || undefined" target="_blank" rel="noreferrer"
          :title="`查看 ${match.source.name} 原榜`">
          <span>{{ match.source.name }}</span>
          <div>
            <b :class="{ better: match.targetRank < match.peerRank }">#{{ match.targetRank }}</b>
            <small>对</small>
            <b :class="{ better: match.peerRank < match.targetRank }">#{{ match.peerRank }}</b>
          </div>
        </a>
      </div>
    </div>
    <details>
      <summary>按共同榜单的最佳名次比较 · 查看规则</summary>
      <p>左侧名次和胜负均从 {{ target }} 的角度展示。每个模型在同一榜只取最佳配置，点榜名可查看原始来源。文章评价不计入胜负。</p>
      <p>至少共同入榜两次才判断相对水平。若至少三分之二的共同榜单上，双方名次差不超过该榜参评项数的 10%，则归为水平接近。总数未知时只认并列。未归入接近组的对手，按至少三分之二的共同榜单领先或落后分组，其余归为各有胜负。名次接近只反映榜单位置，不能证明能力相同。</p>
    </details>
  </section>
  <p v-else-if="sources.some((source) => source.peers)" class="peers">没有其他可核对名次的同榜模型。</p>
  <p v-else-if="sources.length" class="peers">这份历史报告未保存同榜模型的名次，重新生成后可查看横向对比。</p>
</template>

<style scoped>
.peers {
  margin: 16px 0;
  padding: clamp(16px, 2vw, 24px);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  font-size: 13px;
}
header, .pair, .peer-group, .peer-group > div {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
header, .pair { justify-content: space-between; }
h2 { margin: 0; font-size: 18px; }
button, summary { cursor: pointer; }
button {
  border: 0;
  background: none;
  padding: 4px 0;
  color: var(--forest-light);
  font-size: 12px;
}
.peer-group { align-items: flex-start; margin-top: 12px; }
.peer-group strong { width: 92px; padding-top: 5px; }
.ahead strong, .better { color: #237346; }
.behind strong { color: #97502c; }
.peer-group > div { flex: 1 1 220px; min-width: 0; }
.peer-group button {
  padding: 5px 10px;
  border: 1px solid var(--line);
  border-radius: 7px;
  color: var(--ink-soft);
  overflow-wrap: anywhere;
}
.peer-group button:hover { border-color: var(--forest-light); }
.peer-group button[aria-pressed=true] { color: white; background: var(--forest); }
.peer-group .more { border: 0; color: var(--muted); }
.head-to-head {
  margin: 18px 0 10px;
  padding: 15px;
  border-radius: 10px;
  background: #f2f5ee;
}
.pair strong { overflow-wrap: anywhere; }
.pair span, small { margin: 0 6px; color: var(--muted); font-weight: 400; }
.pair b { color: var(--forest-light); }
.matches {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(120px, 100%), 1fr));
  gap: 10px;
  margin-top: 12px;
  border-top: 1px solid #dae2d7;
  padding-top: 12px;
}
.matches a { color: #59645a; font-size: 12px; }
.matches a:hover span { text-decoration: underline; }
.matches b { font: 500 16px var(--font-mono); }
details { font-size: 12px; color: #657066; }
details p { margin: 6px 0 0; }
</style>
