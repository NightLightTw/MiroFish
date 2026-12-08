<template>
  <div class="cost-panel">
    <div class="cost-header" role="button" :aria-expanded="expanded" @click="toggle">
      <span class="cost-icon">{{ expanded ? '▾' : '▸' }}</span>
      <span class="cost-title">{{ $t('cost.title') }}</span>
      <span v-if="cost && cost.phases.length" class="cost-summary">
        {{ formatUsd(cost.totals) }} · {{ formatDuration(cost.totals.duration_s) }}
      </span>
      <button class="cost-refresh" @click.stop="load" :disabled="loading" :title="$t('cost.refresh')">↻</button>
    </div>
    <div v-if="expanded" class="cost-body">
      <div v-if="plan && (plan.current || plan.runs.length)" class="cost-plan">
        <div class="cost-plan-title">{{ $t('cost.plan.title') }}</div>
        <template v-if="plan.current">
          <div>{{ $t('cost.plan.fiveHour', { pct: plan.current.five_hour_pct, reset: formatReset(plan.current.five_hour_resets_at) }) }}</div>
          <div>{{ $t('cost.plan.weekly', { pct: plan.current.weekly_pct, reset: formatReset(plan.current.weekly_resets_at) }) }}</div>
          <div v-if="plan.current.limit_reached" class="cost-plan-warn">{{ $t('cost.plan.limitReached') }}</div>
          <div v-if="plan.same_account === false" class="cost-plan-warn">{{ $t('cost.plan.accountMismatch') }}</div>
        </template>
        <div v-else>{{ $t('cost.plan.unavailable', { reason: plan.reason }) }}</div>
        <div v-for="run in plan.runs" :key="run.simulation_id">
          <span class="cost-sim">{{ run.simulation_id }}</span>
          {{ $t('cost.plan.runUsed', { five: run.five_hour_delta ?? '?', weekly: run.weekly_delta ?? '?' }) }}
        </div>
        <div v-if="plan.runs.length" class="cost-note">{{ $t('cost.plan.sharedHint') }}</div>
      </div>
      <div v-if="error" class="cost-empty">{{ error }}</div>
      <div v-else-if="!cost || !cost.phases.length" class="cost-empty">{{ $t('cost.empty') }}</div>
      <table v-else class="cost-table">
        <thead>
          <tr>
            <th>{{ $t('cost.phase') }}</th>
            <th>{{ $t('cost.tokens') }}</th>
            <th>{{ $t('cost.usd') }}</th>
            <th>{{ $t('cost.duration') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in cost.phases" :key="row.phase + (row.simulation_id || '')">
            <td>
              {{ $t(`cost.phases.${row.phase}`) }}
              <span v-if="row.simulation_id" class="cost-sim">{{ row.simulation_id }}</span>
            </td>
            <td>{{ row.prompt_tokens }} / {{ row.completion_tokens }}</td>
            <td>{{ formatUsd(row) }}</td>
            <td>{{ formatDuration(row.duration_s) }}</td>
          </tr>
        </tbody>
        <tfoot>
          <tr>
            <td>{{ $t('cost.total') }}</td>
            <td>{{ cost.totals.prompt_tokens }} / {{ cost.totals.completion_tokens }}</td>
            <td>{{ formatUsd(cost.totals) }}</td>
            <td>{{ formatDuration(cost.totals.duration_s) }}</td>
          </tr>
        </tfoot>
      </table>
      <div v-if="cost && !cost.totals.cost_complete" class="cost-note">{{ $t('cost.incompleteHint') }}</div>
    </div>
  </div>
</template>

<script setup>
import { ref, watch } from 'vue'
import { getProjectCost, getProjectPlanUsage } from '../api/cost'

const props = defineProps({ projectId: String })

const cost = ref(null)
const plan = ref(null)
const error = ref('')
const loading = ref(false)
const expanded = ref(localStorage.getItem('costPanelExpanded') === '1')

const toggle = () => {
  expanded.value = !expanded.value
  localStorage.setItem('costPanelExpanded', expanded.value ? '1' : '0')
}

const load = async () => {
  // 新建项目时 id 还是 'new'，等拿到真实 id 再查
  if (!/^proj_/.test(props.projectId || '')) return
  loading.value = true
  // 另外請求：讀取方案用量要問 Codex CLI，可能要幾秒，不擋住花費表
  getProjectPlanUsage(props.projectId).then((res) => { plan.value = res.data }).catch(() => { plan.value = null })
  try {
    const res = await getProjectCost(props.projectId)
    cost.value = res.data
    error.value = ''
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

const formatUsd = (row) => {
  const amount = `$${row.cost_usd.toFixed(4)}`
  return row.cost_complete ? amount : `≥ ${amount} *`
}

const formatDuration = (s) => {
  const total = Math.round(s)
  return total < 60 ? `${total}s` : `${Math.floor(total / 60)}m ${total % 60}s`
}

const formatReset = (epoch) => epoch
  ? new Date(epoch * 1000).toLocaleString([], { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })
  : '?'

watch(() => props.projectId, load, { immediate: true })
</script>

<style scoped>
.cost-panel {
  border-top: 1px solid #E0E0E0;
  background: #FAFAFA;
}

.cost-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 24px;
  cursor: pointer;
  user-select: none;
}

.cost-summary {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  color: #666;
}

.cost-icon {
  color: #FF6B35;
}

.cost-title {
  font-size: 0.85rem;
  font-weight: 600;
  flex: 1;
}

.cost-refresh {
  border: none;
  background: none;
  cursor: pointer;
  color: #666;
}

.cost-body {
  border-top: 1px solid #E0E0E0;
  max-height: 40vh;
  overflow-y: auto;
  padding: 12px 24px 16px;
  font-size: 0.8rem;
}

.cost-table {
  width: 100%;
  border-collapse: collapse;
}

.cost-table th {
  color: #999;
  font-weight: 400;
  text-align: right;
  padding: 4px 0;
}

.cost-table td {
  text-align: right;
  padding: 6px 0;
  border-bottom: 1px dashed #E0E0E0;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
}

.cost-table th:first-child,
.cost-table td:first-child {
  text-align: left;
  font-family: inherit;
}

.cost-table tfoot td {
  font-weight: 600;
  border-bottom: none;
}

.cost-sim {
  display: block;
  color: #999;
  font-size: 0.7rem;
}

.cost-plan {
  margin-bottom: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid #E0E0E0;
  line-height: 1.7;
}

.cost-plan-title {
  font-weight: 600;
}

.cost-plan-warn {
  color: #C0392B;
}

.cost-empty,
.cost-note {
  color: #999;
}

.cost-note {
  margin-top: 8px;
  font-size: 0.7rem;
}
</style>
