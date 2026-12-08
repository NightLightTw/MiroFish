<template>
  <div class="model-mix">
    <div class="mix-header">
      <span class="mix-title">{{ $t('modelMix.title') }}</span>
      <span class="mix-desc">{{ $t('modelMix.desc') }}</span>
    </div>

    <p v-if="loaded && !providers.length" class="mix-note">{{ $t('modelMix.noProviders') }}</p>

    <template v-else-if="loaded">
      <div v-for="(row, idx) in draft" :key="idx" class="choice-row">
        <select v-model="row.provider" class="mix-input provider" :aria-label="$t('modelMix.provider')" @change="row.model = defaultModel(row.provider)">
          <option v-for="p in providerOptions(row.provider)" :key="p.id" :value="p.id">{{ p.label }}</option>
        </select>
        <input
          v-model.trim="row.model"
          class="mix-input model"
          :list="`mix-models-${idx}`"
          :placeholder="$t('modelMix.modelPlaceholder')"
          :aria-label="$t('modelMix.model')"
        />
        <datalist :id="`mix-models-${idx}`">
          <option v-for="m in modelsOf(row.provider)" :key="m" :value="m" />
        </datalist>
        <label class="weight">
          {{ $t('modelMix.weight') }}
          <input v-model.number="row.weight" type="number" min="1" max="1000" class="mix-input weight-input" />
        </label>
        <button class="mix-btn icon" :aria-label="$t('modelMix.remove')" :title="$t('modelMix.remove')" @click="draft.splice(idx, 1)">×</button>
      </div>

      <div class="mix-actions">
        <button class="mix-btn" @click="addRow">+ {{ $t('modelMix.addModel') }}</button>
        <button class="mix-btn primary" :disabled="!dirty || saving || !draftValid" @click="apply">{{ $t('modelMix.apply') }}</button>
        <span v-if="dirty" class="mix-note warn">{{ $t('modelMix.unsaved') }}</span>
        <span v-else-if="!saved.choices.length" class="mix-note">{{ $t('modelMix.usingDefault') }}</span>
      </div>
      <p v-if="error" class="mix-note error" role="alert">{{ $t('modelMix.saveFailed', { error }) }}</p>

      <div v-if="saved.choices.length" class="assignment">
        <div class="assignment-head">
          <span class="mix-subtitle">{{ $t('modelMix.assignmentTitle') }}</span>
          <span v-for="c in saved.choices" :key="keyOf(c)" class="count-tag">
            {{ c.model }} · {{ $t('modelMix.countAgents', { count: countOf(c) }) }}
          </span>
        </div>
        <table class="assignment-table">
          <thead>
            <tr>
              <th>{{ $t('modelMix.agent') }}</th>
              <th>{{ $t('modelMix.model') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="agent in saved.agents" :key="agent.agent_id">
              <td>
                <span class="agent-name">{{ agent.name }}</span>
                <span class="agent-type">{{ agent.entity_type }}</span>
              </td>
              <td>
                <select
                  class="mix-input"
                  :value="keyOf(saved.assignments[agent.agent_id])"
                  :disabled="saving"
                  :aria-label="agent.name"
                  @change="override(agent.agent_id, $event.target.value)"
                >
                  <option v-for="c in saved.choices" :key="keyOf(c)" :value="keyOf(c)">
                    {{ labelOf(c.provider) }} · {{ c.model }}
                  </option>
                </select>
                <span v-if="saved.overrides[agent.agent_id]" class="manual-tag">{{ $t('modelMix.manual') }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { getModelProviders, getModelMix, saveModelMix } from '../api/simulation'

const props = defineProps({ simulationId: String })

const providers = ref([])
const saved = ref({ choices: [], overrides: {}, assignments: {}, agents: [] })
const draft = ref([])
const loaded = ref(false)
const saving = ref(false)
const error = ref('')

const keyOf = (c) => (c ? `${c.provider}\n${c.model}` : '')
const labelOf = (id) => providers.value.find(p => p.id === id)?.label || id
const modelsOf = (id) => providers.value.find(p => p.id === id)?.models || []
const defaultModel = (id) => providers.value.find(p => p.id === id)?.default_model || modelsOf(id)[0] || ''
// A saved choice keeps its provider in the list even when that provider is not reachable right now.
const providerOptions = (id) =>
  providers.value.some(p => p.id === id) ? providers.value : [...providers.value, { id, label: id }]
const countOf = (c) => Object.values(saved.value.assignments).filter(a => keyOf(a) === keyOf(c)).length

const strip = (rows) => rows.map(({ provider, model, weight }) => ({ provider, model, weight }))
const dirty = computed(() => JSON.stringify(strip(draft.value)) !== JSON.stringify(strip(saved.value.choices)))
const draftValid = computed(() =>
  draft.value.every(r => r.provider && r.model && r.weight > 0) &&
  new Set(draft.value.map(keyOf)).size === draft.value.length
)

const addRow = () => {
  const provider = providers.value[0].id
  draft.value.push({ provider, model: defaultModel(provider), weight: 1 })
}

const save = async (choices, overrides) => {
  saving.value = true
  error.value = ''
  try {
    const res = await saveModelMix(props.simulationId, { choices, overrides })
    saved.value = res.data
    draft.value = strip(res.data.choices)
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

const apply = () => {
  const kept = new Set(draft.value.map(keyOf))
  const overrides = Object.fromEntries(
    Object.entries(saved.value.overrides).filter(([, pick]) => kept.has(keyOf(pick)))
  )
  return save(strip(draft.value), overrides)
}

const override = (agentId, key) => {
  const [provider, model] = key.split('\n')
  return save(saved.value.choices, { ...saved.value.overrides, [agentId]: { provider, model } })
}

onMounted(async () => {
  try {
    const [providerRes, mixRes] = await Promise.all([getModelProviders(), getModelMix(props.simulationId)])
    providers.value = providerRes.data
    saved.value = mixRes.data
    draft.value = strip(mixRes.data.choices)
  } catch (e) {
    error.value = e.message
  } finally {
    loaded.value = true
  }
})
</script>

<style scoped>
.model-mix {
  margin: 24px 0;
  padding-top: 24px;
  border-top: 1px solid #EAEAEA;
}

.mix-header {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-bottom: 16px;
}

.mix-title {
  font-size: 14px;
  font-weight: 600;
  color: #1E293B;
}

.mix-desc,
.mix-note {
  font-size: 12px;
  color: #64748B;
}

.mix-note.warn { color: #B45309; }
.mix-note.error { color: #B91C1C; margin-top: 8px; }

.choice-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.mix-input {
  height: 32px;
  padding: 0 8px;
  font-size: 13px;
  color: #1E293B;
  background: #FFF;
  border: 1px solid #CBD5E1;
  border-radius: 4px;
}

.mix-input:focus-visible,
.mix-btn:focus-visible {
  outline: 2px solid #FF5722;
  outline-offset: 1px;
}

.mix-input.provider { width: 140px; }
.mix-input.model { flex: 1; min-width: 0; font-family: 'JetBrains Mono', monospace; }
.weight { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #64748B; }
.weight-input { width: 64px; }

.mix-actions {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 12px;
}

.mix-btn {
  height: 32px;
  padding: 0 12px;
  font-size: 13px;
  font-weight: 600;
  color: #333;
  background: #F5F5F5;
  border: none;
  border-radius: 4px;
  cursor: pointer;
}

.mix-btn:hover:not(:disabled) { background: #E5E5E5; }
.mix-btn.primary { background: #000; color: #FFF; }
.mix-btn.primary:hover:not(:disabled) { opacity: 0.8; }
.mix-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.mix-btn.icon { width: 32px; padding: 0; font-size: 16px; }

.assignment { margin-top: 20px; }

.assignment-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.mix-subtitle {
  font-size: 13px;
  font-weight: 600;
  color: #1E293B;
}

.count-tag,
.manual-tag {
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 4px;
  background: #F1F5F9;
  color: #475569;
}

.manual-tag { margin-left: 8px; background: #FFF3E0; color: #B45309; }

.assignment-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.assignment-table th {
  text-align: left;
  font-size: 11px;
  font-weight: 600;
  color: #64748B;
  padding: 6px 8px;
  border-bottom: 1px solid #EAEAEA;
}

.assignment-table td {
  padding: 6px 8px;
  border-bottom: 1px solid #F1F5F9;
}

.agent-name { color: #1E293B; font-weight: 500; }
.agent-type { margin-left: 8px; font-size: 11px; color: #64748B; }
</style>
