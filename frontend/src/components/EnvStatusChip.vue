<template>
  <div v-if="alive !== null" class="env-chip" :class="{ alive }">
    <span class="env-dot"></span>
    <span>{{ alive ? $t('env.aliveHint') : $t('env.closedHint') }}</span>
    <button v-if="alive" class="env-close-btn" :disabled="closing" @click="closeEnv">
      {{ closing ? $t('env.closing') : $t('env.close') }}
    </button>
    <span v-if="error" class="env-error">{{ error }}</span>
  </div>
</template>

<script setup>
import { ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { getEnvStatus, closeSimulationEnv } from '../api/simulation'

const props = defineProps({ simulationId: String })
const { t } = useI18n()

// null until the first answer, so a closed env is never shown as a guess.
const alive = ref(null)
const closing = ref(false)
const error = ref('')

const refresh = async () => {
  if (!props.simulationId) return
  try {
    const res = await getEnvStatus({ simulation_id: props.simulationId })
    alive.value = !!(res.success && res.data?.env_alive)
  } catch {
    alive.value = null
  }
}

const closeEnv = async () => {
  if (!window.confirm(t('env.confirmClose'))) return
  closing.value = true
  error.value = ''
  try {
    const res = await closeSimulationEnv({ simulation_id: props.simulationId })
    if (!res.success) error.value = t('env.closeFailed', { error: res.error || t('common.unknownError') })
  } catch (err) {
    error.value = t('env.closeFailed', { error: err.message })
  } finally {
    closing.value = false
    await refresh()
  }
}

watch(() => props.simulationId, refresh, { immediate: true })
</script>

<style scoped>
.env-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: #6B7280;
  white-space: nowrap;
}

.env-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #9CA3AF;
}

.env-chip.alive .env-dot {
  background: #10B981;
}

.env-close-btn {
  padding: 4px 10px;
  font-size: 12px;
  color: #374151;
  background: #FFF;
  border: 1px solid #D1D5DB;
  border-radius: 4px;
  cursor: pointer;
}

.env-close-btn:hover:not(:disabled) {
  background: #F3F4F6;
}

.env-close-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.env-error {
  color: #DC2626;
}
</style>
