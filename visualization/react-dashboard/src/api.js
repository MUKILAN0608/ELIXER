import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '',
})
export async function fetchHealth() {
  const { data } = await api.get('/health')
  return data
}

export async function fetchState() {
  const { data } = await api.get('/api/session/state')
  return data
}

export async function startSession(maxEpisodes, reuseOnly = true) {
  const { data } = await api.post('/api/session/start', {
    maxEpisodes,
    reuseOnly,
  })
  return data
}

export async function stepSession(steps) {
  const { data } = await api.post('/api/session/step', { steps })
  return data
}

export async function stopSession() {
  const { data } = await api.post('/api/session/stop')
  return data
}

export async function resetSession() {
  const { data } = await api.post('/api/session/reset')
  return data
}

export async function fetchExplainLatest() {
  const { data } = await api.get('/api/explain/latest')
  return data
}

export async function fetchExplain(action) {
  const { data } = await api.post('/api/explain', { action })
  return data
}

export async function fetchBenchmarkSummary() {
  const { data } = await api.get('/api/benchmark/summary')
  return data
}

export async function startAdaptiveSession(maxEpisodes, useQuantumHybrid = false, useNeuroSymbolic = false) {
  const { data } = await api.post('/api/session/start', {
    maxEpisodes,
    reuseOnly: false,
    useAdaptiveSafePPO: true,
    useQuantumHybrid,
    useNeuroSymbolic,
  })
  return data
}
