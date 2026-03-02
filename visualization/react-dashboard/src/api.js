import axios from 'axios'

const api = axios.create({
  baseURL: 'http://127.0.0.1:8000',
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
