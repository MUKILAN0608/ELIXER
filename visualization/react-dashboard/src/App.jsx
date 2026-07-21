import { useEffect, useMemo, useState } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  PolarAngleAxis,
  RadialBar,
  RadialBarChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  fetchHealth,
  fetchState,
  resetSession,
  startSession,
  startAdaptiveSession,
  stepSession,
  stopSession,
} from './api'

function toSeries(history) {
  const length = history?.bp?.length || 0
  return Array.from({ length }, (_, i) => ({
    index: i + 1,
    bp: history.bp[i],
    hr: history.hr[i],
    spo2: history.spo2[i],
    lactate: history.lactate[i],
    shock: history.shock[i],
    mortality: history.mortality[i],
    perfusion: history.perfusion[i],
    instability: history.instability[i],
  }))
}

function toRiskDistribution(series) {
  let low = 0
  let medium = 0
  let high = 0

  for (const row of series) {
    if (row.mortality < 0.2) low += 1
    else if (row.mortality < 0.5) medium += 1
    else high += 1
  }

  return [
    { name: 'Low', value: low || 0.0001, color: '#22c55e' },
    { name: 'Moderate', value: medium || 0.0001, color: '#f59e0b' },
    { name: 'High', value: high || 0.0001, color: '#ef4444' },
  ]
}

function KpiCard({ title, value, subtitle }) {
  return (
    <div className="kpi-card">
      <p className="kpi-title">{title}</p>
      <p className="kpi-value">{value}</p>
      <p className="kpi-subtitle">{subtitle}</p>
    </div>
  )
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [state, setState] = useState(null)
  const [loading, setLoading] = useState(false)
  const [autoRun, setAutoRun] = useState(false)
  const [maxEpisodes, setMaxEpisodes] = useState(20)
  const [stepsPerTick, setStepsPerTick] = useState(5)
  const [useAdaptive, setUseAdaptive] = useState(false)
  const [useQuantum, setUseQuantum] = useState(false)
  const [useNeuroSymbolic, setUseNeuroSymbolic] = useState(false)
  const [error, setError] = useState('')
  const [streamStatus, setStreamStatus] = useState('connecting')

  const series = useMemo(() => toSeries(state?.history || {}), [state])
  const rewardSeries = useMemo(
    () => (state?.episodeRewards || []).map((value, idx) => ({ episode: idx + 1, reward: value })),
    [state]
  )
  const stepsSeries = useMemo(
    () => (state?.episodeSteps || []).map((value, idx) => ({ episode: idx + 1, steps: value })),
    [state]
  )
  const riskDistribution = useMemo(() => toRiskDistribution(series), [series])

  async function refreshState() {
    try {
      const data = await fetchState()
      setState(data)
    } catch (err) {
      setError(err?.response?.data?.detail || err.message)
    }
  }

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {})
    refreshState()
  }, [])

  useEffect(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/session`)

    ws.onopen = () => {
      setStreamStatus('connected')
    }

    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data)
        setState(payload)
      } catch {
        setStreamStatus('degraded')
      }
    }

    ws.onerror = () => {
      setStreamStatus('degraded')
    }

    ws.onclose = () => {
      setStreamStatus('disconnected')
    }

    return () => ws.close()
  }, [])

  useEffect(() => {
    if (!autoRun) return

    const interval = setInterval(async () => {
      try {
        await stepSession(stepsPerTick)
      } catch (err) {
        setError(err?.response?.data?.detail || err.message)
        setAutoRun(false)
      }
    }, 800)

    return () => clearInterval(interval)
  }, [autoRun, stepsPerTick])

  async function onStart() {
    setLoading(true)
    setError('')
    try {
      const data = useAdaptive
        ? await startAdaptiveSession(maxEpisodes, useQuantum, useNeuroSymbolic)
        : await startSession(maxEpisodes, true)
      setState(data)
    } catch (err) {
      setError(err?.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
    }
  }

  async function onStep() {
    setLoading(true)
    setError('')
    try {
      const data = await stepSession(stepsPerTick)
      setState(data)
    } catch (err) {
      setError(err?.response?.data?.detail || err.message)
    } finally {
      setLoading(false)
    }
  }

  async function onStop() {
    setAutoRun(false)
    const data = await stopSession()
    setState(data)
  }

  async function onReset() {
    setAutoRun(false)
    const data = await resetSession()
    setState(data)
  }

  const current = state?.current || {}
  const gaugeData = [
    { name: 'Mortality', value: Math.min(100, Math.max(0, (current.mortality || 0) * 100)), fill: '#ef4444' },
    { name: 'Shock', value: Math.min(100, Math.max(0, (current.shock || 0) * 50)), fill: '#a855f7' },
    { name: 'Oxygen', value: Math.min(100, Math.max(0, current.spo2 || 0)), fill: '#22c55e' },
  ]

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>ELIXIR Clinical Command Center</h1>
          <p>Real-time trauma monitoring, risk surveillance, and reinforcement-learning control</p>
        </div>
        <div className="badge-wrap">
          <span className="badge">API: {health?.ok ? 'online' : 'checking...'}</span>
          <span className={`badge ${state?.trainingActive ? 'success' : ''}`}>
            Session: {state?.trainingStatus || 'idle'}
          </span>
          <span className={`badge ${streamStatus === 'connected' ? 'success' : ''}`}>
            Stream: {streamStatus}
          </span>
        </div>
      </header>

      <section className="controls">
        <label>
          Max Episodes
          <input
            type="number"
            min={1}
            max={2000}
            value={maxEpisodes}
            onChange={(e) => setMaxEpisodes(Number(e.target.value))}
          />
        </label>

        <label>
          Steps / Tick
          <input
            type="number"
            min={1}
            max={500}
            value={stepsPerTick}
            onChange={(e) => setStepsPerTick(Number(e.target.value))}
          />
        </label>

        <label>
          Adaptive Safe PPO
          <input
            type="checkbox"
            checked={useAdaptive}
            onChange={(e) => setUseAdaptive(e.target.checked)}
          />
        </label>

        <label>
          Quantum Hybrid
          <input
            type="checkbox"
            checked={useQuantum}
            disabled={!useAdaptive}
            onChange={(e) => setUseQuantum(e.target.checked)}
          />
        </label>

        <label>
          Neuro-Symbolic AI
          <input
            type="checkbox"
            checked={useNeuroSymbolic}
            disabled={!useAdaptive}
            onChange={(e) => setUseNeuroSymbolic(e.target.checked)}
          />
        </label>

        <button onClick={onStart} disabled={loading}>
          {useAdaptive
            ? useQuantum && useNeuroSymbolic
              ? 'Start Full Hybrid PPO'
              : useQuantum
                ? 'Start Quantum Hybrid PPO'
                : useNeuroSymbolic
                  ? 'Start Neuro-Symbolic PPO'
                  : 'Start Adaptive PPO'
            : 'Start (Reuse Only)'}
        </button>
        <button onClick={onStep} disabled={loading || !state?.trainingActive}>Step</button>
        <button onClick={() => setAutoRun((v) => !v)} disabled={!state?.trainingActive}>
          {autoRun ? 'Pause Auto' : 'Auto Run'}
        </button>
        <button onClick={onStop} disabled={!state?.trainingActive}>Stop</button>
        <button onClick={onReset}>Reset</button>
      </section>

      {error ? <div className="error">{error}</div> : null}

      <section className="kpi-grid">
        <KpiCard title="Blood Pressure" value={`${(current.bp || 0).toFixed(1)} mmHg`} subtitle="Hemodynamic" />
        <KpiCard title="Heart Rate" value={`${(current.hr || 0).toFixed(1)} bpm`} subtitle="Cardiac load" />
        <KpiCard title="SpO₂" value={`${(current.spo2 || 0).toFixed(1)} %`} subtitle="Oxygenation" />
        <KpiCard title="Lactate" value={`${(current.lactate || 0).toFixed(2)}`} subtitle="Metabolic stress" />
        <KpiCard title="Shock Index" value={`${(current.shock || 0).toFixed(3)}`} subtitle="Instability" />
        <KpiCard title="Mortality Risk" value={`${((current.mortality || 0) * 100).toFixed(1)} %`} subtitle="Predicted risk" />
        <KpiCard title="Episode Reward" value={`${(state?.episodeReward || 0).toFixed(2)}`} subtitle="Current episode" />
        <KpiCard title="Total Steps" value={`${state?.totalSteps || 0}`} subtitle={`Episode ${state?.currentEpisode || 0}/${state?.maxEpisodes || 0}`} />
      </section>

      <section className="chart-grid">
        <article className="chart-card">
          <h3>Vital Trends</h3>
          <p className="chart-subtitle">BP, HR, and SpO₂ over current trajectory</p>
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={series}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line dataKey="bp" stroke="#3b82f6" dot={false} name="BP" />
              <Line dataKey="hr" stroke="#22c55e" dot={false} name="HR" />
              <Line dataKey="spo2" stroke="#f59e0b" dot={false} name="SpO2" />
            </LineChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Risk Envelope</h3>
          <p className="chart-subtitle">Shock and mortality evolution</p>
          <ResponsiveContainer width="100%" height={290}>
            <AreaChart data={series}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" />
              <YAxis domain={[0, 2]} />
              <Tooltip />
              <Legend />
              <Area type="monotone" dataKey="mortality" stroke="#ef4444" fill="#ef444440" name="Mortality" />
              <Area type="monotone" dataKey="shock" stroke="#a855f7" fill="#a855f740" name="Shock" />
              <Area type="monotone" dataKey="instability" stroke="#f97316" fill="#f9731640" name="Instability" />
            </AreaChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Metabolic & Oxygen Dynamics</h3>
          <p className="chart-subtitle">Composed chart for lactate stress and oxygen reserve</p>
          <ResponsiveContainer width="100%" height={290}>
            <ComposedChart data={series}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" />
              <YAxis yAxisId="left" />
              <YAxis yAxisId="right" orientation="right" />
              <Tooltip />
              <Legend />
              <Area yAxisId="right" type="monotone" dataKey="spo2" fill="#22c55e33" stroke="#22c55e" name="SpO₂" />
              <Bar yAxisId="left" dataKey="lactate" fill="#ef4444aa" name="Lactate" />
              <Line yAxisId="left" dataKey="perfusion" stroke="#06b6d4" dot={false} name="Perfusion" />
            </ComposedChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Hemodynamic Correlation</h3>
          <p className="chart-subtitle">Scatter relation between BP and HR</p>
          <ResponsiveContainer width="100%" height={290}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="bp" name="BP" unit="mmHg" />
              <YAxis type="number" dataKey="hr" name="HR" unit="bpm" />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} />
              <Scatter data={series} fill="#60a5fa" name="State points" />
            </ScatterChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Episode Rewards</h3>
          <p className="chart-subtitle">Learning progression quality</p>
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={rewardSeries}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="episode" />
              <YAxis />
              <Tooltip />
              <Line dataKey="reward" stroke="#10b981" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Survival Steps by Episode</h3>
          <p className="chart-subtitle">Episode endurance distribution</p>
          <ResponsiveContainer width="100%" height={290}>
            <BarChart data={stepsSeries}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="episode" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="steps" fill="#0ea5e9" />
            </BarChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Risk Distribution</h3>
          <p className="chart-subtitle">Proportion of low / moderate / high risk states</p>
          <ResponsiveContainer width="100%" height={290}>
            <PieChart>
              <Pie data={riskDistribution} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={95} innerRadius={45}>
                {riskDistribution.map((entry) => (
                  <Cell key={entry.name} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card">
          <h3>Clinical Severity Gauges</h3>
          <p className="chart-subtitle">Current criticality snapshot</p>
          <ResponsiveContainer width="100%" height={290}>
            <RadialBarChart cx="50%" cy="50%" innerRadius="15%" outerRadius="95%" barSize={14} data={gaugeData}>
              <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
              <RadialBar background dataKey="value" angleAxisId={0} />
              <Legend iconSize={10} layout="vertical" verticalAlign="middle" align="right" />
              <Tooltip />
            </RadialBarChart>
          </ResponsiveContainer>
        </article>

        <article className="chart-card explanation-panel">
          <h3>Decision Explainability</h3>
          <p className="chart-subtitle">
            Last action: {state?.lastActionName || 'N/A'}
            {state?.policyConfidence != null && (
              <> · Confidence: {(state.policyConfidence * 100).toFixed(1)}%</>
            )}
            {state?.policyEntropy != null && (
              <> · Entropy: {state.policyEntropy.toFixed(3)}</>
            )}
          </p>
          <div className="explanation-content">
            {(state?.explanation?.reasoning || []).map((line, i) => (
              <p key={i} className="reason-line">{line}</p>
            ))}
            {!state?.explanation?.reasoning?.length && (
              <p className="reason-line muted">Start a session and step to see explanations.</p>
            )}
          </div>
          {state?.explanation?.primary_drivers?.length > 0 && (
            <div className="drivers-grid">
              <p><strong>Top physiological drivers</strong></p>
              {state.explanation.primary_drivers.slice(0, 5).map((d) => (
                <div key={d.feature} className="driver-row">
                  <span>{d.feature}</span>
                  <span>{d.value.toFixed(2)}</span>
                  <span className="importance">{(d.importance * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
          {state?.safetyInfo?.interventions?.length > 0 && (
            <div className="safety-interventions">
              <p><strong>Safety interventions</strong></p>
              {state.safetyInfo.interventions.map((iv, i) => (
                <p key={i} className="safety-line">
                  [{iv.level}] {iv.reason}
                </p>
              ))}
            </div>
          )}
          {state?.policyProbs?.length > 0 && (
            <div className="policy-probs">
              <p><strong>Action probabilities</strong></p>
              {state.policyProbs.map((p, i) => (
                <div key={i} className="prob-bar-row">
                  <span>A{i}</span>
                  <div className="prob-bar">
                    <div className="prob-fill" style={{ width: `${p * 100}%` }} />
                  </div>
                  <span>{(p * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
        </article>

        <article className="chart-card">
          <h3>Checkpoint Status</h3>
          <p className="chart-subtitle">Model persistence and reuse context</p>
          <div className="checkpoint-panel">
            <p><strong>Last checkpoint</strong></p>
            <p className="path">{state?.lastCheckpoint || 'Not saved yet'}</p>
            <p><strong>Checkpoint folder</strong></p>
            <p className="path">{state?.checkpointDir || 'N/A'}</p>
            <p><strong>Total episodes completed</strong></p>
            <p>{state?.currentEpisode || 0}</p>
          </div>
        </article>
      </section>
    </div>
  )
}
