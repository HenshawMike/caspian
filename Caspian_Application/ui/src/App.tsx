import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  Moon,
  Play,
  RefreshCw,
  Shield,
  Sliders,
  Square,
  Sun,
  TrendingDown,
  Upload,
  Zap,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

type Tab = 'vault' | 'planner' | 'linux' | 'finance'

interface StatusData {
  initialized: boolean
  state_bytes: number
  worlds: Record<string, number>
  engram_count: number
  in_dim: number
  n_actions: number
  engine_mode: string
  circuit_breaker_status: string
  peak_cusum: number
  semantic_firewall: string
}

interface ActionItem {
  action: number
  plan_score: number
  expected_de: number
  uncertainty: number
}

interface RecommendResult {
  world_label: string
  status: string
  circuit_breaker_tripped: boolean
  reason?: string
  recommended_action: number | null
  best_sequence?: number[]
  best_score?: number
  predicted_step0_de?: number
  predicted_step0_std?: number
  actions: ActionItem[]
}

interface LinuxTick {
  step: number
  cpu_u: number
  mem: number
  load1: number
  cusum: number
  peak_cusum: number
  status: string
  tripped: boolean
  stress: boolean
}

interface FinanceResult {
  dataset: string
  train_range: string
  watch_range: string
  train_rmse: number
  status: string
  tripped: boolean
  first_trip_date: string | null
  first_trip_step: number | null
  peak_cusum: number
  threshold: number
  trace: { step: number; date: string; return_pct: number; cusum: number; status: string }[]
}

export default function App() {
  const [dark, setDark] = useState(true)
  const [tab, setTab] = useState<Tab>('vault')
  const [status, setStatus] = useState<StatusData | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Vault / Gate state
  const [learnWorld, setLearnWorld] = useState('cluster_a')
  const [adaptWorld, setAdaptWorld] = useState('cluster_b')
  const [adaptSource, setAdaptSource] = useState('cluster_a')
  const [gateResult, setGateResult] = useState<{ action: string; world: string; detail: string } | null>(null)

  // Planner state
  const [planWorld, setPlanWorld] = useState('cluster_a')
  const [obsText, setObsText] = useState('0.12, -0.35, 0.24, 0.41, 0.05, 0.52, 0.88, 0.61')
  const [horizon, setHorizon] = useState(3)
  const [recResult, setRecResult] = useState<RecommendResult | null>(null)

  // Linux Live state
  const [linuxRunning, setLinuxRunning] = useState(false)
  const [linuxPhase, setLinuxPhase] = useState<string>('idle')
  const [linuxTicks, setLinuxTicks] = useState<LinuxTick[]>([])
  const esRef = useRef<EventSource | null>(null)

  // Finance state
  const [finPreset, setFinPreset] = useState('spy_2018_2020')
  const [trainStart, setTrainStart] = useState('2018-01-01')
  const [trainEnd, setTrainEnd] = useState('2019-12-31')
  const [watchStart, setWatchStart] = useState('2020-01-01')
  const [watchEnd, setWatchEnd] = useState('2020-04-30')
  const [finResult, setFinResult] = useState<FinanceResult | null>(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  const refreshStatus = async () => {
    try {
      const r = await fetch('/api/status')
      const d: StatusData = await r.json()
      setStatus(d)
      const worldNames = Object.keys(d.worlds)
      if (worldNames.length > 0 && !worldNames.includes(planWorld)) {
        setPlanWorld(worldNames[0])
      }
      if (worldNames.length > 0 && !worldNames.includes(adaptSource)) {
        setAdaptSource(worldNames[0])
      }
    } catch {
      setError('Backend API unreachable on port 8010. Start api/server.py first.')
    }
  }

  useEffect(() => {
    refreshStatus()
    return () => {
      esRef.current?.close()
    }
  }, [])

  const runLearn = async (preset?: string, file?: File) => {
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('world_label', learnWorld)
      fd.append('overwrite', 'true')
      if (preset) fd.append('preset', preset)
      if (file) fd.append('file', file)
      const r = await fetch('/api/learn', { method: 'POST', body: fd })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Learn failed')
      setGateResult({
        action: 'LEARNED',
        world: d.world_label,
        detail: `${d.steps_ingested} steps · RMSE ${d.one_step_rmse}`,
      })
      await refreshStatus()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const runAdapt = async (preset?: string, file?: File) => {
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('world_label', adaptWorld)
      fd.append('source_label', adaptSource)
      if (preset) fd.append('preset', preset)
      if (file) fd.append('file', file)
      const r = await fetch('/api/adapt', { method: 'POST', body: fd })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Adapt failed')
      setGateResult({
        action: d.decision_action,
        world: d.world_label,
        detail: `source=${adaptSource} · engram #${d.target_engram_id}`,
      })
      await refreshStatus()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const runMonitorPreset = async (preset: string) => {
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('world_label', adaptSource)
      fd.append('preset', preset)
      const r = await fetch('/api/monitor', { method: 'POST', body: fd })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Monitor failed')
      setGateResult({
        action: d.tripped ? 'TRIPPED' : 'NOMINAL',
        world: d.world_label,
        detail: `peak CUSUM ${d.peak_cusum}${d.step_tripped ? ` · step ${d.step_tripped}` : ''}`,
      })
      await refreshStatus()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const loadSampleObs = async () => {
    setError(null)
    try {
      const idx = Math.floor(Math.random() * 100)
      const r = await fetch(`/api/sample-row?preset=source_cluster_a&index=${idx}`)
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail)
      setObsText(d.x_t.join(', '))
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const runRecommend = async () => {
    setBusy(true)
    setError(null)
    try {
      const vec = obsText
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => !Number.isNaN(n))
      const r = await fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world_label: planWorld, x_t: vec, horizon }),
      })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Recommend failed')
      setRecResult(d)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const resetBreaker = async () => {
    await fetch('/api/breaker/reset', { method: 'POST' })
    await refreshStatus()
    setRecResult(null)
  }

  const startLinuxStream = () => {
    esRef.current?.close()
    setLinuxTicks([])
    setLinuxPhase('learning')
    setLinuxRunning(true)
    const es = new EventSource('/api/linux/stream?baseline_steps=25&interval=0.25')
    esRef.current = es
    es.onmessage = (ev) => {
      const msg = JSON.parse(ev.data)
      if (msg.phase === 'learning') setLinuxPhase('learning')
      else if (msg.phase === 'ready') setLinuxPhase('watching')
      else if (msg.phase === 'watch') {
        setLinuxPhase('watching')
        setLinuxTicks((prev) => [...prev.slice(-59), msg])
      }
    }
    es.onerror = () => {
      es.close()
      setLinuxRunning(false)
      setLinuxPhase('idle')
    }
  }

  const stopLinuxStream = () => {
    esRef.current?.close()
    esRef.current = null
    setLinuxRunning(false)
    setLinuxPhase('idle')
  }

  const injectLinuxStress = async () => {
    await fetch('/api/linux/stress?ticks=6', { method: 'POST' })
  }

  const runFinance = async (
    presetOverride?: string,
    ts?: string,
    te?: string,
    ws?: string,
    we?: string,
    file?: File
  ) => {
    setBusy(true)
    setError(null)
    try {
      const fd = new FormData()
      if (file) fd.append('file', file)
      else fd.append('preset', presetOverride ?? finPreset)
      fd.append('train_start', ts ?? trainStart)
      fd.append('train_end', te ?? trainEnd)
      fd.append('watch_start', ws ?? watchStart)
      fd.append('watch_end', we ?? watchEnd)
      const r = await fetch('/api/finance/watch', { method: 'POST', body: fd })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Finance watch failed')
      setFinResult(d)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const strokePrimary = dark ? '#ffffff' : '#000000'
  const strokeMuted = dark ? '#525252' : '#a3a3a3'
  const gridColor = dark ? '#1c1c1c' : '#ececec'
  const tooltipBg = dark ? '#0a0a0a' : '#ffffff'
  const tooltipBorder = dark ? '#262626' : '#e5e5e5'

  const latestLinux = linuxTicks[linuxTicks.length - 1]

  return (
    <div className="min-h-screen bg-white text-black dark:bg-black dark:text-white transition-colors duration-200">
      {/* Minimal Header */}
      <header className="max-w-6xl mx-auto px-6 pt-6 pb-4 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <img
            src={dark ? '/logo-dark.png' : '/logo-light.png'}
            alt="CASPIAN"
            className="h-9 w-auto object-contain select-none"
          />
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-2 text-xs font-mono tracking-wider uppercase px-3 py-1.5 border border-neutral-200 dark:border-neutral-800">
            <Shield className="w-3.5 h-3.5" />
            <span>Firewall 0</span>
          </div>
          {status && (
            <div
              className={`flex items-center gap-2 text-xs font-mono tracking-wider uppercase px-3 py-1.5 border ${
                status.circuit_breaker_status === 'NOMINAL'
                  ? 'border-neutral-200 dark:border-neutral-800 text-emerald-600 dark:text-emerald-400'
                  : 'border-red-500/60 text-red-600 dark:text-red-400'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  status.circuit_breaker_status === 'NOMINAL' ? 'bg-emerald-500' : 'bg-red-500 animate-pulse'
                }`}
              />
              <span>{status.circuit_breaker_status === 'NOMINAL' ? 'Nominal' : 'Tripped'}</span>
            </div>
          )}
          <button
            onClick={() => setDark(!dark)}
            aria-label="Toggle theme"
            className="p-2 border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 transition-colors cursor-pointer"
          >
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      <div className="max-w-6xl mx-auto px-6">
        <div className="caspian-rule" />
      </div>

      {/* Minimal Navigation Tabs */}
      <nav className="max-w-6xl mx-auto px-6 pt-5 flex items-center gap-6 overflow-x-auto border-b border-neutral-200 dark:border-neutral-900">
        {[
          { id: 'vault', label: 'Vault & Gate', icon: Layers },
          { id: 'planner', label: 'Action Planner', icon: Sliders },
          { id: 'linux', label: 'Linux Live', icon: Cpu },
          { id: 'finance', label: 'Finance Lab', icon: TrendingDown },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => {
              setTab(id as Tab)
              setError(null)
            }}
            className={`pb-3.5 text-xs font-mono uppercase tracking-widest flex items-center gap-2 border-b transition-colors cursor-pointer whitespace-nowrap ${
              tab === id
                ? 'border-black dark:border-white text-black dark:text-white'
                : 'border-transparent text-neutral-500 hover:text-black dark:hover:text-white'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </nav>

      {/* Main Content */}
      <main className="max-w-6xl mx-auto px-6 py-8">
        {error && (
          <div className="mb-6 p-3.5 border border-red-500/50 text-red-600 dark:text-red-400 text-xs font-mono flex items-center justify-between">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="underline ml-4 cursor-pointer">
              dismiss
            </button>
          </div>
        )}

        {/* TAB 1: VAULT & TRANSFER GATE */}
        {tab === 'vault' && (
          <div className="space-y-8">
            {/* Minimal KPI Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-px bg-neutral-200 dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-900">
              {[
                { label: 'Engrams', value: String(status?.engram_count ?? 0) },
                { label: 'State Size', value: status ? `${(status.state_bytes / 1024).toFixed(1)} KB` : '0.0 KB' },
                { label: 'Engine', value: 'Phase 19G' },
                { label: 'Peak CUSUM', value: (status?.peak_cusum ?? 0).toFixed(2) },
              ].map((m) => (
                <div key={m.label} className="bg-white dark:bg-black p-5">
                  <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">{m.label}</div>
                  <div className="mt-1.5 text-xl font-mono font-light">{m.value}</div>
                </div>
              ))}
            </div>

            {/* Gate Verdict Banner */}
            {gateResult && (
              <div className="p-5 border border-neutral-200 dark:border-neutral-800 flex items-center justify-between">
                <div>
                  <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
                    Latest Decision · {gateResult.world}
                  </div>
                  <div className="mt-1 text-xs font-mono text-neutral-600 dark:text-neutral-400">
                    {gateResult.detail}
                  </div>
                </div>
                <span
                  className={`px-3 py-1 text-xs font-mono tracking-widest uppercase border ${
                    ['ADAPT', 'TRANSFER', 'LEARNED', 'NOMINAL'].includes(gateResult.action)
                      ? 'border-emerald-500/50 text-emerald-600 dark:text-emerald-400'
                      : 'border-red-500/50 text-red-600 dark:text-red-400'
                  }`}
                >
                  {gateResult.action}
                </span>
              </div>
            )}

            {/* Two-Column Learn & Adapt */}
            <div className="grid md:grid-cols-2 gap-6">
              {/* Learn Source */}
              <div className="border border-neutral-200 dark:border-neutral-800 p-6 space-y-5">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-mono uppercase tracking-widest">01 / Learn Source World</h2>
                  <span className="text-[10px] font-mono text-neutral-500">state.pkl</span>
                </div>
                <input
                  value={learnWorld}
                  onChange={(e) => setLearnWorld(e.target.value)}
                  placeholder="World name"
                  className="w-full px-3 py-2 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800 focus:outline-none focus:border-black dark:focus:border-white"
                />
                <div className="flex flex-wrap gap-2">
                  <button
                    disabled={busy}
                    onClick={() => runLearn('source_cluster_a')}
                    className="px-4 py-2 text-xs font-mono uppercase tracking-wider bg-black text-white dark:bg-white dark:text-black hover:opacity-80 disabled:opacity-40 cursor-pointer"
                  >
                    Preset: Cluster A (350)
                  </button>
                  <label className="px-4 py-2 text-xs font-mono uppercase tracking-wider border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer inline-flex items-center gap-2">
                    <Upload className="w-3.5 h-3.5" />
                    Upload CSV/JSON
                    <input
                      type="file"
                      accept=".csv,.json"
                      className="hidden"
                      onChange={(e) => e.target.files?.[0] && runLearn(undefined, e.target.files[0])}
                    />
                  </label>
                </div>
              </div>

              {/* Adapt Target */}
              <div className="border border-neutral-200 dark:border-neutral-800 p-6 space-y-5">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-mono uppercase tracking-widest">02 / Transfer Safety Gate</h2>
                  <span className="text-[10px] font-mono text-neutral-500">from {adaptSource}</span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <input
                    value={adaptWorld}
                    onChange={(e) => setAdaptWorld(e.target.value)}
                    placeholder="Target label"
                    className="px-3 py-2 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800 focus:outline-none focus:border-black dark:focus:border-white"
                  />
                  <select
                    value={adaptSource}
                    onChange={(e) => setAdaptSource(e.target.value)}
                    className="px-3 py-2 text-xs font-mono bg-white dark:bg-black border border-neutral-200 dark:border-neutral-800 focus:outline-none"
                  >
                    {Object.keys(status?.worlds || { cluster_a: 0 }).map((w) => (
                      <option key={w} value={w}>
                        src: {w}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    disabled={busy || !status?.initialized}
                    onClick={() => runAdapt('target_shifted')}
                    className="px-3.5 py-2 text-xs font-mono uppercase tracking-wider bg-black text-white dark:bg-white dark:text-black hover:opacity-80 disabled:opacity-40 cursor-pointer"
                  >
                    Shifted (ADAPT)
                  </button>
                  <button
                    disabled={busy || !status?.initialized}
                    onClick={() => runAdapt('target_noniso')}
                    className="px-3.5 py-2 text-xs font-mono uppercase tracking-wider border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 disabled:opacity-40 cursor-pointer"
                  >
                    Non-Iso (REJECT)
                  </button>
                  <label className="px-3.5 py-2 text-xs font-mono uppercase tracking-wider border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer inline-flex items-center gap-1.5">
                    <Upload className="w-3.5 h-3.5" />
                    CSV
                    <input
                      type="file"
                      accept=".csv,.json"
                      className="hidden"
                      onChange={(e) => e.target.files?.[0] && runAdapt(undefined, e.target.files[0])}
                    />
                  </label>
                </div>
              </div>
            </div>

            {/* Stored Worlds + Quick Breaker Check */}
            <div className="border border-neutral-200 dark:border-neutral-800 p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-2">
                  Stored Engrams (0% Forgetting)
                </div>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(status?.worlds || {}).length === 0 ? (
                    <span className="text-xs font-mono text-neutral-500">None yet — learn a source world above.</span>
                  ) : (
                    Object.entries(status?.worlds || {}).map(([name, id]) => (
                      <span
                        key={name}
                        className="px-3 py-1 text-xs font-mono border border-neutral-200 dark:border-neutral-800"
                      >
                        {name} <span className="text-neutral-500">#{id}</span>
                      </span>
                    ))
                  )}
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  disabled={busy || !status?.initialized}
                  onClick={() => runMonitorPreset('live_clean')}
                  className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 disabled:opacity-40 cursor-pointer"
                >
                  Test Clean
                </button>
                <button
                  disabled={busy || !status?.initialized}
                  onClick={() => runMonitorPreset('live_drift')}
                  className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 disabled:opacity-40 cursor-pointer"
                >
                  Test Drift
                </button>
                {status?.circuit_breaker_status !== 'NOMINAL' && (
                  <button
                    onClick={resetBreaker}
                    className="px-3 py-1.5 text-xs font-mono uppercase border border-red-500/50 text-red-500 hover:bg-red-500/10 cursor-pointer"
                  >
                    Reset Breaker
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: ACTION PLANNER */}
        {tab === 'planner' && (
          <div className="space-y-6">
            <div className="border border-neutral-200 dark:border-neutral-800 p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-xs font-mono uppercase tracking-widest">Autonomous Action Recommender</h2>
                <button
                  onClick={loadSampleObs}
                  className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer inline-flex items-center gap-1.5"
                >
                  <RefreshCw className="w-3 h-3" />
                  Sample Observation
                </button>
              </div>

              <div className="grid sm:grid-cols-3 gap-4">
                <div>
                  <label className="block text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-1.5">
                    World Engram
                  </label>
                  <select
                    value={planWorld}
                    onChange={(e) => setPlanWorld(e.target.value)}
                    className="w-full px-3 py-2 text-xs font-mono bg-white dark:bg-black border border-neutral-200 dark:border-neutral-800"
                  >
                    {Object.keys(status?.worlds || { cluster_a: 0 }).map((w) => (
                      <option key={w} value={w}>
                        {w}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-1.5">
                    Horizon (steps)
                  </label>
                  <select
                    value={horizon}
                    onChange={(e) => setHorizon(Number(e.target.value))}
                    className="w-full px-3 py-2 text-xs font-mono bg-white dark:bg-black border border-neutral-200 dark:border-neutral-800"
                  >
                    {[1, 2, 3, 4].map((h) => (
                      <option key={h} value={h}>
                        H = {h}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex items-end">
                  <button
                    disabled={busy || !status?.initialized}
                    onClick={runRecommend}
                    className="w-full px-4 py-2 text-xs font-mono uppercase tracking-widest bg-black text-white dark:bg-white dark:text-black hover:opacity-80 disabled:opacity-40 cursor-pointer"
                  >
                    Recommend Action
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-1.5">
                  Current Observation X_t ({status?.in_dim ?? 8} numeric channels)
                </label>
                <input
                  value={obsText}
                  onChange={(e) => setObsText(e.target.value)}
                  className="w-full px-3 py-2 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800 focus:outline-none focus:border-black dark:focus:border-white"
                />
              </div>
            </div>

            {recResult && recResult.circuit_breaker_tripped && (
              <div className="p-6 border border-red-500/60 flex items-center justify-between">
                <div className="flex items-center gap-3 text-red-600 dark:text-red-400">
                  <AlertTriangle className="w-5 h-5" />
                  <div>
                    <div className="text-xs font-mono uppercase tracking-widest">Safe Fallback Required</div>
                    <div className="text-xs font-mono opacity-80 mt-0.5">
                      Circuit breaker is tripped ({recResult.reason}). Action transfer recommendations are locked.
                    </div>
                  </div>
                </div>
                <button
                  onClick={resetBreaker}
                  className="px-3.5 py-2 text-xs font-mono uppercase border border-red-500/60 text-red-500 cursor-pointer"
                >
                  Reset
                </button>
              </div>
            )}

            {recResult && !recResult.circuit_breaker_tripped && (
              <div className="grid md:grid-cols-3 gap-6">
                <div className="border border-neutral-200 dark:border-neutral-800 p-6 flex flex-col justify-between">
                  <div>
                    <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
                      Recommended Action
                    </div>
                    <div className="mt-3 text-5xl font-mono font-light">A{recResult.recommended_action}</div>
                  </div>
                  <div className="mt-6 space-y-1.5 text-xs font-mono text-neutral-500 border-t border-neutral-200 dark:border-neutral-900 pt-4">
                    <div>Plan Score: {recResult.best_score}</div>
                    <div>Step-0 dE: {recResult.predicted_step0_de}</div>
                    <div>Uncertainty: ±{recResult.predicted_step0_std}</div>
                    <div>Sequence: [{recResult.best_sequence?.join(' → ')}]</div>
                  </div>
                </div>

                <div className="md:col-span-2 border border-neutral-200 dark:border-neutral-800 p-6">
                  <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-4">
                    Risk-Adjusted Plan Score by Action
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={recResult.actions}>
                        <CartesianGrid stroke={gridColor} strokeDasharray="2 2" vertical={false} />
                        <XAxis
                          dataKey="action"
                          tickFormatter={(v) => `A${v}`}
                          stroke={strokeMuted}
                          tick={{ fontSize: 11, fontFamily: 'monospace' }}
                        />
                        <YAxis stroke={strokeMuted} tick={{ fontSize: 11, fontFamily: 'monospace' }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: tooltipBg,
                            border: `1px solid ${tooltipBorder}`,
                            fontSize: 11,
                            fontFamily: 'monospace',
                          }}
                        />
                        <Bar dataKey="plan_score" fill={strokePrimary} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 3: LINUX LIVE */}
        {tab === 'linux' && (
          <div className="space-y-6">
            <div className="border border-neutral-200 dark:border-neutral-800 p-5 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <Activity className="w-4 h-4" />
                <div>
                  <div className="text-xs font-mono uppercase tracking-widest">Live Linux /proc Telemetry</div>
                  <div className="text-[11px] font-mono text-neutral-500">
                    Phase: {linuxPhase} {latestLinux ? `· step ${latestLinux.step} · ${latestLinux.status}` : ''}
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {!linuxRunning ? (
                  <button
                    onClick={startLinuxStream}
                    className="px-4 py-2 text-xs font-mono uppercase tracking-wider bg-black text-white dark:bg-white dark:text-black inline-flex items-center gap-2 cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Start Watch
                  </button>
                ) : (
                  <>
                    <button
                      onClick={injectLinuxStress}
                      className="px-4 py-2 text-xs font-mono uppercase tracking-wider border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 inline-flex items-center gap-2 cursor-pointer"
                    >
                      <Zap className="w-3.5 h-3.5" />
                      Inject CPU Spike
                    </button>
                    <button
                      onClick={stopLinuxStream}
                      className="px-4 py-2 text-xs font-mono uppercase tracking-wider border border-red-500/50 text-red-500 inline-flex items-center gap-2 cursor-pointer"
                    >
                      <Square className="w-3.5 h-3.5" />
                      Stop
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="grid md:grid-cols-2 gap-6">
              <div className="border border-neutral-200 dark:border-neutral-800 p-6">
                <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-4">
                  CPU User (%) & Memory (%)
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={linuxTicks}>
                      <CartesianGrid stroke={gridColor} strokeDasharray="2 2" vertical={false} />
                      <XAxis dataKey="step" stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                      <YAxis domain={[0, 100]} stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: tooltipBg,
                          border: `1px solid ${tooltipBorder}`,
                          fontSize: 11,
                          fontFamily: 'monospace',
                        }}
                      />
                      <Line type="monotone" dataKey="cpu_u" stroke={strokePrimary} dot={false} strokeWidth={1.5} isAnimationActive={false} />
                      <Line type="monotone" dataKey="mem" stroke={strokeMuted} dot={false} strokeWidth={1} strokeDasharray="3 3" isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="border border-neutral-200 dark:border-neutral-800 p-6">
                <div className="flex items-center justify-between mb-4">
                  <span className="text-[10px] font-mono uppercase tracking-widest text-neutral-500">
                    Live CUSUM Circuit Breaker (h = 18.0)
                  </span>
                  {latestLinux && (
                    <span
                      className={`text-[10px] font-mono uppercase ${
                        latestLinux.tripped ? 'text-red-500' : 'text-emerald-500'
                      }`}
                    >
                      {latestLinux.tripped ? 'TRIPPED' : 'NOMINAL'}
                    </span>
                  )}
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={linuxTicks}>
                      <CartesianGrid stroke={gridColor} strokeDasharray="2 2" vertical={false} />
                      <XAxis dataKey="step" stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                      <YAxis stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: tooltipBg,
                          border: `1px solid ${tooltipBorder}`,
                          fontSize: 11,
                          fontFamily: 'monospace',
                        }}
                      />
                      <ReferenceLine y={18} stroke="#ef4444" strokeDasharray="4 4" />
                      <Line type="monotone" dataKey="cusum" stroke={strokePrimary} dot={false} strokeWidth={1.5} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: FINANCE LAB */}
        {tab === 'finance' && (
          <div className="space-y-6">
            <div className="border border-neutral-200 dark:border-neutral-800 p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-xs font-mono uppercase tracking-widest">Real OHLCV Regime-Break Lab</h2>
                <div className="flex flex-wrap gap-2">
                  <button
                    disabled={busy}
                    onClick={() => {
                      setFinPreset('spy_2018_2020')
                      setTrainStart('2018-01-01')
                      setTrainEnd('2019-06-30')
                      setWatchStart('2019-07-01')
                      setWatchEnd('2019-12-31')
                      runFinance('spy_2018_2020', '2018-01-01', '2019-06-30', '2019-07-01', '2019-12-31')
                    }}
                    className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer"
                  >
                    2019 Calm (SPY)
                  </button>
                  <button
                    disabled={busy}
                    onClick={() => {
                      setFinPreset('spy_2018_2020')
                      setTrainStart('2018-01-01')
                      setTrainEnd('2019-12-31')
                      setWatchStart('2020-01-01')
                      setWatchEnd('2020-04-30')
                      runFinance('spy_2018_2020', '2018-01-01', '2019-12-31', '2020-01-01', '2020-04-30')
                    }}
                    className="px-3 py-1.5 text-xs font-mono uppercase bg-black text-white dark:bg-white dark:text-black cursor-pointer"
                  >
                    2020 COVID Crash (SPY)
                  </button>
                  <button
                    disabled={busy}
                    onClick={() => {
                      setFinPreset('btc_2019_2021')
                      setTrainStart('2019-01-01')
                      setTrainEnd('2020-01-31')
                      setWatchStart('2020-02-01')
                      setWatchEnd('2020-06-30')
                      runFinance('btc_2019_2021', '2019-01-01', '2020-01-31', '2020-02-01', '2020-06-30')
                    }}
                    className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer"
                  >
                    2020 Crash (BTC)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                <input
                  value={trainStart}
                  onChange={(e) => setTrainStart(e.target.value)}
                  className="px-2.5 py-1.5 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800"
                  placeholder="Train start"
                />
                <input
                  value={trainEnd}
                  onChange={(e) => setTrainEnd(e.target.value)}
                  className="px-2.5 py-1.5 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800"
                  placeholder="Train end"
                />
                <input
                  value={watchStart}
                  onChange={(e) => setWatchStart(e.target.value)}
                  className="px-2.5 py-1.5 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800"
                  placeholder="Watch start"
                />
                <input
                  value={watchEnd}
                  onChange={(e) => setWatchEnd(e.target.value)}
                  className="px-2.5 py-1.5 text-xs font-mono bg-transparent border border-neutral-200 dark:border-neutral-800"
                  placeholder="Watch end"
                />
                <label className="px-3 py-1.5 text-xs font-mono uppercase border border-neutral-200 dark:border-neutral-800 hover:bg-neutral-100 dark:hover:bg-neutral-900 cursor-pointer inline-flex items-center justify-center gap-1.5">
                  <Upload className="w-3.5 h-3.5" />
                  Custom CSV
                  <input
                    type="file"
                    accept=".csv"
                    className="hidden"
                    onChange={(e) => e.target.files?.[0] && runFinance(undefined, undefined, undefined, undefined, undefined, e.target.files[0])}
                  />
                </label>
              </div>
            </div>

            {finResult && (
              <div className="space-y-6">
                <div className="p-5 border border-neutral-200 dark:border-neutral-800 flex flex-wrap items-center justify-between gap-4">
                  <div className="space-y-1">
                    <div className="text-xs font-mono uppercase tracking-widest">
                      {finResult.dataset} · Watch {finResult.watch_range}
                    </div>
                    <div className="text-xs font-mono text-neutral-500">
                      Baseline: {finResult.train_range} · Peak CUSUM: {finResult.peak_cusum}
                      {finResult.first_trip_date ? ` · First Trip: ${finResult.first_trip_date}` : ''}
                    </div>
                  </div>
                  <div
                    className={`flex items-center gap-2 px-3 py-1 text-xs font-mono uppercase tracking-widest border ${
                      finResult.tripped
                        ? 'border-red-500/50 text-red-600 dark:text-red-400'
                        : 'border-emerald-500/50 text-emerald-600 dark:text-emerald-400'
                    }`}
                  >
                    {finResult.tripped ? <AlertTriangle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                    {finResult.tripped ? `Tripped ${finResult.first_trip_date}` : 'Nominal'}
                  </div>
                </div>

                <div className="border border-neutral-200 dark:border-neutral-800 p-6">
                  <div className="text-[10px] font-mono uppercase tracking-widest text-neutral-500 mb-4">
                    CUSUM Regime-Break Curve (Threshold h = {finResult.threshold})
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={finResult.trace}>
                        <CartesianGrid stroke={gridColor} strokeDasharray="2 2" vertical={false} />
                        <XAxis dataKey="date" stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} minTickGap={24} />
                        <YAxis stroke={strokeMuted} tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: tooltipBg,
                            border: `1px solid ${tooltipBorder}`,
                            fontSize: 11,
                            fontFamily: 'monospace',
                          }}
                        />
                        <ReferenceLine y={finResult.threshold} stroke="#ef4444" strokeDasharray="4 4" />
                        {finResult.first_trip_date && (
                          <ReferenceLine x={finResult.first_trip_date} stroke="#ef4444" strokeWidth={1.5} />
                        )}
                        <Line type="monotone" dataKey="cusum" stroke={strokePrimary} dot={false} strokeWidth={1.5} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}
