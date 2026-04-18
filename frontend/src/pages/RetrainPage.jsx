import React, { useState, useEffect, useRef } from 'react'

export default function RetrainPage({ isActive }) {
  const [state, setState] = useState('idle') // idle | reindexing | done | error
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [duration, setDuration] = useState(null)
  const [systemStats, setSystemStats] = useState(null)
  const pollRef = useRef(null)

  // Fetch system stats on mount
  useEffect(() => {
    fetchStats()
    return () => clearInterval(pollRef.current)
  }, [])

  // Refetch when tab becomes active
  useEffect(() => {
    if (isActive) {
      fetchStats()
    }
  }, [isActive])

  const fetchStats = async () => {
    try {
      const res = await fetch('/api/stats/')
      const data = await res.json()
      setSystemStats(data)
    } catch (err) {
      console.error('Failed to fetch stats', err)
    }
  }

  const startReindexing = async () => {
    setState('reindexing')
    setResult(null)
    setError(null)
    setDuration(null)

    try {
      const res = await fetch('/api/retrain/start', { method: 'POST' })
      const data = await res.json()

      if (data.status === 'already_running') {
        // Already running — just start polling
      }

      // Start polling for status
      pollRef.current = setInterval(pollStatus, 1500)
    } catch (err) {
      setState('error')
      setError(err.message)
    }
  }

  const pollStatus = async () => {
    try {
      const res = await fetch('/api/retrain/status')
      const data = await res.json()
      setDuration(data.duration_sec)

      if (data.state === 'done') {
        clearInterval(pollRef.current)
        setState('done')
        setResult(data.result)
        fetchStats() // refresh stats
      } else if (data.state === 'error') {
        clearInterval(pollRef.current)
        setState('error')
        setError(data.error)
      }
    } catch (err) {
      console.error('Poll failed', err)
    }
  }

  const canReindex = systemStats && systemStats.crops_saved > 0

  return (
    <div className="space-y-8">
      {/* ── Header Card ─────────────────────── */}
      <div className="backdrop-blur-xl bg-white/5 border border-white/10 rounded-2xl p-8">
        <div className="flex items-start gap-4 mb-6">
          <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center text-2xl shrink-0 shadow-lg shadow-purple-500/20">
            🧠
          </div>
          <div>
            <h2 className="text-xl font-bold mb-1">Re-Index Embeddings</h2>
            <p className="text-gray-400 text-sm leading-relaxed">
              Re-embed all saved face crops using the{' '}
              <span className="text-purple-300 font-medium">ArcFace</span> recognition model
              and rebuild the FAISS index. Useful after cleaning up crops,
              adjusting quality thresholds, or upgrading the model.
            </p>
          </div>
        </div>

        {/* ── Architecture Info ─────────────── */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-8">
          <InfoTile label="Detector" value="RetinaFace" sub="SCRFD backbone" />
          <InfoTile label="Recognizer" value="ArcFace" sub="w600k_r50 (512-dim)" />
          <InfoTile label="Index" value="FAISS" sub="Inner Product (cosine)" />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-8">
          <InfoTile label="Min Face Size" value="30×30 px" sub="quality filter" />
          <InfoTile label="Det Threshold" value="0.60" sub="confidence gate" />
          <InfoTile label="Best Crop" value="Top 1 of 5" sub="per track selection" />
        </div>

        {/* ── System Stats ───────────────── */}
        {systemStats && (
          <div className="bg-white/5 border border-white/10 rounded-xl p-5 mb-6">
            <h3 className="text-sm font-semibold text-gray-300 mb-3 flex items-center gap-2">
              <span>📊</span> Current Index
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <StatTile label="Persons Indexed" value={systemStats.persons_indexed} color="text-white" />
              <StatTile label="Crops Saved" value={systemStats.crops_saved} color="text-cyan-300" />
              <StatTile label="Videos" value={systemStats.videos_uploaded} color="text-emerald-400" />
              <StatTile
                label="Feedback"
                value={systemStats.feedback?.total ?? 0}
                color="text-purple-300"
              />
            </div>
          </div>
        )}

        {/* ── Reindex Button ───────────────── */}
        <button
          id="reindex-button"
          onClick={startReindexing}
          disabled={state === 'reindexing' || !canReindex}
          className={`w-full sm:w-auto bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 disabled:opacity-40 text-white font-bold py-4 px-10 rounded-xl shadow-lg shadow-purple-500/25 transition-all transform active:scale-95 cursor-pointer disabled:cursor-not-allowed text-base flex items-center gap-3 justify-center ${
            state === 'reindexing' ? 'animate-pulse' : ''
          }`}
        >
          {state === 'reindexing' ? (
            <>
              <Spinner /> Re-indexing…
            </>
          ) : (
            <>🔄 Re-Index All Crops</>
          )}
        </button>

        {!canReindex && (
          <p className="text-yellow-400/80 text-xs mt-3">
            ⚠️ No crop images found. Ingest CCTV footage first to generate face crops.
          </p>
        )}
      </div>

      {/* ── Processing Status Card ─────────── */}
      {state === 'reindexing' && (
        <div className="backdrop-blur-xl bg-white/5 border border-purple-500/30 rounded-2xl p-8 animate-pulse-subtle">
          <div className="flex items-center gap-4">
            <Spinner size={8} />
            <div>
              <h3 className="text-lg font-bold text-purple-300">Re-indexing in progress…</h3>
              <p className="text-gray-400 text-sm">
                Re-embedding all face crops with ArcFace and rebuilding the FAISS index.
                {duration != null && <span className="ml-2 font-mono text-purple-300">{duration}s elapsed</span>}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* ── Success Card ─────────────────── */}
      {state === 'done' && result && (
        <div className="backdrop-blur-xl bg-emerald-500/5 border border-emerald-500/30 rounded-2xl p-8">
          <div className="flex items-center gap-3 mb-5">
            <span className="text-3xl">✅</span>
            <div>
              <h3 className="text-lg font-bold text-emerald-300">Re-indexing Complete!</h3>
              <p className="text-gray-400 text-sm">
                All crops have been re-embedded with ArcFace and the FAISS index has been rebuilt.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
            <ResultTile label="Crops Re-indexed" value={result.crops_reindexed} />
            <ResultTile label="Crops Skipped" value={result.crops_skipped} />
            <ResultTile label="Duration" value={duration != null ? `${duration}s` : '—'} />
          </div>
        </div>
      )}

      {/* ── Error Card ───────────────────── */}
      {state === 'error' && (
        <div className="backdrop-blur-xl bg-red-500/5 border border-red-500/30 rounded-2xl p-8">
          <div className="flex items-center gap-3 mb-2">
            <span className="text-3xl">❌</span>
            <h3 className="text-lg font-bold text-red-300">Re-indexing Failed</h3>
          </div>
          <p className="text-red-400/80 font-mono text-sm bg-red-500/10 rounded-lg p-4 mt-2 break-all">
            {error}
          </p>
        </div>
      )}
    </div>
  )
}

/* ── Sub-components ─────────────────────────────────── */

function InfoTile({ label, value, sub }) {
  return (
    <div className="bg-white/5 border border-white/10 rounded-xl p-4 text-center">
      <p className="text-[11px] uppercase tracking-wider text-gray-500 mb-1">{label}</p>
      <p className="text-lg font-bold text-white">{value}</p>
      <p className="text-xs text-gray-500 mt-0.5">{sub}</p>
    </div>
  )
}

function StatTile({ label, value, color }) {
  return (
    <div className="text-center">
      <p className={`text-2xl font-bold ${color}`}>{value}</p>
      <p className="text-[11px] uppercase tracking-wider text-gray-500 mt-1">{label}</p>
    </div>
  )
}

function ResultTile({ label, value }) {
  return (
    <div className="bg-white/5 border border-emerald-500/10 rounded-lg p-3 text-center">
      <p className="text-xs text-gray-500 mb-1">{label}</p>
      <p className="text-sm font-bold text-emerald-300">{value}</p>
    </div>
  )
}

function Spinner({ size = 5 }) {
  return (
    <svg
      className={`animate-spin h-${size} w-${size} text-purple-400`}
      style={{ width: size * 4, height: size * 4 }}
      xmlns="http://www.w3.org/2000/svg"
      fill="none"
      viewBox="0 0 24 24"
    >
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
      />
    </svg>
  )
}
