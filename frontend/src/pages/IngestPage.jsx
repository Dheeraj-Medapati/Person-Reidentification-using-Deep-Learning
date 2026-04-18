import React, { useState, useRef, useEffect, useCallback } from 'react'

/* ════════════════════════════════════════════════════════
   Filename → camera_id + location parser
   ════════════════════════════════════════════════════════ */
function parseFilename(filename) {
  const base = filename.replace(/\.[^.]+$/, '')
  const tokens = base.split(/[_\-]+/)

  if (tokens.length >= 2) {
    const camIdx = tokens.findIndex(
      (t) => /cam/i.test(t) || /^[A-Z]{2,}\d+$/.test(t)
    )
    if (camIdx !== -1) {
      const camToken = tokens[camIdx]
      const locTokens = tokens.filter((_, i) => i !== camIdx)
      return {
        camera_id: camToken,
        location: locTokens.join(' ').replace(/\b\w/g, (c) => c.toUpperCase()),
      }
    }
    return {
      camera_id: tokens[tokens.length - 1],
      location: tokens.slice(0, -1).join(' ').replace(/\b\w/g, (c) => c.toUpperCase()),
    }
  }
  return { camera_id: 'UNKNOWN', location: base }
}

/* ════════════════════════════════════════════════════════
   Main Component
   ════════════════════════════════════════════════════════ */
export default function IngestPage() {
  const [mode, setMode] = useState('single') // 'single' | 'batch'

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* ── Mode Toggle ───────────────────────── */}
      <div className="flex gap-2 backdrop-blur-xl bg-white/5 border border-white/10 rounded-xl p-1.5 w-fit">
        <button
          onClick={() => setMode('single')}
          className={`px-5 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer flex items-center gap-2 ${
            mode === 'single'
              ? 'bg-gradient-to-r from-emerald-500/20 to-cyan-500/20 text-white border border-emerald-500/30 shadow-lg shadow-emerald-500/10'
              : 'text-gray-400 hover:text-white hover:bg-white/5'
          }`}
        >
          📹 Single Video
        </button>
        <button
          onClick={() => setMode('batch')}
          className={`px-5 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer flex items-center gap-2 ${
            mode === 'batch'
              ? 'bg-gradient-to-r from-purple-500/20 to-pink-500/20 text-white border border-purple-500/30 shadow-lg shadow-purple-500/10'
              : 'text-gray-400 hover:text-white hover:bg-white/5'
          }`}
        >
          📁 Batch Upload
        </button>
      </div>

      {mode === 'single' ? <SingleMode /> : <BatchMode />}
    </div>
  )
}

/* ════════════════════════════════════════════════════════
   Job status polling hook
   ════════════════════════════════════════════════════════ */
function useJobPoller(jobId, onUpdate, onComplete) {
  const intervalRef = useRef(null)

  useEffect(() => {
    if (!jobId) return

    const poll = async () => {
      try {
        const res = await fetch(`/api/ingest/status/${jobId}`)
        const data = await res.json()
        onUpdate(data)
        if (data.state === 'done' || data.state === 'error') {
          clearInterval(intervalRef.current)
          onComplete(data)
        }
      } catch (err) {
        console.error('Poll error:', err)
      }
    }

    // Start polling every 2 seconds
    poll() // immediate first check
    intervalRef.current = setInterval(poll, 2000)

    return () => clearInterval(intervalRef.current)
  }, [jobId]) // eslint-disable-line react-hooks/exhaustive-deps
}

/* ════════════════════════════════════════════════════════
   SINGLE MODE — manual input with background processing
   ════════════════════════════════════════════════════════ */
function SingleMode() {
  const [file, setFile] = useState(null)
  const [cameraId, setCameraId] = useState('')
  const [location, setLocation] = useState('')
  const [uploading, setUploading] = useState(false)
  const [jobId, setJobId] = useState(null)
  const [jobStatus, setJobStatus] = useState(null)
  const [result, setResult] = useState(null)

  useJobPoller(
    jobId,
    (data) => setJobStatus(data),
    (data) => {
      if (data.state === 'done') {
        setResult(data.result)
      } else if (data.state === 'error') {
        setResult({ status: 'error', detail: data.error })
      }
      setJobId(null) // stop polling
    }
  )

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!file || !cameraId || !location) return

    setUploading(true)
    setResult(null)
    setJobStatus(null)

    const form = new FormData()
    form.append('file', file)
    form.append('camera_id', cameraId)
    form.append('location', location)

    try {
      const res = await fetch('/api/ingest/', { method: 'POST', body: form })
      const data = await res.json()
      if (data.status === 'processing') {
        setJobId(data.job_id)
      } else {
        setResult(data)
      }
    } catch (err) {
      console.error(err)
      setResult({ status: 'error', detail: err.message })
    } finally {
      setUploading(false)
    }
  }

  const isProcessing = !!jobId

  return (
    <div className="backdrop-blur-xl bg-white/5 border border-white/10 rounded-2xl p-8">
      <div className="flex items-start gap-4 mb-6">
        <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 flex items-center justify-center text-2xl shrink-0 shadow-lg shadow-emerald-500/20">
          📹
        </div>
        <div>
          <h2 className="text-xl font-bold mb-1">Ingest Single Video</h2>
          <p className="text-gray-400 text-sm">Upload a video — processing runs in the background. You can search while it's working.</p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        {/* Video upload */}
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-1">Video File</label>
          <label className="block w-full rounded-xl border-2 border-dashed border-white/20 hover:border-cyan-400 transition-colors cursor-pointer p-6 text-center bg-black/20">
            <input type="file" accept="video/*" onChange={e => setFile(e.target.files[0])} className="hidden" />
            {file ? (
              <div>
                <span className="text-cyan-400 font-mono text-sm">{file.name}</span>
                <p className="text-gray-500 text-xs mt-1">{(file.size / (1024 * 1024)).toFixed(1)} MB</p>
              </div>
            ) : (
              <span className="text-gray-500 text-sm">Click to select a video file (.mp4, .avi, etc.)</span>
            )}
          </label>
        </div>

        {/* Camera ID */}
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-1">Camera ID</label>
          <input
            type="text"
            value={cameraId}
            onChange={e => setCameraId(e.target.value)}
            placeholder="e.g. CAM-01"
            className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white placeholder-gray-600 focus:outline-none focus:border-cyan-500 transition-colors"
          />
        </div>

        {/* Location */}
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-1">Location</label>
          <input
            type="text"
            value={location}
            onChange={e => setLocation(e.target.value)}
            placeholder="e.g. Main Entrance, Building A"
            className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white placeholder-gray-600 focus:outline-none focus:border-cyan-500 transition-colors"
          />
        </div>

        <button
          type="submit"
          disabled={!file || !cameraId || !location || uploading || isProcessing}
          className="w-full bg-gradient-to-r from-emerald-500 to-cyan-600 hover:from-emerald-400 hover:to-cyan-500 disabled:opacity-40 text-white font-semibold py-3 rounded-xl shadow-lg shadow-green-500/20 transition-all transform active:scale-95 cursor-pointer disabled:cursor-not-allowed"
        >
          {uploading ? 'Uploading…' : isProcessing ? 'Processing in background…' : 'Upload & Process'}
        </button>
      </form>

      {/* Live status while processing */}
      {isProcessing && jobStatus && (
        <div className="mt-6 p-4 rounded-xl border border-amber-500/30 bg-amber-500/10">
          <div className="flex items-center gap-3 mb-2">
            <Spinner />
            <p className="font-bold text-amber-400 text-sm">Processing in background…</p>
          </div>
          <p className="text-gray-300 text-xs">
            Duration: <span className="font-mono text-white">{jobStatus.duration_sec?.toFixed(1) ?? '—'}s</span>
            {' · '}Total indexed: <span className="font-mono text-white">{jobStatus.total_indexed ?? '—'}</span>
          </p>
          <p className="text-gray-500 text-xs mt-1">You can switch tabs and search while this runs.</p>
        </div>
      )}

      {/* Final result */}
      {result && !isProcessing && (
        <div className={`mt-6 p-4 rounded-xl border ${result.status === 'success' ? 'border-emerald-500/30 bg-emerald-500/10' : 'border-red-500/30 bg-red-500/10'}`}>
          {result.status === 'success' ? (
            <div className="space-y-1 text-sm">
              <p className="font-bold text-emerald-400">✅ Processing Complete</p>
              <p className="text-gray-300">Frames processed: <span className="text-white font-mono">{result.frames_processed}</span></p>
              <p className="text-gray-300">Persons indexed:  <span className="text-white font-mono">{result.persons_indexed}</span></p>
              <p className="text-gray-300">Camera: <span className="text-white font-mono">{result.camera_id}</span> · Location: <span className="text-white font-mono">{result.location}</span></p>
            </div>
          ) : (
            <p className="text-red-400 text-sm">❌ {result.detail || 'Unknown error'}</p>
          )}
        </div>
      )}
    </div>
  )
}

/* ════════════════════════════════════════════════════════
   BATCH MODE — multi-file with background processing
   ════════════════════════════════════════════════════════ */
function BatchMode() {
  const [queue, setQueue] = useState([])
  const [processing, setProcessing] = useState(false)
  const fileInputRef = useRef(null)
  const pollIntervalsRef = useRef({})

  // Cleanup all polling intervals on unmount
  useEffect(() => {
    return () => {
      Object.values(pollIntervalsRef.current).forEach(clearInterval)
    }
  }, [])

  const handleFiles = (e) => {
    const files = Array.from(e.target.files)
    if (!files.length) return

    const newItems = files.map((file) => {
      const parsed = parseFilename(file.name)
      return {
        file,
        camera_id: parsed.camera_id,
        location: parsed.location,
        status: 'pending',  // pending | uploading | processing | done | error
        job_id: null,
        result: null,
        jobStatus: null,
      }
    })

    setQueue((prev) => [...prev, ...newItems])
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const updateItem = useCallback((idx, patch) => {
    setQueue((prev) => prev.map((item, i) => (i === idx ? { ...item, ...patch } : item)))
  }, [])

  const removeItem = (idx) => {
    if (queue[idx]?.status === 'uploading' || queue[idx]?.status === 'processing') return
    // Clear any polling interval
    if (pollIntervalsRef.current[idx]) {
      clearInterval(pollIntervalsRef.current[idx])
      delete pollIntervalsRef.current[idx]
    }
    setQueue((prev) => prev.filter((_, i) => i !== idx))
  }

  const clearDone = () => {
    setQueue((prev) => prev.filter((item) => item.status !== 'done' && item.status !== 'error'))
  }

  const startPolling = useCallback((idx, jobId) => {
    const poll = async () => {
      try {
        const res = await fetch(`/api/ingest/status/${jobId}`)
        const data = await res.json()
        updateItem(idx, { jobStatus: data })
        if (data.state === 'done') {
          clearInterval(pollIntervalsRef.current[idx])
          delete pollIntervalsRef.current[idx]
          updateItem(idx, { status: 'done', result: data.result })
        } else if (data.state === 'error') {
          clearInterval(pollIntervalsRef.current[idx])
          delete pollIntervalsRef.current[idx]
          updateItem(idx, { status: 'error', result: { detail: data.error } })
        }
      } catch (err) {
        console.error('Poll error:', err)
      }
    }
    poll() // immediate
    pollIntervalsRef.current[idx] = setInterval(poll, 2000)
  }, [updateItem])

  const processQueue = async () => {
    setProcessing(true)

    for (let i = 0; i < queue.length; i++) {
      if (queue[i].status !== 'pending') continue

      updateItem(i, { status: 'uploading' })

      const item = queue[i]
      const form = new FormData()
      form.append('file', item.file)
      form.append('camera_id', item.camera_id)
      form.append('location', item.location)

      try {
        const res = await fetch('/api/ingest/', { method: 'POST', body: form })
        const data = await res.json()
        if (data.status === 'processing' && data.job_id) {
          // Upload succeeded, now poll for background processing
          updateItem(i, { status: 'processing', job_id: data.job_id })
          startPolling(i, data.job_id)
        } else if (data.status === 'success') {
          // Unlikely with new API but handle gracefully
          updateItem(i, { status: 'done', result: data })
        } else {
          updateItem(i, { status: 'error', result: data })
        }
      } catch (err) {
        updateItem(i, { status: 'error', result: { detail: err.message } })
      }
    }

    setProcessing(false)
  }

  const pendingCount = queue.filter((q) => q.status === 'pending').length
  const doneCount = queue.filter((q) => q.status === 'done').length
  const errorCount = queue.filter((q) => q.status === 'error').length
  const activeCount = queue.filter((q) => q.status === 'uploading' || q.status === 'processing').length

  const statusIcon = {
    pending: '⏳',
    uploading: '📤',
    processing: '⚙️',
    done: '✅',
    error: '❌',
  }

  return (
    <>
      {/* ── Upload Section ─────────────────────── */}
      <div className="backdrop-blur-xl bg-white/5 border border-white/10 rounded-2xl p-8">
        <div className="flex items-start gap-4 mb-6">
          <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center text-2xl shrink-0 shadow-lg shadow-purple-500/20">
            📁
          </div>
          <div>
            <h2 className="text-xl font-bold mb-1">Batch Upload Videos</h2>
            <p className="text-gray-400 text-sm leading-relaxed">
              Select multiple videos at once. <span className="text-cyan-300 font-medium">Camera ID</span> and{' '}
              <span className="text-cyan-300 font-medium">Location</span> are auto-parsed from the filename
              (e.g. <code className="text-xs bg-white/10 px-1.5 py-0.5 rounded font-mono">MainEntrance_CAM01.mp4</code>).
              You can edit them before processing. <span className="text-emerald-300 font-medium">Search works while videos process in the background.</span>
            </p>
          </div>
        </div>

        {/* Drop zone */}
        <label className="group block w-full rounded-xl border-2 border-dashed border-white/20 hover:border-purple-400 transition-colors cursor-pointer p-10 text-center bg-black/20 mb-6">
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            multiple
            onChange={handleFiles}
            className="hidden"
          />
          <svg className="mx-auto w-12 h-12 text-gray-500 group-hover:text-purple-400 transition-colors mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M12 4v16m8-8H4" />
          </svg>
          <p className="text-gray-400 group-hover:text-purple-300 text-sm font-medium transition-colors">
            Click to select video files — or drag &amp; drop
          </p>
          <p className="text-gray-600 text-xs mt-1">
            Supports .mp4, .avi, .mkv, .mov — select multiple at once
          </p>
        </label>

        {/* Action bar */}
        {queue.length > 0 && (
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={processQueue}
              disabled={processing || pendingCount === 0}
              className="bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 disabled:opacity-40 text-white font-semibold py-3 px-8 rounded-xl shadow-lg shadow-purple-500/20 transition-all transform active:scale-95 cursor-pointer disabled:cursor-not-allowed flex items-center gap-2"
            >
              {processing ? (
                <>
                  <Spinner /> Uploading…
                </>
              ) : (
                <>🚀 Process {pendingCount} Video{pendingCount !== 1 ? 's' : ''}</>
              )}
            </button>

            {(doneCount > 0 || errorCount > 0) && (
              <button
                onClick={clearDone}
                className="text-gray-400 hover:text-white text-sm px-4 py-2 rounded-lg bg-white/5 hover:bg-white/10 transition-all cursor-pointer"
              >
                Clear finished
              </button>
            )}

            <div className="ml-auto flex gap-4 text-xs">
              {pendingCount > 0 && <span className="text-gray-400">⏳ {pendingCount} pending</span>}
              {activeCount > 0 && <span className="text-amber-400">⚙️ {activeCount} processing</span>}
              {doneCount > 0 && <span className="text-emerald-400">✅ {doneCount} done</span>}
              {errorCount > 0 && <span className="text-red-400">❌ {errorCount} failed</span>}
            </div>
          </div>
        )}
      </div>

      {/* ── Video Queue ────────────────────────── */}
      {queue.length > 0 && (
        <div className="space-y-3">
          {queue.map((item, idx) => (
            <div
              key={idx}
              className={`backdrop-blur-lg border rounded-xl overflow-hidden transition-all ${
                item.status === 'uploading' || item.status === 'processing'
                  ? 'bg-amber-500/5 border-amber-500/30 shadow-lg shadow-amber-500/5'
                  : item.status === 'done'
                  ? 'bg-emerald-500/5 border-emerald-500/20'
                  : item.status === 'error'
                  ? 'bg-red-500/5 border-red-500/20'
                  : 'bg-white/5 border-white/10'
              }`}
            >
              <div className="p-5">
                {/* File header */}
                <div className="flex items-center gap-3 mb-4">
                  <span className="text-xl">{statusIcon[item.status]}</span>
                  <div className="flex-1 min-w-0">
                    <p className="font-mono text-sm text-white truncate">{item.file.name}</p>
                    <p className="text-xs text-gray-500">
                      {(item.file.size / (1024 * 1024)).toFixed(1)} MB
                      {item.job_id && <span className="ml-2 text-gray-600">Job: {item.job_id}</span>}
                    </p>
                  </div>
                  {item.status === 'pending' && (
                    <button
                      onClick={() => removeItem(idx)}
                      className="text-gray-500 hover:text-red-400 transition-colors text-lg cursor-pointer px-2"
                      title="Remove"
                    >
                      ✕
                    </button>
                  )}
                  {item.status === 'uploading' && (
                    <span className="text-amber-400 text-xs font-medium animate-pulse">Uploading…</span>
                  )}
                  {item.status === 'processing' && (
                    <span className="text-amber-400 text-xs font-medium animate-pulse">Processing in background…</span>
                  )}
                </div>

                {/* Editable fields (only when pending) */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] uppercase tracking-wider text-gray-500 mb-1">
                      Camera ID
                    </label>
                    {item.status === 'pending' ? (
                      <input
                        type="text"
                        value={item.camera_id}
                        onChange={(e) => updateItem(idx, { camera_id: e.target.value })}
                        className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-cyan-500 transition-colors font-mono"
                      />
                    ) : (
                      <p className="text-sm text-white font-mono bg-white/5 rounded-lg px-3 py-2 border border-white/5">
                        {item.camera_id}
                      </p>
                    )}
                  </div>
                  <div>
                    <label className="block text-[11px] uppercase tracking-wider text-gray-500 mb-1">
                      Location
                    </label>
                    {item.status === 'pending' ? (
                      <input
                        type="text"
                        value={item.location}
                        onChange={(e) => updateItem(idx, { location: e.target.value })}
                        className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-cyan-500 transition-colors"
                      />
                    ) : (
                      <p className="text-sm text-white bg-white/5 rounded-lg px-3 py-2 border border-white/5">
                        {item.location}
                      </p>
                    )}
                  </div>
                </div>

                {/* Live progress while processing */}
                {item.status === 'processing' && item.jobStatus && (
                  <div className="mt-3 text-xs text-gray-400">
                    Duration: <span className="font-mono text-white">{item.jobStatus.duration_sec?.toFixed(1) ?? '—'}s</span>
                    {' · '}Total indexed: <span className="font-mono text-white">{item.jobStatus.total_indexed ?? '—'}</span>
                    <p className="text-gray-600 mt-1">💡 You can search while this processes.</p>
                  </div>
                )}

                {/* Result summary */}
                {item.status === 'done' && item.result && (
                  <div className="mt-4 grid grid-cols-2 sm:grid-cols-3 gap-3">
                    <MiniStat label="Frames" value={item.result.frames_processed} />
                    <MiniStat label="Persons Indexed" value={item.result.persons_indexed} />
                    <MiniStat label="Status" value="Indexed" color="text-emerald-400" />
                  </div>
                )}

                {item.status === 'error' && item.result && (
                  <p className="mt-3 text-red-400 text-xs font-mono bg-red-500/10 rounded-lg p-3">
                    {item.result.detail || 'Processing failed'}
                  </p>
                )}
              </div>

              {/* Processing animation bar */}
              {(item.status === 'uploading' || item.status === 'processing') && (
                <div className="h-1 w-full bg-white/5 overflow-hidden">
                  <div className="h-full bg-gradient-to-r from-amber-400 to-purple-400 animate-progress-indeterminate" />
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* ── Empty state ────────────────────────── */}
      {queue.length === 0 && (
        <div className="text-center py-12 text-gray-600">
          <p className="text-4xl mb-3">📁</p>
          <p className="text-sm">No videos queued. Select files above to get started.</p>
        </div>
      )}
    </>
  )
}

/* ════════════════════════════════════════════════════════
   Sub-components
   ════════════════════════════════════════════════════════ */

function MiniStat({ label, value, color = 'text-white' }) {
  return (
    <div className="bg-white/5 rounded-lg p-2.5 text-center">
      <p className={`text-sm font-bold ${color}`}>{value}</p>
      <p className="text-[10px] uppercase tracking-wider text-gray-500 mt-0.5">{label}</p>
    </div>
  )
}

function Spinner() {
  return (
    <svg
      className="animate-spin h-5 w-5 text-white"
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
