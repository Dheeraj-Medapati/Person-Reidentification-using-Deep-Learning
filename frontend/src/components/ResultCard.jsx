import React, { useState } from 'react'

export default function ResultCard({ result, queryFilename }) {
  const { score, metadata, id } = result
  const { camera_id, location, timestamp_sec, crop_url, track_id, video_source, det_score } = metadata
  const [feedback, setFeedback] = useState(null) // 'up' | 'down' | null

  const submitFeedback = async (isCorrect) => {
    const val = isCorrect ? 'up' : 'down'
    setFeedback(val)

    try {
      await fetch('/api/feedback/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          result_id: id,
          query_filename: queryFilename,
          crop_filename: crop_url?.split('/').pop() || '',
          is_correct: isCorrect,
        }),
      })
    } catch (err) {
      console.error('Feedback failed', err)
    }
  }

  // Convert seconds to mm:ss
  const formatTime = (sec) => {
    const m = Math.floor(sec / 60)
    const s = Math.floor(sec % 60)
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
  }

  // Color similarity score
  const scoreColor = score >= 0.6 ? 'text-emerald-400' : score >= 0.4 ? 'text-amber-400' : 'text-red-400'

  return (
    <div className="backdrop-blur-lg bg-white/5 border border-white/10 rounded-xl overflow-hidden hover:border-cyan-500/40 transition-all group">
      {/* Crop image */}
      <div className="w-full h-52 bg-black/40 flex items-center justify-center overflow-hidden">
        <img
          src={crop_url}
          alt={`Person ${track_id}`}
          className="h-full object-cover group-hover:scale-105 transition-transform duration-300"
          onError={(e) => { e.target.style.display = 'none' }}
        />
      </div>

      {/* Info */}
      <div className="p-4 space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-xs font-mono bg-cyan-500/20 text-cyan-300 px-2 py-0.5 rounded-full">
            {camera_id}
          </span>
          <span className={`text-xs font-mono font-semibold ${scoreColor}`}>
            {(score * 100).toFixed(1)}% match
          </span>
        </div>

        <p className="text-sm text-gray-300 flex items-center gap-1">
          <span>📍</span> {location}
        </p>
        <p className="text-sm text-gray-300 flex items-center gap-1">
          <span>⏱️</span> {formatTime(timestamp_sec)} into <span className="font-mono text-xs text-gray-500 truncate">{video_source}</span>
        </p>

        {/* Detection confidence badge */}
        {det_score != null && (
          <p className="text-xs text-gray-500 flex items-center gap-1">
            <span>🎯</span> Face confidence: <span className="font-mono text-gray-400">{Number(det_score).toFixed(0)}%</span>
          </p>
        )}

        {/* Feedback buttons — click again to change */}
        <div className="flex gap-2 pt-2 border-t border-white/10 mt-2">
          <button
            onClick={() => submitFeedback(true)}
            disabled={feedback === 'up'}
            className={`flex-1 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              feedback === 'up'
                ? 'bg-emerald-500/30 text-emerald-300 border border-emerald-500/40'
                : feedback === 'down'
                  ? 'bg-white/5 hover:bg-emerald-500/20 text-gray-500 hover:text-emerald-300 border border-white/10'
                  : 'bg-white/5 hover:bg-emerald-500/20 text-gray-400 hover:text-emerald-300 border border-white/10'
            }`}
          >
            👍 Correct
          </button>
          <button
            onClick={() => submitFeedback(false)}
            disabled={feedback === 'down'}
            className={`flex-1 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              feedback === 'down'
                ? 'bg-red-500/30 text-red-300 border border-red-500/40'
                : feedback === 'up'
                  ? 'bg-white/5 hover:bg-red-500/20 text-gray-500 hover:text-red-300 border border-white/10'
                  : 'bg-white/5 hover:bg-red-500/20 text-gray-400 hover:text-red-300 border border-white/10'
            }`}
          >
            👎 Wrong
          </button>
        </div>
      </div>
    </div>
  )
}
