import React, { useState } from 'react'
import ResultCard from '../components/ResultCard'

export default function SearchPage() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [searched, setSearched] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)

  const handleFile = (e) => {
    const f = e.target.files[0]
    if (f) {
      setFile(f)
      setPreview(URL.createObjectURL(f))
      setResults([])
      setSearched(false)
      setErrorMsg(null)
    }
  }

  const handleSearch = async () => {
    if (!file) return
    setLoading(true)
    setSearched(true)
    setErrorMsg(null)

    const form = new FormData()
    form.append('file', file)

    try {
      const res = await fetch('/api/search/', { method: 'POST', body: form })
      const data = await res.json()

      if (res.ok && data.status === 'success') {
        const filteredMatches = data.matches.filter(match => match.score >= 0.25)
        setResults(filteredMatches)
      } else {
        // Backend returned an error (e.g. no face detected)
        setErrorMsg(data.detail || 'Search failed. Please try a different image.')
        setResults([])
      }
    } catch (err) {
      console.error(err)
      setErrorMsg('Network error. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      {/* ── Upload Section ─────────────────── */}
      <div className="backdrop-blur-xl bg-white/5 border border-white/10 rounded-2xl p-8 mb-8">
        <h2 className="text-xl font-bold mb-1">Search by Face</h2>
        <p className="text-gray-400 text-sm mb-6">
          Upload a photo with a <span className="text-cyan-300 font-medium">clearly visible face</span> to
          find where this person was seen across all cameras.
        </p>

        <div className="flex flex-col sm:flex-row gap-6 items-start">
          {/* Drop zone */}
          <label className="relative flex-shrink-0 w-48 h-56 rounded-xl border-2 border-dashed border-white/20 hover:border-cyan-400 transition-colors cursor-pointer overflow-hidden bg-black/30 flex items-center justify-center group">
            <input type="file" accept="image/*" onChange={handleFile} className="hidden" />
            {preview ? (
              <img src={preview} alt="query" className="w-full h-full object-cover" />
            ) : (
              <div className="text-center p-4">
                <svg className="mx-auto w-10 h-10 text-gray-500 group-hover:text-cyan-400 transition-colors mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M12 4v16m8-8H4" /></svg>
                <span className="text-xs text-gray-500">Click to upload</span>
              </div>
            )}
          </label>

          {/* Search button */}
          <div className="flex flex-col gap-3 justify-center pt-4">
            <button
              onClick={handleSearch}
              disabled={!file || loading}
              className="bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-40 text-white font-semibold py-3 px-8 rounded-xl shadow-lg shadow-blue-500/20 transition-all transform active:scale-95 cursor-pointer disabled:cursor-not-allowed"
            >
              {loading ? 'Searching…' : 'Search All Cameras'}
            </button>
            {file && <span className="text-xs text-gray-500">{file.name}</span>}
            <p className="text-[11px] text-gray-600 max-w-xs">
              Uses ArcFace to extract a face embedding and match against the FAISS index.
            </p>
          </div>
        </div>
      </div>

      {/* ── Results Grid ───────────────────── */}
      {searched && (
        <div>
          <h3 className="text-lg font-bold mb-4">
            {loading ? 'Searching…' : `${results.length} Match${results.length !== 1 ? 'es' : ''} Found`}
          </h3>

          {/* Error message (e.g. no face detected) */}
          {errorMsg && !loading && (
            <div className="mb-6 p-4 rounded-xl border border-amber-500/30 bg-amber-500/10">
              <p className="text-amber-300 text-sm flex items-center gap-2">
                <span>⚠️</span> {errorMsg}
              </p>
              <p className="text-gray-500 text-xs mt-2">
                Tip: Use a clear, front-facing photo where the face is at least 30×30 pixels.
              </p>
            </div>
          )}

          {results.length === 0 && !loading && !errorMsg && (
            <div className="text-center py-16 text-gray-500">
              <p className="text-4xl mb-2">🚫</p>
              <p>No matches found in the database. Try ingesting some CCTV footage first.</p>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {results.map((r, i) => (
              <ResultCard
                key={i}
                result={r}
                queryFilename={file?.name || ''}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
