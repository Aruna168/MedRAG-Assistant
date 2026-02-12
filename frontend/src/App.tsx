import { useMemo, useState } from 'react'
import axios from 'axios'

type Message = {
  role: 'user' | 'assistant'
  text: string
  sources?: string[]
  contexts?: string[]
}

const DOMAINS = [
  'general',
  'cardiology',
  'nephrology',
  'dentistry',
  'gastrology',
]

export default function App() {
  const [query, setQuery] = useState('')
  const [domain, setDomain] = useState('general')
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(false)

  const canAsk = useMemo(() => query.trim().length > 0 && !loading, [query, loading])

  async function onAsk() {
    if (!canAsk) return
    const userMsg: Message = { role: 'user', text: query }
    setMessages((m) => [...m, userMsg])
    setLoading(true)
    try {
      const resp = await axios.post('http://localhost:8000/query', {
        query,
        top_k: 5,
        domain,
      })
      const data = resp.data || {}
      const answer: string = data.answer ?? 'No answer.'
      const sources: string[] = (data.sources ?? []).map((s: any) => (typeof s === 'string' ? s : s?.source ?? ''))
      const contexts: string[] = Array.isArray(data.contexts) ? data.contexts : []
      const aiMsg: Message = { role: 'assistant', text: answer, sources, contexts }
      setMessages((m) => [...m, aiMsg])
    } catch (e: any) {
      const aiMsg: Message = { role: 'assistant', text: 'Error contacting server. Please try again.' }
      setMessages((m) => [...m, aiMsg])
    } finally {
      setLoading(false)
      setQuery('')
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === 'Enter') onAsk()
  }

  return (
    <div className="min-h-screen flex flex-col">
      <header className="p-4 md:p-6">
        <div className="max-w-3xl mx-auto">
          <h1 className="text-2xl md:text-3xl font-semibold text-medical-800">MediQuery – AI Clinical Assistant</h1>
          <p className="text-slate-600 mt-1">Ask clinical questions and get concise, sourced answers.</p>
        </div>
      </header>

      <main className="flex-1 pb-28 px-4">
        <div className="max-w-3xl mx-auto space-y-4">
          <div className="card p-4 md:p-5">
            <div className="flex flex-col md:flex-row gap-3">
              <input
                className="input"
                placeholder="Ask any clinical question…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={onKeyDown}
              />
              <select
                className="input md:w-48"
                value={domain}
                onChange={(e) => setDomain(e.target.value)}
              >
                {DOMAINS.map((d) => (
                  <option key={d} value={d}>
                    {d.charAt(0).toUpperCase() + d.slice(1)}
                  </option>
                ))}
              </select>
              <button className="btn-primary w-full md:w-auto" onClick={onAsk} disabled={!canAsk}>
                {loading ? (
                  <span className="inline-flex items-center gap-2">
                    <Spinner />
                    Thinking…
                  </span>
                ) : (
                  'Ask'
                )}
              </button>
            </div>
          </div>

          <div className="space-y-3">
            {messages.map((m, idx) => (
              <div key={idx} className={`card p-4 ${m.role === 'user' ? 'border-medical-200' : 'border-slate-200'}`}>
                <div className="flex items-start gap-3">
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center ${m.role === 'user' ? 'bg-medical-100 text-medical-700' : 'bg-slate-100 text-slate-700'}`}>
                    {m.role === 'user' ? 'U' : 'AI'}
                  </div>
                  <div className="flex-1">
                    <div className="whitespace-pre-wrap leading-relaxed max-h-60 overflow-y-auto pr-1">{m.text}</div>
                    {m.role === 'assistant' && (
                      <div className="mt-3 text-xs text-slate-600">
                        <p className="font-medium mb-1">📘 Sources:</p>
                        <ul className="list-disc pl-5 space-y-1">
                          {parseCitations(m.contexts || m.sources || []).map((c, i) => (
                            <li key={i} className="truncate">{c}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </main>

      <footer className="fixed bottom-0 inset-x-0 bg-white/80 backdrop-blur border-t border-slate-200 p-3">
        <div className="max-w-3xl mx-auto text-xs text-slate-500">For clinical education only. Not a substitute for professional judgment.</div>
      </footer>
    </div>
  )
}

function Spinner() {
  return (
    <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"></path>
    </svg>
  )
}

function parseCitations(items: string[]): string[] {
  // Expected context format: "[domain/Book.pdf#range, Page N] chunk text"
  // We output: "Book: <BookName>, Page <N>"
  return items.map((s) => {
    const m = s.match(/\[(.*?)\]/)
    if (!m) return s
    const inside = m[1] || ''
    // Extract page number
    const pageMatch = inside.match(/Page\s+(\d+)/i)
    const page = pageMatch ? pageMatch[1] : ''
    // Extract book/file name after last '/'
    const parts = inside.split('/')
    const last = parts[parts.length - 1] || inside
    const book = last.split('#')[0]
    const bookName = book.replace(/\.[^.]+$/, '')
    if (page) return `Book: ${bookName}, Page ${page}`
    return `Book: ${bookName}`
  })
}


