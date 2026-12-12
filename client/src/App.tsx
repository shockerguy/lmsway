import path from 'node:path';
import dotenv from 'dotenv';
import { useEffect, useState, type FormEvent, type KeyboardEvent } from 'react'
import './App.css'

dotenv.config({ path: path.resolve(__dirname, '../../.env') });

const WS_URL = `ws://${process.env.SERVER_ADDRESS}:${process.env.PORT}`
const RECONNECT_DELAY_MS = 2000

type Ping = { type: 'ping'; seq: number; ts: number }

function App() {
  const [input, setInput] = useState('')
  const canSend = input.trim().length > 0
  const [connected, setConnected] = useState(false)
  const [lastPing, setLastPing] = useState<Ping | null>(null)

  // Stay connected to the server's websocket; it sends a ping every second.
  useEffect(() => {
    let ws: WebSocket
    let retry: number | undefined
    let stopped = false

    const connect = () => {
      ws = new WebSocket(WS_URL)
      ws.onopen = () => setConnected(true)
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data)
        if (msg.type === 'ping') setLastPing(msg)
      }
      ws.onclose = () => {
        if (stopped) return
        setConnected(false)
        retry = window.setTimeout(connect, RECONNECT_DELAY_MS)
      }
    }
    connect()

    return () => {
      stopped = true
      window.clearTimeout(retry)
      ws.close()
    }
  }, [])

  function send() {
    const prompt = input.trim()
    if (!prompt) return
    // TODO: send the prompt to the LLM server once it exposes an HTTP API.
    console.log('prompt:', prompt)
    setInput('')
  }

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    send()
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sends, Shift+Enter inserts a newline; ignore Enter while an IME is composing.
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      send()
    }
  }

  return (
    <main className="chat">
      <h1>LMSway</h1>
      <form className="chatbox" onSubmit={handleSubmit}>
        <textarea
          className="chatbox-input"
          aria-label="Message"
          placeholder="Ask anything…"
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          autoFocus
        />
        <button
          type="submit"
          className="chatbox-send"
          aria-label="Send message"
          disabled={!canSend}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M12 19V5" />
            <path d="m5 12 7-7 7 7" />
          </svg>
        </button>
      </form>
      <p className="chat-hint"><code className="key">Enter</code> to send; <code className="key">Shift</code>+<code className="key">Enter</code> for a new line</p>
      <p className="chat-hint">
        Server: {connected ? 'connected' : 'disconnected'}
        {lastPing && ` · last ping #${lastPing.seq} at ${new Date(lastPing.ts * 1000).toLocaleTimeString()}`}
      </p>
    </main>
  )
}

export default App
