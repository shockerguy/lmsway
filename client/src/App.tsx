import { useEffect, useState } from 'react'
import './App.css'

const WS_URL = `ws://${window.location.hostname}:8000`
const RECONNECT_DELAY_MS = 2000

type Ping = { type: 'ping'; seq: number; ts: number }

function App() {
  const [connected, setConnected] = useState(false)
  const [lastPing, setLastPing] = useState<Ping | null>(null)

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

  return (
    <>
      <head><title>LMSway</title></head>
      <h1>LMSway</h1>
      <p>Server: {connected ? 'connected' : 'disconnected'}</p>
      <p>
        Last ping:{' '}
        {lastPing
          ? `#${lastPing.seq} at ${new Date(lastPing.ts * 1000).toLocaleTimeString()}`
          : 'none yet'}
      </p>
    </>
  )
}

export default App
