import { useEffect, useRef, useState } from 'react'
import ChatOutput from './ChatOutput'
import AutoToggle from './AutoToggle'
import SettingsPanel, { type ConfigStatus } from './SettingsPanel'
import { ServerSocket, type ConnectionStatus, type ServerAddress, type SessionConfig } from './serverSocket'
import { loadSettings, saveSettings, type Settings } from './settings'
import './App.css'

/** Pause after the last settings change before the server gets the new config. */
const CONFIG_DELAY_MS = 300
const PANEL_KEY = 'lmsway.settingsOpen'

function App() {
  // The prompt is whatever is in the input box; the output generates from it as it stands.
  const [input, setInput] = useState('')
  const [settings, setSettings] = useState<Settings>(loadSettings)
  const [panelOpen, setPanelOpen] = useState(() => window.localStorage.getItem(PANEL_KEY) !== 'false')

  // One connection for the whole page; it reconnects on its own when it drops. It sends the
  // session config first thing on every connection.
  const [socket] = useState(() => {
    const s = new ServerSocket(settings.server)
    s.setConfig(settings.config)
    return s
  })
  const [status, setStatus] = useState<ConnectionStatus>(socket.status)
  const [url, setUrl] = useState(socket.url)
  const [configStatus, setConfigStatus] = useState<ConfigStatus | null>(null)
  // The config as last given to the socket: ChatOutput goes on afresh when it changes.
  const [sentConfig, setSentConfig] = useState<SessionConfig>(settings.config)
  const configTimer = useRef(0)

  const [clearSignal, setClearSignal] = useState(0)
  const [tokenCount, setTokenCount] = useState(0)

  const [steer, setSteer] = useState<{ snippet: string | null; error: string | null }>({ snippet: null, error: null })

  useEffect(() => {
    const unsubscribe = socket.subscribe({
      onStatus: (next) => {
        setStatus(next)
        setUrl(socket.url)
      },
      onMessage: (message) => {
        if (message.type === 'config_status') setConfigStatus(message)
      },
    })
    socket.connect()
    return () => {
      unsubscribe()
      socket.close()
      window.clearTimeout(configTimer.current)
    }
  }, [socket])

  function update(next: Settings) {
    setSettings(next)
    saveSettings(next)
  }

  function changeServer(server: ServerAddress) {
    update({ ...settings, server })
    setConfigStatus(null) // another server may run another model
    socket.setServer(server)
    setUrl(socket.url)
  }

  function changeConfig(change: Partial<SessionConfig>) {
    const config = { ...settings.config, ...change }
    update({ ...settings, config })
    // Sliders send a change per step: wait for them to settle. The socket gets the config
    // before ChatOutput hears of it, so its rewind (and steering) follow it on the wire.
    window.clearTimeout(configTimer.current)
    configTimer.current = window.setTimeout(() => {
      socket.setConfig(config)
      setSentConfig(config)
    }, CONFIG_DELAY_MS)
  }

  function togglePanel() {
    const open = !panelOpen
    setPanelOpen(open)
    window.localStorage.setItem(PANEL_KEY, String(open))
  }

  return (
    <>
      <header className="app-header">
        <div className="app-title">
          <h1>LMSway</h1>
          <img src="/logo-8-bit.png" alt="" className="app-logo" height={'10px'} />
        </div>
        <h2>Concept Injection Platform</h2>
      </header>
      <div className="app-main">
        <main className="chat">
          <ChatOutput
            socket={socket}
            prompt={input.trim()}
            alpha={settings.alpha}
            config={sentConfig}
            auto={settings.auto}
            clearSignal={clearSignal}
            onTokenCount={setTokenCount}
            onAutoChange={(auto) => update({ ...settings, auto })}
            onAlphaChange={(alpha) => update({ ...settings, alpha })}
            onSteerChange={(snippet, error) => setSteer({ snippet, error })}
          />
          <div className="chat-footer">
            <div className="chatbox">
              <textarea
                className="chatbox-input"
                aria-label="Prompt"
                placeholder="Ask anything…"
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                autoFocus
              />
              <span className="chatbox-count" title="Tokens in the response: words and line breaks, as the output counts them">
                {tokenCount.toLocaleString()} {tokenCount === 1 ? 'token' : 'tokens'}
              </span>
              <button
                type="button"
                className="chatbox-clear"
                title="Clear the prompt and the response (sway stays)"
                disabled={!input && tokenCount === 0}
                onClick={() => {
                  setInput('')
                  setClearSignal((n) => n + 1)
                }}
              >
                Clear
              </button>
              <AutoToggle compact auto={settings.auto} onChange={(auto) => update({ ...settings, auto })} />
            </div>
            <p className="chat-hint">Drag the bar down to generate and up to take text back. Edit the output in place, or select part of it to steer toward it</p>
          </div>
        </main>
        <SettingsPanel
          open={panelOpen}
          onToggle={togglePanel}
          server={settings.server}
          url={url}
          status={status}
          onServer={changeServer}
          steerSnippet={steer.snippet}
          steerError={steer.error}
          alpha={settings.alpha}
          onAlpha={(alpha) => update({ ...settings, alpha })}
          config={settings.config}
          configStatus={configStatus}
          onConfig={changeConfig}
          auto={settings.auto}
          onAuto={(auto) => update({ ...settings, auto })}
        />
      </div>
    </>
  )
}

export default App
