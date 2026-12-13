import { useEffect, useState, type KeyboardEvent } from 'react'
import ChatOutput from './ChatOutput'
import { ServerSocket } from './serverSocket'
import './App.css'

function App() {
  const [input, setInput] = useState('')
  // The prompt the output responds to, and a count of how often one was set: setting the
  // same prompt again still starts a fresh response.
  const [prompt, setPrompt] = useState({ text: '', id: 0 })

  // One connection for the whole page; it reconnects on its own when it drops.
  const [socket] = useState(() => new ServerSocket())
  useEffect(() => {
    socket.connect()
    return () => socket.close()
  }, [socket])

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sets the prompt, Shift+Enter inserts a newline; ignore Enter while an IME is composing.
    if (e.key !== 'Enter' || e.shiftKey || e.nativeEvent.isComposing) return
    e.preventDefault()
    const text = input.trim()
    if (!text) return
    setPrompt((p) => ({ text, id: p.id + 1 }))
    setInput('')
  }

  return (
    <>
      <header className="app-header">
        <h1>LMSway</h1>
      </header>
      <main className="chat">
        {/* Remounted per prompt, so every response starts from an empty output. */}
        <ChatOutput key={prompt.id} socket={socket} prompt={prompt.text} />
        <div className="chat-footer">
          <div className="chatbox">
            <textarea
              className="chatbox-input"
              aria-label="Prompt"
              placeholder="Ask anything…"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              autoFocus
            />
          </div>
          <p className="chat-hint"><code className="key">Enter</code> to set prompt; <code className="key">Shift</code>+<code className="key">Enter</code> for a new line; drag the bar to generate</p>
        </div>
      </main>
    </>
  )
}

export default App
