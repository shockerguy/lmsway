import { useEffect, useState } from 'react'
import ChatOutput from './ChatOutput'
import { ServerSocket } from './serverSocket'
import './App.css'

function App() {
  // The prompt is whatever is in the input box; the output generates from it as it stands.
  const [input, setInput] = useState('')

  // One connection for the whole page; it reconnects on its own when it drops.
  const [socket] = useState(() => new ServerSocket())
  useEffect(() => {
    socket.connect()
    return () => socket.close()
  }, [socket])

  return (
    <>
      <header className="app-header">
        <h1>LMSway</h1>
      </header>
      <main className="chat">
        <ChatOutput socket={socket} prompt={input.trim()} />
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
          </div>
          <p className="chat-hint">Drag the bar down to generate and up to take text back. Edit the output in place, or select part of it to steer toward it</p>
        </div>
      </main>
    </>
  )
}

export default App
