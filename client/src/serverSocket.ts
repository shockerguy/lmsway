// SERVER_ADDRESS and PORT come from the repo-root .env (see vite.config.ts).
// A wildcard bind address is not something a browser can connect to, so fall back to
// the host this page was served from.
const WILDCARD_HOSTS = new Set(['', '0.0.0.0', '::'])
const envHost = import.meta.env.SERVER_ADDRESS
const WS_HOST = WILDCARD_HOSTS.has(envHost) ? window.location.hostname : envHost
const WS_PORT = import.meta.env.PORT || '8000'
const WS_URL = `ws://${WS_HOST}:${WS_PORT}`
const RECONNECT_DELAY_MS = 2000

/**
 * Messages the client sends. `epoch` is bumped by the client on every rewind or new prompt;
 * the server echoes it on everything it sends, so stale replies can be told apart from
 * current ones. A "token" is a word with its leading spaces, or a single newline.
 */
export type ClientMessage =
  /** Respond to `text`, continuing after `tokens` (the response the client already holds). */
  | { type: 'prompt'; epoch: number; text: string; tokens: string[] }
  /**
   * Keep the first `length` tokens and generate afresh from there, dropping anything owed.
   * `output_text` (here and below) is the whole response after the user edited it: the server
   * adopts it under `epoch` before the rest of the message applies. It is only sent once,
   * with the first message after the edit, never per keystroke.
   */
  | { type: 'rewind'; epoch: number; length: number; output_text?: string }
  /** Stream `count` more tokens. */
  | { type: 'generate'; epoch: number; count: number; output_text?: string }
  /**
   * Steer generation toward the response's characters [char_start, char_end), counted in
   * Unicode code points, with strength `alpha` (0 to 2).
   */
  | { type: 'steer_set'; epoch: number; char_start: number; char_end: number; alpha: number; output_text?: string }
  /** Change the strength of the current steering. */
  | { type: 'steer_alpha'; alpha: number }
  /** Stop steering. */
  | { type: 'steer_clear' }

export type ServerMessage =
  | { type: 'ping'; seq: number; ts: number }
  | { type: 'token'; epoch: number; index: number; text: string }
  /** No tokens left; `length` is the total number of tokens. */
  | { type: 'end'; epoch: number; length: number }
  /** Generation failed; an `end` follows. */
  | { type: 'error'; epoch: number; message: string }
  /** The answer to every steer_* message: whether generation is steered now, and toward what. */
  | {
      type: 'steer_status'
      active: boolean
      char_start?: number
      char_end?: number
      alpha?: number
      error?: string
    }

export interface SocketListener {
  onOpen?: () => void
  onMessage?: (message: ServerMessage) => void
}

/** A websocket to the server that reconnects when the connection drops. */
export class ServerSocket {
  private ws: WebSocket | undefined
  private retry: number | undefined
  private listeners = new Set<SocketListener>()

  connect() {
    window.clearTimeout(this.retry)
    const ws = new WebSocket(WS_URL)
    this.ws = ws
    // Handlers check `this.ws === ws` so a socket replaced or closed by close() goes quiet.
    ws.onopen = () => {
      if (this.ws === ws) this.listeners.forEach((l) => l.onOpen?.())
    }
    ws.onmessage = (event) => {
      if (this.ws !== ws || typeof event.data !== 'string') return
      let message: ServerMessage
      try {
        message = JSON.parse(event.data)
      } catch {
        return
      }
      if (typeof message?.type !== 'string') return
      this.listeners.forEach((l) => l.onMessage?.(message))
    }
    ws.onclose = () => {
      if (this.ws !== ws) return
      this.retry = window.setTimeout(() => this.connect(), RECONNECT_DELAY_MS)
    }
  }

  close() {
    window.clearTimeout(this.retry)
    const ws = this.ws
    this.ws = undefined
    ws?.close()
  }

  /** Returns false (and sends nothing) while the socket is not open. */
  send(message: ClientMessage): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false
    this.ws.send(JSON.stringify(message))
    return true
  }

  get isOpen(): boolean {
    return this.ws?.readyState === WebSocket.OPEN
  }

  /** Returns a function that removes the listener again. */
  subscribe(listener: SocketListener): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }
}
