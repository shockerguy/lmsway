// SERVER_ADDRESS and PORT come from the repo-root .env (see vite.config.ts).
// A wildcard bind address is not something a browser can connect to, so fall back to
// the host this page was served from.
const WILDCARD_HOSTS = new Set(['', '0.0.0.0', '::'])
const RECONNECT_DELAY_MS = 2000

/** Where the server listens: a host name or IP address, and a port. */
export interface ServerAddress {
  host: string
  port: string
}

/** The server the .env names, which the page connects to unless the user picks another. */
export function defaultServer(): ServerAddress {
  const host = import.meta.env.SERVER_ADDRESS
  return {
    host: WILDCARD_HOSTS.has(host) ? window.location.hostname : host,
    port: import.meta.env.PORT || '8000',
  }
}

/** The websocket URL of `address`. A host may be given with a ws:// or wss:// scheme. */
export function serverUrl({ host, port }: ServerAddress): string {
  let h = host.trim()
  const scheme = /^wss?:\/\//i.exec(h)?.[0].toLowerCase() ?? 'ws://'
  h = h.replace(/^wss?:\/\//i, '').replace(/\/+$/, '')
  if (WILDCARD_HOSTS.has(h)) h = window.location.hostname
  // An IPv6 address goes in brackets.
  if (h.includes(':') && !h.startsWith('[')) h = `[${h}]`
  return `${scheme}${h}:${port.trim()}`
}

/** Settings of the session the server keeps for this connection; null means its default. */
export interface SessionConfig {
  temperature: number | null
  max_tokens: number | null
  layer: number | null
}

/** The connection as the user sees it. `invalid`: the address is not a usable URL. */
export type ConnectionStatus = 'connecting' | 'open' | 'closed' | 'invalid'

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
   * Unicode code points, with strength `alpha` (-2 to 2: a negative one steers away from them).
   */
  | { type: 'steer_set'; epoch: number; char_start: number; char_end: number; alpha: number; output_text?: string }
  /** Change the strength of the current steering. */
  | { type: 'steer_alpha'; alpha: number }
  /** Stop steering. */
  | { type: 'steer_clear' }
  /**
   * Change this session's sampling temperature, word limit and steering layer. A layer change
   * also stops steering on the server (without a steer_status): send steer_set again after it.
   */
  | ({ type: 'config' } & SessionConfig)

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
      layer?: number
      error?: string
    }
  /** The answer to config: the settings in effect, and the server's defaults (null if the model failed to load). */
  | ({
      type: 'config_status'
      temperature: number
      max_tokens: number
      layer: number | null
      n_layer: number | null
      defaults: { temperature: number; max_tokens: number; layer: number } | null
      error?: string
    })

export interface SocketListener {
  onOpen?: () => void
  onMessage?: (message: ServerMessage) => void
  onStatus?: (status: ConnectionStatus) => void
}

/**
 * A websocket to the server that reconnects when the connection drops. It also holds the
 * session config, and sends it first thing on every connection: before the listeners hear
 * of it and send the prompt and steering, which are then computed under it.
 */
export class ServerSocket {
  private ws: WebSocket | undefined
  private retry: number | undefined
  private listeners = new Set<SocketListener>()
  private config: SessionConfig | undefined
  url: string
  status: ConnectionStatus = 'closed'

  constructor(address: ServerAddress = defaultServer()) {
    this.url = serverUrl(address)
  }

  /** Connect to another server from now on (or reconnect to the same one). */
  setServer(address: ServerAddress) {
    this.close()
    this.url = serverUrl(address)
    this.connect()
  }

  /** Send `config` now if connected, and on every connection from now on. */
  setConfig(config: SessionConfig) {
    this.config = config
    this.send({ type: 'config', ...config })
  }

  private setStatus(status: ConnectionStatus) {
    this.status = status
    this.listeners.forEach((l) => l.onStatus?.(status))
  }

  connect() {
    window.clearTimeout(this.retry)
    let ws: WebSocket
    try {
      ws = new WebSocket(this.url)
    } catch {
      this.ws = undefined
      this.setStatus('invalid') // not retried: it would fail the same way
      return
    }
    this.ws = ws
    this.setStatus('connecting')
    // Handlers check `this.ws === ws` so a socket replaced or closed by close() goes quiet.
    ws.onopen = () => {
      if (this.ws !== ws) return
      if (this.config) ws.send(JSON.stringify({ type: 'config', ...this.config }))
      this.setStatus('open')
      this.listeners.forEach((l) => l.onOpen?.())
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
      this.setStatus('closed')
      this.retry = window.setTimeout(() => this.connect(), RECONNECT_DELAY_MS)
    }
  }

  close() {
    window.clearTimeout(this.retry)
    const ws = this.ws
    this.ws = undefined
    ws?.close()
    this.setStatus('closed')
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
