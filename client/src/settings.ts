import { defaultServer, type ServerAddress, type SessionConfig } from './serverSocket'
import { DEFAULT_ALPHA, MAX_ALPHA, MIN_ALPHA } from './steering'

/** Everything the settings panel controls. Kept in localStorage between visits. */
export interface Settings {
  server: ServerAddress
  /** Steering strength: negative steers away from the selected text. */
  alpha: number
  /** Session settings for the server; null fields use the server's defaults. */
  config: SessionConfig
  /** Auto mode: generate on until the response ends, without dragging the bar. */
  auto: boolean
}

const STORAGE_KEY = 'lmsway.settings'

export const MIN_TEMPERATURE = 0
export const MAX_TEMPERATURE = 2
/** The server's cap on the response limit (MAX_WORDS_LIMIT in server/main.py). */
export const MAX_RESPONSE_WORDS = 32768

export function defaultSettings(): Settings {
  return {
    server: defaultServer(),
    alpha: DEFAULT_ALPHA,
    config: { temperature: null, max_tokens: null, layer: null },
    auto: false,
  }
}

function numberOrNull(value: unknown, min: number, max: number, integer = false): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  if (integer && !Number.isInteger(value)) return null
  return Math.min(Math.max(value, min), max)
}

/** The saved settings, with anything missing or malformed replaced by its default. */
export function loadSettings(): Settings {
  const defaults = defaultSettings()
  let saved: Partial<Settings> | null
  try {
    saved = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? 'null')
  } catch {
    saved = null
  }
  if (!saved || typeof saved !== 'object') return defaults
  const server = saved.server
  const config = saved.config
  return {
    server:
      server && typeof server.host === 'string' && typeof server.port === 'string' && server.host.trim()
        ? { host: server.host, port: server.port }
        : defaults.server,
    alpha: numberOrNull(saved.alpha, MIN_ALPHA, MAX_ALPHA) ?? defaults.alpha,
    config: {
      temperature: numberOrNull(config?.temperature, MIN_TEMPERATURE, MAX_TEMPERATURE),
      max_tokens: numberOrNull(config?.max_tokens, 1, MAX_RESPONSE_WORDS, true),
      layer: numberOrNull(config?.layer, 1, Infinity, true),
    },
    auto: saved.auto === true,
  }
}

/** Whether `server` is the one the .env names. */
export function isDefaultServer(server: ServerAddress): boolean {
  const d = defaultServer()
  return server.host === d.host && server.port === d.port
}

export function saveSettings(settings: Settings) {
  // The .env's server is not saved, so a later change to the .env takes effect: only an
  // address the user picked is.
  const { server, ...rest } = settings
  const saved = isDefaultServer(server) ? rest : settings
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(saved))
  } catch {
    // Storage is full or disabled: the settings last for this visit only.
  }
}
