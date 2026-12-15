import { useState, type FormEvent, type ReactNode } from 'react'
import { defaultServer, type ConnectionStatus, type ServerAddress, type ServerMessage, type SessionConfig } from './serverSocket'
import AutoToggle from './AutoToggle'
import { MAX_ALPHA, MIN_ALPHA, steerVerb } from './steering'
import { MAX_RESPONSE_WORDS, MAX_TEMPERATURE, MIN_TEMPERATURE, isDefaultServer } from './settings'
import './SettingsPanel.css'

export type ConfigStatus = Extract<ServerMessage, { type: 'config_status' }>

const STATUS_TEXT: Record<ConnectionStatus, string> = {
  connecting: 'Connecting…',
  open: 'Connected',
  closed: 'Not connected, retrying…',
  invalid: 'Not a valid address',
}

/**
 * The settings sidebar: the server to connect to, steering and generation settings. It sits
 * beside the output and folds away with the tab on its edge.
 *
 * Model and environment settings go here as sections: more are planned.
 */
export default function SettingsPanel({
  open,
  onToggle,
  server,
  url,
  status,
  onServer,
  steerSnippet,
  steerError,
  alpha,
  onAlpha,
  config,
  configStatus,
  onConfig,
  auto,
  onAuto,
}: {
  open: boolean
  onToggle: () => void
  /** The server address as set, and the URL it gives. */
  server: ServerAddress
  url: string
  status: ConnectionStatus
  /** Connect to `address` (again, if it is the current one). */
  onServer: (address: ServerAddress) => void
  steerSnippet: string | null
  steerError: string | null
  alpha: number
  onAlpha: (alpha: number) => void
  /** The settings as the user set them (null: the server's default). */
  config: SessionConfig
  /** What the server last said is in effect, and its defaults; null before it has answered. */
  configStatus: ConfigStatus | null
  onConfig: (change: Partial<SessionConfig>) => void
  auto: boolean
  onAuto: (auto: boolean) => void
}) {
  const defaults = configStatus?.defaults ?? null
  const nLayer = configStatus?.n_layer ?? null
  const temperature = config.temperature ?? defaults?.temperature ?? null

  return (
    <aside className="settings" data-open={open || undefined} aria-label="Settings">
      <button
        type="button"
        className="settings-toggle"
        aria-expanded={open}
        aria-controls="settings-body"
        title={open ? 'Hide settings' : 'Show settings'}
        onClick={onToggle}
      >
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d={open ? 'm9 6 6 6-6 6' : 'm15 6-6 6 6 6'} />
        </svg>
      </button>

      <div className="settings-body" id="settings-body" inert={!open}>
        <h2 className="settings-title">Settings</h2>

        <Section title="Server">
          <p className="settings-status" data-status={status}>
            <span className="settings-dot" aria-hidden="true" />
            <span>
              {STATUS_TEXT[status]}
              <span className="settings-url">{url}</span>
            </span>
          </p>
          {/* Keyed on the address, so the fields start from it again whenever it is set. */}
          <ServerForm key={`${server.host}:${server.port}`} server={server} onServer={onServer} />
        </Section>

        <Section title="Steering">
          <div className="settings-field">
            <span className="settings-label">Phrase</span>
            {steerError ? (
              <p className="settings-error">Steering failed: {steerError}</p>
            ) : steerSnippet !== null ? (
              <p className="settings-phrase">
                {steerVerb(alpha)} <q>{steerSnippet}</q>
              </p>
            ) : (
              <p className="settings-hint">None. Select text in the output to steer toward it.</p>
            )}
          </div>

          <label className="settings-field">
            <span className="settings-label">
              Strength <output>{alpha.toFixed(2)}</output>
            </span>
            <input
              type="range"
              min={MIN_ALPHA}
              max={MAX_ALPHA}
              step={0.05}
              value={alpha}
              onChange={(e) => onAlpha(Number(e.target.value))}
              aria-valuetext={alpha.toFixed(2)}
            />
            <span className="settings-scale" aria-hidden="true">
              <span>Away</span>
              <span>Toward</span>
            </span>
          </label>

          <NumberSetting
            label="Layer"
            value={config.layer}
            fallback={configStatus?.layer ?? defaults?.layer ?? null}
            defaultValue={defaults?.layer ?? null}
            min={1}
            max={nLayer !== null ? nLayer - 1 : undefined}
            hint={
              nLayer !== null
                ? `Residual stream read and steered, 1 to ${nLayer - 1}. Changing it recomputes the steering.`
                : 'Residual stream read and steered. Its range is known once the model has loaded.'
            }
            onChange={(layer) => onConfig({ layer })}
          />
        </Section>

        <Section title="Generation">
          <div className="settings-field">
            <AutoToggle auto={auto} onChange={onAuto} />
            <span className="settings-hint">
              Generates on its own until the response ends or reaches the response limit. Clicking or dragging the bar turns it off.
            </span>
          </div>

          <div className="settings-field">
            <label className="settings-label" htmlFor="settings-temperature">
              Temperature <output>{temperature !== null ? temperature.toFixed(2) : '–'}</output>
              <ResetButton
                show={config.temperature !== null}
                value={defaults?.temperature.toFixed(2)}
                onClick={() => onConfig({ temperature: null })}
              />
            </label>
            <input
              id="settings-temperature"
              type="range"
              min={MIN_TEMPERATURE}
              max={MAX_TEMPERATURE}
              step={0.05}
              value={temperature ?? 0.8}
              onChange={(e) => onConfig({ temperature: Number(e.target.value) })}
              aria-valuetext={temperature !== null ? temperature.toFixed(2) : 'server default'}
            />
            <span className="settings-hint">
              {config.temperature === null ? 'The model’s default. ' : ''}0 always picks the likeliest word.
            </span>
          </div>

          <NumberSetting
            label="Response limit"
            value={config.max_tokens}
            fallback={configStatus?.max_tokens ?? defaults?.max_tokens ?? null}
            defaultValue={defaults?.max_tokens ?? null}
            min={1}
            max={MAX_RESPONSE_WORDS}
            hint="Words (tokens as the output counts them) before the response ends."
            onChange={(max_tokens) => onConfig({ max_tokens })}
          />
        </Section>

        {configStatus?.error && <p className="settings-error">Server: {configStatus.error}</p>}

        {/* More settings are planned: add each as a <Section> above this note. */}
        <p className="settings-note">More settings are on the way.</p>
      </div>
    </aside>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="settings-section">
      <h3>{title}</h3>
      {children}
    </section>
  )
}

/** "Default (value)": puts a setting back to its default. `value` is left out while unknown. */
function ResetButton({
  show,
  value,
  onClick,
  title = 'Use the server’s default',
}: {
  show: boolean
  value?: string | number | null
  onClick: () => void
  title?: string
}) {
  if (!show) return null
  return (
    <button type="button" className="settings-reset" onClick={onClick} title={title}>
      {value != null ? `Default (${value})` : 'Default'}
    </button>
  )
}

function validPort(port: string): boolean {
  const n = Number(port)
  return /^\d+$/.test(port.trim()) && n >= 1 && n <= 65535
}

/** Address and port; connects on Enter or the button, not as they are typed. */
function ServerForm({ server, onServer }: { server: ServerAddress; onServer: (address: ServerAddress) => void }) {
  const [host, setHost] = useState(server.host)
  const [port, setPort] = useState(server.port)
  const hostOk = host.trim() !== ''
  const portOk = validPort(port)
  const changed = host.trim() !== server.host || port.trim() !== server.port

  function submit(e: FormEvent) {
    e.preventDefault()
    if (hostOk && portOk) onServer({ host: host.trim(), port: port.trim() })
  }

  return (
    <form className="settings-server" onSubmit={submit}>
      <label className="settings-field settings-host">
        <span className="settings-label">
          Address
          <ResetButton
            show={!isDefaultServer(server)}
            value={`${defaultServer().host}:${defaultServer().port}`}
            onClick={() => onServer(defaultServer())}
            title={`Use the server the .env names: ${defaultServer().host}:${defaultServer().port}`}
          />
        </span>
        <input
          type="text"
          value={host}
          onChange={(e) => setHost(e.target.value)}
          spellCheck={false}
          autoComplete="off"
          aria-invalid={!hostOk || undefined}
        />
      </label>
      <label className="settings-field settings-port">
        <span className="settings-label">Port</span>
        <input
          type="text"
          inputMode="numeric"
          value={port}
          onChange={(e) => setPort(e.target.value)}
          aria-invalid={!portOk || undefined}
        />
      </label>
      <button type="submit" className="settings-button" disabled={!hostOk || !portOk}>
        {changed ? 'Connect' : 'Reconnect'}
      </button>
    </form>
  )
}

/**
 * A whole number the user can set or leave to the server (`value` null). Shows the value in
 * effect (`fallback`) while unset; applies on Enter or when the field loses focus.
 */
function NumberSetting(props: {
  label: string
  value: number | null
  fallback: number | null
  defaultValue: number | null
  min: number
  max?: number
  hint: string
  onChange: (value: number | null) => void
}) {
  // Keyed on what it shows, so the draft starts from it again whenever it changes.
  return <NumberField key={`${props.value}:${props.fallback}`} {...props} />
}

function NumberField({
  label,
  value,
  fallback,
  defaultValue,
  min,
  max,
  hint,
  onChange,
}: Parameters<typeof NumberSetting>[0]) {
  const shown = value ?? fallback
  const [draft, setDraft] = useState(shown !== null ? String(shown) : '')
  const n = Number(draft)
  const valid = draft.trim() === '' || (Number.isInteger(n) && n >= min && (max === undefined || n <= max))

  function commit() {
    if (!valid) return
    if (draft.trim() === '') {
      if (value !== null) onChange(null)
      return
    }
    // The default, typed in, is the default: it follows the server's if that changes.
    const next = n === defaultValue && value === null ? null : n
    if (next !== value) onChange(next)
  }

  return (
    <label className="settings-field">
      <span className="settings-label">
        {label}
        <ResetButton show={value !== null} value={defaultValue} onClick={() => onChange(null)} />
      </span>
      <input
        type="number"
        min={min}
        max={max}
        step={1}
        value={draft}
        placeholder={defaultValue !== null ? `Default (${defaultValue})` : 'Default'}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') commit()
          if (e.key === 'Escape') setDraft(shown !== null ? String(shown) : '')
        }}
        aria-invalid={!valid || undefined}
      />
      <span className="settings-hint">
        {value === null && defaultValue !== null ? `The server’s default. ` : ''}
        {hint}
      </span>
    </label>
  )
}
