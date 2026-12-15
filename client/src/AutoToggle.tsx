import './AutoToggle.css'

/**
 * The auto mode switch: on, the output generates by itself until the response ends. `compact`
 * is the small version that sits in the prompt box; the full one is a labelled row.
 */
export default function AutoToggle({
  auto,
  onChange,
  compact = false,
}: {
  auto: boolean
  onChange: (auto: boolean) => void
  compact?: boolean
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={auto}
      className="auto-toggle"
      data-compact={compact || undefined}
      title={auto ? 'Auto mode is on: generating until the response ends' : 'Generate until the response ends'}
      onClick={() => onChange(!auto)}
    >
      <span className="auto-toggle-label">{compact ? 'Auto' : 'Auto mode'}</span>
      <span className="auto-toggle-track" aria-hidden="true">
        <span className="auto-toggle-thumb" />
      </span>
    </button>
  )
}
