import './SteerBar.css'

export const MIN_ALPHA = 0
export const MAX_ALPHA = 2
export const DEFAULT_ALPHA = 0.8

/**
 * Steering controls under the output: what generation is steered toward, its strength, and a
 * button to stop steering.
 */
export default function SteerBar({
  snippet,
  alpha,
  error,
  onAlpha,
  onClear,
}: {
  /** The highlighted text generation is steered toward, or null when it is not steered. */
  snippet: string | null
  alpha: number
  error: string | null
  onAlpha: (alpha: number) => void
  onClear: () => void
}) {
  const active = snippet !== null
  return (
    <div className="steer-bar" data-active={active || undefined}>
      <p className="steer-state" title={snippet ?? undefined}>
        {error ? (
          <span className="steer-error">Steering failed: {error}</span>
        ) : active ? (
          <>
            Steering toward <q>{snippet}</q>
          </>
        ) : (
          'Select text in the output to steer toward it'
        )}
      </p>
      <label className="steer-alpha">
        <span>Strength</span>
        <input
          type="range"
          min={MIN_ALPHA}
          max={MAX_ALPHA}
          step={0.05}
          value={alpha}
          onChange={(e) => onAlpha(Number(e.target.value))}
          aria-valuetext={alpha.toFixed(2)}
        />
        <output>{alpha.toFixed(2)}</output>
      </label>
      <button type="button" className="steer-clear" disabled={!active} onClick={onClear}>
        Clear steering
      </button>
    </div>
  )
}
