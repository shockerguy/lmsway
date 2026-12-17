import Slider from './Slider'
import { MAX_ALPHA, MIN_ALPHA, steerVerb } from './steering'
import './SteerBar.css'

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
            {steerVerb(alpha)} <q>{snippet}</q>
          </>
        ) : (
          'Select text in the output to sway toward/away from it'
        )}
      </p>
      <label className="steer-alpha">
        <span>Strength</span>
        <Slider
          min={MIN_ALPHA}
          max={MAX_ALPHA}
          step={0.1}
          origin={0}
          value={alpha}
          onChange={onAlpha}
          ariaValueText={alpha.toFixed(2)}
        />
        <output>{alpha.toFixed(2)}</output>
      </label>
      <button type="button" className="steer-clear" disabled={!active} onClick={onClear}>
        Clear sway
      </button>
    </div>
  )
}
