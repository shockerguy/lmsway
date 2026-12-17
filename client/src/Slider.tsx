import { useEffect, useRef, type CSSProperties } from 'react'
import './Slider.css'

/** Knob width in CSS pixels; the CSS takes it from here. */
const KNOB_W = 6
/** Size of one wake pixel, in CSS pixels. */
const CELL = 3
/** Wake frames per second: low, for a stepped, 8-bit look. */
const FPS = 12
/** How fast the air drifts and churns: 1 is the original pace. */
const PACE = 0.6
/** The lightest the wake gets: this share of the way from the fill to white. */
const MAX_ALPHA = 0.75

/**
 * A range slider: a flat track, a thin knob and a fill from `origin` to the knob, with a pixel
 * wake, like turbulent air behind a moving car, that trails from the knob back toward the origin
 * and reaches further the further the value is from it. Below the origin the fill is red.
 *
 * A real range input, invisible, lies over it, so the keyboard, screen readers and dragging work
 * as they do on any slider; its thumb is wider than the knob, so the knob is easy to grab.
 */
export default function Slider({
  id,
  min,
  max,
  step,
  value,
  origin = min,
  onChange,
  ariaValueText,
}: {
  id?: string
  min: number
  max: number
  step: number
  value: number
  /** Where the fill starts: `min` (the default) or a value inside the range, such as 0. */
  origin?: number
  onChange: (value: number) => void
  ariaValueText?: string
}) {
  const span = max - min || 1
  const fraction = (v: number) => Math.min(1, Math.max(0, (v - min) / span))
  const p = fraction(value)
  const o = fraction(origin)
  // How far the value is from the origin, as a share of the furthest it can be.
  const room = p >= o ? 1 - o : o
  const reach = room > 0 ? Math.abs(p - o) / room : 0

  // The wake's loop reads the latest position from here, so it runs once for the slider's life.
  const geometry = useRef({ p, o, reach })
  useEffect(() => {
    geometry.current = { p, o, reach }
  }, [p, o, reach])
  const canvasRef = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = canvasRef.current
    if (canvas) return runWake(canvas, () => geometry.current)
  }, [])

  const style = {
    '--knob-w': `${KNOB_W}px`,
    '--lo': Math.min(p, o),
    '--hi': Math.max(p, o),
    '--p': p,
  } as CSSProperties

  return (
    <span
      className="slider"
      style={style}
      data-origin={o === 0 ? 'min' : undefined}
      data-negative={value < origin || undefined}
    >
      <span className="slider-track" aria-hidden="true">
        <span className="slider-fill" />
        <canvas className="slider-wake" ref={canvasRef} />
        <span className="slider-knob" />
      </span>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-valuetext={ariaValueText}
      />
    </span>
  )
}

/**
 * Draws the wake on `canvas`, one canvas pixel per CELL, until the returned function stops it.
 *
 * The air is a noise field fixed to the track, drifting toward the origin and churning as it
 * goes; only the window it shows through, which trails the knob, moves with the knob. So moving
 * the knob uncovers air that is already there instead of dragging a pattern along.
 */
function runWake(canvas: HTMLCanvasElement, geometry: () => { p: number; o: number; reach: number }): () => void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return () => {}
  const still = window.matchMedia('(prefers-reduced-motion: reduce)')
  let image: ImageData | null = null
  let frame = 0
  let last = -Infinity
  let blank = false
  // The air's own clock and how far it has drifted, in cells: both advance a frame at a time, so
  // moving the knob (which sets how fast it drifts) never jumps the field, only its pace changes.
  let clock = 0
  let drift = 0

  function draw(now: number) {
    frame = requestAnimationFrame(draw)
    if (now - last < 1000 / FPS) return
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000)) // a long pause does not leap ahead
    last = now

    const width = canvas.clientWidth
    const height = canvas.clientHeight
    if (width === 0 || height === 0) return
    const cols = Math.max(1, Math.round(width / CELL))
    const rows = Math.max(1, Math.round(height / CELL))
    if (canvas.width !== cols || canvas.height !== rows) {
      canvas.width = cols
      canvas.height = rows
      image = null
    }
    image ??= ctx!.createImageData(cols, rows)

    const { p, o, reach } = geometry()
    if (reach === 0) {
      if (!blank) ctx!.clearRect(0, 0, cols, rows)
      blank = true
      return
    }
    blank = false

    // In cells along the track: the knob's center, where the wake starts, and the origin. The wake
    // starts under the knob, which hides that part, so the cell that straddles the knob's edge is
    // drawn and the wake meets the knob with no bare strip of fill.
    const scale = cols / width
    const start = (KNOB_W / 2 + p * (width - KNOB_W)) * scale
    const originX = (o === 0 ? 0 : KNOB_W / 2 + o * (width - KNOB_W)) * scale
    const dir = originX < start ? -1 : 1 // the way the air flows: toward the origin
    const length = Math.max(1, reach * Math.abs(originX - start))

    if (!still.matches) {
      clock += PACE * dt
      drift += dir * PACE * (3 + 9 * reach) * dt // toward the origin, faster the further out
    }
    const t = clock
    const strength = 0.45 + 0.55 * reach
    const mid = (rows - 1) / 2
    const data = image.data

    for (let x = 0; x < cols; x++) {
      const d = (x + 0.5 - start) * dir // distance behind the knob
      const along = d >= 0 && d <= length ? 1 - d / length : 0
      // Strongest right behind the knob, and the further it has been dragged, the stronger.
      const boost = reach * along * along
      // Air at this point of the track, carried back to where it was at time 0.
      const ax = x - drift
      for (let y = 0; y < rows; y++) {
        let alpha = 0
        if (along > 0) {
          // Fills the track's height, a little fainter at the top and bottom edges.
          const edge = Math.abs(y - mid) / (mid + 0.5)
          const across = 1 - 0.25 * edge * edge
          // Domain-warped noise: swirls that fold over and churn as they drift.
          const wx = noise(ax * 0.2 + t * 0.35, y * 0.35)
          const wy = noise(ax * 0.2 + 17.3, y * 0.35 - t * 0.45)
          const f = 0.65 * noise(ax * 0.34 + 2.6 * wx, y * 0.45 + 2.6 * wy + t * 0.25) +
            0.35 * noise(ax * 0.75 - 1.4 * wy + 40, y * 0.9 + 1.4 * wx)
          // Near the knob more of the air lights up, and brighter.
          const v = smoothstep(0.4 - 0.35 * boost, 0.8 - 0.3 * boost, f) * along ** 0.6 * across
          alpha = (Math.floor(v * 4.99) / 4) * (0.55 + 0.45 * boost) * strength * MAX_ALPHA // four steps
        }
        const i = (y * cols + x) * 4
        data[i] = data[i + 1] = data[i + 2] = 255
        data[i + 3] = alpha * 255
      }
    }
    ctx!.putImageData(image, 0, 0)
  }

  frame = requestAnimationFrame(draw)
  return () => cancelAnimationFrame(frame)
}

function smoothstep(a: number, b: number, x: number): number {
  const k = Math.min(1, Math.max(0, (x - a) / (b - a)))
  return k * k * (3 - 2 * k)
}

/** Value noise in 0–1, smooth between whole-number lattice points. */
function noise(x: number, y: number): number {
  const xi = Math.floor(x)
  const yi = Math.floor(y)
  const xf = x - xi
  const yf = y - yi
  const u = xf * xf * (3 - 2 * xf)
  const v = yf * yf * (3 - 2 * yf)
  const a = hash(xi, yi)
  const b = hash(xi + 1, yi)
  const c = hash(xi, yi + 1)
  const d = hash(xi + 1, yi + 1)
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}

function hash(x: number, y: number): number {
  let h = Math.imul(x, 374761393) + Math.imul(y, 668265263)
  h = Math.imul(h ^ (h >>> 13), 1274126177)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}
