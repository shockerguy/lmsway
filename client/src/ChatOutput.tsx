import {
  Fragment,
  useEffect,
  useEffectEvent,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react'
import type { ServerMessage, ServerSocket } from './serverSocket'
import './ChatOutput.css'

/** Tokens requested from the server at a time while the text is catching up with the bar. */
const BATCH_SIZE = 4
/** Height of one line of output, in pixels. The bar only ever stops on a multiple of it. */
const LINE_HEIGHT = 27

/**
 * How far down the text must reach for the bar to sit at `barY`: one full line past it, so
 * the next line is already complete when the bar is dragged down onto it. At the top no
 * text is wanted at all.
 */
function reach(barY: number): number {
  return barY > 0 ? barY + LINE_HEIGHT : 0
}

/** The token the server sends for a line break. */
const NEWLINE = '\n'

/**
 * Epochs are shared by every ChatOutput on the page: a new one (one per prompt) must not reuse
 * an epoch of the last, or tokens of the old response still in flight would be accepted.
 */
let lastEpoch = 0
function nextEpoch(): number {
  return ++lastEpoch
}

/** Bottom edge of the last token, measured from the top of `content`. */
function contentBottom(content: HTMLElement): number {
  const last = content.lastElementChild
  if (!last) return 0
  return last.getBoundingClientRect().bottom - content.getBoundingClientRect().top
}

interface Live {
  /** Bumped on every rewind; the server echoes it so stale tokens can be recognised. */
  epoch: number
  /** Tokens received, in order. Mirrors the `tokens` state for use outside render. */
  tokens: string[]
  /** Tokens requested from the server that have not arrived yet. */
  outstanding: number
  /** True once the server has sent its ending token. */
  ended: boolean
  /** Top of the bar, in pixels from the top of the output area; a multiple of LINE_HEIGHT. */
  barY: number
  /** Pointer offset inside the bar while it is being dragged, otherwise null. */
  grab: number | null
}

/**
 * Streamed model output for `prompt` with a draggable bar under it. Mount a new one for each
 * prompt; with an empty prompt it stays empty.
 *
 * The bar snaps to lines: the text above it is always a whole number of lines tall. Dragging
 * the bar down asks the server for more tokens until the text fills those lines plus one
 * hidden line below (unless the server has sent its ending token); dragging it up rewinds the
 * server and drops the tokens below that.
 */
export default function ChatOutput({ socket, prompt }: { socket: ServerSocket; prompt: string }) {
  const [tokens, setTokens] = useState<string[]>([])
  const [ended, setEnded] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [barY, setBarY] = useState(0)
  const [maxY, setMaxY] = useState(0)
  const [dragging, setDragging] = useState(false)

  // Everything the socket and pointer handlers need to read or write synchronously. Only
  // touched from event handlers, effects and observer callbacks, never during render.
  const live = useRef<Live>({ epoch: 0, tokens: [], outstanding: 0, ended: false, barY: 0, grab: null })
  const outputRef = useRef<HTMLDivElement>(null)
  const barRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)

  /**
   * Farthest the bar can go, snapped to a line: the last whole line that fits in the output
   * area, or the last line of text once the server has ended.
   */
  function limit(): number {
    const output = outputRef.current
    const bar = barRef.current
    const content = contentRef.current
    if (!output || !bar || !content) return 0
    let lines = Math.floor((output.clientHeight - bar.offsetHeight) / LINE_HEIGHT)
    if (live.current.ended) lines = Math.min(lines, Math.round(contentBottom(content) / LINE_HEIGHT))
    return Math.max(0, lines) * LINE_HEIGHT
  }

  /** Snap the bar to the line nearest `y`, drop tokens it no longer needs and request any it does. */
  function moveBar(y: number) {
    const s = live.current
    const max = limit()
    setMaxY(max)
    const snapped = Math.min(Math.max(Math.round(y / LINE_HEIGHT) * LINE_HEIGHT, 0), max)
    if (snapped === s.barY) return
    s.barY = snapped
    setBarY(snapped)
    trim()
    pump()
  }

  /** Rewind the server and forget every token on a line past what the bar needs. */
  function trim() {
    const s = live.current
    const content = contentRef.current
    if (!content) return
    const origin = content.getBoundingClientRect().top
    const rendered = content.children
    let keep = rendered.length
    // Token tops sit on multiples of LINE_HEIGHT; compare half a line out to absorb rounding.
    const cutoff = reach(s.barY) - LINE_HEIGHT / 2
    while (keep > 0 && rendered[keep - 1].getBoundingClientRect().top - origin >= cutoff) keep--
    if (keep === rendered.length) return

    s.epoch = nextEpoch()
    s.outstanding = 0
    s.ended = false
    s.tokens = s.tokens.slice(0, keep)
    setEnded(false)
    setError(null)
    setTokens(s.tokens)
    socket.send({ type: 'rewind', epoch: s.epoch, length: keep })
  }

  /** Keep the bar within its limits after the text or the output area changed size. */
  function syncBar() {
    const s = live.current
    const max = limit()
    setMaxY(max)
    if (s.barY > max) {
      s.barY = max
      setBarY(max)
    }
  }

  /** If the text stops short of what the bar needs, ask the server for more. */
  function pump() {
    const s = live.current
    const content = contentRef.current
    if (!content || !prompt || s.ended || s.outstanding > 0 || !socket.isOpen) return
    // Wait until the tokens we hold are on screen, otherwise the measurement is stale.
    if (content.children.length !== s.tokens.length) return
    if (contentBottom(content) >= reach(s.barY) - LINE_HEIGHT / 2) return
    if (socket.send({ type: 'generate', epoch: s.epoch, count: BATCH_SIZE })) s.outstanding = BATCH_SIZE
  }

  // The functions below run from effects, so they are effect events: they always see the
  // latest render without making the effects re-subscribe.

  const handleStart = useEffectEvent(() => {
    // Give the server our prompt. After a reconnect its session is fresh, so also hand it the
    // response we already hold: it carries on after that (or not at all, if it had ended).
    if (!prompt || !socket.isOpen) return
    const s = live.current
    s.epoch = nextEpoch()
    s.outstanding = 0
    socket.send({ type: 'prompt', epoch: s.epoch, text: prompt, tokens: s.tokens })
    pump()
  })

  const handleMessage = useEffectEvent((message: ServerMessage) => {
    const s = live.current
    if (message.type === 'token') {
      if (message.epoch !== s.epoch || message.index !== s.tokens.length) return
      s.outstanding = Math.max(0, s.outstanding - 1)
      s.tokens = [...s.tokens, message.text]
      setTokens(s.tokens)
    } else if (message.type === 'end') {
      if (message.epoch !== s.epoch) return
      s.outstanding = 0
      s.ended = true
      setEnded(true)
      // The bar cannot sit below the end of the text. If the last token has not been
      // rendered yet, the resize observer repeats this once it is.
      syncBar()
    } else if (message.type === 'error') {
      if (message.epoch !== s.epoch) return
      setError(message.message)
    }
  })

  const handleObserved = useEffectEvent(() => {
    syncBar()
    pump()
  })

  const handleRendered = useEffectEvent(() => pump())

  useEffect(() => {
    const unsubscribe = socket.subscribe({
      onOpen: () => handleStart(),
      onMessage: (message) => handleMessage(message),
    })
    handleStart() // the socket may be open already
    return unsubscribe
  }, [socket])

  useEffect(() => {
    const observer = new ResizeObserver(() => handleObserved())
    if (outputRef.current) observer.observe(outputRef.current)
    if (contentRef.current) observer.observe(contentRef.current)
    return () => observer.disconnect()
  }, [])

  // A token landing on the current line does not change the text's height, so the
  // observer stays quiet; check after every render whether the text still falls short.
  useEffect(() => {
    handleRendered()
  }, [tokens])

  function handlePointerDown(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    live.current.grab = e.clientY - e.currentTarget.getBoundingClientRect().top
    setDragging(true)
  }

  function handlePointerMove(e: PointerEvent<HTMLDivElement>) {
    const s = live.current
    const output = outputRef.current
    if (s.grab === null || !output) return
    moveBar(e.clientY - output.getBoundingClientRect().top - s.grab)
  }

  function handlePointerEnd() {
    live.current.grab = null
    setDragging(false)
  }

  function handleKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const s = live.current
    const target =
      e.key === 'ArrowDown' ? s.barY + LINE_HEIGHT
      : e.key === 'ArrowUp' ? s.barY - LINE_HEIGHT
      : e.key === 'Home' ? 0
      : e.key === 'End' ? Infinity
      : null
    if (target === null) return
    e.preventDefault()
    moveBar(target)
  }

  const canUp = barY > 0
  const canDown = barY < maxY
  const lines = barY / LINE_HEIGHT

  return (
    <div className="chat-output" ref={outputRef}>
      <div className="chat-output-text" style={{ height: barY }}>
        <div className="chat-output-content" ref={contentRef} style={{ lineHeight: `${LINE_HEIGHT}px` }}>
          {tokens.map((token, i) =>
            token === NEWLINE ? (
              // A block ends the line; a second one in a row leaves a blank line.
              <span key={i} className="chat-output-break" style={{ height: tokens[i - 1] === NEWLINE ? LINE_HEIGHT : 0 }} />
            ) : (
              <Fragment key={i}>
                {/^\s/.test(token) && ' '}
                <span className="chat-output-token">{token.trimStart()}</span>
              </Fragment>
            ),
          )}
        </div>
      </div>

      <div
        className="chat-output-bar"
        ref={barRef}
        style={{ top: barY }}
        data-dragging={dragging || undefined}
        role="slider"
        tabIndex={0}
        aria-label="Output length"
        aria-orientation="vertical"
        aria-valuemin={0}
        aria-valuemax={maxY / LINE_HEIGHT}
        aria-valuenow={lines}
        aria-valuetext={ended && !canDown ? 'End of output' : `${lines} ${lines === 1 ? 'line' : 'lines'}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerEnd}
        onPointerCancel={handlePointerEnd}
        onKeyDown={handleKeyDown}
      >
        <svg className="chat-output-arrow" data-disabled={!canUp || undefined} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="m6 15 6-6 6 6" />
        </svg>
        <div className="chat-output-rule" />
        <div className="chat-output-rule" />
        {(error || prompt) && (
          <p className="chat-output-prompt" data-error={error !== null || undefined} title={error ?? prompt}>
            {error ? `Generation failed: ${error}` : `Generating from: ${prompt}`}
          </p>
        )}
        <svg className="chat-output-arrow" data-disabled={!canDown || undefined} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="m6 9 6 6 6-6" />
        </svg>
      </div>
    </div>
  )
}
