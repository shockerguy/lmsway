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
/** Pixels the bar moves per arrow-key press (about one line of text). */
const KEY_STEP = 27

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
  /** Top of the bar, in pixels from the top of the output area. */
  barY: number
  /** Pointer offset inside the bar while it is being dragged, otherwise null. */
  grab: number | null
}

/**
 * Streamed model output with a draggable bar under it.
 *
 * The text above the bar is exactly as tall as the bar's position. Dragging the bar down
 * asks the server for more tokens until the text reaches it (unless the server has sent
 * its ending token); dragging it up rewinds the server and drops the tokens below it.
 */
export default function ChatOutput({ socket }: { socket: ServerSocket }) {
  const [tokens, setTokens] = useState<string[]>([])
  const [ended, setEnded] = useState(false)
  const [barY, setBarY] = useState(0)
  const [maxY, setMaxY] = useState(0)
  const [dragging, setDragging] = useState(false)

  // Everything the socket and pointer handlers need to read or write synchronously. Only
  // touched from event handlers, effects and observer callbacks, never during render.
  const live = useRef<Live>({ epoch: 0, tokens: [], outstanding: 0, ended: false, barY: 0, grab: null })
  const outputRef = useRef<HTMLDivElement>(null)
  const barRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)

  /** Farthest the bar can go: the bottom of the output area, or the end of the text once it has ended. */
  function limit(): number {
    const output = outputRef.current
    const bar = barRef.current
    const content = contentRef.current
    if (!output || !bar || !content) return 0
    let max = output.clientHeight - bar.offsetHeight
    if (live.current.ended) max = Math.min(max, contentBottom(content))
    return Math.max(0, max)
  }

  /** Move the bar (clamped), drop tokens that fell below it and request any it now needs. */
  function moveBar(y: number) {
    const s = live.current
    const max = limit()
    s.barY = Math.min(Math.max(y, 0), max)
    setBarY(s.barY)
    setMaxY(max)
    trim()
    pump()
  }

  /** Rewind the server and forget every token that lies entirely below the bar. */
  function trim() {
    const s = live.current
    const content = contentRef.current
    if (!content) return
    const origin = content.getBoundingClientRect().top
    const rendered = content.children
    let keep = rendered.length
    while (keep > 0 && rendered[keep - 1].getBoundingClientRect().top - origin >= s.barY) keep--
    if (keep === rendered.length) return

    s.epoch++
    s.outstanding = 0
    s.ended = false
    s.tokens = s.tokens.slice(0, keep)
    setEnded(false)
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

  /** If the text stops short of the bar, ask the server for more. */
  function pump() {
    const s = live.current
    const content = contentRef.current
    if (!content || s.ended || s.outstanding > 0 || !socket.isOpen) return
    // Wait until the tokens we hold are on screen, otherwise the measurement is stale.
    if (content.children.length !== s.tokens.length) return
    if (contentBottom(content) >= s.barY) return
    if (socket.send({ type: 'generate', epoch: s.epoch, count: BATCH_SIZE })) s.outstanding = BATCH_SIZE
  }

  // The functions below run from effects, so they are effect events: they always see the
  // latest render without making the effects re-subscribe.

  const handleOpen = useEffectEvent(() => {
    // A new connection has a fresh server session; tell it how much text we already hold.
    const s = live.current
    s.epoch++
    s.outstanding = 0
    s.ended = false
    setEnded(false)
    socket.send({ type: 'rewind', epoch: s.epoch, length: s.tokens.length })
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
    }
  })

  const handleObserved = useEffectEvent(() => {
    syncBar()
    pump()
  })

  const handleRendered = useEffectEvent(() => pump())

  useEffect(() => {
    return socket.subscribe({
      onOpen: () => handleOpen(),
      onMessage: (message) => handleMessage(message),
    })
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
      e.key === 'ArrowDown' ? s.barY + KEY_STEP
      : e.key === 'ArrowUp' ? s.barY - KEY_STEP
      : e.key === 'Home' ? 0
      : e.key === 'End' ? Infinity
      : null
    if (target === null) return
    e.preventDefault()
    moveBar(target)
  }

  const canUp = barY > 0.5
  const canDown = barY < maxY - 0.5

  return (
    <div className="chat-output" ref={outputRef}>
      <div className="chat-output-text" style={{ height: barY }}>
        <div className="chat-output-content" ref={contentRef}>
          {tokens.map((token, i) => (
            <Fragment key={i}>
              {/^\s/.test(token) && ' '}
              <span className="chat-output-token">{token.trimStart()}</span>
            </Fragment>
          ))}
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
        aria-valuemax={Math.round(maxY)}
        aria-valuenow={Math.round(barY)}
        aria-valuetext={ended && !canDown ? 'End of output' : undefined}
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
        <svg className="chat-output-arrow" data-disabled={!canDown || undefined} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="m6 9 6 6 6-6" />
        </svg>
      </div>
    </div>
  )
}
