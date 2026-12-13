import {
  Fragment,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react'
import type { ServerMessage, ServerSocket } from './serverSocket'
import './ChatOutput.css'

/** Tokens requested from the server at a time while the text is catching up with the bar. */
const BATCH_SIZE = 4
/** Height of one line of output, in pixels. The bar and the scroll position only ever stop on a multiple of it. */
const LINE_HEIGHT = 27
/** Blank lines always kept visible below the bar, so it never sits on the bottom edge of the box. */
const BLANK_LINES = 1
/** Pause after the last change to the prompt before it is sent to the server. */
const PROMPT_DELAY_MS = 400
/** Fastest the box scrolls while the bar is dragged past its edge, in pixels per frame. */
const MAX_AUTOSCROLL = 12
/** Pixels scrolled per frame for each pixel the pointer is past the edge. */
const AUTOSCROLL_RATE = 0.1

/**
 * How far down the text must reach for the bar to sit at `barY`: one full line past it, so
 * the next line is already complete when the bar is dragged down onto it. At the top no
 * text is wanted at all.
 */
function reach(barY: number): number {
  return barY > 0 ? barY + LINE_HEIGHT : 0
}

function floorLine(y: number): number {
  return Math.floor(y / LINE_HEIGHT) * LINE_HEIGHT
}

function ceilLine(y: number): number {
  return Math.ceil(y / LINE_HEIGHT) * LINE_HEIGHT
}

function roundLine(y: number): number {
  return Math.round(y / LINE_HEIGHT) * LINE_HEIGHT
}

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'
}

/** The token the server sends for a line break. */
const NEWLINE = '\n'

/**
 * Epochs only ever grow, so tokens of an abandoned request that are still in flight can never
 * be mistaken for current ones.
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
  /** Bumped on every rewind or prompt change; the server echoes it so stale tokens can be recognised. */
  epoch: number
  /** The prompt the server was last given; empty when there is none and nothing is generated. */
  prompt: string
  /** Tokens received, in order. Mirrors the `tokens` state for use outside render. */
  tokens: string[]
  /** Tokens requested from the server that have not arrived yet. */
  outstanding: number
  /** True once the server has sent its ending token. */
  ended: boolean
  /** Top of the bar, in pixels from the top of the text; a multiple of LINE_HEIGHT. */
  barY: number
  /** Height of the bar, in pixels. */
  barHeight: number
  /** Pointer offset inside the bar while it is being dragged, otherwise null. */
  grab: number | null
  /** The pointer's last clientY while the bar is being dragged. */
  pointerY: number
  /** The pending auto-scroll animation frame, or 0. */
  frame: number
  /** Where wheel scrolling is heading, before snapping to a line; null when it is not. */
  wheelTarget: number | null
  /** Bring the bar into view once it has been rendered at its new position. */
  reveal: boolean
}

/**
 * Streamed model output for `prompt` in a scrolling box, with a draggable bar under it.
 *
 * The bar snaps to lines: the text above it is always a whole number of lines tall. Dragging
 * the bar down asks the server for more tokens until the text fills those lines plus one
 * hidden line below (unless the server has sent its ending token); dragging it up rewinds the
 * server and drops the tokens below that. Dragging it past the bottom or top of the box
 * scrolls the box. A changed prompt applies to the tokens generated from then on.
 */
export default function ChatOutput({ socket, prompt }: { socket: ServerSocket; prompt: string }) {
  const [tokens, setTokens] = useState<string[]>([])
  const [ended, setEnded] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [barY, setBarY] = useState(0)
  const [barHeight, setBarHeight] = useState(0)
  const [maxY, setMaxY] = useState(Infinity)
  const [viewHeight, setViewHeight] = useState(0)
  const [dragging, setDragging] = useState(false)

  // Everything the socket, pointer and scroll handlers need to read or write synchronously.
  // Only touched from event handlers, effects and observer callbacks, never during render.
  const live = useRef<Live>({
    epoch: 0,
    prompt: '',
    tokens: [],
    outstanding: 0,
    ended: false,
    barY: 0,
    barHeight: 0,
    grab: null,
    pointerY: 0,
    frame: 0,
    wheelTarget: null,
    reveal: false,
  })
  const frameRef = useRef<HTMLDivElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const barRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)

  /** Farthest the bar can go: unlimited, or the last line of text once the server has ended. */
  function limit(): number {
    const content = contentRef.current
    if (!live.current.ended || !content) return Infinity
    return roundLine(contentBottom(content))
  }

  /** Snap the bar to the line nearest `y`, drop tokens it no longer needs and request any it does. */
  function moveBar(y: number) {
    const s = live.current
    const max = limit()
    setMaxY(max)
    const snapped = Math.min(Math.max(roundLine(y), 0), max)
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

  /** Keep the bar within its limits after the text changed size. */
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
    if (!content || !s.prompt || s.ended || s.outstanding > 0 || !socket.isOpen) return
    // Wait until the tokens we hold are on screen, otherwise the measurement is stale.
    if (content.children.length !== s.tokens.length) return
    if (contentBottom(content) >= reach(s.barY) - LINE_HEIGHT / 2) return
    if (socket.send({ type: 'generate', epoch: s.epoch, count: BATCH_SIZE })) s.outstanding = BATCH_SIZE
  }

  /**
   * Give the server the prompt and the text we hold; it generates from both from now on.
   * Also used after a reconnect, when the server's session is fresh.
   */
  function sendPrompt() {
    const s = live.current
    if (!socket.isOpen) return
    s.epoch = nextEpoch()
    s.outstanding = 0
    socket.send({ type: 'prompt', epoch: s.epoch, text: s.prompt, tokens: s.tokens })
    pump()
  }

  // -- scrolling ---------------------------------------------------------------------------

  /** Range of bar positions (snapped to lines) that are fully in view with the blank lines below. */
  function visibleRange(): { min: number; max: number } {
    const scroller = scrollRef.current
    if (!scroller) return { min: 0, max: 0 }
    const top = scroller.scrollTop
    const min = ceilLine(top)
    const max = floorLine(top + scroller.clientHeight - live.current.barHeight - BLANK_LINES * LINE_HEIGHT)
    return { min, max: Math.max(min, max) }
  }

  /** Bar position under the pointer at `clientY`, in pixels from the top of the text. */
  function pointerToBar(clientY: number): number {
    const scroller = scrollRef.current
    if (!scroller) return 0
    return clientY - scroller.getBoundingClientRect().top + scroller.scrollTop - (live.current.grab ?? 0)
  }

  /** Follow the pointer with the bar, as far as the visible part of the box allows. */
  function dragTo(clientY: number) {
    const { min, max } = visibleRange()
    moveBar(Math.min(Math.max(pointerToBar(clientY), min), max))
  }

  /** While the pointer is past the top or bottom edge of the box, scroll it and take the bar along. */
  function autoscroll() {
    const s = live.current
    s.frame = 0
    const scroller = scrollRef.current
    if (s.grab === null || !scroller) return
    const target = pointerToBar(s.pointerY)
    const { min, max } = visibleRange()
    const past = target > max ? target - max : target < min ? target - min : 0
    if (past === 0) return
    // Scrolling down goes no faster than the text arrives: the bar waits a line past its end.
    const content = contentRef.current
    if (past > 0 && content && s.barY >= roundLine(contentBottom(content)) + LINE_HEIGHT) {
      s.frame = requestAnimationFrame(autoscroll)
      return
    }
    const step = Math.sign(past) * Math.max(1, Math.min(MAX_AUTOSCROLL, Math.abs(past) * AUTOSCROLL_RATE))
    scroller.scrollTop += step
    dragTo(s.pointerY)
    s.frame = requestAnimationFrame(autoscroll)
  }

  /** Smoothly scroll to the line nearest the current position, if it is between lines. */
  function snapScroll() {
    const scroller = scrollRef.current
    if (!scroller) return
    const max = scroller.scrollHeight - scroller.clientHeight
    const top = Math.min(roundLine(scroller.scrollTop), floorLine(max))
    if (Math.abs(top - scroller.scrollTop) > 0.5) scroller.scrollTo({ top, behavior: scrollBehavior() })
  }

  /** Scroll so the bar, and the blank lines below it, are in view. */
  function revealBar() {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller) return
    const { min, max } = visibleRange()
    let top = scroller.scrollTop
    if (s.barY > max) top = ceilLine(s.barY + s.barHeight + BLANK_LINES * LINE_HEIGHT - scroller.clientHeight)
    else if (s.barY < min) top = floorLine(s.barY)
    if (top !== scroller.scrollTop) scroller.scrollTo({ top, behavior: scrollBehavior() })
  }

  // The functions below run from effects, so they are effect events: they always see the
  // latest render without making the effects re-subscribe.

  const handleOpen = useEffectEvent(() => {
    if (live.current.prompt) sendPrompt()
  })

  const handlePromptSettled = useEffectEvent(() => {
    const s = live.current
    if (prompt === s.prompt) return
    s.prompt = prompt
    // A new prompt may well not end where the last one did.
    s.ended = false
    setEnded(false)
    setError(null)
    setMaxY(Infinity)
    sendPrompt()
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
    const s = live.current
    const frame = frameRef.current
    const bar = barRef.current
    // The box is a whole number of lines tall, so every line-snapped scroll position fits.
    if (frame) setViewHeight(Math.max(LINE_HEIGHT, floorLine(frame.clientHeight)))
    if (bar && bar.offsetHeight !== s.barHeight) {
      s.barHeight = bar.offsetHeight
      setBarHeight(s.barHeight)
    }
    syncBar()
    pump()
  })

  const handleRendered = useEffectEvent(() => pump())

  const handleWheel = useEffectEvent((e: WheelEvent) => {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller || e.ctrlKey || e.deltaY === 0) return // leave pinch-zoom and sideways scrolling be
    e.preventDefault()
    const delta = e.deltaY * (e.deltaMode === 1 ? LINE_HEIGHT : e.deltaMode === 2 ? scroller.clientHeight : 1)
    const max = scroller.scrollHeight - scroller.clientHeight
    // Small trackpad deltas add up until they reach the next line.
    s.wheelTarget = Math.min(Math.max((s.wheelTarget ?? scroller.scrollTop) + delta, 0), max)
    scroller.scrollTo({ top: Math.min(roundLine(s.wheelTarget), floorLine(max)), behavior: scrollBehavior() })
  })

  const handleScrollEnd = useEffectEvent(() => {
    const s = live.current
    s.wheelTarget = null
    // After the scrollbar was dragged, settle on a line.
    if (s.grab === null) snapScroll()
  })

  useEffect(() => {
    const unsubscribe = socket.subscribe({
      onOpen: () => handleOpen(),
      onMessage: (message) => handleMessage(message),
    })
    return unsubscribe
  }, [socket])

  // The prompt is whatever is in the input box; wait for typing to pause before using it.
  useEffect(() => {
    const timer = window.setTimeout(() => handlePromptSettled(), PROMPT_DELAY_MS)
    return () => window.clearTimeout(timer)
  }, [prompt])

  useEffect(() => {
    const observer = new ResizeObserver(() => handleObserved())
    for (const el of [frameRef.current, barRef.current, contentRef.current]) if (el) observer.observe(el)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const scroller = scrollRef.current
    if (!scroller) return
    const onWheel = (e: WheelEvent) => handleWheel(e)
    // Without scrollend support, treat a pause in scrolling as its end.
    let timer = 0
    const onScroll = () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(() => handleScrollEnd(), 150)
    }
    const hasScrollEnd = 'onscrollend' in window
    scroller.addEventListener('wheel', onWheel, { passive: false }) // passive listeners cannot cancel the native scroll
    if (hasScrollEnd) scroller.addEventListener('scrollend', handleScrollEnd)
    else scroller.addEventListener('scroll', onScroll)
    return () => {
      window.clearTimeout(timer)
      scroller.removeEventListener('wheel', onWheel)
      scroller.removeEventListener('scrollend', handleScrollEnd)
      scroller.removeEventListener('scroll', onScroll)
    }
  }, [])

  useEffect(() => () => cancelAnimationFrame(live.current.frame), [])

  // A token landing on the current line does not change the text's height, so the
  // observer stays quiet; check after every render whether the text still falls short.
  useEffect(() => {
    handleRendered()
  }, [tokens])

  // After a keyboard move, scroll once the box has grown to make room for the bar.
  useLayoutEffect(() => {
    const s = live.current
    if (!s.reveal) return
    s.reveal = false
    revealBar()
  })

  function handlePointerDown(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    live.current.grab = e.clientY - e.currentTarget.getBoundingClientRect().top
    live.current.pointerY = e.clientY
    setDragging(true)
  }

  function handlePointerMove(e: PointerEvent<HTMLDivElement>) {
    const s = live.current
    if (s.grab === null) return
    s.pointerY = e.clientY
    dragTo(e.clientY)
    if (!s.frame) s.frame = requestAnimationFrame(autoscroll)
  }

  function handlePointerEnd() {
    const s = live.current
    s.grab = null
    cancelAnimationFrame(s.frame)
    s.frame = 0
    setDragging(false)
    snapScroll()
  }

  function handleKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const s = live.current
    const page = Math.max(LINE_HEIGHT, floorLine(viewHeight - s.barHeight - BLANK_LINES * LINE_HEIGHT))
    const textEnd = contentRef.current ? roundLine(contentBottom(contentRef.current)) : 0
    const target =
      e.key === 'ArrowDown' ? s.barY + LINE_HEIGHT
      : e.key === 'ArrowUp' ? s.barY - LINE_HEIGHT
      : e.key === 'PageDown' ? s.barY + page
      : e.key === 'PageUp' ? s.barY - page
      : e.key === 'Home' ? 0
      : e.key === 'End' ? (s.ended ? Infinity : Math.max(s.barY, textEnd))
      : null
    if (target === null) return
    e.preventDefault()
    s.reveal = true
    moveBar(target)
    revealBar() // in case the bar did not move but is out of view
  }

  const canUp = barY > 0
  const canDown = barY < maxY
  const lines = barY / LINE_HEIGHT
  // Room for the bar and the blank lines below it, plus one more line to scroll into while dragging.
  const trackHeight = Math.max(viewHeight, ceilLine(barY + barHeight + (BLANK_LINES + 1) * LINE_HEIGHT))

  return (
    <div className="chat-output" ref={frameRef}>
      <div className="chat-output-scroller" ref={scrollRef} style={{ height: viewHeight }}>
        <div className="chat-output-track" style={{ height: trackHeight }}>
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
            aria-valuemax={Number.isFinite(maxY) ? maxY / LINE_HEIGHT : Math.max(lines + 1, viewHeight / LINE_HEIGHT)}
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
      </div>
    </div>
  )
}
