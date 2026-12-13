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
/** Lines per second the box scrolls while the bar is dragged far past its top or bottom edge. */
const AUTOSCROLL_MAX_SPEED = 30
/**
 * Pixels past the edge at which that speed is reached. Below it the speed grows with the
 * square of the distance, so a small overshoot creeps and a long pull races.
 */
const AUTOSCROLL_RAMP = 150
/** Lines scrolled per wheel notch (100px of pixel delta), like vim's and most terminals' default. */
const WHEEL_LINES = 3
/**
 * Time constant of the scroll glide, in milliseconds: each frame closes the gap to the target
 * line exponentially, so scrolling starts at full speed and eases into place (~95% in 3x this).
 */
const SCROLL_GLIDE_MS = 45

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

function reducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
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
  /** Time of the last auto-scroll frame, or 0 when it is not running. */
  autoTime: number
  /** Auto-scroll distance not yet scrolled (or rewound) because it is less than a pixel (or line). */
  autoCarry: number
  /**
   * While a drag rewinds in place (see updateRewinding()), where the bar is shown: barY steps up
   * a line at a time and the box glides after it, with the bar shown wherever the glide has got
   * to. Otherwise null.
   */
  rewindY: number | null
  /** While rewinding in place, the bar's distance from the top of the view, which it keeps. */
  rewindOffset: number
  /** The line (in pixels) the box is gliding to, or null when it is not gliding. */
  scrollTarget: number | null
  /** Where the glide has got to; kept unrounded, since the browser may round scrollTop. */
  scrollPos: number
  /** Time of the glide's last frame. */
  scrollTime: number
  /** The pending glide animation frame, or 0. */
  scrollFrame: number
  /** Wheel movement, in lines, not yet added to the target because it is less than one line. */
  wheelLines: number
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
  // The box's content never gets shorter than this (the bottom of the view when last set): if
  // it did, the browser would scroll up to match, and while dragging that would move the text
  // under the pointer and pull the bar up a line on every move.
  const [trackFloor, setTrackFloor] = useState(0)
  const [dragging, setDragging] = useState(false)
  const [rewindY, setRewindY] = useState<number | null>(null)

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
    autoTime: 0,
    autoCarry: 0,
    rewindY: null,
    rewindOffset: 0,
    scrollTarget: null,
    scrollPos: 0,
    scrollTime: 0,
    scrollFrame: 0,
    wheelLines: 0,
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
    holdView()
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

  /**
   * Range of bar positions (snapped to lines) that are fully in view with the blank lines below,
   * with the box scrolled to `top` (by default where it is now).
   */
  function visibleRange(top = scrollRef.current?.scrollTop ?? 0): { min: number; max: number } {
    const scroller = scrollRef.current
    if (!scroller) return { min: 0, max: 0 }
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

  /** Lines per second to scroll or rewind for a pointer `distance` pixels past where it takes effect. */
  function dragSpeed(distance: number): number {
    const ramp = Math.min(1, Math.max(0, distance) / AUTOSCROLL_RAMP)
    return ramp * ramp * AUTOSCROLL_MAX_SPEED
  }

  /** How far the pointer is above the point it grabbed the bar by, in pixels (negative when below). */
  function pointerAboveBar(): number {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller || s.grab === null) return 0
    const shown = s.rewindY ?? s.barY
    return scroller.getBoundingClientRect().top + shown - scroller.scrollTop + s.grab - s.pointerY
  }

  /**
   * Decide whether a drag rewinds in place: while the output reaches above the view, pulling the
   * bar up keeps it where it is on screen and rewinds the text under it instead, so what is being
   * taken back stays in view. That lasts until the pointer comes back down to the bar, or until
   * the output fits in the box: from then on the bar simply follows the pointer again.
   */
  function updateRewinding() {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller) return
    const above = pointerAboveBar()
    if (s.rewindY === null) {
      // Judged by where the box is heading, so the last glide to the top does not count.
      const heading = roundLine(s.scrollTarget ?? scroller.scrollTop)
      if (above > 0 && heading >= LINE_HEIGHT) {
        s.rewindOffset = s.barY - heading
        s.rewindY = Math.round(scroller.scrollTop) + s.rewindOffset
        s.autoCarry = 0
        setRewindY(s.rewindY)
      }
    } else if (above <= 0) {
      endRewind()
      dragTo(s.pointerY)
    }
  }

  /** Leave rewinding in place: the bar is shown at barY again, and the box settles on a line. */
  function endRewind() {
    const s = live.current
    if (s.rewindY === null) return
    s.rewindY = null
    s.autoCarry = 0
    setRewindY(null)
    snapScroll()
  }

  /**
   * Runs every frame of a drag. While rewinding, takes back text at a speed set by how far the
   * pointer is above the bar, scrolling up with it so the bar stays put. Otherwise, while the
   * pointer is past the top or bottom edge of the box, scrolls it and takes the bar along.
   */
  function dragFrame(now: number) {
    const s = live.current
    s.frame = 0
    const scroller = scrollRef.current
    if (s.grab === null || !scroller) return
    const dt = s.autoTime ? Math.min(Math.max(now - s.autoTime, 0), 100) : 0
    s.autoTime = now
    s.frame = requestAnimationFrame(dragFrame)

    updateRewinding()
    if (s.rewindY !== null) {
      // Take back whole lines as the pull's speed adds up to them; the box glides after each,
      // and setScrollTop() keeps the bar shown in step with it.
      s.autoCarry += dragSpeed(pointerAboveBar()) * (dt / 1000)
      while (s.autoCarry >= 1 && s.barY > 0) {
        const top = s.barY - LINE_HEIGHT - s.rewindOffset
        if (top < 0) {
          // The output fits in the box now: the bar goes back to following the pointer.
          endRewind()
          dragTo(s.pointerY)
          return
        }
        s.autoCarry -= 1
        moveBar(s.barY - LINE_HEIGHT)
        glideTo(top)
      }
      return
    }

    const target = pointerToBar(s.pointerY)
    const { min, max } = visibleRange()
    const past = target > max ? target - max : target < min ? target - min : 0
    if (past === 0) {
      s.autoCarry = 0
      return
    }
    // Scrolling down goes no faster than the text arrives: the bar waits a line past its end.
    const content = contentRef.current
    if (past > 0 && content && s.barY >= roundLine(contentBottom(content)) + LINE_HEIGHT) return

    if (Math.sign(past) !== Math.sign(s.autoCarry)) s.autoCarry = 0
    s.autoCarry += Math.sign(past) * dragSpeed(Math.abs(past)) * LINE_HEIGHT * (dt / 1000)
    const step = Math.trunc(s.autoCarry)
    if (step === 0) return
    s.autoCarry -= step
    jumpScroll(scroller.scrollTop + step)
    dragTo(s.pointerY)
  }

  function stopDragFrames() {
    const s = live.current
    cancelAnimationFrame(s.frame)
    s.frame = 0
    s.autoTime = 0
    s.autoCarry = 0
    endRewind()
  }

  /** Keep the content at least tall enough for the box to stay scrolled where it is now. */
  function holdView() {
    const scroller = scrollRef.current
    if (scroller) setTrackFloor(ceilLine(scroller.scrollTop + scroller.clientHeight))
  }

  /** Farthest the box can scroll, on a line. */
  function maxScroll(scroller: HTMLElement): number {
    return Math.max(0, floorLine(scroller.scrollHeight - scroller.clientHeight))
  }

  /** Stop gliding and forget any wheel movement still pending. */
  function stopGlide() {
    const s = live.current
    cancelAnimationFrame(s.scrollFrame)
    s.scrollFrame = 0
    s.scrollTarget = null
    s.wheelLines = 0
  }

  /** Scroll to `top` at once, cancelling any glide. */
  function jumpScroll(top: number) {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller) return
    stopGlide()
    s.scrollPos = top
    setScrollTop(scroller, top)
  }

  /**
   * Put the box's scroll position at `pos`, in whole pixels; while rewinding in place, the bar
   * is shown the same distance down, so it stays put on screen while the text moves.
   */
  function setScrollTop(scroller: HTMLElement, pos: number) {
    const s = live.current
    const px = Math.round(pos)
    scroller.scrollTop = px
    if (s.rewindY !== null) {
      s.rewindY = Math.max(0, px + s.rewindOffset)
      setRewindY(s.rewindY)
    }
  }

  /** Glide to the line at `top`, from wherever the box is now or retargeting a glide under way. */
  function glideTo(top: number) {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller) return
    top = Math.min(Math.max(top, 0), maxScroll(scroller))
    if (reducedMotion()) {
      jumpScroll(top)
      return
    }
    if (s.scrollTarget === null) {
      s.scrollPos = scroller.scrollTop
      s.scrollTime = performance.now()
    }
    s.scrollTarget = top
    if (!s.scrollFrame) s.scrollFrame = requestAnimationFrame(glideFrame)
  }

  function glideFrame(now: number) {
    const s = live.current
    s.scrollFrame = 0
    const scroller = scrollRef.current
    if (!scroller || s.scrollTarget === null) return
    const dt = Math.min(Math.max(now - s.scrollTime, 0), 100) // a stalled tab should not jump
    s.scrollTime = now
    s.scrollPos += (s.scrollTarget - s.scrollPos) * (1 - Math.exp(-dt / SCROLL_GLIDE_MS))
    if (Math.abs(s.scrollTarget - s.scrollPos) < 0.5) {
      s.scrollPos = s.scrollTarget
      s.scrollTarget = null
    }
    setScrollTop(scroller, s.scrollPos)
    if (s.scrollTarget !== null) s.scrollFrame = requestAnimationFrame(glideFrame)
  }

  /** Glide to the line nearest the current position, if the box is between lines and not already heading to one. */
  function snapScroll() {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller || s.scrollTarget !== null) return
    const top = Math.min(roundLine(scroller.scrollTop), maxScroll(scroller))
    if (Math.abs(top - scroller.scrollTop) > 0.5) glideTo(top)
  }

  /** Scroll so the bar, and the blank lines below it, are in view. */
  function revealBar() {
    const s = live.current
    const scroller = scrollRef.current
    if (!scroller) return
    // Judge from where the box is heading, if it is gliding.
    const from = s.scrollTarget ?? scroller.scrollTop
    const { min, max } = visibleRange(from)
    let top = from
    if (s.barY > max) top = ceilLine(s.barY + s.barHeight + BLANK_LINES * LINE_HEIGHT - scroller.clientHeight)
    else if (s.barY < min) top = floorLine(s.barY)
    if (top !== from) glideTo(top)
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
    // Firefox reports mouse wheels in lines; everything else is in pixels, 100 to a notch.
    const lines =
      e.deltaMode === 1 ? e.deltaY
      : e.deltaMode === 2 ? e.deltaY * (scroller.clientHeight / LINE_HEIGHT)
      : (e.deltaY / 100) * WHEEL_LINES
    // Trackpads send many small deltas: they add up until they make a whole line. A change of
    // direction drops whatever was left over the other way.
    if (Math.sign(lines) !== Math.sign(s.wheelLines)) s.wheelLines = 0
    s.wheelLines += lines
    const whole = Math.trunc(s.wheelLines)
    if (whole === 0) return
    s.wheelLines -= whole
    // Further notches move the target on from where the glide is heading, not from where it is.
    glideTo((s.scrollTarget ?? roundLine(scroller.scrollTop)) + whole * LINE_HEIGHT)
  })

  const handleScroll = useEffectEvent(() => {
    const s = live.current
    const scroller = scrollRef.current
    // Scrolled by something other than the glide (the scrollbar, most likely): let that win.
    if (scroller && s.scrollTarget !== null && Math.abs(scroller.scrollTop - s.scrollPos) > 2) stopGlide()
  })

  const handleScrollEnd = useEffectEvent(() => {
    if (live.current.grab !== null) return
    // After the scrollbar was dragged, settle on a line.
    snapScroll()
    // Blank space held below the bar that is now out of view can go.
    if (live.current.scrollTarget === null) holdView()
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
    const onScrollEnd = () => handleScrollEnd()
    // Without scrollend support, treat a pause in scrolling as its end.
    const hasScrollEnd = 'onscrollend' in window
    let timer = 0
    const onScroll = () => {
      handleScroll()
      if (hasScrollEnd) return
      window.clearTimeout(timer)
      timer = window.setTimeout(onScrollEnd, 150)
    }
    scroller.addEventListener('wheel', onWheel, { passive: false }) // passive listeners cannot cancel the native scroll
    scroller.addEventListener('scroll', onScroll)
    if (hasScrollEnd) scroller.addEventListener('scrollend', onScrollEnd)
    return () => {
      window.clearTimeout(timer)
      scroller.removeEventListener('wheel', onWheel)
      scroller.removeEventListener('scroll', onScroll)
      scroller.removeEventListener('scrollend', onScrollEnd)
    }
  }, [])

  useEffect(() => {
    const s = live.current
    return () => {
      cancelAnimationFrame(s.frame)
      cancelAnimationFrame(s.scrollFrame)
    }
  }, [])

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
    if (!live.current.frame) live.current.frame = requestAnimationFrame(dragFrame)
  }

  function handlePointerMove(e: PointerEvent<HTMLDivElement>) {
    const s = live.current
    if (s.grab === null) return
    s.pointerY = e.clientY
    updateRewinding()
    if (s.rewindY === null) dragTo(e.clientY) // while rewinding, the drag frames move the bar
  }

  function handlePointerEnd() {
    const s = live.current
    s.grab = null
    stopDragFrames()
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
  const trackHeight = Math.max(viewHeight, trackFloor, ceilLine(barY + barHeight + (BLANK_LINES + 1) * LINE_HEIGHT))

  return (
    <div className="chat-output" ref={frameRef}>
      <div className="chat-output-scroller" ref={scrollRef} style={{ height: viewHeight }}>
        <div className="chat-output-track" style={{ height: trackHeight }} data-rewinding={rewindY !== null || undefined}>
          <div className="chat-output-text" style={{ height: rewindY ?? barY }}>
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
            style={{ top: rewindY ?? barY }}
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
