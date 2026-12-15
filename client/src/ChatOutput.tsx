import {
  Fragment,
  memo,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react'
import { flushSync } from 'react-dom'
import {
  NEWLINE,
  adjustSpan,
  leadOf,
  readContent,
  splitWords,
  toCodePoints,
  tokenOffsets,
  type DomPoint,
  type Span,
} from './outputText'
import type { ServerMessage, ServerSocket, SessionConfig } from './serverSocket'
import SteerBar from './SteerBar'
import './ChatOutput.css'

/** Tokens requested from the server at a time while the text is catching up with the bar. */
const BATCH_SIZE = 4
/**
 * In auto mode the bar always wants more, so requests are kept this far ahead of what has
 * arrived instead of waiting for each batch to render: generation streams without a round
 * trip's pause per batch.
 */
const AUTO_AHEAD = 32
/** Tokens per memoized run of the text: a new token re-renders only the run it lands in. */
const RUN_SIZE = 64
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

/** Pause after the last move of the strength slider before the server is told. */
const ALPHA_DELAY_MS = 250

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

/** The element of each token, in order (a word's separator space is not one). */
function tokenElements(content: HTMLElement): NodeListOf<HTMLElement> {
  return content.querySelectorAll<HTMLElement>(':scope > .chat-output-para > [data-tok]')
}

/** [start, end) of each paragraph: the tokens up to and including a newline, or to the end. */
function paragraphs(tokens: string[]): [number, number][] {
  const out: [number, number][] = []
  let start = 0
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === NEWLINE) {
      out.push([start, i + 1])
      start = i + 1
    }
  }
  if (start < tokens.length) out.push([start, tokens.length])
  return out
}

/**
 * Where the DOM point (`node`, `offset`) falls in tokens.join(''), read from the token element
 * it is in rather than by walking the whole box; null when it is not inside a token's text
 * (the caller then reads the box). Only valid while the box shows exactly `tokens`.
 */
function pointOffset(node: Node, offset: number, tokens: string[], offsets: number[]): number | null {
  if (node.nodeType !== Node.TEXT_NODE) return null
  let el = node.parentElement
  if (el?.tagName === 'MARK') el = el.parentElement
  if (!el) return null
  if (el.dataset.sep !== undefined) {
    const i = +el.dataset.sep
    if (tokens[i] === undefined) return null
    return offsets[i] + (offset > 0 ? leadOf(tokens[i]).length : 0)
  }
  if (el.dataset.tok === undefined || el.dataset.break !== undefined) return null
  const i = +el.dataset.tok
  if (tokens[i] === undefined) return null
  // The word's text nodes, in order: around and inside the steered <mark>, if any.
  let within = 0
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    if (t === node) return offsets[i] + leadOf(tokens[i]).length + within + offset
    within += t.textContent?.length ?? 0
  }
  return null
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

/**
 * One token of the output. A word's leading whitespace is shown as a single space in its own
 * inline span, where the line can break, and the word itself as an unbreakable inline-block
 * whose box is exactly one line tall, which the bar logic measures. A newline is an empty
 * block (a line's height tall when it leaves a blank line). `mark` is the steered span.
 */
function renderToken(tokens: string[], i: number, start: number, mark: Span | null) {
  const token = tokens[i]
  if (token === NEWLINE) {
    return (
      <span
        key={i}
        data-tok={i}
        data-break=""
        className="chat-output-break"
        style={{ height: tokens[i - 1] === NEWLINE ? LINE_HEIGHT : 0 }}
      />
    )
  }
  const lead = leadOf(token)
  const word = token.slice(lead.length)
  const from = start + lead.length
  const sepMarked = mark !== null && lead !== '' && mark.start < from && mark.end > start
  const a = mark ? clamp(mark.start - from, 0, word.length) : 0
  const b = mark ? clamp(mark.end - from, 0, word.length) : 0
  return (
    <Fragment key={i}>
      {lead && (
        <span data-sep={i} className={sepMarked ? 'chat-output-steered' : undefined}>
          {' '}
        </span>
      )}
      <span data-tok={i} className="chat-output-token">
        {b > a ? (
          <>
            {word.slice(0, a)}
            <mark className="chat-output-steered">{word.slice(a, b)}</mark>
            {word.slice(b)}
          </>
        ) : (
          word
        )}
      </span>
    </Fragment>
  )
}

interface RunProps {
  tokens: string[]
  start: number
  end: number
  offsets: number[]
  /** The steered span, if it overlaps these tokens. */
  mark: Span | null
}

/** Tokens [start, end) of the text. */
const TokenRun = memo(function TokenRun({ tokens, start, end, offsets, mark }: RunProps) {
  const out = []
  for (let i = start; i < end; i++) out.push(renderToken(tokens, i, offsets[i], mark))
  return out
}, sameRun)

/** Whether a run would render the same: same tokens (and the one before, which a newline looks at), offsets and mark. */
function sameRun(a: RunProps, b: RunProps): boolean {
  if (a.start !== b.start || a.end !== b.end || a.mark !== b.mark) return false
  if (a.offsets[a.start] !== b.offsets[b.start]) return false
  for (let i = Math.max(0, a.start - 1); i < a.end; i++) if (a.tokens[i] !== b.tokens[i]) return false
  return true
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
  /** The user has edited the text in the box since it was last read back (see commitEdit()). */
  dirty: boolean
  /** The text when the user started editing, and the steered span then. */
  editBase: string
  editMark: Span | null
  /**
   * Edited text the server has not been given yet: it goes with the next message that
   * generates, rewinds or steers. Edits are never sent per keystroke.
   */
  pendingText: string | null
  /** The steered span as shown, in UTF-16 offsets of the text; null when it is not shown. */
  mark: Span | null
  /** Steering as the server last confirmed it; null when generation is not steered. */
  steer: { snippet: string } | null
  /** A steer_set awaiting its steer_status: the span it asked for and that span's text. */
  pendingSteer: { span: Span; snippet: string } | null
  /** Steering strength (alpha) for the next steer_set, and of the current steering. */
  alpha: number
  /** Pending steer_alpha send, or 0. */
  alphaTimer: number
  /** Auto mode: the bar follows the end of the text, so generation goes on until the response ends. */
  auto: boolean
  /** Tokens arrived but not yet rendered are rendered together on this frame (or timer), or 0. */
  tokenFlush: number
  /** How many tokens the last render put in the box. */
  rendered: number
  /** A selectionchange is waiting for the next frame to be read, or 0. */
  selectionFrame: number
}

/**
 * Streamed model output for `prompt` in a scrolling box, with a draggable bar under it.
 *
 * The bar snaps to lines: the text above it is always a whole number of lines tall. Dragging
 * the bar down asks the server for more tokens until the text fills those lines plus one
 * hidden line below (unless the server has sent its ending token); dragging it up rewinds the
 * server and drops the tokens below that. Dragging it past the bottom or top of the box
 * scrolls the box. A changed prompt applies to the tokens generated from then on.
 *
 * The text is editable in place. Edits stay local until the user next generates (moves the
 * bar) or steers: the edited text then goes to the server with that message, once. Selecting
 * text shows a "Steer toward selection" button, which steers generation toward the selected
 * span (highlighted while it is in effect); the bar under the box sets the strength.
 *
 * In auto mode the bar moves down by itself as the text reaches it, so generation goes on
 * until the response ends (or reaches the word limit). Taking hold of the bar (a click, a
 * drag or a key) turns auto mode off, so the bar stays wherever it is put.
 *
 * Bumping `clearSignal` clears the response and the prompt the server has (the caller
 * empties the input box), keeping steering: the next prompt is generated under it.
 *
 * `config` is the session config last given to the socket: when it changes, generation goes
 * on afresh from the end of the text under the new settings (and steering is computed again
 * if the steering layer changed, as the server drops it then).
 */
export default function ChatOutput({
  socket,
  prompt,
  alpha,
  config,
  auto,
  clearSignal,
  onAutoChange,
  onAlphaChange,
  onSteerChange,
  onTokenCount,
}: {
  socket: ServerSocket
  prompt: string
  /** Steering strength: of the current steering, and of the next. */
  alpha: number
  config: SessionConfig
  /** Generate on by itself until the response ends. */
  auto: boolean
  /** Bumped to clear the response and the prompt (but not steering). */
  clearSignal: number
  /** Told how many tokens the response has, whenever that changes. */
  onTokenCount: (count: number) => void
  /** Asks for auto mode off: the user took hold of the bar. */
  onAutoChange: (auto: boolean) => void
  onAlphaChange: (alpha: number) => void
  /** Told what generation is steered toward (null: nothing) and why steering failed, when that changes. */
  onSteerChange: (snippet: string | null, error: string | null) => void
}) {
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
  // Bumped to render the text afresh after the user edited it: the edited DOM is not React's.
  const [editKey, setEditKey] = useState(0)
  // The editKey whose content has been laid out in full once (see the effect below).
  const [settledKey, setSettledKey] = useState(-1)
  const [mark, setMark] = useState<Span | null>(null)
  // While an edit moved the steered span, its old highlight would sit on the wrong text. It is
  // hidden with an attribute outside the editable element: while the user edits, React must not
  // touch the elements inside it, which are the browser's then.
  const [markHidden, setMarkHidden] = useState(false)
  const [steerSnippet, setSteerSnippet] = useState<string | null>(null)
  const [steerError, setSteerError] = useState<string | null>(null)
  const [selection, setSelection] = useState<{ span: Span; top: number; left: number } | null>(null)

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
    dirty: false,
    editBase: '',
    editMark: null,
    pendingText: null,
    mark: null,
    steer: null,
    pendingSteer: null,
    alpha,
    alphaTimer: 0,
    auto,
    tokenFlush: 0,
    rendered: 0,
    selectionFrame: 0,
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

  // -- editing and steering ----------------------------------------------------------------

  /** The text in the box as the user sees it (edits included), and where `points` fall in it. */
  function readBox(points: DomPoint[] = []) {
    const content = contentRef.current
    if (!content) return { text: live.current.tokens.join(''), offsets: points.map(() => null) }
    return readContent(content, live.current.tokens, points)
  }

  /** Attach the edited text, if the server has not had it yet, to a message about to be sent. */
  function withText<M extends object>(message: M): M & { output_text?: string } {
    const text = live.current.pendingText
    return text === null ? message : { ...message, output_text: text }
  }

  /** The user typed or deleted in the box. Nothing is sent: see commitEdit(). */
  function handleInput() {
    const s = live.current
    if (!s.dirty) {
      s.dirty = true
      s.editBase = s.tokens.join('')
      s.editMark = s.mark
      // Words still on their way were generated after the old text: drop them.
      s.epoch = nextEpoch()
      s.outstanding = 0
      setMaxY(Infinity)
    }
    if (s.editMark) {
      // An edit after the steered span leaves it be; one before it moves it; one inside it
      // makes it stale. The highlight comes back (moved) when the edit is read back. (Reading
      // the box walks all of it: only done when there is a span to follow.)
      s.mark = adjustSpan(s.editMark, s.editBase, readBox().text)
      setMarkHidden(s.mark?.start !== s.editMark.start)
    }
    // Keep what is being typed above the bar, where it can be seen.
    const content = contentRef.current
    const sel = window.getSelection()
    if (content && sel && sel.rangeCount > 0) {
      const rect = sel.getRangeAt(0).getBoundingClientRect()
      const y = rect.bottom - content.getBoundingClientRect().top
      if (rect.height > 0 && y > s.barY) {
        s.barY = ceilLine(y)
        setBarY(s.barY)
        s.reveal = true
      }
    }
  }

  /**
   * Take the user's edits into the token list, which the box is then rendered from again. The
   * server gets the edited text with the next message that generates, rewinds or steers.
   */
  function commitEdit() {
    const s = live.current
    if (!s.dirty) return
    const text = readBox().text
    s.dirty = false
    s.tokens = splitWords(text)
    s.pendingText = text
    s.ended = false
    s.outstanding = 0
    flushSync(() => {
      setTokens(s.tokens)
      setEditKey((key) => key + 1)
      setEnded(false)
      setError(null)
      setMaxY(Infinity)
      setMark(s.mark)
      setMarkHidden(false)
    })
  }

  /** Steer generation toward the selected text. */
  function steerToSelection() {
    const s = live.current
    if (!selection || !s.prompt) return
    commitEdit() // the selection's offsets are already in the edited text
    const text = s.tokens.join('')
    const { span } = selection
    s.pendingSteer = { span, snippet: text.slice(span.start, span.end) }
    const sent = socket.send(withText({
      type: 'steer_set' as const,
      epoch: s.epoch,
      char_start: toCodePoints(text, span.start),
      char_end: toCodePoints(text, span.end),
      alpha: s.alpha,
    }))
    if (sent) s.pendingText = null
    else setSteerError('not connected to the server')
    window.getSelection()?.removeAllRanges()
    setSelection(null)
    pump()
  }

  function clearSteering() {
    const s = live.current
    commitEdit() // the highlight goes, which re-renders the text
    window.clearTimeout(s.alphaTimer)
    s.pendingSteer = null
    s.steer = null
    s.mark = s.editMark = null
    setMark(null)
    setSteerSnippet(null)
    setSteerError(null)
    socket.send({ type: 'steer_clear' })
  }

  function changeAlpha(value: number) {
    const s = live.current
    if (value === s.alpha) return
    s.alpha = value
    if (!s.steer) return
    window.clearTimeout(s.alphaTimer)
    s.alphaTimer = window.setTimeout(() => socket.send({ type: 'steer_alpha', alpha: live.current.alpha }), ALPHA_DELAY_MS)
  }

  /** Snap the bar to the line nearest `y`, drop tokens it no longer needs and request any it does. */
  function moveBar(y: number) {
    const s = live.current
    commitEdit() // moving the bar generates or rewinds: from the text as edited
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
    const rendered = tokenElements(content)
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
    if (socket.send(withText({ type: 'rewind' as const, epoch: s.epoch, length: keep }))) s.pendingText = null
    // The steered span cannot reach past the text: what is generated there later is new.
    const length = s.tokens.join('').length
    if (s.mark && s.mark.end > length) {
      s.mark = s.mark.start < length ? { start: s.mark.start, end: length } : null
      setMark(s.mark)
    }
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
    autoAdvance()
    const s = live.current
    const content = contentRef.current
    // While the user is editing, nothing generates until they move the bar (see commitEdit()).
    if (!content || !s.prompt || s.ended || s.dirty || !socket.isOpen) return
    if (s.auto) {
      // The bar follows the text whatever arrives: keep the requests ahead of it.
      if (s.outstanding > AUTO_AHEAD / 2) return
      const count = AUTO_AHEAD - s.outstanding
      if (socket.send(withText({ type: 'generate' as const, epoch: s.epoch, count }))) {
        s.outstanding += count
        s.pendingText = null
      }
      return
    }
    if (s.outstanding > 0) return
    // Wait until the tokens we hold are on screen, otherwise the measurement is stale.
    if (s.rendered !== s.tokens.length) return
    if (contentBottom(content) >= reach(s.barY) - LINE_HEIGHT / 2) return
    if (socket.send(withText({ type: 'generate' as const, epoch: s.epoch, count: BATCH_SIZE }))) {
      s.outstanding = BATCH_SIZE
      s.pendingText = null
    }
  }

  /**
   * Auto mode: move the bar down to the end of the text, which pump() then asks to go a line
   * further. pump() calls it, after every render among other times, so it keeps going until
   * the response ends. Leaves
   * the bar be while it is held, rewinding or the text is being edited. The box scrolls along
   * if the bar was in view.
   */
  function autoAdvance() {
    const s = live.current
    const content = contentRef.current
    const scroller = scrollRef.current
    if (!s.auto || !content || !scroller || !s.prompt || s.ended || s.dirty) return
    if (s.grab !== null || s.rewindY !== null) return
    if (s.rendered !== s.tokens.length) return // not on screen yet
    // At least the first line: with the bar at the top no text is wanted at all.
    const end = Math.max(LINE_HEIGHT, ceilLine(contentBottom(content)))
    if (end <= s.barY) return
    const following = s.barY <= visibleRange(s.scrollTarget ?? scroller.scrollTop).max
    s.barY = end
    setBarY(end)
    if (following) s.reveal = true
  }

  /**
   * Give the server the prompt and the text we hold; it generates from both from now on.
   * Also used after a reconnect, when the server's session is fresh.
   */
  function sendPrompt() {
    const s = live.current
    if (!socket.isOpen) return
    commitEdit()
    s.epoch = nextEpoch()
    s.outstanding = 0
    // The tokens are the response as the user has it, edits included.
    if (socket.send({ type: 'prompt', epoch: s.epoch, text: s.prompt, tokens: s.tokens })) s.pendingText = null
    pump()
  }

  /**
   * The server dropped steering (a new connection, or another steering layer): steer it again
   * toward the same span. `reason` says why, should that span be gone.
   */
  function resendSteering(reason: string) {
    const s = live.current
    if (!s.prompt) {
      // Cleared: the text the vector came from is gone, so it cannot be rebuilt.
      if (s.steer || s.pendingSteer) {
        s.steer = s.pendingSteer = null
        s.mark = s.editMark = null
        setMark(null)
        setSteerSnippet(null)
        setSteerError(`${reason}, and the text it steered toward was cleared: select text to steer again`)
      }
      return
    }
    const text = s.tokens.join('')
    if (!s.pendingSteer) {
      if (!s.steer) return
      if (!s.mark) {
        // The span was edited away; the vector it gave cannot be rebuilt.
        s.steer = null
        setSteerSnippet(null)
        setSteerError(`${reason} and the steered text has since changed: select it again`)
        return
      }
      s.pendingSteer = { span: s.mark, snippet: s.steer.snippet }
    }
    const span = s.pendingSteer.span
    socket.send({
      type: 'steer_set',
      epoch: s.epoch,
      char_start: toCodePoints(text, span.start),
      char_end: toCodePoints(text, span.end),
      alpha: s.alpha,
    })
  }

  /**
   * Render the tokens that arrived, once per frame however many came: tokens stream in far
   * faster than they are worth rendering one by one. A hidden tab gets no frames, so a timer.
   */
  function scheduleTokens() {
    const s = live.current
    if (s.tokenFlush) return
    const flush = () => {
      s.tokenFlush = 0
      setTokens(s.tokens)
    }
    s.tokenFlush = document.hidden ? -window.setTimeout(flush, 0) : requestAnimationFrame(flush)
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
    resendSteering('the connection dropped')
  })

  /** The session config changed (and went out on the socket just before this). */
  const handleConfigChanged = useEffectEvent((layerChanged: boolean) => {
    const s = live.current
    // A new connection is sent the prompt and steering again anyway.
    if (!socket.isOpen) return
    if (!s.prompt) {
      if (layerChanged) resendSteering('the steering layer changed') // which drops it, if cleared
      return
    }
    if (s.dirty) {
      // Mid-edit the span's offsets are not the server's: steering cannot be rebuilt now.
      // Nothing else to do: the edit, once committed, goes on from the edited text.
      if (layerChanged && (s.steer || s.pendingSteer)) {
        s.steer = s.pendingSteer = null
        s.mark = s.editMark = null
        setSteerSnippet(null)
        setSteerError('the steering layer changed while the text was being edited: select it again')
      }
      return
    }
    // Words generated ahead under the old settings are gone; and a response that ended at
    // the old word limit may go on under a higher one.
    s.epoch = nextEpoch()
    s.outstanding = 0
    s.ended = false
    setEnded(false)
    setError(null)
    setMaxY(Infinity)
    if (socket.send(withText({ type: 'rewind' as const, epoch: s.epoch, length: s.tokens.length }))) s.pendingText = null
    if (layerChanged) resendSteering('the steering layer changed')
    pump()
  })

  /**
   * Clear the response and the prompt, at once and on the server too. Steering stays: its
   * vector is the server's, and the next prompt is generated under it. Its highlight goes
   * with the text.
   */
  const handleClear = useEffectEvent(() => {
    const s = live.current
    stopDragFrames()
    if (s.dirty) {
      s.dirty = false
      setEditKey((key) => key + 1) // the edited DOM is the browser's: render the box afresh
    }
    s.prompt = '' // the caller empties the input box, which then settles on the same
    s.epoch = nextEpoch()
    s.outstanding = 0
    s.ended = false
    s.tokens = []
    s.pendingText = null
    s.mark = s.editMark = null
    s.barY = 0
    setTokens([])
    setEnded(false)
    setError(null)
    setMaxY(Infinity)
    setMark(null)
    setMarkHidden(false)
    setSelection(null)
    setBarY(0)
    setTrackFloor(0)
    jumpScroll(0)
    socket.send({ type: 'prompt', epoch: s.epoch, text: '', tokens: [] })
  })

  const handleAlphaProp = useEffectEvent((value: number) => changeAlpha(value))
  const reportSteer = useEffectEvent((snippet: string | null, error: string | null) => onSteerChange(snippet, error))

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
    if (message.type === 'steer_status') {
      const pending = s.pendingSteer
      s.pendingSteer = null
      setSteerError(message.error ?? null)
      if (!message.active) {
        s.steer = null
        s.mark = s.editMark = null
        if (!s.dirty) setMark(null) // else when the edit is read back
        setSteerSnippet(null)
      } else if (pending && !message.error) {
        // A new steer_set took effect (a failed one leaves the previous steering in place).
        s.steer = { snippet: pending.snippet }
        s.mark = pending.span
        if (s.dirty) {
          // Typed since it was sent: the span's offsets no longer line up with the box.
          s.mark = s.editMark = null
        } else {
          setMark(s.mark)
        }
        setSteerSnippet(pending.snippet)
      }
    } else if (message.type === 'token') {
      if (s.dirty || message.epoch !== s.epoch || message.index !== s.tokens.length) return
      s.outstanding = Math.max(0, s.outstanding - 1)
      s.tokens = [...s.tokens, message.text]
      scheduleTokens()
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

  const handleAutoProp = useEffectEvent((value: boolean) => {
    live.current.auto = value
    pump()
  })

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

  /** Offer to steer toward the selection while text in the box is selected. */
  const handleSelectionChange = useEffectEvent(() => {
    const content = contentRef.current
    const frame = frameRef.current
    const sel = window.getSelection()
    if (!content || !frame || !sel || sel.rangeCount === 0 || sel.isCollapsed) {
      setSelection(null)
      return
    }
    const range = sel.getRangeAt(0)
    if (!content.contains(range.startContainer) || !content.contains(range.endContainer)) {
      setSelection(null)
      return
    }
    const s = live.current
    // Unedited, each end is found from its own token; otherwise the box is read.
    const offsets = s.dirty ? null : tokenOffsets(s.tokens)
    let start = offsets && pointOffset(range.startContainer, range.startOffset, s.tokens, offsets)
    let end = offsets && pointOffset(range.endContainer, range.endOffset, s.tokens, offsets)
    if (start === null || end === null) {
      ;[start, end] = readBox([
        { node: range.startContainer, offset: range.startOffset },
        { node: range.endContainer, offset: range.endOffset },
      ]).offsets
    }
    if (start === null || end === null || end <= start) {
      setSelection(null)
      return
    }
    const rect = range.getBoundingClientRect()
    const box = frame.getBoundingClientRect()
    setSelection({ span: { start, end }, top: rect.top - box.top, left: rect.left + rect.width / 2 - box.left })
  })

  useEffect(() => {
    // A drag fires many per frame: read the selection once a frame.
    const s = live.current
    const onSelectionChange = () => {
      if (s.selectionFrame) return
      s.selectionFrame = requestAnimationFrame(() => {
        s.selectionFrame = 0
        handleSelectionChange()
      })
    }
    document.addEventListener('selectionchange', onSelectionChange)
    return () => document.removeEventListener('selectionchange', onSelectionChange)
  }, [])

  useEffect(() => {
    const unsubscribe = socket.subscribe({
      onOpen: () => handleOpen(),
      onMessage: (message) => handleMessage(message),
    })
    return unsubscribe
  }, [socket])

  useEffect(() => handleAlphaProp(alpha), [alpha])

  useEffect(() => handleAutoProp(auto), [auto])

  const lastClear = useRef(clearSignal)
  useEffect(() => {
    if (clearSignal === lastClear.current) return
    lastClear.current = clearSignal
    handleClear()
  }, [clearSignal])

  const reportCount = useEffectEvent((count: number) => onTokenCount(count))
  useEffect(() => reportCount(tokens.length), [tokens.length])

  useEffect(() => reportSteer(steerSnippet, steerError), [steerSnippet, steerError])

  // Skips the first config: a connection starts with it.
  const lastConfig = useRef(config)
  useEffect(() => {
    const last = lastConfig.current
    if (config === last) return
    lastConfig.current = config
    handleConfigChanged(config.layer !== last.layer)
  }, [config])

  // The prompt is whatever is in the input box; wait for typing to pause before using it.
  useEffect(() => {
    const timer = window.setTimeout(() => handlePromptSettled(), PROMPT_DELAY_MS)
    return () => window.clearTimeout(timer)
  }, [prompt])

  // A new content element (editKey) is laid out in full before off-screen paragraphs may be
  // skipped: each paragraph then remembers its real height (contain-intrinsic-size: auto)
  // rather than standing in at one line, which would move the text under the bar.
  useEffect(() => {
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => setSettledKey(editKey))
    })
    return () => cancelAnimationFrame(frame)
  }, [editKey])

  // Observed again after an edit, which renders a new content element (editKey).
  useEffect(() => {
    const observer = new ResizeObserver(() => handleObserved())
    for (const el of [frameRef.current, barRef.current, contentRef.current]) if (el) observer.observe(el)
    return () => observer.disconnect()
  }, [editKey])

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
      cancelAnimationFrame(s.selectionFrame)
      if (s.tokenFlush > 0) cancelAnimationFrame(s.tokenFlush)
      else window.clearTimeout(-s.tokenFlush)
      window.clearTimeout(s.alphaTimer)
    }
  }, [])

  // A token landing on the current line does not change the text's height, so the
  // observer stays quiet; check after every render whether the text still falls short.
  useEffect(() => {
    live.current.rendered = tokens.length
    handleRendered()
  }, [tokens])

  // After a keyboard move, scroll once the box has grown to make room for the bar.
  useLayoutEffect(() => {
    const s = live.current
    if (!s.reveal) return
    s.reveal = false
    revealBar()
  })

  /** The user moves the bar themselves: auto mode would fight them, so it goes off. */
  function stopAuto() {
    const s = live.current
    if (!s.auto) return
    s.auto = false // at once, before the prop comes back round
    onAutoChange(false)
  }

  function handlePointerDown(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    stopAuto()
    commitEdit() // measure the edited text from the start of the drag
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
    stopAuto()
    s.reveal = true
    moveBar(target)
    revealBar() // in case the bar did not move but is out of view
  }

  const canUp = barY > 0
  const canDown = barY < maxY
  const lines = barY / LINE_HEIGHT
  // Room for the bar and the blank lines below it, plus one more line to scroll into while dragging.
  const trackHeight = Math.max(viewHeight, trackFloor, ceilLine(barY + barHeight + (BLANK_LINES + 1) * LINE_HEIGHT))
  const offsets = tokenOffsets(tokens)

  return (
    <>
    <div className="chat-output" ref={frameRef}>
      <div className="chat-output-scroller" ref={scrollRef} style={{ height: viewHeight }}>
        <div className="chat-output-track" style={{ height: trackHeight }} data-rewinding={rewindY !== null || undefined}>
          <div className="chat-output-text" style={{ height: rewindY ?? barY }} data-stale-mark={markHidden || undefined}>
            <div
              className="chat-output-content"
              key={editKey}
              ref={contentRef}
              style={{ lineHeight: `${LINE_HEIGHT}px` }}
              contentEditable="plaintext-only"
              suppressContentEditableWarning
              spellCheck={false}
              role="textbox"
              aria-multiline="true"
              aria-label="Output (editable)"
              data-settled={settledKey === editKey || undefined}
              onInput={handleInput}
            >
              {/* Paragraphs are blocks the browser skips laying out and painting while they are
                  off screen (content-visibility); within one, tokens render in memoized runs. */}
              {paragraphs(tokens).map(([ps, pe]) => {
                const runs = []
                for (let r = ps; r < pe; r += RUN_SIZE) {
                  const re = Math.min(r + RUN_SIZE, pe)
                  const runMark = mark && mark.start < offsets[re] && mark.end > offsets[r] ? mark : null
                  runs.push(<TokenRun key={r} tokens={tokens} start={r} end={re} offsets={offsets} mark={runMark} />)
                }
                return (
                  <span key={ps} className="chat-output-para">
                    {runs}
                  </span>
                )
              })}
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

      {selection && prompt && (
        <button
          type="button"
          className="chat-output-steer"
          style={{
            top: selection.top >= 36 ? selection.top - 34 : selection.top + LINE_HEIGHT + 4,
            left: clamp(selection.left, 90, (frameRef.current?.clientWidth ?? 180) - 90),
          }}
          // Keep the selection: a click would otherwise collapse it before the button sees it.
          onMouseDown={(e) => e.preventDefault()}
          onClick={steerToSelection}
        >
          Steer toward selection
        </button>
      )}
    </div>
    <SteerBar snippet={steerSnippet} alpha={alpha} error={steerError} onAlpha={onAlphaChange} onClear={clearSteering} />
    </>
  )
}
