/**
 * The output box's text as tokens (words), as the user edits it, and the offsets used to
 * steer toward a part of it.
 *
 * Offsets on the client are UTF-16 code units (JavaScript string indices); the server counts
 * Unicode code points, so offsets are converted with toCodePoints() before they are sent.
 */

/** The token the server sends for a line break. */
export const NEWLINE = '\n'

/**
 * Splits text into tokens the way the server does (server/main.py WORD_RE): a word with its
 * leading spaces, a single newline, or trailing spaces.
 */
const WORD_RE = /\n|[^\S\n]*\S+|[^\S\n]+/g

export function splitWords(text: string): string[] {
  return text.match(WORD_RE) ?? []
}

/** A token's leading whitespace, which the box shows as a single space. */
export function leadOf(token: string): string {
  return /^[^\S\n]*/.exec(token)![0]
}

/** Where each token starts in tokens.join(''), plus the total length at the end. */
export function tokenOffsets(tokens: string[]): number[] {
  const offsets = [0]
  for (const token of tokens) offsets.push(offsets[offsets.length - 1] + token.length)
  return offsets
}

/** A UTF-16 offset into `text` as a code point offset (what the server counts). */
export function toCodePoints(text: string, offset: number): number {
  return Array.from(text.slice(0, offset)).length
}

export interface DomPoint {
  node: Node
  offset: number
}

/**
 * Reads the output box back into text, and finds where in that text the given DOM points
 * (such as the ends of the selection) fall.
 *
 * The box shows a token's leading whitespace as one space in a `data-sep` span and a newline as
 * an empty `data-break` block, so a separator still holding its single space stands for the
 * token's real whitespace: an untouched box reads back as exactly tokens.join(''). Whatever
 * the user typed or deleted is read as it is, including the line breaks a browser inserts
 * (<br>, or a <div> around a new line).
 */
export function readContent(
  content: HTMLElement,
  tokens: string[],
  points: DomPoint[] = [],
): { text: string; offsets: (number | null)[] } {
  let text = ''
  const offsets: (number | null)[] = points.map(() => null)
  const at = (node: Node, offset: number, value: number) => {
    points.forEach((p, k) => {
      if (offsets[k] === null && p.node === node && p.offset === offset) offsets[k] = value
    })
  }

  const visit = (node: Node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      const value = node.textContent ?? ''
      const sep = node.parentElement?.dataset.sep
      if (sep !== undefined && value === ' ' && tokens[+sep] !== undefined) {
        const lead = leadOf(tokens[+sep])
        at(node, 0, text.length)
        at(node, 1, text.length + lead.length)
        text += lead
        return
      }
      points.forEach((p, k) => {
        if (offsets[k] === null && p.node === node) offsets[k] = text.length + Math.min(p.offset, value.length)
      })
      // Browsers type a no-break space where an ordinary one would collapse (a trailing or
      // second space): the user meant a space. Same length, so the offsets hold.
      text += value.replace(/\u00a0/g, ' ')
      return
    }
    if (!(node instanceof HTMLElement)) return
    if (node.tagName === 'BR') {
      text += '\n'
      return
    }
    if (node !== content && node.dataset.break !== undefined) text += '\n'
    else if (node !== content && /^(DIV|P)$/.test(node.tagName) && text && !text.endsWith('\n')) text += '\n'
    const children = node.childNodes
    for (let k = 0; k < children.length; k++) {
      at(node, k, text.length)
      visit(children[k])
    }
    at(node, children.length, text.length)
  }

  visit(content)
  return { text, offsets }
}

/** A highlighted range of the text, in UTF-16 offsets. */
export interface Span {
  start: number
  end: number
}

/**
 * Where `span` ends up after `before` was edited into `after`: unchanged if the edit is after
 * it, shifted if the edit is wholly before it, and null if the edit touches it.
 */
export function adjustSpan(span: Span, before: string, after: string): Span | null {
  let prefix = 0
  const limit = Math.min(before.length, after.length)
  while (prefix < limit && before[prefix] === after[prefix]) prefix++
  if (prefix >= span.end) return span
  let suffix = 0
  while (suffix < limit - prefix && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) suffix++
  if (before.length - suffix <= span.start) {
    const shift = after.length - before.length
    return { start: span.start + shift, end: span.end + shift }
  }
  return null
}
