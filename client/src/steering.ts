/** Steering strength (alpha): below zero steers away from the selected text. */
export const MIN_ALPHA = -5
export const MAX_ALPHA = 5
export const DEFAULT_ALPHA = 3

/** How steering at `alpha` reads in a sentence: "Steering toward" or "Steering away from". */
export function steerVerb(alpha: number): string {
  return alpha < 0 ? 'Steering away from' : 'Steering toward'
}
