/** Steering strength (alpha): below zero steers away from the selected text. */
export const MIN_ALPHA = -2
export const MAX_ALPHA = 2
export const DEFAULT_ALPHA = 0.8

/** How steering at `alpha` reads in a sentence: "Steering toward" or "Steering away from". */
export function steerVerb(alpha: number): string {
  return alpha < 0 ? 'Steering away from' : 'Steering toward'
}
