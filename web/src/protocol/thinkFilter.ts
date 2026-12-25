/**
 * Strip <think>...</think> blocks from text.
 *
 * Handles complete blocks, bare prefilled `...reasoning...</think>` traces
 * (when `<think>` was part of the prompt), and incomplete trailing `<think>...`
 * blocks during streaming.
 */
export function stripThinkBlocks(text: string): string {
  // Strip complete think blocks
  let result = text.replace(/<think>[\s\S]*?<\/think>\s*/gi, '');
  // Strip bare prefilled reasoning trace ending with `</think>` (no opening `<think>`)
  if (/<\/think>/i.test(result)) {
    result = result.replace(/^[\s\S]*?<\/think>\s*/i, '');
  }
  // Strip incomplete think block at the end (still streaming)
  result = result.replace(/<think>[\s\S]*$/i, '');
  return result;
}
