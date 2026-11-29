/** The conversation's font size, as a setting.
 *
 * Why a setting at all: a chat pane is read for minutes at a time, and the
 * useful range is narrow but genuinely different per person -- 13px on a 27"
 * display and 13px on a laptop lid are not the same reading experience. pi-web
 * exposes this as `--chat-content-font-size`; the same idea, with the value
 * stored locally because it is a property of *this browser's* display, not of
 * the account.
 *
 * Why one token rather than a class per size: every element in a message reads
 * `--chat-font-size` (see 01-theme-tokens.css), so changing one custom property
 * moves the whole transcript at once. A class per size would have to be applied
 * to each element, and the first one somebody forgot would be the bug.
 */

export const CHAT_FONT_SIZES = [13, 14, 15, 16, 17] as const

export type ChatFontSize = (typeof CHAT_FONT_SIZES)[number]

const STORAGE_KEY = 'simple.chat.fontSize'

export const DEFAULT_CHAT_FONT_SIZE: ChatFontSize = 14

function isSize(value: unknown): value is ChatFontSize {
  return (CHAT_FONT_SIZES as readonly number[]).includes(Number(value))
}

export function readChatFontSize(): ChatFontSize {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (raw !== null && isSize(Number(raw))) return Number(raw) as ChatFontSize
  } catch {
    // Storage refused (private mode, a locked profile): the default is right.
  }
  return DEFAULT_CHAT_FONT_SIZE
}

/** Write the size to the document and remember it.
 *
 * Set on `documentElement`, not on `#root`: the token is read by rules that
 * match outside the React tree too (the composer's textarea is styled from
 * 04-composer.css), and a variable set on `#root` would leave those at the
 * default. This is the same mistake the theme made once -- it wrote
 * `data-theme` on `#root` while every rule selected `html[data-theme]`.
 */
export function applyChatFontSize(size: ChatFontSize): void {
  const clean = isSize(size) ? size : DEFAULT_CHAT_FONT_SIZE
  document.documentElement.style.setProperty('--chat-font-size', `${clean}px`)
  try {
    window.localStorage.setItem(STORAGE_KEY, String(clean))
  } catch {
    // The size still applies for this visit; only the memory of it is lost.
  }
}
