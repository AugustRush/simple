/** Markdown → HTML for the transcript.
 *
 * Why a parser and not a regex pass
 * ---------------------------------
 * This was 92 lines of `String.replace` that understood fenced code, inline
 * code, links, headings and `- ` lists. It did not understand tables -- so a
 * GFM table arrived in the transcript as a paragraph of pipe characters, which
 * is what a reader saw: `| 工具 | 用途 |` and a row of dashes underneath. It also
 * had no ordered lists, no block quotes, no horizontal rules and no nested
 * lists; each of those was a separate afternoon of regex work, and every one of
 * them is already specified.
 *
 * Markdown is a specification, not a format to be re-derived. `marked` is that
 * specification in 35KB, and what is left here is the part that is *ours*:
 *
 *   - code blocks get our own header and language label, because the transcript
 *     shows them as a card rather than a bare `<pre>`
 *   - images go through `markdownMediaHref`, which attaches the session and its
 *     token -- a relative path in an agent's answer is a file in *that session's*
 *     workspace, and a bare `<img src>` cannot say so
 *   - links get `target="_blank"`, and internal ones get the session attached
 *
 * Those three are the only things a generic renderer cannot know. Everything
 * else is the specification's business.
 */

import { Marked } from 'marked'
import { escapeHtml, markdownMediaHref, replaceMarkdownImages } from './media'

/** One instance for the whole app: `marked` keeps its lexer state per instance,
 *  and building one per message would rebuild the grammar for every bubble. */
const marked = new Marked({
  gfm: true,
  breaks: true,
})

// Our code-block card, in place of `<pre><code>`. The language label comes from
// the fence's info string; a fence with no language says "code", which is what
// the old renderer said too.
marked.use({
  renderer: {
    code({ text, lang }: { text: string; lang?: string }) {
      const label = lang ? escapeHtml(lang.split(/\s+/)[0]) : 'code'
      return (
        `<div class="code-block"><div class="code-block-head"><span>${label}</span></div>` +
        `<pre><code>${escapeHtml(text)}</code></pre></div>`
      )
    },
    // A link in an answer leaves the app: it goes to a page the transcript does
    // not own, so it opens in a new tab and does not get a handle on ours.
    link({ href, title, tokens }: { href: string; title?: string | null; tokens: unknown[] }) {
      const label = marked.Parser.parseInline(tokens as never) as string
      const titleAttr = title ? ` title="${escapeHtml(title)}"` : ''
      return `<a href="${escapeHtml(href)}"${titleAttr} target="_blank" rel="noreferrer">${label}</a>`
    },
  },
})

export function markdownToHtml(
  text: string,
  sessionId?: string | null,
  token?: string | null,
): string {
  const source = String(text || '')
  if (!source.trim()) return ''

  // Images are lifted out before parsing: their target needs the session and its
  // token, which the parser cannot supply, and a placeholder keeps the `alt` and
  // the position while the rest of the document is parsed normally.
  const images: string[] = []
  const withPlaceholders = replaceMarkdownImages(source, (alt, target) => {
    const index = images.length
    const href = markdownMediaHref(target, sessionId, token)
    images.push(
      `<img class="md-img" src="${escapeHtml(href)}" alt="${escapeHtml(alt)}" loading="lazy" />`,
    )
    return `\u0000IMAGE${index}\u0000`
  })

  let html = marked.parse(withPlaceholders, { async: false }) as string

  // A `display: table` element ignores `overflow`, so a wide table cannot scroll
  // itself -- it widens the bubble instead and pushes the page. The wrapper is
  // what carries the scroll; see `.md-table-wrap` in 03-chat.css.
  html = html.replace(/<table>/g, '<div class="md-table-wrap"><table>')
  html = html.replace(/<\/table>/g, '</table></div>')

  // A placeholder that landed inside a paragraph is a lone token; one that landed
  // in its own paragraph is wrapped in `<p>`. Both are the image itself, so the
  // wrapper goes -- an `<img>` in a `<p>` gets the paragraph's margins and the
  // picture sits low in its own bubble.
  html = html.replace(/<p>\s*\u0000IMAGE(\d+)\u0000\s*<\/p>/g, (_m, i: string) => images[Number(i)] || '')
  html = html.replace(/\u0000IMAGE(\d+)\u0000/g, (_m, i: string) => images[Number(i)] || '')

  return html
}
