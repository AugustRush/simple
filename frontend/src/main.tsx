import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'
import { applyTheme, readThemePreference, resolveTheme } from './lib/theme'
import { applyChatFontSize, readChatFontSize } from './lib/chatFont'

const root = document.getElementById('root')!

// Before the first paint, on `html` -- which is what every theme rule selects on.
// This used to set the attribute on `#root`, which no rule matches, so a
// light-theme reader got one frame of the dark `:root` tokens on every reload.
applyTheme(resolveTheme(readThemePreference()))

// Same place, same reason: a custom property read by stylesheets that match
// outside the React tree. Applying it after mount would let one frame of prose
// render at the default size and then jump.
applyChatFontSize(readChatFontSize())

//: How the last interaction arrived: pointer or keyboard.
//:
//: Focus rings are a keyboard affordance, and `:focus-visible` is supposed to
//: know that -- but it does not when focus is moved *by script*, which is what
//: antd does when it hands focus back to the button that opened a modal. The
//: button then wears a 2px ring for the rest of the visit, after a click, and on
//: a solid primary it reads as a second border rather than a focus indicator
//: (measured on the memory toolbar).
//:
//: So the ring is made conditional on how the person is actually working: the
//: stylesheets only draw it when the answer is "keyboard".
document.documentElement.dataset.input = 'pointer'
window.addEventListener(
  'pointerdown',
  () => { document.documentElement.dataset.input = 'pointer' },
  { capture: true, passive: true },
)
window.addEventListener(
  'keydown',
  () => { document.documentElement.dataset.input = 'keyboard' },
  { capture: true, passive: true },
)

ReactDOM.createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
