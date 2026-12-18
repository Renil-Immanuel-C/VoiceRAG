// Things Python can't do for opening a page and the empty state:
// - Fade the loading screen out once everything is there, and let the empty state's text and cards come in (see theme.css).
// - Without a document, a card opens the file dialog (data.pick). The app then does what the card says with the new file.
// - After a suggestion that the visitor completes, the cursor goes to the end of the chat box. data.focus changes each time.
// - Streamlit opens pages with a chat box at their end. An empty chat (data.top, its id) should open at the heading.
// - Citation badges in answers open their source in the side panel (trigger "cite"); times are shown in the visitor's own
//   time zone; switching to another chat (data.chat) fades the conversation in; Escape closes the source panel.
const root = document.documentElement
const drawing = () => document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState !== "notRunning"
const pause = (ms) => new Promise((r) => setTimeout(r, ms))

export default function ({ data, setTriggerValue }) {
  window.__voiceragCite = setTriggerValue
  if (window.__voiceragChat !== undefined && data.chat !== window.__voiceragChat && "vrReady" in root.dataset) switchIn()
  window.__voiceragChat = data.chat
  if (!window.__voiceragWatching) {
    window.__voiceragWatching = true
    watchPage()
  }
  if (window.__voiceragPick === undefined) {
    document.addEventListener("click", (e) => {
      if (window.__voiceragPick && e.target.closest?.('[class*="st-key-prompt-"] button')) pickFiles()
    })
  }
  window.__voiceragPick = data.pick
  window.__voiceragPicked = data.picked

  if (!window.__voiceragOpened) {
    window.__voiceragOpened = true
    openPage()
  }

  if (data.top !== window.__voiceragTop) {
    window.__voiceragTop = data.top
    if (data.top && "vrReady" in root.dataset) comeIn() // a new or another empty chat
    const main = document.querySelector(".stMain")
    if (data.top && main) {
      // it scrolls again as parts of the page arrive, so stay at the top until they have, or until the visitor does something
      const toTop = () => main.scrollTo(0, 0)
      const size = new ResizeObserver(toTop)
      const stop = () => {
        size.disconnect()
        main.removeEventListener("scroll", toTop)
        for (const type of ["wheel", "touchstart", "pointerdown", "keydown"]) window.removeEventListener(type, stop, true)
      }
      size.observe(main.firstElementChild)
      main.addEventListener("scroll", toTop)
      for (const type of ["wheel", "touchstart", "pointerdown", "keydown"]) window.addEventListener(type, stop, true)
      setTimeout(stop, 2000)
      toTop()
    }
  }

  if (!data.focus || window.__voiceragFocused === data.focus) return
  window.__voiceragFocused = data.focus
  const started = performance.now()
  const timer = setInterval(() => {
    const box = document.querySelector('[data-testid="stChatInputTextArea"]')
    const ready = box && !box.disabled
    if (ready) {
      box.focus()
      box.setSelectionRange(box.value.length, box.value.length)
    }
    if (ready || performance.now() - started > 3000) clearInterval(timer)
  }, 50)
  return () => clearInterval(timer)
}

// The click also redraws the page, which replaces Streamlit's file input while the dialog is open. So the dialog belongs
// to an input of our own, and the files go to the upload box once the app knows the choice (data.picked) and is done drawing.
function pickFiles() {
  const own = Object.assign(document.createElement("input"), { type: "file", accept: ".pdf,application/pdf", multiple: true })
  own.addEventListener("change", async () => {
    const started = performance.now()
    while ((!window.__voiceragPicked || drawing()) && performance.now() - started < 10000) await pause(50)
    const box = document.querySelector('[data-testid="stFileUploaderDropzoneInput"]')
    if (!box || box.disabled) return
    const files = new DataTransfer()
    for (const file of own.files) files.items.add(file)
    box.files = files.files
    box.dispatchEvent(new Event("change", { bubbles: true }))
  })
  own.click()
}

// The loading screen lasts as long as the loading does, but long enough to be read when that is very short.
async function openPage() {
  const splash = document.querySelector(".vr-splash")
  const moving = !matchMedia("(prefers-reduced-motion: reduce)").matches
  let skip = !splash || !moving
  addEventListener("pointerdown", () => (skip = true), { once: true })
  addEventListener("keydown", () => (skip = true), { once: true })
  let quiet = 0
  while (performance.now() < 60000) {
    await pause(50)
    quiet = !drawing() && document.querySelector(".vr-end") ? quiet + 50 : 0 // .vr-end: the last thing on every page; it may draw twice
    if (quiet >= 200 && (skip || performance.now() - (window.__voiceragSplash ?? 0) >= 1200)) break
  }
  root.dataset.vrReady = ""
  comeIn()
}

// ---- citations, times and the source panel ----------------------------------------------------------------------------
const badgeOf = (target) => target.closest?.('[data-testid="stChatMessage"] .stMarkdownBadge')
const answerOf = (badge) => badge.closest('[data-testid="stChatMessage"]')?.querySelector("[data-answer]")?.dataset.answer

function cite(badge) {
  const id = answerOf(badge)
  const number = Number.parseInt(badge.textContent, 10)
  if (!id || !Number.isInteger(number)) return
  window.__voiceragPanelFocus = true
  window.__voiceragCite?.("cite", { id, n: number })
}

// Streamlit sets the theme's colour scheme on its app element only. Dialogs and popovers are outside it, and theme.css's
// light-dark() colours there would follow the light scheme: the page root gets the same scheme as the app.
function followScheme() {
  const app = document.querySelector('[data-testid="stApp"]')
  if (app) root.style.colorScheme = getComputedStyle(app).colorScheme
}

function tidy() {
  followScheme()
  // Streamlit's page links don't say which page is open: aria-current tells assistive technology, and theme.css styles it
  for (const link of document.querySelectorAll('[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]')) {
    const here = new URL(link.getAttribute("href"), location.href).pathname === location.pathname
    if (here !== link.hasAttribute("aria-current")) here ? link.setAttribute("aria-current", "page") : link.removeAttribute("aria-current")
  }
  // badges of finished answers are buttons; those still being written are not (they have no answer id yet)
  for (const badge of document.querySelectorAll('[data-testid="stChatMessage"] .stMarkdownBadge:not([tabindex])')) {
    if (!answerOf(badge)) continue
    badge.tabIndex = 0
    badge.setAttribute("role", "button")
    badge.setAttribute("aria-label", `Show source ${badge.textContent.trim()}`)
  }
  const local = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" })
  const full = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" })
  for (const time of document.querySelectorAll("time.vr-time:not([data-local])")) {
    const at = new Date(time.getAttribute("datetime"))
    if (Number.isNaN(at.getTime())) continue
    time.textContent = local.format(at)
    time.title = full.format(at)
    time.dataset.local = ""
  }
  const close = document.querySelector('.st-key-context-close button')
  if (close && window.__voiceragPanelFocus) {
    window.__voiceragPanelFocus = false
    close.focus({ preventScroll: true })
  }
}

function watchPage() {
  document.addEventListener("click", (e) => {
    const badge = badgeOf(e.target)
    if (badge) cite(badge)
  })
  document.addEventListener("keydown", (e) => {
    const badge = badgeOf(e.target)
    if (badge && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault()
      cite(badge)
    } else if (e.key === "Escape" && document.querySelector(".st-key-context-panel") && !document.querySelector('[role="dialog"]')) {
      document.querySelector(".st-key-context-close button")?.click()
    }
  })
  let queued = false
  new MutationObserver(() => {
    if (queued) return
    queued = true
    requestAnimationFrame(() => {
      queued = false
      tidy()
    })
  }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] })
  tidy()
}

let switching
function switchIn() {
  clearTimeout(switching)
  root.dataset.vrSwitch = ""
  switching = setTimeout(() => delete root.dataset.vrSwitch, 400)
}

let entrance
function comeIn() {
  clearTimeout(entrance)
  root.dataset.vrIntro = ""
  entrance = setTimeout(() => delete root.dataset.vrIntro, 2000)
}
