// Theme buttons press the matching item in Streamlit's own menu (hidden by theme.css), because that changes the theme
// without reloading the page. A reload would end the session and delete the visitor's chats.
// Used by the top bar and the Appearance panel: every [data-theme] button on the page shows the same choice.
function themeButtons(parentElement) {
  const buttons = [...parentElement.querySelectorAll("[data-theme]")]
  const find = (id) => document.querySelector(`[data-testid="${id}"]`)

  function mark(choice) {
    for (const b of document.querySelectorAll("[data-theme]")) b.setAttribute("aria-pressed", String(b.dataset.theme === choice))
  }
  function saved() {
    try {
      const key = Object.keys(localStorage).find((k) => k.startsWith("stActiveTheme-") && k.includes(`${location.pathname}-v`))
      return JSON.parse(localStorage.getItem(key)) ?? "System"
    } catch {
      return "System" // storage is blocked
    }
  }
  async function choose(button) {
    find("stMainMenuButton")?.click()
    let item = null
    for (let i = 0; i < 40 && !item; i++) {
      await new Promise((r) => setTimeout(r, 25))
      item = find(`stMainMenuItem-theme-${button.dataset.theme}`)
    }
    if (!item) return
    item.click()
    mark(button.dataset.theme)
    await new Promise((r) => setTimeout(r, 50))
    if (find("stMainMenuPopover")) find("stMainMenuButton")?.click()
    button.focus({ preventScroll: true })
  }

  for (const b of buttons) b.onclick = () => choose(b)
  if (!buttons.some((b) => b.hasAttribute("aria-pressed"))) mark(saved())
}
