// The top bar: the open conversation's title, or the page's (data.title, data.chat), the status (from theme.css) and the
// theme switch.
export default function ({ data, parentElement }) {
  const title = parentElement.querySelector(".vr-bar-title")
  title.querySelector("b").textContent = data.title
  title.classList.toggle("is-page", !data.chat)
  themeButtons(parentElement)
}
