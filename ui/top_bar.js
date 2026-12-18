// The top bar: the open conversation's title, or the page's (data.title, data.chat), the status (from theme.css) and the
// theme switch.
export default function ({ data, parentElement }) {
  // inside another page (the hosting platform's frame): theme.css leaves room for the toolbar that page draws over this one
  if (window.self !== window.top) document.documentElement.dataset.vrFramed = ""
  const title = parentElement.querySelector(".vr-bar-title")
  title.querySelector("b").textContent = data.title
  title.classList.toggle("is-page", !data.chat)
  themeButtons(parentElement)
}
