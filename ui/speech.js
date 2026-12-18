// The Listen, Pause, Resume and Stop buttons under one answer. speech_engine.js does the speaking.
export default function ({ data, parentElement }) {
  const engine = speechEngine()
  const root = parentElement.querySelector("#speech")
  const status = root.querySelector("#status")
  const [play, pause, resume, stop] = ["play", "pause", "resume", "stop"].map((id) => root.querySelector("#" + id))
  const LABEL = { idle: "", starting: "Starting…", speaking: "Speaking", paused: "Paused" }

  function show() {
    const { state, message } = engine.state(data.id)
    const problem = engine.unavailable()
    const focused = root.getRootNode().activeElement
    root.dataset.state = state
    play.hidden = state !== "idle"
    play.disabled = Boolean(problem)
    pause.hidden = state !== "speaking" && state !== "starting"
    resume.hidden = state !== "paused"
    stop.hidden = state === "idle"
    status.textContent = LABEL[state] || message || problem
    // keep keyboard users on the control that replaced the one they pressed
    if (focused?.hidden) [play, pause, resume].find((b) => !b.hidden)?.focus()
  }

  // Copy: the answer as written, citation numbers included
  const actions = parentElement.querySelector("#actions")
  const copy = actions.querySelector("#copy")
  const copied = actions.querySelector("#copied")
  copy.onclick = async () => {
    let done = false
    try {
      await navigator.clipboard.writeText(data.copy)
      done = true
    } catch {
      const area = Object.assign(document.createElement("textarea"), { value: data.copy }) // without the Clipboard API
      area.style.position = "fixed"
      area.style.opacity = "0"
      document.body.append(area)
      area.select()
      done = document.execCommand("copy")
      area.remove()
    }
    copied.textContent = done ? "Copied" : "Couldn't copy. Select the text instead."
    actions.dataset.copied = String(done)
    clearTimeout(copy.timer)
    copy.timer = setTimeout(() => {
      copied.textContent = ""
      delete actions.dataset.copied
    }, 2200)
  }

  const start = () => engine.play(data.id, data.parts, data.lang)
  play.onclick = start
  pause.onclick = () => engine.pause()
  resume.onclick = () => engine.resume()
  stop.onclick = () => engine.stop()
  engine.listen(root, show)
  show()

  if (data.autoplay && !engine.played.has(data.autoplay)) {
    engine.played.add(data.autoplay)
    start()
  }

  return () => {
    // the answer left the page: its chat was cleared, deleted or switched away from
    engine.unlisten(root)
    engine.stop(data.id)
  }
}
