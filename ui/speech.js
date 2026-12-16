// Reads an answer aloud with the browser's own voices. Mounted once under each answer.
// All players share window.speechSynthesis, so window.__voiceragSpeech records which one is in use:
// starting one stops the other, and each answer starts by itself at most once.
export default function (component) {
  const { data, parentElement } = component
  const root = parentElement.querySelector("#speech")
  const synth = window.speechSynthesis
  const shared = (window.__voiceragSpeech ??= { owner: null, started: new Set(), reset: null })
  const status = root.querySelector("#status")
  const buttons = Object.fromEntries(["play", "pause", "resume", "stop"].map((id) => [id, root.querySelector("#" + id)]))

  function show(state, message) {
    root.dataset.state = state
    const focused = root.getRootNode().activeElement
    buttons.play.hidden = state !== "idle"
    buttons.pause.hidden = state !== "speaking"
    buttons.resume.hidden = state !== "paused"
    buttons.stop.hidden = state === "idle"
    status.textContent = message ?? { idle: "", speaking: "Speaking", paused: "Paused" }[state]
    if (focused?.hidden) {
      // keep keyboard users on the control that replaced the one they pressed
      ;[buttons.play, buttons.pause, buttons.resume].find((b) => !b.hidden)?.focus()
    }
  }

  if (!synth || typeof SpeechSynthesisUtterance === "undefined") {
    show("idle", "This browser can't read answers aloud.")
    buttons.play.hidden = true
    return
  }

  const owns = () => shared.owner === data.id

  function stop() {
    if (!owns()) return
    shared.owner = null
    synth.cancel()
    show("idle")
  }

  function play() {
    shared.reset?.() // tell another answer's player that it has been interrupted
    synth.cancel()
    synth.resume() // a paused queue would otherwise stay silent
    shared.owner = data.id
    shared.reset = () => show("idle")
    show("speaking")
    const token = (shared.token = {}) // ignore late events from an interrupted run
    const finish = (message) => {
      if (shared.token !== token || !owns()) return
      shared.owner = null
      show("idle", message)
    }
    data.parts.forEach((text, i) => {
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.lang = data.lang
      utterance.rate = data.rate
      if (i === data.parts.length - 1) utterance.onend = () => finish()
      utterance.onerror = (e) => {
        if (e.error === "interrupted" || e.error === "canceled") return
        synth.cancel()
        finish(e.error === "not-allowed" ? "Press Play to listen." : "Speech stopped unexpectedly.")
      }
      synth.speak(utterance)
    })
  }

  buttons.play.onclick = play
  buttons.stop.onclick = stop
  buttons.pause.onclick = () => {
    synth.pause()
    show("paused")
  }
  buttons.resume.onclick = () => {
    synth.resume()
    show("speaking")
  }

  // Streamlit runs this function again on later updates; keep showing what is really happening.
  if (owns()) {
    shared.reset = () => show("idle")
    show(synth.paused ? "paused" : "speaking")
  } else if (!root.dataset.state) {
    show("idle")
  }
  if (!shared.leaving) {
    shared.leaving = true
    window.addEventListener("pagehide", () => synth.cancel()) // some browsers keep talking after the page closes
  }
  if (data.autoplay && !shared.started.has(data.id)) {
    shared.started.add(data.id)
    play()
  }

  return stop // the answer was removed, for example by clearing the conversation
}
