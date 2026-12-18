// Voice and speed. The list of voices and the choice stay in the browser: they are never sent to the server.
export default function ({ data, parentElement }) {
  const engine = speechEngine()
  const root = parentElement.querySelector("#voice-settings")
  const [voice, rate, rateText, preview, note] = ["voice", "rate", "rate-text", "preview", "note"].map((id) =>
    root.querySelector("#" + id),
  )
  const speed = (value) => `${Number(value).toFixed(1)}×`

  function show() {
    const voices = engine.voices()
    const problem = engine.unavailable()
    const list = JSON.stringify(voices.map((v) => v.voiceURI))
    if (root.dataset.voices !== list) {
      // rebuild only when the list changes, or an open menu would close
      root.dataset.voices = list
      const fits = (v) => v.lang.toLowerCase().startsWith(data.lang)
      const sorted = [...voices].sort((a, b) => fits(b) - fits(a) || a.name.localeCompare(b.name))
      voice.replaceChildren(
        ...sorted.map((v) => new Option(v.name.includes("(") ? v.name : `${v.name} (${v.lang})`, v.voiceURI)),
      )
      if (!voices.length) voice.replaceChildren(new Option(engine.voicesLoading() ? "Loading voices…" : "No voices available"))
    } else if (!voices.length && !engine.voicesLoading()) {
      voice.options[0].text = "No voices available"
    }
    if (voices.length) voice.value = engine.pickVoice(data.lang).voiceURI
    voice.disabled = rate.disabled = !voices.length
    if (root.getRootNode().activeElement !== rate) rate.value = engine.prefs.rate
    rateText.textContent = speed(rate.value)
    rate.setAttribute("aria-valuetext", speed(rate.value))
    const { state, message } = engine.state("preview")
    preview.disabled = !voices.length
    preview.textContent = state === "idle" ? "Preview" : "Stop"
    note.textContent = problem || message
    note.hidden = !note.textContent
  }

  voice.onchange = () => engine.choose({ voice: voice.value })
  rate.oninput = () => {
    rateText.textContent = speed(rate.value)
    rate.setAttribute("aria-valuetext", speed(rate.value))
  }
  rate.onchange = () => engine.choose({ rate: Number(rate.value) })
  preview.onclick = () => {
    if (engine.state("preview").state !== "idle") engine.stop("preview")
    else engine.play("preview", ["This is how your answers will sound."], data.lang)
  }
  engine.listen(root, show)
  show()

  // a new question, or switching "Read answers aloud" off, ends whatever is being read
  if (data.asking || (engine.readAloud && !data.readAloud)) engine.stop()
  engine.readAloud = data.readAloud

  return () => engine.unlisten(root)
}
