// Speaks text with the voices installed on the visitor's device. Shared by speech.js and speech_settings.js:
// app.py puts this file in front of each, and window.__voiceragSpeech keeps it to one instance per page,
// so two answers can never talk over each other.
//
// - Only voices with localService are used. Chrome and Edge also offer online voices, which send the text to
//   Google or Microsoft.
// - Pausing stops the browser's speech and remembers the word. Browsers differ too much in how pause() behaves
//   (on Android it ends the speech), and this way a new voice or speed applies from the next word.
// - "speaking" is shown only once the browser reports that it has started.
function speechEngine() {
  if (window.__voiceragSpeech) return window.__voiceragSpeech

  const synth = window.speechSynthesis
  const supported = Boolean(synth) && typeof SpeechSynthesisUtterance !== "undefined"
  const STORE = "voicerag.speech"
  const START_TICKS = 4 // seconds to wait for speech to start before trying once more
  const VOICES_MS = 3000 // browsers load their voice list in the background
  const loadedAt = performance.now()
  const listeners = new Map()
  const prefs = { voice: null, rate: 1 }
  let now = { owner: null, state: "idle", message: "" }
  let job = null // { owner, parts, lang, index, offset, run, utterance, timer }

  try {
    const saved = JSON.parse(localStorage.getItem(STORE)) ?? {}
    if (typeof saved.voice === "string") prefs.voice = saved.voice
    if (saved.rate >= 0.5 && saved.rate <= 2) prefs.rate = saved.rate
  } catch {
    // storage is blocked or damaged: use the defaults
  }

  function notify() {
    // moves the logo (see theme.css)
    if (now.state === "idle") delete document.documentElement.dataset.vrSpeech
    else document.documentElement.dataset.vrSpeech = now.state
    listeners.forEach((listener) => listener())
  }
  function set(state, message = "") {
    now = { owner: job?.owner ?? now.owner, state, message }
    notify()
  }

  // ---- voices ----------------------------------------------------------------------------
  const language = (code) => code.replace("_", "-").toLowerCase()
  const voices = () => (supported ? synth.getVoices().filter((v) => v.localService) : [])
  const voicesLoading = () => supported && !voices().length && performance.now() - loadedAt < VOICES_MS

  function pickVoice(lang) {
    const all = voices()
    const chosen = all.find((v) => v.voiceURI === prefs.voice)
    if (chosen) return chosen
    const fitting = all.filter((v) => language(v.lang).startsWith(lang))
    const here = fitting.filter((v) => language(v.lang) === language(navigator.language))
    const isDefault = (v) => v.default
    return here.find(isDefault) ?? here[0] ?? fitting.find(isDefault) ?? fitting[0] ?? all.find(isDefault) ?? all[0]
  }

  function unavailable() {
    if (!supported) return "This browser can't read answers aloud."
    if (voices().length || voicesLoading()) return ""
    return synth.getVoices().length
      ? "This browser only has online voices, which would send answers to another company. Add a voice in your device's settings to use this."
      : "No voices are installed on this device, so answers can't be read aloud."
  }

  // ---- speaking --------------------------------------------------------------------------
  function halt() {
    if (!job) return false
    clearInterval(job.timer)
    job.run = null // late events of this utterance no longer count
    const active = synth.speaking || synth.pending
    if (active) synth.cancel()
    return active
  }

  function fail(message) {
    halt()
    set("idle", message)
    job = null
  }

  function begin(wasActive) {
    set("starting")
    const run = (job.run = {})
    // some browsers drop speech that is requested in the same moment as a cancel
    if (wasActive) setTimeout(() => job?.run === run && speak(), 80)
    else speak()
  }

  function advance() {
    clearInterval(job.timer)
    job.index += 1
    job.offset = 0
    if (job.index < job.parts.length) return speak()
    set("idle")
    job = null
  }

  // the logo takes a small beat at each word; voices that don't report words still have the wave itself
  const still = window.matchMedia("(prefers-reduced-motion: reduce)")
  function beat() {
    if (still.matches) return
    for (const logo of document.querySelectorAll(".vr-logo")) {
      logo.animate({ scale: ["1", "1.09", "1"] }, { duration: 240, easing: "ease-out" })
    }
  }

  function speak(secondTry = false) {
    const run = (job.run = {})
    const current = () => job?.run === run
    const voice = pickVoice(job.lang)
    if (!voice) {
      if (voicesLoading()) return void setTimeout(() => current() && speak(), 250)
      return fail(unavailable())
    }
    const from = job.offset
    const text = job.parts[job.index].slice(from)
    if (!text.trim()) return advance()

    // kept on the job: Chrome can lose the events of an utterance that nothing refers to
    const utterance = (job.utterance = new SpeechSynthesisUtterance(text))
    utterance.voice = voice
    utterance.lang = voice.lang
    utterance.rate = prefs.rate
    let started = false
    let ticks = 0
    utterance.onstart = () => {
      if (!current()) return
      started = true
      ticks = 0
      if (now.state !== "speaking") set("speaking")
    }
    utterance.onboundary = (e) => {
      if (!current()) return
      job.offset = from + e.charIndex
      beat()
    }
    utterance.onend = () => current() && advance()
    utterance.onerror = (e) => {
      if (!current()) return
      if (e.error === "not-allowed") fail("Your browser blocked automatic playback. Press Listen.")
      else if (e.error === "interrupted" || e.error === "canceled") fail("Playback was interrupted. Press Listen to start again.")
      else fail("This voice couldn't play. Choose another one under Voice in the sidebar.")
    }
    clearInterval(job.timer)
    job.timer = setInterval(() => {
      if (!current()) return
      ticks = started && (synth.speaking || synth.pending) ? 0 : ticks + 1
      if (started && ticks >= 3) advance() // the browser finished without saying so
      else if (!started && ticks >= START_TICKS) {
        if (secondTry) return fail("Your browser didn't start speaking. Choose another voice, or close other tabs that are speaking.")
        halt()
        speak(true)
      }
    }, 1000)
    synth.resume() // a queue paused by someone else would stay silent
    synth.speak(utterance)
  }

  const engine = {
    supported,
    prefs,
    voices,
    voicesLoading,
    pickVoice,
    unavailable,
    played: new Set(), // automatic playbacks that already happened, so a redraw never repeats one
    readAloud: false,
    state: (owner) => (now.owner === owner ? now : { owner, state: "idle", message: "" }),
    listen: (key, listener) => listeners.set(key, listener),
    unlisten: (key) => listeners.delete(key),
    play(owner, parts, lang) {
      const wasActive = halt()
      job = { owner, parts, lang: language(lang), index: 0, offset: 0 }
      if (!supported) return fail(unavailable())
      begin(wasActive)
    },
    pause() {
      if (!job) return
      halt()
      set("paused")
    },
    resume() {
      if (job && now.state === "paused") begin(false)
    },
    stop(owner) {
      if (!job || (owner && job.owner !== owner)) return
      halt()
      set("idle")
      job = null
    },
    choose(change) {
      Object.assign(prefs, change)
      try {
        localStorage.setItem(STORE, JSON.stringify(prefs))
      } catch {
        // still applies until the page is closed
      }
      if (job && now.state !== "paused") begin(halt())
      else notify()
    },
  }

  if (supported) {
    synth.getVoices() // asks the browser to load them
    synth.addEventListener?.("voiceschanged", notify)
    setTimeout(notify, VOICES_MS + 50)
    window.addEventListener("pagehide", () => engine.stop()) // some browsers keep talking after the page closes
    // the microphone must not record the answer being read aloud
    document.addEventListener("click", (e) => e.target.closest?.('[data-testid="stChatInputMicButton"]') && engine.stop(), true)
  }
  return (window.__voiceragSpeech = engine)
}

