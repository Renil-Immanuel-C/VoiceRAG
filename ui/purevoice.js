// PureVoice: a spoken conversation about the chat's documents, one turn at a time.
//   listen -> a pause ends the turn -> Python transcribes it, searches and answers (data.busy) -> the answer is read aloud
//   (speech_engine.js, the voices on this device) -> listen again.
// Turn-based, not real-time: nothing is heard while an answer is prepared or read aloud, which also keeps the microphone
// from recording the answer. The microphone is open only while PureVoice is on, and is released when it stops.
// A turn goes to Python as a 16-bit mono WAV in base64 (trigger "utterance"), the same format as the chat box's recorder.
// Python answers with data.result = { id, say: { parts, lang } | null, note, halt } for the turn with that id.
const STATES = new WeakMap()
const OWNER = "purevoice" // speech_engine.js plays one owner at a time
const RATE = 16000 // what Whisper uses; less to send
const START_MS = 180 // this long above the noise before it counts as speech
const END_MS = 1100 // a pause this long ends the turn
const MIN_SPEECH_MS = 450
const MAX_SPEECH_MS = 30000
const IDLE_MS = 45000 // no speech for this long: stop listening, so the microphone isn't left open by mistake
const PRE_MS = 350 // audio kept from before speech was noticed, so the first syllable isn't cut
const TEXT = {
  ready: ["Ready", "Press Start, then ask your question out loud."],
  listening: ["Listening", "Ask your question. A short pause sends it."],
  hearing: ["Listening", "I'm listening. Pause when you're done."],
  processing: ["Processing", "Transcribing, searching your documents and writing the answer."],
  starting: ["Speaking", "Getting the voice ready."],
  speaking: ["Speaking", "Interrupt to ask something else."],
  paused: ["Paused", "Resume to hear the rest of the answer."],
  stopped: ["Stopped", "Press Start to go on with the conversation."],
}

export default function ({ data, parentElement, setTriggerValue }) {
  const engine = speechEngine()
  let s = STATES.get(parentElement)
  if (!s) {
    s = { phase: "ready", active: false, handled: new Set(), pending: null, note: "" }
    STATES.set(parentElement, s)
    setUp(s, parentElement, engine)
  }
  s.data = data
  s.send = setTriggerValue

  // Python's answer to the turn that was sent
  const result = data.result
  if (result && result.id === s.pending && !s.handled.has(result.id)) {
    s.handled.add(result.id)
    s.pending = null
    s.note = result.note || ""
    if (result.halt) stopAll(s, engine, false)
    else if (result.say && s.active) {
      setPhase(s, "starting")
      engine.play(OWNER, result.say.parts, result.say.lang)
    } else if (s.active) listen(s)
    else setPhase(s, "stopped")
  } else if (data.busy && s.active) setPhase(s, "processing")
  else if (s.phase === "processing" && !data.busy && !s.pending) {
    // the turn ended without a result, for example because it was stopped
    if (s.active) listen(s)
    else setPhase(s, "stopped")
  }
  render(s)
  return () => {
    // leaving PureVoice (another mode, chat or page): release the microphone and stop speaking
    s.active = false
    engine.stop(OWNER)
    engine.unlisten(OWNER)
    closeMic(s)
    STATES.delete(parentElement)
    delete document.documentElement.dataset.vrVoice
  }
}

function setUp(s, root, engine) {
  const $ = (id) => root.querySelector("#" + id)
  s.ui = {
    box: $("pv"), label: $("label"), hint: $("hint"), note: $("note"),
    start: $("start"), send: $("send"), pause: $("pause"), resume: $("resume"), interrupt: $("interrupt"), stop: $("stop"),
  }
  const { ui } = s
  ui.start.onclick = async () => {
    s.note = ""
    s.active = true
    if (await openMic(s)) listen(s)
    else s.active = false
    render(s)
  }
  ui.send.onclick = () => finishTurn(s, true)
  ui.pause.onclick = () => engine.pause()
  ui.resume.onclick = () => engine.resume()
  ui.interrupt.onclick = () => {
    engine.stop(OWNER)
    listen(s)
  }
  ui.stop.onclick = () => stopAll(s, engine, true)

  // the answer being read aloud: its end is the cue to listen again
  engine.listen(OWNER, () => {
    const { state, message } = engine.state(OWNER)
    if (state === "starting" || state === "speaking" || state === "paused") return setPhase(s, state)
    if (!["starting", "speaking", "paused"].includes(s.phase)) return
    if (message) s.note = message // no voice, blocked playback: the answer is still there to read
    if (!s.active) return setPhase(s, "stopped")
    // another answer's Listen button took over: wait until that one is done
    if (document.documentElement.dataset.vrSpeech) return setPhase(s, "stopped")
    setTimeout(() => s.active && s.phase !== "processing" && listen(s), 350) // let the last word fade out of the room
  })
}

function setPhase(s, phase) {
  s.phase = phase
  render(s)
}

function render(s) {
  const { ui, phase } = s
  if (!ui) return
  const [label, hint] = TEXT[phase]
  ui.box.dataset.phase = phase
  document.documentElement.dataset.vrVoice = s.active ? phase : "off" // the logo and status follow (theme.css)
  ui.label.textContent = label
  ui.hint.textContent = s.data?.blocked || hint
  ui.note.textContent = s.note
  ui.note.hidden = !s.note
  const listening = phase === "listening" || phase === "hearing"
  const show = {
    start: phase === "ready" || phase === "stopped",
    send: phase === "hearing",
    pause: phase === "speaking" || phase === "starting",
    resume: phase === "paused",
    interrupt: phase === "speaking" || phase === "paused" || phase === "starting",
    stop: listening || phase === "processing" || phase === "speaking" || phase === "paused" || phase === "starting",
  }
  for (const [name, visible] of Object.entries(show)) ui[name].hidden = !visible
  ui.start.disabled = Boolean(s.data?.blocked)
  ui.start.textContent = phase === "stopped" ? "Start again" : "Start"
  // keep keyboard users on a control: the one they pressed may have just been hidden
  const focused = ui.box.getRootNode().activeElement
  if (focused && focused.hidden) Object.keys(show).map((n) => ui[n]).find((b) => !b.hidden)?.focus()
}

function stopAll(s, engine, pressed) {
  const wasProcessing = s.phase === "processing"
  s.active = false
  s.pending = null
  engine.stop(OWNER)
  closeMic(s)
  setPhase(s, "stopped")
  if (pressed && wasProcessing) s.send("stop", Date.now()) // a new run ends the one that is writing the answer
}

// ---- the microphone --------------------------------------------------------------------------------------------------
async function openMic(s) {
  if (s.stream) return true
  if (!navigator.mediaDevices?.getUserMedia) {
    s.note = "This browser can't record from a microphone here. PureVoice needs a secure (https) page."
    return false
  }
  try {
    s.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    })
  } catch (e) {
    s.note = e?.name === "NotAllowedError"
      ? "Microphone access is blocked. Allow it in your browser's site settings, then press Start."
      : "No microphone was found. Connect one, then press Start."
    return false
  }
  const ctx = (s.ctx = new AudioContext())
  const source = ctx.createMediaStreamSource(s.stream)
  // ScriptProcessor is old but works in every browser without a separate worklet file
  const node = (s.node = ctx.createScriptProcessor(2048, 1, 1))
  node.onaudioprocess = (e) => onAudio(s, e.inputBuffer.getChannelData(0), ctx.sampleRate)
  source.connect(node)
  node.connect(ctx.destination) // it only runs when connected; it outputs silence
  return true
}

function closeMic(s) {
  s.stream?.getTracks().forEach((t) => t.stop()) // the browser's recording sign goes away
  s.node?.disconnect()
  s.ctx?.close().catch(() => {})
  s.stream = s.ctx = s.node = null
  s.turn = null
  setLevel(s, 0)
}

function listen(s) {
  if (!s.stream) return setPhase(s, "stopped")
  s.turn = { pre: [], preMs: 0, speech: null, speechMs: 0, loudMs: 0, quietMs: 0, idleMs: 0, floor: s.turn?.floor ?? 0 }
  s.ctx?.resume()
  setPhase(s, "listening")
}

function onAudio(s, samples, rate) {
  const t = s.turn
  if (!t || (s.phase !== "listening" && s.phase !== "hearing")) return setLevel(s, 0)
  let sum = 0
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i]
  const rms = Math.sqrt(sum / samples.length)
  const ms = (samples.length / rate) * 1000
  const threshold = Math.max(0.012, t.floor * 3)
  const chunk = new Float32Array(samples)
  setLevel(s, Math.min(1, rms / (threshold * 2.5)))
  t.rate = rate

  if (!t.speech) {
    t.pre.push(chunk)
    t.preMs += ms
    while (t.preMs > PRE_MS && t.pre.length > 1) t.preMs -= (t.pre.shift().length / rate) * 1000
    if (rms > threshold) t.loudMs += ms
    else {
      t.loudMs = 0
      t.floor = t.floor ? t.floor * 0.95 + rms * 0.05 : rms // the room's own noise
    }
    if (t.loudMs >= START_MS) {
      t.speech = t.pre
      t.speechMs = t.preMs
      setPhase(s, "hearing")
    } else if ((t.idleMs += ms) >= IDLE_MS) {
      s.note = "I stopped listening because nothing was said for a while."
      stopAll(s, speechEngine(), false)
    }
    return
  }
  t.speech.push(chunk)
  t.speechMs += ms
  t.quietMs = rms > threshold * 0.7 ? 0 : t.quietMs + ms
  if (t.quietMs >= END_MS || t.speechMs >= MAX_SPEECH_MS) finishTurn(s, false)
}

function finishTurn(s, pressed) {
  const t = s.turn
  if (!t?.speech) return
  s.turn = null
  if (!pressed && t.speechMs - t.quietMs < MIN_SPEECH_MS) return listen(s) // a cough or a click
  const id = Math.random().toString(36).slice(2) + Date.now().toString(36)
  s.pending = id
  s.note = ""
  setPhase(s, "processing")
  s.send("utterance", { id, audio: wavBase64(t.speech, t.rate) })
}

let levelFrame = 0
function setLevel(s, level) {
  if (levelFrame) return
  levelFrame = requestAnimationFrame(() => {
    levelFrame = 0
    s.ui?.box.style.setProperty("--level", level.toFixed(2))
  })
}

// ---- WAV ---------------------------------------------------------------------------------------------------------------
function wavBase64(chunks, rate) {
  let length = 0
  for (const c of chunks) length += c.length
  const all = new Float32Array(length)
  let at = 0
  for (const c of chunks) {
    all.set(c, at)
    at += c.length
  }
  const step = rate / RATE
  const count = Math.floor(all.length / step)
  const view = new DataView(new ArrayBuffer(44 + count * 2))
  const text = (offset, value) => [...value].forEach((ch, i) => view.setUint8(offset + i, ch.charCodeAt(0)))
  text(0, "RIFF")
  view.setUint32(4, 36 + count * 2, true)
  text(8, "WAVE")
  text(12, "fmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, RATE, true)
  view.setUint32(28, RATE * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  text(36, "data")
  view.setUint32(40, count * 2, true)
  for (let i = 0; i < count; i++) {
    // the average of the samples this one stands for, which also filters out what 16 kHz can't hold
    const from = Math.floor(i * step)
    const to = Math.max(from + 1, Math.floor((i + 1) * step))
    let sum = 0
    for (let j = from; j < to; j++) sum += all[j]
    const v = Math.max(-1, Math.min(1, sum / (to - from)))
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true)
  }
  const bytes = new Uint8Array(view.buffer)
  let binary = ""
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}
