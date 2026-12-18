// Keeps today's question count in the visitor's own browser, so reloading the page doesn't start it again.
// It holds a date and a number: no identifier, and nothing about the visitor. Clearing site data resets it.
let sent = 0 // a count on its way to the server

export default function ({ data, setStateValue }) {
  const STORE = "voicerag.questions"

  function saved() {
    try {
      const record = JSON.parse(localStorage.getItem(STORE))
      return record?.day === data.day && Number.isFinite(record.used) ? record.used : 0
    } catch {
      return 0
    }
  }

  function sync() {
    const used = saved()
    if (data.used >= sent) sent = 0 // it arrived
    // Sending restarts the app, which draws this again with the old count before the new one arrives. Sending it again
    // then would restart the app over and over, and the page would never be finished.
    if (used > data.used && used !== sent) {
      sent = used
      setStateValue("record", { day: data.day, used })
    } else if (used < data.used) {
      try {
        localStorage.setItem(STORE, JSON.stringify({ day: data.day, used: data.used }))
      } catch {
        // storage is blocked: the server still counts this session
      }
    }
  }

  sync()
  // Streamlit runs this function again on every update, so there is one listener and it calls the latest sync
  if (!window.__voiceragUsage) {
    window.addEventListener("storage", (e) => e.key === STORE && window.__voiceragUsage()) // another tab asked a question
  }
  window.__voiceragUsage = sync
}
