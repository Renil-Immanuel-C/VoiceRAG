# Patch notes

A readable history of meaningful patches, newest first. [`CHANGELOG.md`](CHANGELOG.md) lists what changed in each version; this file says
why, what it touched and how it was checked. Patch identifiers (`PN-nnn`) are sequential and never reused. "Ships in" is the version
that first contains the patch. Dates are the day the work was done; the commit date will be later.

Entries record technical changes only: never keys, tokens, document text, questions, transcripts, audio, personal data or raw provider
traffic. See [`docs/RELEASE_PROCESS.md`](docs/RELEASE_PROCESS.md).

---

## PN-007 · Precise privacy wording
**Ships in** 0.9.2 · **Date** 2026-12-19

- **Reason:** a signed-out inspection of the live deployment found requests that VoiceRAG does not make: analytics and advertising requests from the Streamlit Community Cloud page around the app, and a Streamlit usage report from inside the app's frame even with `gatherUsageStats = false`. The earlier absolute wording about analytics and tracking was therefore too broad for a hosted deployment.
- **Affected:** `app.py` (Privacy and About text), `README.md`, `docs/SECURITY.md`, `docs/DEPLOYMENT.md`, `tests/test_app.py`, `tests/test_version.py`.
- **User-visible:** the Privacy page says that VoiceRAG adds no analytics, trackers or accounts of its own, and that the host may collect its own usage data. The first fact reads "No account or trackers of its own". No layout change.
- **Backend / infrastructure:** none. The pipeline and the Groq and Cloudflare integrations are unchanged.
- **Security:** no behaviour changed. The security document now separates what the app does from what the host may do, and lists what was observed (services and field names only, no values kept). What the host collects on its servers is not verified.
- **Failed resources:** the three console 404s (a Heap script and two `/api/v2/user/details` calls) are made by the platform's own page, outside the app's frame. No asset of this project is missing, so nothing was changed for them.
- **Tests:** a test that fails if the repository names an analytics or tracking service; a test that absolute privacy claims do not return to the app, README or documents and that the host caveat is present; the Privacy page test now checks the new text.
- **Known limitations:** the inspection was one signed-out Chrome session. The list of services may change without notice, and it says nothing about what the host stores.

## PN-006 · Hosted deployment fixes and a shorter Privacy page
**Ships in** 0.9.1 · **Date** 2026-12-19

- **Reason:** the first hosted deployment showed the top-bar buttons under the host's toolbar and a setup warning that could outlive the secrets being saved; the Privacy page was too long for a quick read.
- **Affected:** `app.py` (settings read, Privacy page), `ui/top_bar.js`, `ui/theme.css`, `tests/test_app.py`, README and changelog.
- **User-visible:** Privacy & data as animated questions and answers with a processing overview; the top bar clear of the host's toolbar when the app is embedded.
- **Backend / infrastructure:** `Settings` are read again while a key is missing, instead of being cached for the whole process. Nothing else in the backend changed.
- **Security:** none of the claims about data handling changed; the answers are a shorter statement of them. Policy links open in a new tab with `noopener noreferrer`. No secret is read, shown or logged by the new code.
- **Tests:** pytest including a new test that fails without the settings fix; browser checks of the animation, keyboard use, focus ring, reduced motion, 360 and 390 px, and the embedded top bar (against a stand-in toolbar, not the host's real one).
- **Known limitations:** the host's real toolbar is drawn outside the app's frame and could not be inspected; the space reserved for it was measured from a screenshot of it. Collapsing animations rely on a newer browser feature and fall back to a fade elsewhere.

## PN-005 · Release hardening and patch history
**Ships in** 0.9.0 · **Date** 2026-12-18

- **Reason:** prepare the project for a local commit: one version source, a safe change history, a full re-check.
- **Affected:** `VERSION`, `CHANGELOG.md`, `PATCH_NOTES.md`, `docs/RELEASE_PROCESS.md`, `pyproject.toml`, `src/voicerag/__init__.py`, `tests/test_version.py`, README and deployment/security notes.
- **User-visible:** none.
- **Backend / infrastructure:** the version was `0.1.0` in two files; it is now read from `VERSION` by both.
- **Security:** a test rejects key-like strings and sensitive-looking wording in the patch history. The deployment and security documents now say that Zero Data Retention at Groq has **not** been verified by this project.
- **Tests:** full pytest suite; browser regression checks; both evaluations re-run (retrieval: same results; requests: 57 of 58, the same as before). Simulated providers unless stated in the final report.
- **Known limitations:** see "Demo and production" in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## PN-004 · Pages, PureVoice, document reuse and the app-wide limit
**Ships in** 0.9.0 · **Date** 2026-12-18

- **Reason:** make the app a complete product: dedicated Privacy and About pages, a spoken mode, reuse of an uploaded PDF in another chat, and protection of the shared free quotas.
- **Affected:** `app.py`, `app_pages/`, `ui/purevoice.js`, `ui/purevoice.css`, `ui/theme.css`, `ui/top_bar.js`, `ui/composer.js`, `src/voicerag/limits.py`, `llm.py`, `speech_to_text.py`, `vector_store.py`, `workspace.py`, `config.py`, DM Serif Display files.
- **User-visible:** Privacy & data and About pages; Document Chat / PureVoice switch; Add existing document; sources grouped by document and page; "View all sources"; a message when the app's daily limit is reached.
- **Backend / infrastructure:** additive only. `AppBudget` (thread-safe, in memory, resets at midnight UTC, `VOICERAG_LLM_REQUESTS_PER_DAY`), taken before each request to the provider; `decode_turn` validates a PureVoice turn; `VectorStore.copy_document_to` copies stored vectors between chats. Retrieval, chunking, prompts, citations and the 0.50 threshold are unchanged.
- **Security:** a spoken turn is validated on the server before anything is sent. Reused documents live in separate collections. Nothing is written to disk. The app-wide limit counts every request sent, failed ones too.
- **Tests:** 398 pytest tests (374 before this patch; none removed or weakened). Browser checks with simulated services: 15 stop, 22 extra, 14 cards, 13 flow, 15 chats, 5 mobile, 30 logo, 20 responsive/keyboard/credit, 15 pages and reuse, 11 PureVoice with a simulated microphone, contrast at or above 4.5:1. Real Groq and Cloudflare: one document, one question, one spoken turn (about 5 Groq requests).
- **Known limitations:** PureVoice is turn-based, ends a turn after about a second of silence, and is stopped by a button, not by speaking. Not tested on a physical phone, Safari or Firefox. The limit is lost on restart and not shared between instances.

## PN-003 · Workspace, sources panel, usage allowance and About
**Ships in** 0.9.0 · **Date** 2026-12-17

- **Reason:** turn a single-document demo into a workspace that can be explained to a visitor.
- **Affected:** `src/voicerag/workspace.py`, `about.py`, `limits.py`, `app.py`, `ui/top_bar.*`, `ui/composer.js`, `ui/usage.js`, `ui/speech_engine.js`, `ui/speech_settings.*`, `ui/theme_buttons.js`.
- **User-visible:** up to five temporary chats, a top bar with the real status, Copy, Regenerate, message times, a source panel opened from citation badges, a daily allowance with a progress bar, and the creator credit.
- **Backend / infrastructure:** `Workspace`/`Chat` hold the session's chats; `DailyAllowance` keeps the day's count in the visitor's browser and the server only raises its own count from it; titles are made without a model.
- **Security:** a chat's documents are in their own randomly named collection. The panel shows stored passages only, never model text.
- **Tests:** covered by the suite listed under PN-004 (374 tests and 112 browser checks before PN-004).
- **Known limitations:** the daily allowance can be reset by clearing the browser's site data.

## PN-002 · Visual redesign, loading screen and theme
**Ships in** 0.9.0 · **Date** 2026-12-17

- **Reason:** a more finished look, with an animated loading screen and logo, light/dark/system themes and self-hosted fonts and icons.
- **Affected:** `ui/theme.css`, `.streamlit/config.toml`, `static/` (fonts, logo), `ui/icons/`.
- **User-visible:** new look, Manrope and Inter type, animated logo that shows what the app is doing, phone layout, reduced-motion support.
- **Backend / infrastructure:** none. A custom module reloader that had been tried was removed before release.
- **Security:** fonts and icons are served from the app itself; no external request is made. Each font family and the icon set keep their licence file.
- **Tests:** browser checks of overflow, contrast and motion; part of the suite under PN-004.
- **Known limitations:** the CSS depends partly on Streamlit's own element identifiers and may need work after a Streamlit upgrade.

## PN-001 · Understanding requests
**Ships in** 0.9.0 · **Date** 2026-12-17

- **Reason:** real use showed that "Summarise the letter" and "Can you read the document?" found nothing, and that a follow-up rewrite could change the request ([`docs/EVALUATION.md`](docs/EVALUATION.md), section 7).
- **Affected:** `src/voicerag/understanding.py`, `retrieval.py`, `pipeline.py`, `generation.py`, `evaluation/requests.json`, `evaluation/run_requests.py`.
- **User-visible:** summaries, named sections, page numbers and "which documents do I have?" are answered from the right passages; the ending of a document is included in overviews.
- **Backend / infrastructure:** rules recognise clear wording; a small model is asked only for follow-ups or unclear requests, and its reply is checked against fixed categories and the chat's own documents.
- **Security:** hidden instructions in a PDF cannot choose a category or a document outside the chat.
- **Tests:** unit tests in `test_understanding.py` and `test_retrieval.py`. Evaluation: 20 of 49 before, 49 of 49 after, 57 of 58 on the extended set (re-run on 2026-12-18 with the same result). The 66-question retrieval results are unchanged.
- **Known limitations:** the requests were written by the people and tools that made the fix, and two of the three documents are synthetic.

---

Earlier work, before versions were recorded, is summarised at the end of [`CHANGELOG.md`](CHANGELOG.md) and is in the Git history.
