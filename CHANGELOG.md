# Changelog

All notable changes to VoiceRAG are recorded here, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/). The current version is in [`VERSION`](VERSION); the reasons behind each
change are in [`PATCH_NOTES.md`](PATCH_NOTES.md); how to make a release is in [`docs/RELEASE_PROCESS.md`](docs/RELEASE_PROCESS.md).

This file describes the software, not its use. It never contains keys, tokens, document text, questions, transcripts or personal data.

## [Unreleased]

### Added
### Changed
### Fixed
### Security
### Documentation

## [0.9.2] — 2026-12-19

A patch release that makes the privacy wording precise about what VoiceRAG does and what its host may do.

### Changed
- The Privacy & data page, the About page, the README and the security document no longer promise that a hosted deployment is free of analytics or tracking. They now say what is true: VoiceRAG adds no analytics, advertising trackers or accounts of its own and keeps no conversation database, while the hosting platform (Streamlit Community Cloud) may collect its own operational and usage data.
- The row of facts on the Privacy page reads "No account or trackers of its own".

### Security
- `docs/SECURITY.md` has a new section on the hosting platform. An inspection of the live deployment saw requests from the platform's own page (Google Analytics, Google Tag Manager, DoubleClick, Heap, Segment) and a Streamlit usage report sent from inside the app's frame, although `gatherUsageStats` is `false`. None of it comes from this repository. What the platform collects is not verified.
- A test now fails if the repository names an analytics or tracking service, and if an unqualified claim about analytics, tracking or telemetry returns to the app, the README or the documents.

### Documentation
- `PATCH_NOTES.md` (PN-004) gave the 0.9.0 test count as 389; the release has 398 (counted again from the tagged commit).
- `docs/DEPLOYMENT.md` explains three 404 messages in the browser console. All three come from the platform's page around the app (a Heap script and two `/api/v2/user/details` calls for a signed-out visitor), not from VoiceRAG.

## [0.9.1] — 2026-12-19

A patch release after the first hosted deployment: fixes for running inside Streamlit Community Cloud and a shorter Privacy page.

### Changed
- **Privacy & data** is now short questions with answers that open with a small animation ("Is my data saved?", "Who else receives my data?", "Are the API keys safe?" and so on), a row of three facts, and a "How it's built" section with the processing steps from PDF to voice. The facts are the same as before, in fewer words; the long cards and the table were removed.

### Fixed
- When the app is shown inside another page, as on Streamlit Community Cloud, its top bar now leaves room for that page's own toolbar (Share, GitHub) instead of sitting under it.
- The app read its settings once per server process and kept "keys missing" even after hosted secrets were saved. It now reads them again while any key is missing, so saved secrets are noticed without a restart. Nothing changes once the keys are present.

### Documentation
- The daily question count is kept per website address, so `localhost` and a deployed address count separately; stated in the README.

## [0.9.0] — 2026-12-18

The first versioned release. It is feature-complete for a portfolio demo and deliberately **not** 1.0.0: the public deployment checklist in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) (new keys, Zero Data Retention, a check on a real phone) has not been completed. The release is
ready to be committed locally; it has not been deployed.

### Added
- **Conversations.** Up to five temporary chats per session, each with its own documents and history. Rename, clear and delete. Titles come from the file name or the first question, without a model call.
- **Answers.** Streamed answers with visible steps, a Stop button, Copy, Regenerate for the latest answer, message times in the visitor's time zone, and Markdown including code blocks and tables.
- **Sources.** Grouped by document and then by page, most relevant pages first, with a "View all sources" control. Citation badges open a source panel that shows the stored passage.
- **Request understanding.** Summaries, named sections, page numbers, "which documents do I have?" and follow-ups are recognised and handled separately from fact search. A small model is asked only when rules are not enough.
- **PureVoice.** An optional, turn-based spoken mode beside Document Chat: listen, transcribe, search, answer, read aloud, listen again. Start, Send now, Pause, Resume, Interrupt and Stop. It is not real-time voice chat.
- **Add existing document.** Reuses a PDF already indexed in this session in another chat without uploading or embedding it again. Each chat keeps its own copy of the passages.
- **Privacy & data and About VoiceRAG** as in-app pages with their own addresses (`/privacy`, `/about`), a back link, and the open conversation kept.
- **Usage limits.** 20 questions a day for each visitor, a limit on attempts per hour, and an app-wide daily limit on requests to the AI provider (`VOICERAG_LLM_REQUESTS_PER_DAY`, default 300). A failed question is given back to the visitor's allowance. The app-wide limit counts every request that is sent, failed ones too, because the provider counts them.
- **Interface.** Light, dark and system appearance, an animated loading screen and logo that follow what the app is doing, a phone layout, support for reduced motion.
- **Voice output.** One shared browser speech engine for Listen buttons and voice settings, with choice of voice and speed, pause, resume and stop.
- **Assets.** Self-hosted Manrope, Inter, DM Serif Display and JetBrains Mono (each with its licence) and Lucide icons (ISC licence).
- **Evaluation.** A 58-request set and runner (`evaluation/requests.json`, `evaluation/run_requests.py`).
- **Patch history.** `CHANGELOG.md`, `PATCH_NOTES.md`, `VERSION`, `docs/RELEASE_PROCESS.md` and `tests/test_version.py`, which keeps them consistent.

### Changed
- Retrieval of overviews now includes the ending of a document and the documents named in a question. The similarity threshold is unchanged at 0.50.
- Space Grotesk was replaced by Manrope; the old font files and licence were removed.
- A line the model writes in bold on its own is shown as a heading. Read-aloud pieces end at sentences, and short sentences share a piece, so browsers pause less between them.
- When a provider's daily quota is used up, visitors read "isn't available right now. It should be back within a day", and the log (not the page) names the service.
- The version is read from `VERSION` by `pyproject.toml` and by the package. It was `0.1.0` in two places before.

### Fixed
- Requests such as "Summarise the letter" and "Can you read the document?" found nothing. Whole-document wording was incomplete, and a follow-up rewrite could change the request.

### Security
- The app-wide daily limit protects the shared free quotas: nothing is sent to a provider once it is used up, and visitors see no consumption numbers.
- PureVoice turns are validated on the server before any transcription (an id, base64 audio within the recording size limit, then the usual WAV checks).
- Reusing a document copies stored passages into the other chat's own collection, so a search still sees one chat only. Copies between different embedding models are refused.
- Checked again for this release, with nothing found: a secret scan of the 162 files in the working tree, and a search for telemetry, outside requests and writes to disk. Streamlit usage statistics and ChromaDB telemetry remain off.

### Documentation
- README, architecture, security, deployment and evaluation documents describe the new pages, PureVoice, document reuse and the limits, including what the limits cannot do.
- The three screenshots in `docs/images/` show the current interface, taken from a run against the real services.

## Earlier development (before versions were recorded)

| Date | Commit | What it was |
|---|---|---|
| 2026-10-30 | `151ce06` to `5043c33` | Batches 1 to 6: PDF reader, cleaner and chunker; embeddings, ChromaDB and retrieval; grounded answers and citation checks; Streamlit interface; local speech; evaluation set |
| 2026-11-10 | `d9f144e`, `578bc01`, `410a1d7` | Interface polish, citation badges, violet theme with self-hosted fonts |
| 2026-11-15 | `7a82f6a` | Preparation for a public repository |
| 2026-12-16 | `ddd841a` | Move to hosted services (Groq and Cloudflare Workers AI) and preparation for Streamlit Community Cloud |

`pyproject.toml` said `0.1.0` during this time, but no release was tagged.
