# VoiceRAG

**Ask questions about your PDFs by typing or speaking. Answers cite the pages they came from and can be read aloud.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Runs on hosted APIs](https://img.shields.io/badge/models-hosted%20free%20tiers-6D28D9)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

<p align="center">
  <img src="docs/images/03-answer-with-sources.png" alt="VoiceRAG answering a question with a cited source passage" width="900">
</p>

## Table of contents

- [Overview](#overview)
- [Key features](#key-features)
- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Technology stack](#technology-stack)
- [Screenshots](#screenshots)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Privacy](#privacy)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Versions and changes](#versions-and-changes)
- [Licence and credits](#licence-and-credits)

## Overview

Technical PDFs (papers, manuals, reports) are long, and finding a specific fact in them is slow. VoiceRAG lets you upload PDFs, then ask questions about them in plain language, by keyboard or microphone. It retrieves the most relevant passages and has a hosted language model write an answer grounded in those passages, with numbered citations (document, page, match strength) you can expand and check. A separate PureVoice mode lets you hold a spoken conversation about the documents, one turn at a time.

There are no models to install: the app calls hosted services (Groq and Cloudflare Workers AI) that have free tiers, and your browser reads answers aloud. That means document text, questions and recordings **do leave your machine**. See [Privacy](#privacy) before you upload anything sensitive.

## Key features

| Area | What is implemented |
|---|---|
| Documents | Multi-PDF upload, validation (type, size, pages, password, corrupt or empty files), parsing in a separate process with a time limit, header/footer and hyphenation cleanup, duplicate detection by content hash, per-document delete |
| Retrieval | Sentence-aware passages (800 characters, 150 overlap, one page each), semantic and keyword search combined, an evidence check before the model is called, optional per-document scope. Summaries, named sections, page numbers and "which documents do I have?" are recognised and handled separately |
| Answers | Grounded prompt, refusal when the documents do not contain the answer, follow-up questions understood from the conversation, streamed output with steps that show what is really happening, a Stop button for every question, Copy, Regenerate for the latest answer, and the time of each message in the visitor's time zone |
| Citations | Numbered `[n]` markers shown as badges. Clicking one opens a source panel (at the side, or from the bottom on phones) with the document, page, the stored passage and its match strength, and previous/next between the cited sources. Under each answer, the sources are grouped by document and then by page, the most relevant pages first; further pages are behind **View all sources**, and every passage keeps its number. Citations the model invented are removed and reported |
| Chats | Up to five temporary chats at once, each with its own documents and history; create, rename, switch, delete. A chat is named after its first document, or its first question when the file name says nothing, without asking a model; a name the visitor chose is kept. The open chat's title is in the top bar. **Add existing document** puts a PDF already uploaded in this session into another chat without uploading or indexing it again; each chat keeps its own copy of the passages, so removing it from one chat leaves the other alone |
| Voice | Recordings transcribed into an editable question. Answers read aloud by a voice on the visitor's own device, with a choice of voice and speed, and pause, resume and stop |
| PureVoice | An optional mode beside Document Chat. It listens, notices when you stop speaking, transcribes the question (Groq Whisper), answers from the documents (Groq) and reads the answer aloud (the browser's speech synthesis), then listens again. Pause, resume, interrupt and stop buttons; every turn is written into the conversation with its sources. It is turn-based, not real-time voice chat: you can't interrupt it by speaking |
| Fair use | 20 questions a day for each visitor, with a progress bar, a warning at 80% and the time of the reset. An app-wide daily limit on requests to the AI provider (300 by default) protects the shared free quota; when it is reached, every visitor is told to come back after midnight UTC. A failed question is given back to the visitor's allowance; the app-wide limit counts every request that was sent |
| Pages | **Privacy & data** explains what is sent to which service, what is kept and for how long, and offers buttons to delete it. **About VoiceRAG** describes what the app does and what it is built with (checked against the code by a test). Both open inside the app and keep the open conversation; the creator's credit links to the portfolio |
| Interface | Streamlit app with light and dark themes and a switch between them (top bar, or Appearance in the sidebar), an animated loading screen, a top bar with the conversation title and the current status, document cards with real page and passage counts, suggestions that also work before the first upload, self-hosted fonts and icons, a waveform logo that shows what the app is doing, phone layout, reduced-motion support, safe rendering of untrusted PDF text |

## Architecture

```mermaid
flowchart LR
    PDF[PDF] --> X[Extract text<br/>separate process] --> C[Clean and split<br/>one page per passage] --> E[Embed<br/>Cloudflare bge-m3] --> DB[(ChromaDB<br/>in memory, per session)]
    MIC[Microphone] --> STT[Transcribe<br/>Groq Whisper] --> ED[Edit, then send]
    ED --> Q[Question]
    TXT[Keyboard] --> Q
    Q --> RW[What is wanted?<br/>rules, or Groq gpt-oss-20b] --> R[Search, a section,<br/>or the whole document]
    DB --> R
    R -->|no evidence| N[Say so, without<br/>calling the model]
    R --> G[Answer<br/>Groq gpt-oss-120b] --> V[Check citations] --> A[Answer + sources]
    A --> S[Read aloud<br/>by the browser]
```

Modules, design decisions and how to change a provider: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## How it works

**Indexing.** Each PDF is validated and its text extracted page by page in a separate process. The text is cleaned (repeated headers and footers, hyphenation, ligatures) and split into passages that never cross a page, so every passage has an exact page number. Passages are embedded and stored in memory for the current browser session only. Uploading an identical file again is detected and skipped.

**Asking.** The app first works out what is wanted. Clear requests such as "Summarise the letter" are recognised by simple rules. Follow-ups and unclear wording go to a small model, which also rewrites follow-ups so that they make sense alone. For a specific question, semantic and keyword search then look for passages together. A passage is used only if it is similar enough to the question or contains its distinctive terms. If none qualifies, the app says it could not find the answer **without calling the language model**. 

**Summaries and sections.** A short document (up to 12 passages, about two to four pages) is read completely. From a longer one, the model gets the opening, the ending, summary-like sections and samples from the rest, and the answer says how much was read. A named section or page is read as a whole.

**Checking.** Citation numbers that don't match a real passage are removed. Sources always come from stored data, never from model text. An answer without any citation is marked as such.

**Voice.** A recording is transcribed and placed in the chat box, so mistakes can be corrected before sending. Answers are read aloud by the browser, using only voices installed on the device: Chrome and Edge also offer online voices, which would send the answer to Google or Microsoft, so the app leaves them out.

**Chats.** Each chat has its own document collection, so a search can't reach another chat's documents. All chats share the visitor's daily question allowance and the limit of five documents.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (tested with 3.11) |
| UI | [Streamlit](https://streamlit.io) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io) |
| Vector store | [ChromaDB](https://www.trychroma.com), in memory |
| Embeddings | `@cf/baai/bge-m3` on [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) |
| Answers and rewriting | `openai/gpt-oss-120b` and `openai/gpt-oss-20b` on [Groq](https://groq.com) |
| Speech to text | `whisper-large-v3-turbo` on Groq |
| Text to speech | The browser's [SpeechSynthesis API](https://developer.mozilla.org/docs/Web/API/SpeechSynthesis) |
| Tests | pytest, Streamlit `AppTest` |
| Fonts | Manrope, Inter, JetBrains Mono, self-hosted |

No models are installed locally. All three hosted services are used through the OpenAI-compatible API, so another provider can be set by configuration.

## Screenshots

| Empty state | Document indexed |
|---|---|
| ![Empty state](docs/images/01-empty-state.png) | ![Document ready](docs/images/02-document-ready.png) |

The hero image above shows a cited answer with an expanded source passage. The screenshots use the 38-page public report listed under [Credits](#licence-and-credits) (not included in the repository).

## Installation

You need Python 3.11 or newer and two free accounts. Neither asks for a payment card.

**1. Install (PowerShell)**

```powershell
git clone https://github.com/Renil-Immanuel-C/VoiceRAG.git
cd VoiceRAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, use `source .venv/bin/activate` and `cp .env.example .env`.

**2. Get the keys and put them in `.env`**

| Variable | Where to get it |
|---|---|
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) |
| `CLOUDFLARE_ACCOUNT_ID` | [Cloudflare dashboard](https://dash.cloudflare.com/sign-up) > Workers AI > **Use REST API** |
| `CLOUDFLARE_API_TOKEN` | The same page > **Create a Workers AI API Token** |

**3. Start**

```powershell
streamlit run app.py
```

After changing the code or the files in `ui/`, stop the server with Ctrl+C and start it again.

Then open the address Streamlit prints (normally http://localhost:8501).

To put the app online, follow [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Configuration

Settings are read from environment variables, then from `.env`. Only the three keys above are required. [`.env.example`](.env.example) lists everything with its default value.

| Variable | Default | Meaning |
|---|---|---|
| `VOICERAG_LLM_MODEL` | `openai/gpt-oss-120b` | Model that writes answers (also selectable in the app) |
| `VOICERAG_REWRITE_MODEL` | `openai/gpt-oss-20b` | Small model that works out what unclear requests and follow-ups mean |
| `VOICERAG_EMBED_MODEL` | `@cf/baai/bge-m3` | Embedding model |
| `VOICERAG_STT_MODEL` / `VOICERAG_STT_LANGUAGE` | `whisper-large-v3-turbo` / `en` | Speech recognition. `auto` detects the language |
| `VOICERAG_LLM_BASE_URL`, `VOICERAG_EMBED_BASE_URL`, `VOICERAG_STT_BASE_URL` (and `..._API_KEY`) | Groq, Cloudflare, Groq | Use another OpenAI-compatible provider |
| `VOICERAG_CHUNK_SIZE` / `VOICERAG_CHUNK_OVERLAP` | `800` / `150` | Passage length and overlap in characters |
| `VOICERAG_TOP_K` | `4` | Passages retrieved per question |
| `VOICERAG_MIN_SCORE` | `0.5` | Minimum similarity. Measured for `bge-m3`; measure again if you change the embedding model |
| `VOICERAG_MAX_PDF_MB` / `_MAX_PAGES` / `_MAX_CHUNKS` | `25` / `400` / `2000` | Limits for one PDF |
| `VOICERAG_MAX_DOCUMENTS` / `VOICERAG_MAX_CHATS` | `5` / `5` | Documents (all chats together) and chats per session |
| `VOICERAG_QUESTIONS_PER_DAY` | `20` | Questions per visitor and UTC day. A soft limit: the visitor's browser keeps the count |
| `VOICERAG_PDF_TIMEOUT_S` / `VOICERAG_MAX_AUDIO_S` | `60` / `60` | Time allowed for reading a PDF, and longest recording |
| `VOICERAG_MAX_QUESTIONS_PER_HOUR` | `20` | Attempts per session, including failed ones; recordings are counted separately |
| `VOICERAG_LLM_REQUESTS_PER_DAY` | `300` | Requests to the AI provider by all visitors together per UTC day: answers, request sorting and transcriptions. In memory, so a restart starts again and each server instance counts on its own. `0` means no limit |

## Usage

1. Add one or more PDFs. Each one shows its progress and then "Ready" in the sidebar.
2. Type a question, pick a suggestion, or press the microphone and speak. A spoken question appears in the chat box, where you can correct it before sending.
3. Read the answer. The numbered badges match the source cards below it: expand one to see the exact passage and its page.
4. Ask follow-ups ("and what about its limitations?"). The app works out what you mean from the conversation.
5. Press **Listen** under any answer, or turn on **Read answers aloud** to hear the latest answer and every new one. Choose the voice and speed under **Voice** in the sidebar.
6. Switch to **PureVoice** above the chat box for a spoken conversation: press **Start**, ask your question, and pause when you are done. The answer is read aloud, then it listens for the next question. **Document Chat** brings the chat box back.
7. Use **New chat** for a separate topic with its own documents, and the **···** menu beside the open chat to rename, clear or delete it. **Add existing document**, under the upload button, adds a PDF from another chat of this session.
8. **Clear session**, on the **Privacy & data** page, deletes all chats and documents. Leaving or reloading the page does too. Today's question count stays. **Clear this conversation**, on the same page, removes only the open chat's messages.

Command-line helpers in [`scripts/`](scripts): `check_services.py` (test the keys), `ingest_preview.py` (inspect passages), `search_demo.py` (see what a question finds), `ask_demo.py` (ask from a terminal).

## Privacy

This app uses hosted services. The text of your PDFs goes to Cloudflare to be indexed. Your questions, recent conversation, file names, passages from your PDFs and recordings go to Groq. The app itself keeps chats and documents in memory only, for the current session. The visitor's browser stores today's question count and the chosen voice and speed. VoiceRAG adds no analytics, advertising trackers or accounts of its own, but the platform that hosts it (Streamlit Community Cloud for the public demo) may collect its own operational and usage data, which the app cannot switch off. Don't upload confidential or personal documents. Details, provider policies and known risks: [`docs/SECURITY.md`](docs/SECURITY.md).

## Project structure

```
VoiceRAG/
├── VERSION                 The version number, the only place it is written
├── CHANGELOG.md            What changed in each version
├── PATCH_NOTES.md          Why each patch was made and how it was checked
├── app.py                  Streamlit front end: workspace, Privacy & data and About pages
├── app_pages/              Page routes (the pages themselves are drawn by app.py)
├── src/voicerag/           Core package
│   ├── config.py           Settings
│   ├── providers.py        Client and error messages for hosted services
│   ├── pdf_reader.py       Validation; runs pdf_worker.py in a separate process
│   ├── text_cleaner.py     Header/footer, hyphenation and whitespace cleanup
│   ├── chunking.py         Sentence-aware, page-bounded passages
│   ├── embeddings.py       Hosted embeddings
│   ├── vector_store.py     ChromaDB, one collection per chat
│   ├── understanding.py    What a request asks for
│   ├── retrieval.py        Search, sections, overviews, evidence check
│   ├── llm.py              Hosted language models
│   ├── generation.py       Prompts, streaming, calls to the small model
│   ├── citations.py        Citation checks
│   ├── conversation.py     History sent to the model
│   ├── pipeline.py         Indexing and question-answering flows
│   ├── speech_to_text.py   Recording checks and hosted transcription
│   ├── text_to_speech.py   Prepares answers to be spoken
│   ├── workspace.py        Temporary chats of one session
│   ├── limits.py           Per-visitor limits and the app-wide daily request limit
│   ├── uploads.py          Safe file names
│   ├── display.py          Safe text rendering
│   ├── about.py            Facts for the About page; the creator's portfolio link
│   └── metrics.py          Evaluation metrics
├── ui/                     Theme, icons, loading screen, top bar, theme switch, speech player, voice settings, question count, PureVoice
├── static/                 Logo, self-hosted fonts and their licences
├── .streamlit/             Theme and server settings, secrets example
├── tests/                  pytest suite (hosted services are faked)
├── evaluation/             Question set, runners, raw results
├── scripts/                Command-line helpers
└── docs/                   Architecture, security, deployment, evaluation
```

## Testing

```powershell
pip install -r requirements-dev.txt
pytest
```

The tests replace every hosted service with a fake, so they need no keys or network. To test the real services, run `python scripts/check_services.py`, which makes one small call to each.

## Evaluation

66 questions about two documents, 44 answerable and 22 not. Retrieval was measured on Cloudflare and the answers came from `gpt-oss-120b` on Groq.

| Measurement | Result |
|---|---|
| Found a page that contains the answer | 43 of 44 |
| Answered, with citations | 42 of 44 |
| Answers read and graded correct and supported | 39 of 44 |
| Unanswerable questions refused | 22 of 22 |
| Median time per question | 0.8 s |

A second set of 58 requests tests whether the app understands what is asked ("Can you read the document?", "Explain it like I'm five", "And the other document?"). It handles 57 of them. The version before handled 20 of the first 49.

This is a small test made by the people and tools that built the app, not an independent benchmark. Method, failures and commands: [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Limitations

- Scanned PDFs without a text layer are rejected; there is no OCR.
- Answers can be wrong. The citation check proves that a cited passage exists, not that it supports the claim, so check the sources shown.
- Summaries of long documents are based on 12 passages, not on the full text. The answer says so. Questions that need many pages can be answered incompletely for the same reason.
- A long section or chapter may be read only partly, because sections are found by their subject and not from a table of contents.
- The similarity threshold (0.50) was measured on two documents, and the margin above unrelated questions was small. It may need adjusting for other documents.
- The free tiers have daily limits, shared by everyone who uses the same keys. Five visitors who each use all 20 questions reach it. Answers then stop until it resets.
- There are no user accounts. Anyone who can open a public deployment can use its quota.
- The daily question allowance is a courtesy limit, not security: clearing the browser's site data resets it. It is kept per website address, so `localhost` and a deployed address count separately.
- The app-wide daily limit is kept in memory: a restart starts it again, it is not shared between server instances, and it is not tamper-proof. The providers' own quotas remain the real ceiling.
- PureVoice is turn-based. It decides that you have finished from about a second of silence, so a long pause mid-sentence sends the question early (and noise can keep it listening). It can't be interrupted by speaking; use the Interrupt button. It was tested in Chrome with a synthetic voice played through a simulated microphone, plus a check with the real transcription service, not with real speakers in noisy rooms or on phones.
- Spoken answers need a voice installed on the visitor's device. They were tested in Chrome and Edge on Windows, not on a real phone, Safari or Firefox.
- Not tested: real speakers with different accents or background noise, real scanned documents, and long PDFs near the limits on the hosted services.

## Future improvements

- OCR for scanned PDFs
- Reranking of retrieved passages
- Checking that each cited passage supports its sentence
- Independent evaluation on more documents

## Versions and changes

The current version is in [`VERSION`](VERSION), the only place the number is written. It is a `0.x` version: a feature-complete portfolio demo, not yet a 1.0.0. [`CHANGELOG.md`](CHANGELOG.md) lists what changed in each version, [`PATCH_NOTES.md`](PATCH_NOTES.md) says why and how each patch was checked, and [`docs/RELEASE_PROCESS.md`](docs/RELEASE_PROCESS.md) describes how a change is released. These files describe the software only and never contain keys, documents, questions or personal data.

## Licence and credits

VoiceRAG is released under the [MIT License](LICENSE).

- **Evaluation report (not included).** The evaluation uses the public report *Machine Learning with Limited Data* (original version) by Dstl, the UK Defence Science and Technology Laboratory, © Crown copyright 2020, published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) except where otherwise stated inside the document (some figures in it are credited as CC BY-SA). It is **not stored in this repository** and is not covered by this project's MIT licence. Get it from the [official GOV.UK publication page](https://www.gov.uk/government/publications/machine-learning-with-limited-data), or run `python evaluation/sample_report.py` to download it to `docs/sample.pdf` and verify it against the expected SHA-256. The screenshots in `docs/images/` show short excerpts from it, shown here with the same attribution.
- **Icons.** [Lucide](https://lucide.dev), ISC licence. The licence text is in [`ui/icons/`](ui/icons).
- **Fonts.** Manrope, Inter and JetBrains Mono are used under the SIL Open Font License 1.1. Licence texts and sources are in [`static/fonts/`](static/fonts).
- **Models.** The hosted models are used through Groq and Cloudflare and are not part of this repository. Each provider's terms and each model's licence apply.
- **Libraries.** Streamlit, the OpenAI Python client, httpx2, PyMuPDF, ChromaDB, NumPy and python-dotenv are used under their respective licences. PyMuPDF is AGPL-3.0 or commercial, which matters if you offer a modified version as a service.
