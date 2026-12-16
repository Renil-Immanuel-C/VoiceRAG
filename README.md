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
- [Licence and credits](#licence-and-credits)

## Overview

Technical PDFs (papers, manuals, reports) are long, and finding a specific fact in them is slow. VoiceRAG lets you upload PDFs, then ask questions about them in plain language, by keyboard or microphone. It retrieves the most relevant passages and has a hosted language model write an answer grounded in those passages, with numbered citations (document, page, match strength) you can expand and check.

There are no models to install: the app calls hosted services (Groq and Cloudflare Workers AI) that have free tiers, and your browser reads answers aloud. That means document text, questions and recordings **do leave your machine**. See [Privacy](#privacy) before you upload anything sensitive.

## Key features

| Area | What is implemented |
|---|---|
| Documents | Multi-PDF upload, validation (type, size, pages, password, corrupt or empty files), parsing in a separate process with a time limit, header/footer and hyphenation cleanup, duplicate detection by content hash, per-document delete |
| Retrieval | Sentence-aware passages (800 characters, 150 overlap, one page each), semantic and keyword search combined, an evidence check before the model is called, support for whole-document questions, optional per-document scope |
| Answers | Grounded prompt, refusal when the documents do not contain the answer, follow-up questions rewritten into standalone search queries, streamed output with a live step timeline |
| Citations | Numbered `[n]` markers shown as badges, expandable source passages with document, page and match strength, citations the model invented are removed and reported |
| Voice | Recordings transcribed into an editable question, answers read aloud by the browser with pause, resume, stop and replay |
| Interface | Streamlit app with light and dark themes, self-hosted fonts, responsive layout, safe rendering of untrusted PDF text |

## Architecture

```mermaid
flowchart LR
    PDF[PDF] --> X[Extract text<br/>separate process] --> C[Clean and split<br/>one page per passage] --> E[Embed<br/>Cloudflare bge-m3] --> DB[(ChromaDB<br/>in memory, per session)]
    MIC[Microphone] --> STT[Transcribe<br/>Groq Whisper] --> ED[Edit, then send]
    ED --> Q[Question]
    TXT[Keyboard] --> Q
    Q --> RW[Rewrite follow-up<br/>Groq gpt-oss-20b] --> R[Retrieve<br/>semantic + keyword]
    DB --> R
    R -->|no evidence| N[Say so, without<br/>calling the model]
    R --> G[Answer<br/>Groq gpt-oss-120b] --> V[Check citations] --> A[Answer + sources]
    A --> S[Read aloud<br/>by the browser]
```

Modules, design decisions and how to change a provider: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## How it works

**Indexing.** Each PDF is validated and its text extracted page by page in a separate process. The text is cleaned (repeated headers and footers, hyphenation, ligatures) and split into passages that never cross a page, so every passage has an exact page number. Passages are embedded and stored in memory for the current browser session only. Uploading an identical file again is detected and skipped.

**Asking.** A follow-up question is first rewritten so that it makes sense alone. Semantic and keyword search then look for passages together. A passage is used only if it is similar enough to the question or contains its distinctive terms. If none qualifies, the app says it could not find the answer **without calling the language model**. Questions about the whole document ("What is this about?") get its opening, summary-like sections and samples from the rest instead.

**Checking.** Citation numbers that don't match a real passage are removed. Sources always come from stored data, never from model text. An answer without any citation is marked as such.

**Voice.** A recording is transcribed and placed in the chat box, so mistakes can be corrected before sending. Answers are read aloud by the browser, with pause, resume and stop.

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
| Fonts | Space Grotesk, Inter, JetBrains Mono, self-hosted |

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

Then open the address Streamlit prints (normally http://localhost:8501).

To put the app online, follow [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Configuration

Settings are read from environment variables, then from `.env`. Only the three keys above are required. [`.env.example`](.env.example) lists everything with its default value.

| Variable | Default | Meaning |
|---|---|---|
| `VOICERAG_LLM_MODEL` | `openai/gpt-oss-120b` | Model that writes answers (also selectable in the app) |
| `VOICERAG_REWRITE_MODEL` | `openai/gpt-oss-20b` | Model that rewrites follow-up questions |
| `VOICERAG_EMBED_MODEL` | `@cf/baai/bge-m3` | Embedding model |
| `VOICERAG_STT_MODEL` / `VOICERAG_STT_LANGUAGE` | `whisper-large-v3-turbo` / `en` | Speech recognition. `auto` detects the language |
| `VOICERAG_LLM_BASE_URL`, `VOICERAG_EMBED_BASE_URL`, `VOICERAG_STT_BASE_URL` (and `..._API_KEY`) | Groq, Cloudflare, Groq | Use another OpenAI-compatible provider |
| `VOICERAG_CHUNK_SIZE` / `VOICERAG_CHUNK_OVERLAP` | `800` / `150` | Passage length and overlap in characters |
| `VOICERAG_TOP_K` | `4` | Passages retrieved per question |
| `VOICERAG_MIN_SCORE` | `0.5` | Minimum similarity. Measured for `bge-m3`; measure again if you change the embedding model |
| `VOICERAG_MAX_PDF_MB` / `_MAX_PAGES` / `_MAX_CHUNKS` | `25` / `400` / `2000` | Limits for one PDF |
| `VOICERAG_MAX_DOCUMENTS` | `5` | Documents per session |
| `VOICERAG_PDF_TIMEOUT_S` / `VOICERAG_MAX_AUDIO_S` | `60` / `60` | Time allowed for reading a PDF, and longest recording |
| `VOICERAG_MAX_QUESTIONS_PER_HOUR` | `20` | Questions, and separately recordings, per session |

## Usage

1. Add one or more PDFs in the sidebar and wait for "Ready" on each card.
2. Type a question, pick an example, or press the microphone and speak. A spoken question appears in the chat box, where you can correct it before sending.
3. Read the answer. The numbered badges match the source cards below it: expand one to see the exact passage and its page.
4. Ask follow-ups ("and what about its limitations?"). The app works out what you mean from the conversation.
5. Press **Listen** under any answer, or turn on **Read answers aloud** to hear each one automatically.
6. **Start over** deletes the documents and the conversation. Leaving the page does too.

Command-line helpers in [`scripts/`](scripts): `check_services.py` (test the keys), `ingest_preview.py` (inspect passages), `search_demo.py` (see what a question finds), `ask_demo.py` (ask from a terminal).

## Privacy

This app uses hosted services. The text of your PDFs goes to Cloudflare to be indexed. Your questions, recent conversation, matching passages and recordings go to Groq. The app itself keeps documents in memory only, for the current session. Don't upload confidential or personal documents. Details, provider policies and known risks: [`docs/SECURITY.md`](docs/SECURITY.md).

## Project structure

```
VoiceRAG/
├── app.py                  Streamlit front end
├── src/voicerag/           Core package
│   ├── config.py           Settings
│   ├── providers.py        Client and error messages for hosted services
│   ├── pdf_reader.py       Validation; runs pdf_worker.py in a separate process
│   ├── text_cleaner.py     Header/footer, hyphenation and whitespace cleanup
│   ├── chunking.py         Sentence-aware, page-bounded passages
│   ├── embeddings.py       Hosted embeddings
│   ├── vector_store.py     ChromaDB, one collection per session
│   ├── retrieval.py        Semantic and keyword search, overviews, evidence check
│   ├── llm.py              Hosted language models
│   ├── generation.py       Prompt, streaming, rewriting
│   ├── citations.py        Citation checks
│   ├── conversation.py     History sent to the model
│   ├── pipeline.py         Indexing and question-answering flows
│   ├── speech_to_text.py   Recording checks and hosted transcription
│   ├── text_to_speech.py   Prepares answers to be spoken
│   ├── limits.py           Per-session limits
│   ├── uploads.py          Safe file names
│   ├── display.py          Safe text rendering
│   └── metrics.py          Evaluation metrics
├── ui/                     Theme, and the browser speech player
├── static/fonts/           Self-hosted fonts and their licences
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

This is a small test made by the people and tools that built the app, not an independent benchmark. Method, failures and commands: [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Limitations

- Scanned PDFs without a text layer are rejected; there is no OCR.
- Answers can be wrong. The citation check proves that a cited passage exists, not that it supports the claim, so check the sources shown.
- Questions that need many pages can be answered incompletely, because only a few passages are sent to the model.
- The similarity threshold (0.50) was measured on two documents, and the margin above unrelated questions was small. It may need adjusting for other documents.
- The free tiers have daily limits, shared by everyone who uses the same keys. When one is reached, the app says so and stops answering until it resets.
- There are no user accounts. Anyone who can open a public deployment can use its quota.
- Spoken answers depend on the voices in the visitor's browser. The app was tested in Chromium only.
- Not tested: real speakers with different accents or background noise, real scanned documents, and long PDFs near the limits on the hosted services.

## Future improvements

- OCR for scanned PDFs
- Reranking of retrieved passages
- Checking that each cited passage supports its sentence
- Independent evaluation on more documents

## Licence and credits

VoiceRAG is released under the [MIT License](LICENSE).

- **Evaluation report (not included).** The evaluation uses the public report *Machine Learning with Limited Data* (original version) by Dstl, the UK Defence Science and Technology Laboratory, © Crown copyright 2020, published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) except where otherwise stated inside the document (some figures in it are credited as CC BY-SA). It is **not stored in this repository** and is not covered by this project's MIT licence. Get it from the [official GOV.UK publication page](https://www.gov.uk/government/publications/machine-learning-with-limited-data), or run `python evaluation/sample_report.py` to download it to `docs/sample.pdf` and verify it against the expected SHA-256. The screenshots in `docs/images/` show short excerpts from it, shown here with the same attribution.
- **Fonts.** Space Grotesk, Inter and JetBrains Mono are used under the SIL Open Font License 1.1. Licence texts and sources are in [`static/fonts/`](static/fonts).
- **Models.** The hosted models are used through Groq and Cloudflare and are not part of this repository. Each provider's terms and each model's licence apply.
- **Libraries.** Streamlit, the OpenAI Python client, httpx2, PyMuPDF, ChromaDB, NumPy and python-dotenv are used under their respective licences. PyMuPDF is AGPL-3.0 or commercial, which matters if you offer a modified version as a service.
