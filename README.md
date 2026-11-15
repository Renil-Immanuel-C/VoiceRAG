# VoiceRAG

**A local-first, voice-enabled question-answering app for technical PDFs. Ask by typing or speaking, and every answer cites the pages it came from.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Local first](https://img.shields.io/badge/runs-100%25%20locally-6D28D9)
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
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Licence and credits](#licence-and-credits)

## Overview

Technical PDFs (papers, manuals, reports) are long, and finding a specific fact in them is slow. VoiceRAG lets you upload PDFs, then ask questions about them in plain language, by keyboard or microphone. It retrieves the most relevant passages and has a local language model write an answer grounded in those passages, with numbered citations (document, page, similarity) you can expand and check.

Everything runs on your own machine: PDF parsing, embeddings, the vector database, the language model, speech recognition and speech synthesis. No document, question or recording is sent to a cloud service. Model weights are downloaded once and then used offline.

## Key features

| Area | What is implemented |
|---|---|
| Documents | Multi-PDF upload, validation (type, size, password, corrupt/empty files), per-page text extraction, header/footer and hyphenation cleanup, duplicate detection by content hash, per-document delete |
| Retrieval | Sentence-aware chunking (800 characters, 150 overlap, one page per chunk), local embeddings, persistent ChromaDB store, top-k search with a minimum-similarity gate, optional per-document scope |
| Answers | Grounded prompt, refusal when the documents do not contain the answer, follow-up questions rewritten into standalone search queries, streamed output with a live step timeline |
| Citations | Numbered `[n]` markers shown as badges, expandable source passages with document, page and match strength, citations the model invented are removed and reported |
| Voice | Microphone input transcribed locally with faster-whisper, optional spoken answers using your operating system's voice, replayable audio |
| Interface | Streamlit app with light and dark themes, self-hosted fonts, responsive layout, safe rendering of untrusted PDF text |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Indexing (on upload)"]
        PDF[PDF file] --> R[pdf_reader<br/>validate + extract per page]
        R --> C[text_cleaner]
        C --> K[chunking<br/>800 chars, 150 overlap]
        K --> E1[embeddings<br/>nomic-embed-text via Ollama]
        E1 --> DB[(ChromaDB<br/>persistent, cosine)]
    end

    subgraph Ask["Question answering"]
        MIC[Microphone] --> STT[faster-whisper<br/>local speech-to-text]
        TXT[Typed question] --> Q[Question]
        STT --> Q
        Q --> CQ[condense_question<br/>follow-ups become standalone]
        CQ --> E2[embed query]
        E2 --> DB
        DB --> RT[retrieval<br/>top-k + min similarity]
        RT -->|no passage passes| NE[refuse without calling the LLM]
        RT --> G[generation<br/>grounded prompt, Ollama LLM]
        G --> V[verify_citations]
        V --> UI[Streamlit UI<br/>answer + sources]
        UI --> TTS[pyttsx3<br/>optional spoken answer]
    end
```

The diagram follows the modules in [`src/voicerag/`](src/voicerag): `pdf_reader`, `text_cleaner`, `chunking`, `embeddings`, `vector_store`, `retrieval`, `generation`, `pipeline`, `speech_to_text`, `text_to_speech`, `uploads`, `display` and `config`. [`app.py`](app.py) is the Streamlit front end that wires them together.

## How it works

**Indexing.** Each uploaded PDF is validated, its text extracted page by page, cleaned (repeated headers and footers, hyphenation, ligatures) and split into sentence-aware chunks that never cross a page boundary, so every chunk has an exact page number. Each chunk is embedded with `nomic-embed-text` (served by Ollama) and stored in a persistent ChromaDB collection under a deterministic ID. Re-uploading an identical file is detected by its SHA-256 hash and skipped.

**Asking.** A typed question is used directly. A spoken question is transcribed locally by faster-whisper. If the conversation already has history, the question is first rewritten into a standalone search query. The query is embedded, the closest chunks are fetched from ChromaDB, and chunks below the minimum similarity are dropped. If nothing passes, the app answers that it could not find the answer **without calling the language model**. Otherwise the remaining passages are placed in a grounded prompt and the Ollama model streams an answer. Citation markers that do not point at a real passage are removed, and the sources are always drawn from stored metadata, never from model text.

**Speaking back.** If "Read answers aloud" is on, the answer text is prepared for speech and synthesised with the operating system's voice, then shown with an audio player for replay.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| UI | [Streamlit](https://streamlit.io) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io) |
| Vector store | [ChromaDB](https://www.trychroma.com) (local, persistent) |
| Embeddings and LLM | [Ollama](https://ollama.com) running locally. Defaults: `nomic-embed-text` (embeddings) and `qwen3:4b` (answers) |
| Speech-to-text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), `small` model, CPU int8 |
| Text-to-speech | [pyttsx3](https://github.com/nateshmbhat/pyttsx3) (Windows SAPI5 voices on Windows) |
| Tests | pytest, Streamlit `AppTest` |
| Fonts | Space Grotesk, Inter, JetBrains Mono, self-hosted (no CDN) |

There are no external API calls at run time. Ollama, Whisper and the system voice all run on the local machine.

## Screenshots

| Empty state | Document indexed |
|---|---|
| ![Empty state](docs/images/01-empty-state.png) | ![Document ready](docs/images/02-document-ready.png) |

The hero image above shows a cited answer with an expanded source passage. These screenshots use the 38-page public report listed under [Credits](#licence-and-credits) (not included in the repository) and were captured from the running app in dark mode. The first answer after starting Ollama includes the time to load the model into memory, which is why that screenshot reports a long duration.

## Installation

**Requirements**

- Python 3.11 or newer
- [Ollama](https://ollama.com/download) installed and running
- Enough memory for the chosen model. The default `qwen3:4b` (about 2.5 GB download) ran on a laptop with 16 GB RAM and a 4 GB GPU during development
- Windows is the tested platform. Spoken answers use the operating system's voice through pyttsx3 and were only tested with Windows SAPI5

**Steps (PowerShell)**

```powershell
git clone https://github.com/Renil-Immanuel-C/VoiceRAG.git
cd VoiceRAG

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull qwen3:4b

streamlit run app.py
```

Then open the address Streamlit prints (normally http://localhost:8501).

The Whisper `small` speech model is downloaded automatically the first time you ask a spoken question, so that first voice question needs an internet connection once.

## Configuration

Settings are read from `VOICERAG_*` environment variables. All have defaults, and nothing is required. [`.env.example`](.env.example) lists them with their default values (the app reads the process environment, so set them in your shell, for example `$env:VOICERAG_LLM_MODEL = "qwen2.5:7b"`).

| Variable | Default | Meaning |
|---|---|---|
| `VOICERAG_LLM_MODEL` | `qwen3:4b` | Ollama model that writes answers (also selectable in the app) |
| `VOICERAG_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `VOICERAG_OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `VOICERAG_CHUNK_SIZE` / `VOICERAG_CHUNK_OVERLAP` | `800` / `150` | Chunk length and overlap in characters |
| `VOICERAG_TOP_K` | `4` | Passages retrieved per question |
| `VOICERAG_MIN_SCORE` | `0.58` | Minimum cosine similarity to use a passage |
| `VOICERAG_DATA_DIR` | `data` | Where the vector store and uploaded PDFs are kept |
| `VOICERAG_MAX_PDF_MB` | `50` | Largest accepted PDF |
| `VOICERAG_STT_MODEL` / `_DEVICE` / `_COMPUTE_TYPE` / `_LANGUAGE` | `small` / `cpu` / `int8` / `en` | faster-whisper settings |
| `VOICERAG_TTS_RATE` | `175` | Speech rate for spoken answers |

The in-app Settings panel exposes the answer model, how many passages to read, the minimum match, and which documents to search.

## Usage

1. Start the app and drag one or more PDFs into the sidebar. Wait for "Ready" on each card.
2. Type a question, pick an example, or press the microphone in the chat box and speak.
3. Read the answer. The `[1]`, `[2]` badges link to the source cards below it: expand one to see the exact passage, its page and how closely it matched.
4. Ask follow-ups ("and what about its limitations?") and the app resolves the reference from the conversation.
5. Turn on **Read answers aloud** in the sidebar to hear answers.

If your documents do not contain the answer, the app says so instead of guessing.

Command-line helpers live in [`scripts/`](scripts): `ingest_preview.py` (inspect chunking), `search_demo.py` (index and search), `ask_demo.py` (ask from a terminal), `voice_roundtrip.py` (text to speech to text accuracy check).

## Project structure

```
VoiceRAG/
├── app.py                  Streamlit front end
├── src/voicerag/           Core package
│   ├── pdf_reader.py       Validation and per-page extraction
│   ├── text_cleaner.py     Header/footer, hyphenation and whitespace cleanup
│   ├── chunking.py         Sentence-aware, page-bounded chunks
│   ├── embeddings.py       Ollama embedding client
│   ├── vector_store.py     ChromaDB wrapper
│   ├── retrieval.py        Top-k search with similarity gate
│   ├── generation.py       Grounded prompt, streaming, citation verification
│   ├── pipeline.py         Indexing and question-answering flows
│   ├── speech_to_text.py   faster-whisper wrapper
│   ├── text_to_speech.py   pyttsx3 wrapper
│   ├── uploads.py          Safe file names and storage
│   ├── display.py          Safe text rendering helpers
│   ├── metrics.py          Retrieval/evaluation metrics
│   └── config.py           Settings from environment variables
├── ui/theme.css            Visual layer (hover, focus, state animations)
├── static/fonts/           Self-hosted fonts and their licences
├── .streamlit/config.toml  Theme and server settings
├── tests/                  pytest suite (fakes for Ollama, Whisper, TTS)
├── evaluation/             Question set, runners, raw results, sample-report downloader
├── scripts/                Command-line demos
└── docs/                   EVALUATION.md, screenshots
```

## Testing

```powershell
pip install -r requirements.txt   # includes pytest
pytest
```

The suite uses fakes for Ollama, Whisper and the text-to-speech engine, so it runs without Ollama or downloaded models. It also includes headless UI tests with Streamlit's `AppTest`. Running the app end to end (real Ollama, real Whisper, real voice) is a separate manual check.

## Evaluation

A 38-question set on two documents was used to measure retrieval and answers. Full methodology, raw outputs and caveats are in [`docs/EVALUATION.md`](docs/EVALUATION.md). Headline measurements from that report (single machine, one run per model):

| Measurement | Result |
|---|---|
| Retrieval, correct page in top 3 (answerable questions with page-level ground truth, 800/150 chunks) | 0.97 |
| Retrieval, mean reciprocal rank | 0.92 |
| Unanswerable questions refused (8 total) | 8 of 8 for both tested models |
| Answers graded correct and faithful, `qwen3:4b` | 25 of 30 |
| Answers graded correct and faithful, `qwen2.5:7b` | 24 of 30 |

To reproduce them (needs Ollama running with the models above; the answer runs call the language model and take a while):

```powershell
python evaluation/sample_report.py          # downloads and verifies the public report
python evaluation/run_retrieval.py          # retrieval metrics
python evaluation/run_answers.py            # end-to-end answers (slow)
```

The runners stop with a clear message if `docs/sample.pdf` is missing or is not the exact expected file, so the dataset is never silently evaluated against different content.

These are small-sample figures. The questions were written by the same person who built the system, the manual grading was done by a single non-independent reviewer, and the threshold was calibrated on only three unrelated questions. Treat them as a development check, not a benchmark. The report also lists the failures that were found.

## Limitations

- Scanned PDFs without a text layer are rejected; there is no OCR.
- Retrieval is semantic only. A rare technical term can be missed (one question in the evaluation failed this way); hybrid keyword search was tested as an experiment but is not part of the app.
- Questions that need several pages can be answered incompletely with the default top-4 passages.
- The citation check proves a cited passage exists, not that it supports the claim, so answers should still be verified against the shown sources.
- The similarity threshold (0.58) was calibrated on a small test set and may need tuning for other documents.
- Streamlit's built-in recorder has no elapsed-time counter.
- Spoken answers use the operating system voice and were only tested on Windows. Speech recognition is configured for English.
- Not tested: real human microphone input across accents and noise, browsers other than headless Chromium, and collections of 100+ documents.
- Single-user local app: there is no authentication.

## Future improvements

- Hybrid keyword and semantic search with a redesigned similarity gate
- OCR for scanned PDFs
- Reranking of retrieved passages
- A neural text-to-speech voice
- Independent evaluation on more documents

## Licence and credits

VoiceRAG is released under the [MIT License](LICENSE).

- **Evaluation report (not included).** The evaluation uses the public report *Machine Learning with Limited Data* (original version) by Dstl, the UK Defence Science and Technology Laboratory, © Crown copyright 2020, published under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) except where otherwise stated inside the document (some figures in it are credited as CC BY-SA). It is **not stored in this repository** and is not covered by this project's MIT licence. Get it from the [official GOV.UK publication page](https://www.gov.uk/government/publications/machine-learning-with-limited-data), or run `python evaluation/sample_report.py` to download it to `docs/sample.pdf` and verify it against the expected SHA-256. The screenshots in `docs/images/` show short excerpts from it, shown here with the same attribution.
- **Fonts.** Space Grotesk, Inter and JetBrains Mono are used under the SIL Open Font License 1.1. Licence texts and sources are in [`static/fonts/`](static/fonts).
- **Models.** Ollama models (`qwen3:4b`, `nomic-embed-text`) and the Whisper model are downloaded separately and are not part of this repository. Check each model's own licence before redistributing it.
- **Libraries.** Streamlit, PyMuPDF, ChromaDB, Ollama's Python client, faster-whisper and pyttsx3 are used under their respective licences.
