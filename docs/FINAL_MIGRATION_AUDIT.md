# Final migration audit

Written on 2026-12-16, before the migration work started. It describes the repository as it was then (the Groq
answer integration existed but was uncommitted). The result of the work is in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Verified starting point

| Claim | Checked how | Result |
|---|---|---|
| 120 tests pass | Ran `pytest` | Confirmed: 120 passed |
| Groq answers, streaming and rewriting work | Ran the real app headlessly with a live key | Confirmed |
| Ollama is still needed for embeddings | Read `embeddings.py` | Confirmed |
| Speech is local | Read `speech_to_text.py`, `text_to_speech.py` | Confirmed (faster-whisper, pyttsx3) |
| "What is this document about?" is refused | Live run on `manual.pdf` | Confirmed: 0 of 4 passages passed the 0.58 threshold |

## 2. Architecture before the migration

`app.py` (Streamlit) calls `pipeline.py`, which runs `pdf_reader` -> `text_cleaner` -> `chunking` -> `embeddings`
(Ollama, `nomic-embed-text`) -> `vector_store` (ChromaDB on disk) for indexing, and `generation` (question rewriting) ->
`retrieval` (cosine top-k and one threshold) -> `generation` (answer and citation check) for questions.

## 3. Completed integrations

- Groq answers (`openai/gpt-oss-120b`), streaming, and follow-up rewriting.
- Citation checking, including the `【1】` form that gpt-oss models write.
- PDF validation, text cleaning, page-bounded chunks, duplicate detection by content hash.

## 4. Remaining local dependencies

| Dependency | Used for | Replacement |
|---|---|---|
| `ollama` and a running Ollama server | Embeddings, optional local answers | Hosted embedding API; Groq for answers |
| `faster-whisper` and a downloaded model | Speech to text | Groq Whisper |
| `pyttsx3` (Windows voices) | Spoken answers, synthesised **on the server** | Browser SpeechSynthesis |

Hardcoded assumptions tied to these: the 0.58 threshold (measured for `nomic-embed-text` only), the match-strength
bands in `display.py`, the `search_document:` / `search_query:` prefixes, the Ollama response shape inside `Generator`,
"run `ollama list`" hints, and `VOICERAG_DATA_DIR`.

## 5. Security and privacy risks

| # | Risk | Severity once public |
|---|---|---|
| 1 | **No session isolation.** One vector store is shared by the whole server, so every visitor could list, query and delete every other visitor's documents | Critical |
| 2 | Uploaded PDFs and their text are written to disk and kept until someone deletes them | High |
| 3 | PDFs are parsed inside the web server process with no time limit. A malicious file could hang or crash the app for everyone | High |
| 4 | Model output is rendered as Markdown, so a prompt injection in a PDF could make the answer contain a remote image. The browser would load it and leak conversation text in the URL | High |
| 5 | Passage text can contain `</context>` and break out of its section of the prompt | Medium |
| 6 | Bibliography markers such as `[12]` inside a passage look the same as our citation numbers | Medium |
| 7 | No limits on pages, passages, documents, questions or recording length, so one visitor can use up the free quota | Medium |
| 8 | Provider exception text is shown to users, and file names are written to the log | Low |
| 9 | `.streamlit/secrets.toml` is not in `.gitignore` | Medium |

No key was found in tracked files or Git history.

## 6. Retrieval weaknesses

- Questions about the document as a whole share no meaning with any single passage, so a similarity threshold rejects them.
- Rare exact terms are missed by semantic search (`S11`, "Delta-Encoder", in `EVALUATION.md`).
- The threshold depends on the embedding model, so changing the model invalidates it.
- Overlapping or repeated passages can fill several of the four places.
- The evaluation set has no broad questions, follow-ups, repeated content or large documents.

## 7. Deployment blockers

1. Ollama cannot run on Streamlit Community Cloud.
2. `pyttsx3` needs an operating system voice on the server, and would play nothing useful to the visitor.
3. faster-whisper downloads a model at run time and is heavy for a 690 MB to 2.7 GB memory allowance.
4. ChromaDB needs SQLite 3.35 or newer. Community Cloud documents a Debian 11 base, which ships 3.34.
5. No session isolation (risk 1 above).
6. Groq's free plan allows **100 requests a day and 8,000 tokens a minute per model** (read from live response headers).

## 8. Provider choices

### Embeddings

| Provider | Free without a card? | Free-tier data use | Verdict |
|---|---|---|---|
| **Cloudflare Workers AI** | Yes: 10,000 neurons a day. Sign-up asks for email and password only. Requests fail when the allowance is used up; nothing is billed | No retention, no training | **Chosen** |
| Google Gemini | Free of charge; limits visible only after login | Used to improve products and may be read by human reviewers. Must not be used to serve users in the EEA, UK or Switzerland | Rejected for a public upload app |
| Cohere | Trial key, 1,000 calls a month | Broad rights to use customer data | Rejected |
| Voyage | 200M tokens, but Tier 1 limits and the training opt-out need a payment method | Opt-out needs a card | Rejected |
| Mistral | Quotas only visible after login | May be used for training unless opted out | Not verifiable |
| Jina | Trial tokens, amount not stated | Says no training, but also that its terms may be out of date | Not verifiable |
| Hugging Face | No free credits on free accounts | - | Rejected |

Model: `@cf/baai/bge-m3`. It costs 1,075 neurons per million tokens, so the daily allowance covers roughly 9 million
tokens, it is multilingual, and it needs no query or document prefixes.

Sources, read 2026-12-16: [pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/),
[limits](https://developers.cloudflare.com/workers-ai/platform/limits/),
[data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/),
[OpenAI compatibility](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/),
[account creation](https://developers.cloudflare.com/fundamentals/account/create-account/),
[Gemini terms](https://ai.google.dev/gemini-api/terms), [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing),
[Cohere limits](https://docs.cohere.com/docs/rate-limits), [Cohere terms](https://cohere.com/terms-of-use),
[Voyage limits](https://docs.voyageai.com/docs/rate-limits), [Voyage FAQ](https://docs.voyageai.com/docs/faq),
[Mistral training opt-out](https://help.mistral.ai/en/articles/455207-can-i-opt-out-of-my-input-or-output-data-being-used-for-training),
[Jina legal](https://jina.ai/legal/), [Hugging Face pricing](https://huggingface.co/docs/inference-providers/pricing).

### Speech to text

Groq `whisper-large-v3-turbo`: a production model, 100 requests a day and 25 MB a file on the free plan. Confirmed with a live
call. That call also showed Whisper inventing "Thank you." for pure silence, so silence must be caught before sending.
Sources: [speech to text](https://console.groq.com/docs/speech-to-text), [rate limits](https://console.groq.com/docs/rate-limits),
[your data](https://console.groq.com/docs/your-data).

## 9. Migration plan

1. One OpenAI-compatible client for embeddings, answers and transcription. Provider = base URL + key + model, so it can be changed by configuration.
2. Documents live in memory, per browser session. PDFs are parsed from bytes in a separate process with a time limit.
3. Transcription goes to Groq. The text lands in the chat box for editing and is not sent automatically.
4. Speech moves to the browser.
5. Retrieval: combine semantic and keyword search, handle whole-document questions separately, re-measure the threshold for the new model, extend the evaluation set.
6. Close the risks in section 5, then remove old dependencies, update the docs and prepare the deployment.

## 10. What must keep working

Groq `openai/gpt-oss-120b` answers with streaming, follow-up rewriting, verified citations with page numbers, refusals, typed
input, several PDFs with per-document scope and removal, answer-model selection, the retrieval settings, the visual theme, and
the existing tests (changed only where the component they cover is replaced).
