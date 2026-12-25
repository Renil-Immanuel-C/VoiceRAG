# Security and privacy

## What leaves the app, and where it goes

| Data | Sent to | When |
|---|---|---|
| Text of every uploaded PDF, in passages | Cloudflare Workers AI | While indexing |
| Each question (after follow-up rewriting) | Cloudflare Workers AI | When searching; not for summaries, pages or lists of documents |
| Question, recent conversation, file names, the passages being read (the full text of a short document) | Groq | When answering |
| Question, recent conversation, file names and the first 160 characters of each document in the chat | Groq | When a request is a follow-up or unclear |
| Voice recording | Groq | Only after the visitor records and submits one, or, in PureVoice, after each spoken question (the browser sends the turn when the visitor stops speaking; silence is not sent) |
| Answer text | A voice installed on the visitor's device | When read aloud. Online voices offered by the browser are never used |

PDF files themselves are never sent to a provider, only their text.

**Provider policies** (read on 2026-12-16; check them again before relying on them):
- Cloudflare: no retention of inputs or outputs, no training on them ([data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/)).
- Groq: inputs are not kept by default, but may be logged for up to 30 days to investigate errors or abuse. You can switch on Zero Data
  Retention in [Data Controls](https://console.groq.com/settings/data-controls), which is recommended before going public
  ([your data](https://console.groq.com/docs/your-data)). That page does not say whether data is used for training.
  **Whether Zero Data Retention is switched on for this project's Groq account has not been verified:** it is a console setting that
  nothing in this repository can read. Until someone has checked it, assume the 30-day logging applies.

## What the app keeps

- Documents, passages and conversations exist only in server memory, separately for each browser session. They are deleted when the
  visitor removes them, deletes the chat, presses Clear session, or disconnects. A server that crashes loses them too.
- The visitor's own browser stores two small entries: today's date with the number of questions asked, and the chosen voice and speed. The
  count is sent to the app to continue it after a reload. Neither contains an identifier, and the app sets no cookie of its own.
- PDFs and recordings are processed from memory. The app writes neither to disk.
- Logs contain counts and error types, not file names, questions, document text, keys or provider messages.
- VoiceRAG's own code contains no analytics, advertising or tracking service, keeps no user accounts and has no conversation database. It does not collect behaviour analytics.
- The hosting platform and the browser are outside the app's control and have their own logs.

## The hosting platform

On the public demo, Streamlit Community Cloud serves the app and may collect operational, diagnostic or usage information. This is separate from VoiceRAG and cannot be turned off from the repository.
- `gatherUsageStats = false` in `.streamlit/config.toml` is set, but it does not necessarily switch off every request the platform makes. A browser inspection of the live deployment on 2026-12-19 (signed out, Chrome, field names and addresses only; values were not kept) saw:
  - on the platform's own page around the app: requests to Google Analytics, Google Tag Manager, DoubleClick, Heap and Segment;
  - inside the app's frame: a Streamlit usage report sent to `webhooks.fivetran.com`, with fields such as a session id, the page address, the Streamlit version, browser details and load timings.
- None of that comes from VoiceRAG's code (a test checks that the repository names none of these services). Question and document text were not among the field names seen, but what the platform collects or keeps on its servers has **not** been verified, so this project does not promise that a hosted deployment is free of tracking or telemetry.
- Running the app elsewhere would not involve the platform's page, but this project has not inspected the browser requests of a self-hosted run, so it makes no claim about them. The AI providers' handling of data is described above and is unchanged.

## Protections

| Risk | Protection | Tested by |
|---|---|---|
| One visitor reading another's documents | A separate, randomly named collection per chat | `test_vector_store.py`, `test_workspace.py`, and two browsers against a running app |
| Documents leaking from one chat into another | The same: a search is given one chat's collection only | `test_workspace.py`, `test_app.py` |
| Malicious or broken PDF | Size, type, page, text and passage limits. Parsing in a separate process with a time limit (and CPU and memory limits on Linux), without API keys in its environment | `test_pdf_reader.py`, `test_pipeline.py` |
| Instructions hidden in a PDF | Document text is marked as untrusted, can't close its section of the prompt, and can't imitate our citation numbers | `test_generation.py` |
| Hidden instructions changing how a request is understood | The small model can only choose from fixed categories and from this chat's documents; anything else is discarded | `test_understanding.py` |
| Hidden instructions leaking data through the answer | Images and links in model output are switched off; HTML is never rendered | `test_display.py`, `test_app.py` |
| Invented sources | Every citation number is checked against the passages that were provided. Sources are drawn from stored data, never from model text | `test_generation.py` |
| Keys exposed | Used only on the server, kept out of `repr`, logs and messages. `.env` and `secrets.toml` are ignored by Git | `test_providers.py` |
| One visitor using up the quota | 20 questions a day, hourly limits on attempts and recordings, and a document limit across all chats | `test_app.py`, `test_limits.py` |
| All visitors together using up a shared free quota | An app-wide daily limit on requests to the AI provider (`VOICERAG_LLM_REQUESTS_PER_DAY`), checked before every request is sent; visitors see no numbers about it | `test_limits.py`, `test_providers.py`, `test_app.py` |
| A forged or oversized PureVoice turn | The browser's message is checked on the server: an id and base64 audio within the recording size limit, then the same WAV checks as any recording | `test_providers.py`, `test_speech.py` |
| Hostile file names | Path parts and unusual characters removed; shown as plain text | `test_uploads.py`, `test_display.py` |

## Known risks that remain

- **Prompt injection can't be fully prevented.** A PDF can still influence an answer about itself. The protections limit the damage: the
  model has no tools, sees only that session's documents, and its output can't load anything.
- **Secrets inside documents are not detected.** A password in an uploaded PDF is sent to the providers like any other text.
- **A correct citation is not proof.** The check shows that the cited passage exists, not that it supports the sentence.
- **Visitor limits can be avoided**, for example by clearing the browser's site data or using a private window. The providers' own daily limits are the real ceiling, so a determined visitor
  can use up the day's free quota. Nothing is billed on the free plans.
- **The app-wide limit lives in memory.** A restart resets it, each server instance keeps its own, and it protects the quota, not against a determined attacker.
- **No sign-in.** Anyone with the link can use a public deployment.
- **A web address in an answer** may still appear as a clickable link. Nothing loads unless it is clicked.

## If a key leaks

Delete it at the provider ([Groq](https://console.groq.com/keys), [Cloudflare](https://dash.cloudflare.com/profile/api-tokens)), create a new
one, update `.env` or the deployment's secrets, and restart the app. Removing a key from a file or a chat does not make it safe again.
